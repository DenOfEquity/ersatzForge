"""Steppe 2.1 image upscaling with AyVAE-2D on ZeroGPU."""

import math
import os
import random
import tempfile
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import spaces  # noqa: E402, I001

import gradio as gr  # noqa: E402
from gradio_imageslider import ImageSlider
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from steppe.ayvae import load_ayvae  # noqa: E402
from steppe.model import load_upscaler_file  # noqa: E402
from steppe.sampling import UpscaleSettings  # noqa: E402


import backend.memory_management
DEVICE = backend.memory_management.get_torch_device()

if not backend.memory_management.should_use_bf16(DEVICE):
    import steppe.ayvae
    steppe.ayvae.MEMORY_PER_PIXEL = {"encoder": 1100*2, "teacher": 1750*2, "teacher_alpha": 1770*2, "wit": 310*2, "preview": 120*2}
    steppe.ayvae.MEMORY_PER_CELL = {"encoder": 9500*2, "teacher": 9600*2, "teacher_alpha": 10700*2, "wit": 2400*2, "preview": 0*2}


MAX_PIXELS = 1_500_000
MAX_SIDE = 2560
MAX_SEED = 2**31 - 1
FACTORS = {"2x": 1, "4x (2x → 2x)": 2}
DEFAULT = "500M · Six steps"
VARIANTS = {
    "Recursive 500M · One step": "recursive_500M_1step",
    "Recursive 100M · One step": "recursive_100M_1step",
    "Recursive 20M · One step": "recursive_20M_1step",
    "500M · One step": "2d_500M_1step",
    "500M · Six steps": "2d_500M_base",
    "100M · One step": "2d_100M_1step",
    "20M · One step": "2d_20M_1step",
}
DECODERS = ["High", "Medium", "Low"]
VAE_PATH = hf_hub_download(
    "TensorForger/AyVAE-2D", "ayvae_2d.safetensors", revision="a06cf7c2d4b01a16217e0e8852e9e7e445c51390"
)
VAE = load_ayvae(VAE_PATH, device="cpu")
UPSCALERS = {}

def load_model(model):
    suffix = VARIANTS[model]
    path = hf_hub_download(
        "TensorForger/Steppe-AyVAE-2D",
        f"steppe_ayvae_{suffix}.safetensors",
        revision="8a70eee76a106da90bf73f42e17d0b7e83b8c80f",
    )
    network = load_upscaler_file(path, resolve_vae=lambda: VAE_PATH)
    network.model.to("cpu")
    UPSCALERS[model] = network


def prepare(image: Image.Image) -> tuple[Image.Image, str]:
    """Preserve meaningful opacity, limit the input size and keep its aspect ratio."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    if image.getextrema()[3][0] == 255:
        image = image.convert("RGB")
    width, height = image.size
    ratio = min(1.0, math.sqrt(MAX_PIXELS / (width * height)), MAX_SIDE / max(width, height))
    if ratio == 1:
        return image, ""
    size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
    return image.resize(size, Image.Resampling.LANCZOS), f"Resized from {width} × {height} to fit the demo. "


def comparison_preview(image: Image.Image) -> Image.Image:
    """Show alpha edges against a neutral checkerboard, keeping the download transparent."""
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    if image.mode == "RGB":
        return image
    y, x = np.ogrid[: image.height, : image.width]
    tile = (56 + 24 * ((x // 24 + y // 24) % 2)).astype(np.uint8)
    preview = Image.fromarray(tile).convert("RGB")
    preview.paste(image, mask=image.getchannel("A"))
    return preview


def unload():
    global VAE, UPSCALERS
    del VAE, UPSCALERS


@spaces.GPU()
def upscale(
    image: Image.Image,
    scale: str = "2x",
    hff: float = 0.80,
    guidance: float = 1.0,
    seed: int = 200,
    randomize_seed: bool = True,
    noise_scale: float = 1.0,
    model: str = DEFAULT,
    decoder: str = "High",
    second_hff: float = 0.80,
) -> tuple[tuple[Image.Image, Image.Image], str, int, str]:
    """Upscale an RGB or transparent image with AyVAE and return a comparison and a full-size PNG."""
    global VAE, UPSCALERS
    if image is None:
        raise gr.Error("Upload an image or choose an example.")
    if model not in VARIANTS or decoder not in DECODERS or scale not in FACTORS:
        raise gr.Error("Choose a listed model, decoder and scale.")
        
    if model not in UPSCALERS:
        load_model(model)

    seed = random.randint(0, MAX_SEED) if randomize_seed else int(seed)
    started = time.perf_counter()
    image, note = prepare(image)
    width, height = image.size
    alpha = image.mode == "RGBA"
    passes = FACTORS[scale]
    factor = 2**passes

    backend.memory_management.unload_all_models()

    with torch.inference_mode():
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div_(255)
        pixels = functional.pad(pixels, (0, -width % 8, 0, -height % 8), mode="replicate")
        VAE = VAE.to(DEVICE)
        codes = VAE.encode(pixels[:, :3], pixels[:, 3:] if alpha else None)
        VAE = VAE.to("cpu")
        torch.cuda.empty_cache()
        UPSCALERS[model].model = UPSCALERS[model].model.to(DEVICE)
        for index, detail in enumerate((hff, second_hff)[:passes]):
            settings = UpscaleSettings(
                hff=None if detail < 0 else float(detail),
                guidance=float(guidance),
                noise_scale=None if noise_scale < 0 else float(noise_scale),
                seed=seed if VARIANTS[model].startswith("recursive_") else seed + index,
            )
            codes = UPSCALERS[model].upscale(codes, settings, device=DEVICE)
        UPSCALERS[model].model = UPSCALERS[model].model.to("cpu")
        torch.cuda.empty_cache()
        VAE = VAE.to(DEVICE)
        output = VAE.decode_image(codes, effort=decoder.lower(), decode_alpha=alpha, output_device="cpu")
        VAE = VAE.to("cpu")
        array = output[0, : height * factor, : width * factor].mul_(255).round_().byte().numpy()
        result = Image.fromarray(array)

    with tempfile.NamedTemporaryFile(prefix="steppe-", suffix=".png", delete=False) as file:
        result.save(file, format="PNG", compress_level=2)
    status = (
        f"{note}**{width} × {height} → {result.width} × {result.height}** · "
        f"{result.mode} · {time.perf_counter() - started:.1f} s · Seed {seed}"
    )
    if alpha:
        status += " · The checkerboard appears only in the preview."
    baseline = image.resize(result.size, Image.Resampling.BICUBIC)
    return (comparison_preview(baseline), comparison_preview(result)), file.name, seed, status


INTRO = """
# Steppe 2.1
Upscale a photo, illustration or transparent PNG. AyVAE encodes the image once. Steppe doubles the
resolution in one pass or chains two passes for 4×, then AyVAE decodes the final image.
**Recursive 500M** is trained to upscale its own output. Try 100M or 20M for a smaller model.

[Steppe 2 collection](https://huggingface.co/collections/TensorForger/steppe-2-6b28d25d42795f912a66bdd2) ·
[Upscalers](https://huggingface.co/TensorForger/Steppe-AyVAE-2D) ·
[AyVAE](https://huggingface.co/TensorForger/AyVAE-2D)
"""
CSS = "#col-container { max-width: 1240px; margin: 0 auto; }"

custom_css = "footer {display: none !important;}"

with gr.Blocks(title="Steppe 2.1 · Image upscaler", delete_cache=(3600, 3600), css=custom_css) as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=2):
                image_input = gr.Image(
                    label="Input · RGB or RGBA", type="pil", format="png", image_mode=None, height=360
                )
                scale = gr.Radio(list(FACTORS), value="2x", label="Upscale")
                model = gr.Dropdown(list(VARIANTS), value=DEFAULT, label="Steppe-AyVAE-2D")
                run = gr.Button("Upscale", variant="primary")
                with gr.Accordion("Settings", open=False):
                    decoder = gr.Radio(DECODERS, value="High", label="AyVAE decoder")
                    hff = gr.Slider(
                        -1,
                        1,
                        value=0.80,
                        step=0.01,
                        label="Detail · HFF",
                        info="Below zero lets the model decide. For 4×, set both detail sliders.",
                    )
                    second = gr.Slider(-1, 1, value=0.80, step=0.01, label="Second pass HFF · 4× only")
                    guidance = gr.Slider(
                        1,
                        3,
                        value=1,
                        step=0.1,
                        label="Guidance",
                        info="Higher values emphasize the requested detail.",
                    )
                    noise = gr.Slider(0, 2, value=1, step=0.05, label="Noise scale")
                    with gr.Row():
                        seed = gr.Number(label="Seed", value=200, precision=0, minimum=0, maximum=MAX_SEED)
                        randomize = gr.Checkbox(label="Randomize seed", value=True)
                gr.Markdown("Larger inputs are resized to fit 1.5 MP and 2,560 px per side.")
            with gr.Column(scale=3):
                comparison = ImageSlider(label="Bicubic ↔ Steppe · Preview", type="pil", height=545)
                status = gr.Markdown()
                download = gr.File(label="Full-resolution PNG")

    def deactivate():
        return gr.update(interactive=False)
    def activate():
        return gr.update(interactive=True)

    run.click(fn=deactivate, inputs=None, outputs=[run]).then(
        upscale,
        inputs=[image_input, scale, hff, guidance, seed, randomize, noise, model, decoder, second],
        outputs=[comparison, download, seed, status],
    ).then(fn=activate, inputs=None, outputs=[run])

    demo.unload(unload)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus(), css=CSS)
