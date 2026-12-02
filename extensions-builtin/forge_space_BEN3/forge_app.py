"""BEN3 public demo. Run with `python app.py` on ZeroGPU, a dedicated GPU, or CPU."""
from __future__ import annotations

import glob
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import spaces  # Must precede torch and other CUDA-aware imports.

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from ben3 import BEN3

ROOT = Path(__file__).resolve().parent / "huggingface_space_mirror"
CONFIG = json.loads((ROOT / "config.json").read_text())
CHECKPOINT = ROOT / CONFIG["checkpoint"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = int(CONFIG["image_size"])
MAX_IMAGE_PIXELS = 24_000_000
MAX_VIDEO_PIXELS = 3840 * 2160
MAX_VIDEO_FRAMES = 450
MAX_SECONDS = 15
LOG = logging.getLogger("ben3-space")
# Each request gets its own directory. Gradio copies returned files to its cache.
WORK = Path(tempfile.gettempdir()) / "ben3-space-results"
WORK.mkdir(parents=True, exist_ok=True)

MODEL = BEN3(str(CHECKPOINT), image_size=IMAGE_SIZE, device="cpu", use_fp16=True, compile_model=False).to(DEVICE).eval()


def unload():
    global MODEL
    MODEL = None
    torch.cuda.empty_cache()


def job_dir():
    # Keep recent outputs long enough for Gradio to copy them and users to download.
    now = time.time()
    for path in WORK.iterdir():
        if path.is_dir() and now - path.stat().st_mtime > 86400:
            shutil.rmtree(path, ignore_errors=True)
    return Path(tempfile.mkdtemp(prefix="job-", dir=WORK))


def checkerboard(size):
    w, h = size
    tile = max(12, min(w, h) // 25)
    pattern = ((np.arange(h)[:, None] // tile + np.arange(w)[None, :] // tile) % 2)
    return Image.fromarray(np.where(pattern, 210, 240).astype(np.uint8)).convert("RGBA")


def remove_image(image, progress=gr.Progress()):
    global MODEL
    if image is None:
        raise gr.Error("Upload an image to get started.")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise gr.Error("Please use an image under 24 megapixels.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    progress(0.1, desc="Loading BEN3")
    started = time.perf_counter()
    folder = job_dir()
    try:
        progress(0.35, desc="Extracting foreground")
        with torch.no_grad():
            foreground, mask = MODEL.inference(image)
        elapsed = time.perf_counter() - started
        progress(0.8, desc="Preparing PNG files")
        fg_path = folder / "ben3-foreground.png"
        mask_path = folder / "ben3-mask.png"
        foreground.save(fg_path)
        mask.save(mask_path)
        # The checkerboard is a visual aid, not part of the PNG download.
        preview = Image.alpha_composite(checkerboard(foreground.size), foreground).convert("RGB")
        downloads = [str(fg_path), str(mask_path)]
        progress(1, desc="Done")
        return preview, mask, downloads, f"**Done** · {image.width} × {image.height} px · {elapsed:.2f}s inference"
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        LOG.exception("Image processing failed")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        raise gr.Error("Image processing failed. Try another or smaller image.") from None


def remove_batch(input_dir, output_dir, save_flat, bg_colour, progress=gr.Progress()):
    global MODEL
    # Ensure output folder exists
    os.makedirs(output_dir, exist_ok=True)

    # Supported image extensions
    image_extensions = [".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".avif"]

    # Collect all image files from input folder
    input_images = []
    for ext in image_extensions:
        input_images.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))

    if save_flat:
        bg_colour += "FF"
        colour_rgb = tuple(int(bg_colour[i:i+2], 16) for i in (1, 3, 5, 7))

    progress(0.1, desc="Loading BEN3")

    # Process each image
    processed_images = []
    total = len(input_images)
    for i, image_path in enumerate(input_images):
        try:
            image = Image.open(image_path)

            with torch.no_grad():
                foreground, mask = MODEL.inference(image)

            output_filename = os.path.join(output_dir, f"{Path(image_path).name}")
            output_filename = os.path.splitext(output_filename)[0] + ".png"

            if save_flat:
                background = Image.new("RGBA", foreground.size, colour_rgb)
                foreground = Image.alpha_composite(background, foreground)
                foreground = foreground.convert("RGB")

            foreground.save(output_filename)

            progress(0.1 + 0.9 * (i+1) / total, desc=f"Processing images · {i+1}/{total}")

            processed_images.append(output_filename)

        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")

    return processed_images


def video_metadata(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise gr.Error("This video could not be opened. Try a standard MP4.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0  # matches BEN3's native fallback
    if w <= 0 or h <= 0 or w * h > MAX_VIDEO_PIXELS:
        raise gr.Error(f"Use a video with valid dimensions, at most {MAX_VIDEO_PIXELS / 1e6:.1f} megapixels per frame.")
    return fps, w, h, frames


def remove_video(video, seconds, fps_choice, keep_audio, progress=gr.Progress()):
    global MODEL

    if not video:
        raise gr.Error("Upload a video to get started.")
    if not shutil.which("ffmpeg"):
        raise gr.Error("FFmpeg is required for video processing.")
    if keep_audio and not shutil.which("ffprobe"):
        raise gr.Error("FFprobe is required for video+audio processing.")

    fps, w, h, frames = video_metadata(video)
    seconds = min(MAX_SECONDS, max(1, int(seconds)))
    out_fps = fps if fps_choice == "Original FPS" else min(fps, float(fps_choice))
    # Cap both source duration and number of inferred frames. At typical FPS this is 15s max.
    max_frames = min(max(1, int(seconds * fps)), max(1, int(MAX_VIDEO_FRAMES * fps / out_fps)))
    if frames > 0:
        max_frames = min(max_frames, frames)
    if math.floor(max_frames * out_fps / fps) == 0:
        out_fps = fps
    progress(0.04, desc="Loading BEN3")
    folder = job_dir()
    started = time.perf_counter()
    last_update = 0.0

    def on_frame(done, total):
        nonlocal last_update
        now = time.monotonic()
        if now - last_update > 0.35 or done == total:
            progress(0.08 + 0.80 * min(1, done / max(1, total or max_frames)),
                     desc=f"Processing video · {done}/{total or max_frames} source frames")
            last_update = now

    try:
        with torch.no_grad():
            result = Path(MODEL.segment_video(
                video, output_path=folder / "ben3-foreground.webm",
                fps=out_fps, batch=1, print_frames_processed=False, webm=True,
                max_frames=max_frames, add_audio=bool(keep_audio),
                progress_callback=on_frame))
        progress(0.92, desc="Preparing video for playback")
        if not result.is_file() or result.stat().st_size == 0:
            raise RuntimeError("No output video generated")
        # The file output preserves the VP9 alpha channel even if a browser cannot display it.
        elapsed = time.perf_counter() - started
        progress(1, desc="Done")
        status = f"**Done** · {w} × {h} px · {out_fps:.2f} fps · {elapsed:.1f}s processing"
        if frames <= 0 or max_frames < frames:
            status += f" · first {max_frames / fps:.1f}s maximum"
        status += "\n\nDownload the WebM for the original alpha channel. Transparency in the player depends on your browser."
        return str(result), str(result), status
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        LOG.exception("Video processing failed")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        raise gr.Error("Video processing failed. Try a shorter or lower-resolution MP4.") from None


CSS = (ROOT / "style.css").read_text()
custom_css = "footer {display: none !important;}"

# BackgroundErase design system: brand, ink, muted, soft, and line tokens.
BRAND = gr.themes.Color(
    c50="#f1f7f4", c100="#e1eee8", c200="#c4ddd0", c300="#9bc5b1",
    c400="#6da68e", c500="#447f69", c600="#28634f", c700="#164737",
    c800="#10382a", c900="#0a281f", c950="#05140f", name="be_forest",
)
THEME = gr.themes.Soft()

HEADER = """
<div class="ben3-heading">
  <div class="ben3-heading-copy">
    <h1>BEN<span>3</span></h1>
    <h2>Background removal for images &amp; video</h2>
  </div>
</div>
"""

NAV = """
<div>
  <nav class="ben3-links" aria-label="BEN3 resources">
    <a href="https://github.com/PramaLLC/BEN3/" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
    <a href="https://backgrounderase.net/research/ben3" target="_blank" rel="noopener noreferrer">Research ↗</a>
    <a href="https://www.youtube.com/watch?v=zXS0MacHUfs" target="_blank" rel="noopener noreferrer">Video demo ↗</a>
  </nav>
</div>
"""

with gr.Blocks(title="BEN3 — BackgroundErase", css=custom_css, delete_cache=(3600, 86400), analytics_enabled=False) as demo:
    gr.HTML(HEADER, elem_id="ben3-header")
    with gr.Tabs(elem_id="workflows"):
        with gr.Tab("Image removal", id="image"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=1, min_width=300):
                    source_image = gr.Image(label="01 · Original image", type="pil", image_mode=None,
                                            sources=["upload", "clipboard"], height=350, elem_classes=["media-card", "input-media"])
                    run_image = gr.Button("Remove background", variant="primary", elem_classes="run-button")
                    image_status = gr.Markdown("Ready for an image.", elem_classes="status-text")
                with gr.Column(scale=1, min_width=300):
                    result_image = gr.Image(label="02 · Extracted foreground", type="pil", image_mode="RGB",
                                            format="png", height=350, interactive=False, elem_classes=["media-card", "output-media"])
                    image_files = gr.File(label="Download PNG and alpha mask", file_count="multiple", interactive=False, elem_classes="download-card")
                    with gr.Accordion("View alpha mask", open=False):
                        mask_image = gr.Image(label="Alpha mask · white = foreground", image_mode="L", format="png",
                                              height=250, interactive=False)
            gr.Markdown("The checkerboard is only a preview. Your foreground PNG contains a real alpha channel.", elem_classes="fine-print")

        with gr.Tab("Video removal", id="video"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=1, min_width=300):
                    source_video = gr.Video(label="01 · Original video", sources=["upload"], height=350, elem_classes=["media-card", "input-media"])
                    with gr.Accordion("Clip settings", open=True):
                        seconds = gr.Slider(1, MAX_SECONDS, value=5, step=1, label="First N seconds")
                        fps_choice = gr.Dropdown(["6", "12", "24", "Original FPS"], value="12", label="Output frames per second")
                        keep_audio = gr.Checkbox(True, label="Keep original audio (if present)")
                    run_video = gr.Button("Remove video background", variant="primary", elem_classes="run-button")
                    video_status = gr.Markdown("Ready for a video.", elem_classes="status-text")
                with gr.Column(scale=1, min_width=300):
                    result_video = gr.Video(label="02 · Processed video", format=None, height=350, elem_classes=["media-card", "output-media"],
                                            interactive=False, loop=True)
                    video_file = gr.File(label="Download transparent WebM", interactive=False, elem_classes="download-card")
                    gr.Markdown(f"**Output:** transparent WebM (VP9 alpha). Browser support for transparency varies.\n\nThe public demo processes at most {MAX_SECONDS} seconds or {MAX_VIDEO_FRAMES} output frames, whichever comes first.", elem_classes="info-panel")
            gr.Markdown("BEN3 processes video frames independently. Fine details may flicker between frames; no temporal tracking is used.", elem_classes="fine-print")

        with gr.Tab("Batch images"):
            with gr.Row():
                with gr.Column():
                    input_dir = gr.Textbox(label="Input folder path", max_lines=1)
                    output_dir = gr.Textbox(label="Output folder path (save images will overwrite)", max_lines=1)

                    run_batch = gr.Button("Remove background(s)", variant="primary", elem_classes="run-button")
                    with gr.Row():
                        save_flat = gr.Checkbox(label="Save flat (no mask)", value=False)
                        bg_colour = gr.ColorPicker(label="Background colour for saving flat", value="#000000", visible=True, interactive=True)
                with gr.Column():
                    result_batch = gr.File(label="Processed image(s)", type="filepath", file_count="multiple")


    gr.HTML(NAV, elem_id="ben3-nav")
    gr.HTML('''<div class="bottom-bar"><div><b>BEN3</b> · Built by Prama LLC / BackgroundErase<br><span>DINOv3 ViT-B/16 · DPT decoder · Multi-hypothesis mask selection</span></div><a href="https://backgrounderase.com" target="_blank" rel="noopener noreferrer">Try BackgroundErase ↗</a></div>''')
    run_image.click(remove_image, [source_image],
                    [result_image, mask_image, image_files, image_status],
                    concurrency_id="ben3", concurrency_limit=1, api_name="remove_image")
    run_video.click(remove_video, [source_video, seconds, fps_choice, keep_audio],
                    [result_video, video_file, video_status],
                    concurrency_id="ben3", concurrency_limit=1, api_name="remove_video")
    run_batch.click(remove_batch, [input_dir, output_dir, save_flat, bg_colour],
                    [result_batch],
                    concurrency_id="ben3", concurrency_limit=1, api_name="remove_batch")

    demo.unload(unload)

demo.queue(max_size=12, default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, max_file_size="100mb", show_error=False)
