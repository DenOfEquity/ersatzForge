import datetime
import mimetypes
import os
from functools import reduce
import warnings
from contextlib import ExitStack

import gradio as gr
from packages.gradio_modal import Modal

from PIL import Image, PngImagePlugin  # noqa: F401

from modules import gradio_extensions, infotext_utils, prompt_parser, sd_schedulers, shared  # noqa: F401
from modules import sd_models, script_callbacks, ui_extensions, deepbooru, extra_networks, ui_common, ui_postprocessing, shared_items, ui_settings, timer, sysinfo, ui_checkpoint_merger, scripts, sd_samplers, ui_extra_networks, ui_toprow, launch_utils, ui_loadsave


from modules.call_queue import wrap_gradio_gpu_call, wrap_queued_call, wrap_gradio_call, wrap_gradio_call_no_job # noqa: F401
from modules.infotext_utils import PasteField
from modules.processing_scripts import comments
from modules.shared import opts, cmd_opts
from modules.ui_components import FormRow, FormGroup, ToolButton, FormHTML, InputAccordion, ResizeHandleRow
from modules.ui_gradio_extensions import reload_javascript

from modules_forge.forge_canvas.canvas import ForgeCanvas, canvas_head
from modules_forge import main_entry, forge_space


warnings.filterwarnings("default" if opts.show_warnings else "ignore", category=UserWarning)
warnings.filterwarnings("default" if opts.show_gradio_deprecation_warnings else "ignore", category=gradio_extensions.GradioDeprecationWarning)

# this is a fix for Windows users. Without it, javascript files will be served with text/html content-type and the browser will not show any UI
mimetypes.init()
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")

# Likewise, add explicit content-type header for certain missing image types
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("image/avif", ".avif")

if not cmd_opts.share and not cmd_opts.listen:
    # fix gradio phoning home
    gr.utils.version_check = lambda: None
    gr.utils.get_local_ip_address = lambda: "127.0.0.1"

if cmd_opts.ngrok is not None:
    import modules.ngrok as ngrok
    print("ngrok authtoken detected, trying to connect...")
    ngrok.connect(
        cmd_opts.ngrok,
        cmd_opts.port if cmd_opts.port is not None else 7860,
        cmd_opts.ngrok_options
        )


# Using constants for these since the variation selector isn't visible.
random_symbol = "\U0001f3b2\ufe0f"  # 🎲️
reuse_symbol = "\u267b\ufe0f"  # ♻️
paste_symbol = "\u2199\ufe0f"  # ↙
refresh_symbol = "\U0001f504"  # 🔄
save_style_symbol = "\U0001f4be"  # 💾
apply_style_symbol = "\U0001f4cb"  # 📋
clear_prompt_symbol = "\U0001f5d1\ufe0f"  # 🗑️
extra_networks_symbol = "\U0001F3B4"  # 🎴
switch_values_symbol = "\U000021C5" # ⇅
detect_image_size_symbol = "\U0001F4D0"  # 📐


def roundM(i, m):
    i = int(i)
    m = int(m)
    
    half_m = m // 2
    return m * ((i + half_m) // m)


def calc_resolution_hires(enable, width, height, hr_scale, hr_resize_x, hr_resize_y):
    if not enable:
        return ""

    if hr_resize_x == 0 and hr_resize_y == 0:
        hr_resize_x = int(width * hr_scale)
        hr_resize_y = int(height * hr_scale)
    elif hr_resize_y == 0:
        hr_resize_y = hr_resize_x * height // width
    elif hr_resize_x == 0:
        hr_resize_x = hr_resize_y * width // height
    else:
        pass

    if sd_models.model_data.sd_model is not None:
        factor = 8 if sd_models.model_data.sd_model.is_webui_legacy_model() else 16
    else:
        factor = 16
    new_width  = roundM(hr_resize_x, factor)
    new_height = roundM(hr_resize_y, factor)

    return f"from <span class='resolution'>{width}×{height}</span> to <span class='resolution'>{new_width}×{new_height}</span>"


def resize_from_to_html(width, height, scale_by, max_dim):
    width = int(width)
    height = int(height)

    if not width or not height:
        return gr.Slider(info="(no image)"), gr.Slider(info="(no image)"), ""

    target_width_s  = int(width  * scale_by)
    target_height_s = int(height * scale_by)
    ar = width / height
    if ar >= 1.0:
        target_width_m = max_dim
        target_height_m = int(max_dim / ar)
    else:
        target_width_m = int(max_dim * ar)
        target_height_m = max_dim

    if sd_models.model_data.sd_model is not None:
        factor = 8 if sd_models.model_data.sd_model.is_webui_legacy_model() else 16
    else:
        factor = 16
    target_width_s  = roundM(target_width_s, factor)
    target_height_s = roundM(target_height_s, factor)
    target_width_m  = roundM(target_width_m, factor)
    target_height_m = roundM(target_height_m, factor)

    message_s = f"resize: from {width}×{height} to {target_width_s}×{target_height_s}"
    message_m = f"resize: from {width}×{height} to {target_width_m}×{target_height_m}"

    return gr.Slider(info=message_s), gr.Slider(info=message_m), message_s


def process_interrogate(interrogation_function, mode, ii_input_dir, ii_output_dir, *ii_singles):
    mode = int(mode)
    if mode in (0, 1):
        return [interrogation_function(ii_singles[mode]), None]
    elif mode == 2:
        assert not shared.cmd_opts.hide_ui_dir_config, "Launched with --hide-ui-dir-config, batch img2img disabled"
        images = shared.listfiles(ii_input_dir)
        print(f"Will process {len(images)} images.")
        if ii_output_dir != "":
            os.makedirs(ii_output_dir, exist_ok=True)
        else:
            ii_output_dir = ii_input_dir

        for image in images:
            img = Image.open(image)
            filename = os.path.basename(image)
            left, _ = os.path.splitext(filename)
            print(interrogation_function(img), file=open(os.path.join(ii_output_dir, f"{left}.txt"), "a", encoding="utf-8"))

        return [gr.skip(), None]


def interrogate_deepbooru(image):
    prompt = deepbooru.model.tag(image)
    return gr.skip() if prompt is None else prompt


def update_token_counter(text, steps, styles, *, is_positive=True):
    params = script_callbacks.BeforeTokenCounterParams(text, steps, styles, is_positive=is_positive)
    script_callbacks.before_token_counter_callback(params)
    text = params.prompt
    steps = params.steps
    styles = params.styles
    is_positive = params.is_positive

    apply_styles = shared.prompt_styles.apply_styles_to_prompt if is_positive else shared.prompt_styles.apply_negative_styles_to_prompt
    text = apply_styles(text, styles)

    try:
        text, _ = extra_networks.parse_prompt(text)

        if is_positive:
            _, prompt_flat_list, _ = prompt_parser.get_multicond_prompt_list([text])
        else:
            prompt_flat_list = [text]

        prompt_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(prompt_flat_list, steps)

    except Exception:
        # a parsing error can happen here during typing, and we don't want to bother the user with
        # messages related to it in console
        prompt_schedules = [[[steps, text]]]

    try:
        get_prompt_lengths_on_ui = sd_models.model_data.sd_model.get_prompt_lengths_on_ui
        assert get_prompt_lengths_on_ui is not None
    except Exception:
        return "<span>?/?</span>"

    flat_prompts = reduce(lambda list1, list2: list1+list2, prompt_schedules)
    prompts = [prompt_text for step, prompt_text in flat_prompts]
    token_count, max_length = max([get_prompt_lengths_on_ui(prompt) for prompt in prompts], key=lambda args: args[0])
    if max_length == -1:
        return f"<span>{token_count}</span>"
    return f"<span>{token_count}/{max_length}</span>"


def update_negative_prompt_token_counter(*args):
    return update_token_counter(*args, is_positive=False)


def ordered_ui_categories():
    user_order = {x.strip(): i * 2 + 1 for i, x in enumerate(shared.opts.ui_reorder_list)}

    for _, category in sorted(enumerate(shared_items.ui_reorder_categories()), key=lambda x: user_order.get(x[1], x[0] * 2 + 0)):
        yield category


def create_override_settings_dropdown(tabname, row):
    dropdown = gr.Dropdown([], label="Override settings", visible=False, elem_id=f"{tabname}_override_settings", multiselect=True, filterable=False)

    dropdown.change(
        fn=lambda x: gr.update(visible=bool(x)),
        inputs=[dropdown],
        outputs=[dropdown],
        show_progress="hidden",
    )

    return dropdown


def create_ui():
    import modules.img2img
    import modules.txt2img

    reload_javascript()

    infotext_utils.reset()

    settings = ui_settings.UiSettings()
    settings.register_settings()

    scripts.scripts_current = scripts.scripts_txt2img
    scripts.scripts_txt2img.initialize_scripts(is_img2img=False)

    with gr.Blocks(analytics_enabled=False, head=canvas_head) as txt2img_interface:
        toprow = ui_toprow.Toprow(id_part="txt2img")

        dummy_component = gr.Textbox(visible=False, interactive=False)
        dummy_component_number = gr.Number(visible=False, interactive=False)

        with ResizeHandleRow(equal_height=False):
            with ExitStack() as stack:
                stack.enter_context(gr.Column(variant="compact", elem_id="txt2img_settings"))

                scripts.scripts_txt2img.prepare_ui()

                toprow.create_inline_toprow_prompts()   # forced prompt first
                modal_show_btn_txt2img = gr.Button("Show Extra Networks", elem_classes=["button_extra_networks"])

                for category in ordered_ui_categories():
                    if category == "dimensions":
                        with FormRow():
                            with gr.Column(elem_id="txt2img_column_size", scale=4):
                                width = gr.Slider(minimum=256, maximum=4096, step=8, label="Width", value=512, elem_id="txt2img_width")
                                height = gr.Slider(minimum=256, maximum=4096, step=8, label="Height", value=512, elem_id="txt2img_height")

                            with gr.Column(elem_id="txt2img_dimensions_row", elem_classes="dimensions-tools"):
                                QuickSetList = [
                                    "", 
                                    "2048 × 512",    "1728 × 576",    "1280 × 768",    "1216 × 832",
                                    "1024 × 1024",
                                    "832 × 1216",    "768 × 1280",    "576 × 1728",    "512 × 2048",
                                    "21 : 9", "2 : 1", "16 : 9", "ɸ : 1", "3 : 2", "4 : 3",
                                    "1 : 1",
                                    "3 : 4", "2 : 3", "1 : ɸ", "9 : 16", "1 : 2","9 : 21",
                                    "÷ 2", "× 2",
                                ]
                                def set_res(setting, width, height):
                                    setting = setting.strip()
                                    try:
                                        if setting.startswith(("÷", "/")):
                                            factor = float(setting[1:])
                                            width /= factor
                                            height /= factor
                                        elif setting.startswith(("×", "*", "x")):
                                            factor = float(setting[1:])
                                            width *= factor
                                            height *= factor
                                        elif ":" in setting:
                                            setting = setting.replace("ɸ", "1.618034")
                                            aspect = setting.split(":", 2)
                                            ratio = float(aspect[0].strip()) / float(aspect[1].strip())
                                            num_pixels = width * height
                                            width = (num_pixels * ratio) ** 0.5
                                            height = 16 * round((width / ratio) / 16)
                                            width = height * ratio
                                        elif "×" in setting:
                                            width, height = setting.split("×", 2)
                                            width = float(width.strip())
                                            height = float(height.strip())
                                        elif "x" in setting:
                                            width, height = setting.split("x", 2)
                                            width = float(width.strip())
                                            height = float(height.strip())
                                        else:
                                            return "", gr.skip(), gr.skip()
                                    except Exception:
                                        return "", gr.skip(), gr.skip()

                                    return "", int(16 * round(width/16)), int(16 * round(height / 16))

                                res_switch_btn = ToolButton(value=switch_values_symbol, elem_id="txt2img_res_switch_btn", tooltip="Switch width/height")
                                quick_set = gr.Dropdown(show_label=False, choices=QuickSetList, value="", type="value", allow_custom_value=True, elem_id="txt2img_quickset", tooltip="Resolution QuickSet")

                                res_switch_btn.click(fn=lambda w, h: (h, w), inputs=[width, height], outputs=[width, height], show_progress="hidden", queue=False)
                                quick_set.input(fn=set_res, inputs=[quick_set, width, height], outputs=[quick_set, width, height], show_progress="hidden")

                            with gr.Column(elem_id="txt2img_column_batch"):
                                batch_count = gr.Slider(minimum=1, step=1, label="Batch count", value=1, elem_id="txt2img_batch_count")
                                batch_size = gr.Slider(minimum=1, maximum=8, step=1, label="Batch size", value=1, elem_id="txt2img_batch_size")

                    elif category == "cfg":
                        with gr.Row():
                            distilled_cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label="Distilled CFG scale", value=3.5, elem_id="txt2img_distilled_cfg_scale", visible=False)
                            cfg_scale = gr.Slider(minimum=1.0, maximum=30.0, step=0.1, label="CFG scale", value=7.0, elem_id="txt2img_cfg_scale")
                            cfg_scale.change(lambda x: gr.update(interactive=(x != 1)), inputs=[cfg_scale], outputs=[toprow.negative_prompt], show_progress="hidden")

                    elif category == "checkboxes":
                        with FormRow(elem_classes="checkboxes-row", variant="compact"):
                            pass

                    elif category == "accordions":
                        with gr.Row(elem_id="txt2img_accordions", elem_classes="accordions"):
                            with InputAccordion(False, label="HiRes-fix", elem_id="txt2img_hr") as enable_hr:
                                with enable_hr.extra():
                                    hr_final_resolution = FormHTML(value="", elem_id="txtimg_hr_finalres", show_label=False)

                                with FormRow(elem_id="txt2img_hires_fix_row1", variant="compact"):
                                    hr_upscaler = gr.Dropdown(label="Upscaler", elem_id="txt2img_hr_upscaler", choices=[*shared.latent_upscale_modes, *[x.name for x in shared.sd_upscalers]], value="Lanczos")
                                    hr_second_pass_steps = gr.Slider(minimum=0, maximum=150, step=1, label="HiRes steps", value=0, elem_id="txt2img_hires_steps")
                                    denoising_strength = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label="Denoising strength", value=0.4, elem_id="txt2img_denoising_strength")

                                with FormRow(elem_id="txt2img_hires_fix_row2", variant="compact"):
                                    hr_scale = gr.Slider(minimum=1.0, maximum=4.0, step=0.05, label="Upscale by", value=1.25, elem_id="txt2img_hr_scale")
                                    hr_resize_x = gr.Slider(minimum=0, maximum=4096, step=8, label="Resize width to", value=0, elem_id="txt2img_hr_resize_x")
                                    hr_resize_y = gr.Slider(minimum=0, maximum=4096, step=8, label="Resize height to", value=0, elem_id="txt2img_hr_resize_y")

                                with FormRow(elem_id="txt2img_hires_fix_row_cfg", variant="compact"):
                                    hr_distilled_cfg = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label="HiRes Distilled CFG scale", value=3.5, elem_id="txt2img_hr_distilled_cfg", visible=False)
                                    hr_cfg = gr.Slider(minimum=1.0, maximum=30.0, step=0.1, label="HiRes CFG scale", value=7.0, elem_id="txt2img_hr_cfg")

                                with FormRow(elem_id="txt2img_hires_fix_row3", variant="compact"):
                                    hr_checkpoint_name = gr.Dropdown(label="HiRes checkpoint", elem_id="hr_checkpoint", choices=["Use same checkpoint"] + main_entry.ckpt_list, value="Use same checkpoint", scale=2)
                                    hr_additional_modules = gr.Dropdown(label="HiRes additional modules", elem_id="hr_vae_te", choices=["Use same choices"] + main_entry.module_display, value=["Use same choices"], multiselect=True, scale=3)

                                with FormRow(elem_id="txt2img_hires_fix_row3b", variant="compact"):
                                    sampler_names = sd_samplers.visible_sampler_names()
                                    scheduler_names = sd_schedulers.visible_scheduler_names()
                                    hr_sampler_name = gr.Dropdown(label="HiRes sampling method", elem_id="hr_sampler", choices=["Use same sampler"] + sampler_names, value="Use same sampler")
                                    hr_scheduler = gr.Dropdown(label="HiRes schedule type", elem_id="hr_scheduler", choices=["Use same scheduler"] + scheduler_names, value="Use same scheduler")

                                with FormRow(elem_id="txt2img_hires_fix_row4", variant="compact"):
                                    hr_prompt = gr.Textbox(label="HiRes prompt", elem_id="hires_prompt", show_label=False, lines=3, placeholder="HiRes prompt. Leave empty to use the same prompt as in first pass.", elem_classes=["prompt"], value="")
                                    hr_negative_prompt = gr.Textbox(label="HiRes negative prompt", elem_id="hires_neg_prompt", show_label=False, lines=3, placeholder="HiRes negative prompt. Leave empty to use the same negative prompt as in first pass.", elem_classes=["prompt"], value="")

                                hr_cfg.change(lambda x: gr.update(interactive=(x != 1)), inputs=[hr_cfg], outputs=[hr_negative_prompt], show_progress="hidden")

                            scripts.scripts_txt2img.setup_ui_for_section(category)

                    elif category == "override_settings":
                        with FormRow(elem_id="txt2img_override_settings_row") as row:
                            override_settings = create_override_settings_dropdown("txt2img", row)

                    elif category == "scripts":
                        with FormGroup(elem_id="txt2img_script_container"):
                            custom_inputs = scripts.scripts_txt2img.setup_ui()

                    if category not in {"accordions"}:
                        scripts.scripts_txt2img.setup_ui_for_section(category)

            hr_resolution_preview_inputs = [enable_hr, width, height, hr_scale, hr_resize_x, hr_resize_y]
            for component in hr_resolution_preview_inputs[:4]:
                component.change(
                    fn=calc_resolution_hires,
                    inputs=hr_resolution_preview_inputs,
                    outputs=[hr_final_resolution],
                    show_progress="hidden",
                )
            for component in hr_resolution_preview_inputs[4:]:
                component.change(
                    fn=calc_resolution_hires,
                    js="onCalcResolutionHires",
                    inputs=hr_resolution_preview_inputs,
                    outputs=[hr_final_resolution],
                    show_progress="hidden",
                )

            output_panel_t = ui_common.create_output_panel("txt2img", opts.outdir_txt2img_samples, toprow)

            txt2img_inputs = [
                dummy_component,
                toprow.prompt,
                toprow.negative_prompt,
                toprow.ui_styles.dropdown,
                batch_count,
                batch_size,
                cfg_scale,
                distilled_cfg_scale,
                height,
                width,
                enable_hr,
                denoising_strength,
                hr_scale,
                hr_upscaler,
                hr_second_pass_steps,
                hr_resize_x,
                hr_resize_y,
                hr_checkpoint_name,
                hr_additional_modules,
                hr_sampler_name,
                hr_scheduler,
                hr_prompt,
                hr_negative_prompt,
                hr_cfg,
                hr_distilled_cfg,
                override_settings,
            ] + custom_inputs

            txt2img_outputs = [
                output_panel_t.gallery,
                output_panel_t.generation_info,
                output_panel_t.infotext,
                output_panel_t.html_log,
            ]

            txt2img_args = dict(
                fn=wrap_gradio_gpu_call(modules.txt2img.txt2img, extra_outputs=[None, "", ""]),
                js="submit",
                inputs=txt2img_inputs,
                outputs=txt2img_outputs,
                show_progress="hidden",
            )

            toprow.prompt.submit(**txt2img_args)
            toprow.submit.click(**txt2img_args)

            txt2img_upscale_inputs = txt2img_inputs[0:1] + [output_panel_t.gallery, dummy_component_number, output_panel_t.generation_info] + txt2img_inputs[1:]
            toprow.button_upscale.click(
                fn=wrap_gradio_gpu_call(modules.txt2img.txt2img_upscale, extra_outputs=[None, "", ""]),
                js="submit_txt2img_upscale",
                inputs=txt2img_upscale_inputs,
                outputs=txt2img_outputs,
                show_progress="hidden",
            )

            txt2img_paste_fields = [
                PasteField(toprow.prompt, "Prompt", api="prompt"),
                PasteField(toprow.negative_prompt, "Negative prompt", api="negative_prompt"),
                PasteField(cfg_scale, "CFG scale", api="cfg_scale"),
                PasteField(distilled_cfg_scale, "Distilled CFG scale", api="distilled_cfg_scale"),
                PasteField(width, "Size-1", api="width"),
                PasteField(height, "Size-2", api="height"),
                PasteField(batch_size, "Batch size", api="batch_size"),
                PasteField(toprow.ui_styles.dropdown, lambda d: d["Styles array"] if isinstance(d.get("Styles array"), list) else gr.skip(), api="styles"),
                PasteField(denoising_strength, "Denoising strength", api="denoising_strength"),
                PasteField(enable_hr, lambda d: "Denoising strength" in d and ("HiRes upscale" in d or "HiRes upscaler" in d or "HiRes resize-1" in d), api="enable_hr"),
                PasteField(hr_scale, "HiRes upscale", api="hr_scale"),
                PasteField(hr_upscaler, "HiRes upscaler", api="hr_upscaler"),
                PasteField(hr_second_pass_steps, "HiRes steps", api="hr_second_pass_steps"),
                PasteField(hr_resize_x, "HiRes resize-1", api="hr_resize_x"),
                PasteField(hr_resize_y, "HiRes resize-2", api="hr_resize_y"),
                PasteField(hr_checkpoint_name, "HiRes checkpoint", api="hr_checkpoint_name"),
                PasteField(hr_additional_modules, "HiRes additional modules", api="hr_additional_modules"),
                PasteField(hr_sampler_name, lambda d: d["HiRes sampler"] if d.get("HiRes sampler", None) else gr.skip(), api="hr_sampler_name"),
                PasteField(hr_scheduler, lambda d: d["HiRes schedule type"] if d.get("HiRes schedule type", None) else gr.skip(), api="hr_scheduler"),
                PasteField(hr_prompt, "HiRes prompt", api="hr_prompt"),
                PasteField(hr_negative_prompt, "HiRes negative prompt", api="hr_negative_prompt"),
                PasteField(hr_cfg, "HiRes CFG scale", api="hr_cfg"),
                PasteField(hr_distilled_cfg, "HiRes Distilled CFG scale", api="hr_distilled_cfg"),
                *scripts.scripts_txt2img.infotext_fields
            ]
            infotext_utils.add_paste_fields("txt2img", None, txt2img_paste_fields, override_settings)
            infotext_utils.register_paste_params_button(infotext_utils.ParamBinding(
                paste_button=toprow.paste, tabname="txt2img", source_text_component=toprow.prompt, source_image_component=None,
            ))

            steps = scripts.scripts_txt2img.script("Sampler").steps

            if not opts.disable_token_counters:
                toprow.ui_styles.dropdown.change(fn=wrap_queued_call(update_token_counter), inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], show_progress="hidden")
                toprow.ui_styles.dropdown.change(fn=wrap_queued_call(update_negative_prompt_token_counter), inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], show_progress="hidden")
                toprow.token_button.click(fn=update_token_counter, inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], show_progress="hidden")
                toprow.negative_token_button.click(fn=update_negative_prompt_token_counter, inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], show_progress="hidden")


    scripts.scripts_current = scripts.scripts_img2img
    scripts.scripts_img2img.initialize_scripts(is_img2img=True)

    with gr.Blocks(analytics_enabled=False, head=canvas_head) as img2img_interface:
        toprow = ui_toprow.Toprow(id_part="img2img")

        with ResizeHandleRow(equal_height=False):
            with ExitStack() as stack:
                stack.enter_context(gr.Column(variant="compact", elem_id="img2img_settings"))

                scripts.scripts_img2img.prepare_ui()

                toprow.create_inline_toprow_prompts()  # forced prompts first
                modal_show_btn_img2img = gr.Button("Show Extra Networks", elem_classes=["button_extra_networks"])

                with gr.Tabs(elem_id="mode_img2img"):  # forced image second
                    img2img_selected_tab = gr.State(value=0)

                    with gr.TabItem("img2img", id="img2img", elem_id="img2img_img2img_tab") as tab_img2img:
                        init_img = ForgeCanvas(elem_id="img2img_image", height=512, scribble_color="#ffffff")
                        i2i_method = gr.Radio(choices=["img2img", "sketch", "inpaint", "inpaint+", "lama (no save)", "MAT (no save)"], value="img2img", show_label=False)

                    with gr.TabItem("Inpaint upload", id="inpaint_upload", elem_id="img2img_inpaint_upload_tab") as tab_inpaint_upload:
                        with gr.Row():
                            init_img_inpaint = gr.Image(label="Image for img2img", show_label=False, sources=["upload", "clipboard"], interactive=True, type="pil", height=360, elem_id="img_inpaint_base")
                            init_mask_inpaint = gr.Image(label="Mask", sources=["upload", "clipboard"], interactive=True, type="pil", image_mode="RGBA", height=360, elem_id="img_inpaint_mask")

                    with gr.TabItem("Batch", id="batch", elem_id="img2img_batch_tab") as tab_batch:
                        with gr.Tabs(elem_id="img2img_batch_source"):
                            img2img_batch_source_type = gr.Textbox(visible=False, value="upload", interactive=False)
                            with gr.TabItem("Upload", id="batch_upload", elem_id="img2img_batch_upload_tab") as tab_batch_upload:
                                img2img_batch_upload = gr.Files(label="Files", interactive=True, elem_id="img2img_batch_upload")
                            with gr.TabItem("From directory", id="batch_from_dir", elem_id="img2img_batch_from_dir_tab") as tab_batch_from_dir:
                                hidden = " Disabled when launched with --hide-ui-dir-config." if shared.cmd_opts.hide_ui_dir_config else ""
                                gr.Markdown(f"Process images in a directory on the same machine where the server is running.{hidden}")
                                img2img_batch_input_dir = gr.Textbox(label="Input directory", **shared.hide_dirs, elem_id="img2img_batch_input_dir")
                                img2img_batch_output_dir = gr.Textbox(label="Output directory", placeholder="Overrides normal output directory if set", **shared.hide_dirs, elem_id="img2img_batch_output_dir")
                                img2img_batch_inpaint_mask_dir = gr.Textbox(label="Batch mask directory (for inpaint batch processing only)", **shared.hide_dirs, elem_id="img2img_batch_inpaint_mask_dir")

                            tab_batch_upload.select(fn=lambda: "upload", inputs=None, outputs=[img2img_batch_source_type])
                            tab_batch_from_dir.select(fn=lambda: "from dir", inputs=None, outputs=[img2img_batch_source_type])

                        with InputAccordion(False, label="Append PNG info", elem_id="img2img_batch_use_png_info") as img2img_batch_use_png_info:
                            img2img_batch_png_info_dir = gr.Textbox(label="PNG info directory", **shared.hide_dirs, placeholder="Leave empty to use input directory", elem_id="img2img_batch_png_info_dir")
                            img2img_batch_png_info_props = gr.CheckboxGroup(["Prompt", "Negative prompt", "Seed", "CFG scale", "Sampler", "Schedule type", "Steps", "Model hash"], label="Parameters to take from png info", info="Prompts from png info will be appended to prompts set in UI")

                resize_mode = gr.Radio(label="Resize mode", elem_id="resize_mode", choices=["Just resize", "Crop and resize", "Resize and fill", "Just resize (latent upscale)"], type="index", value="Just resize")

                for category in ordered_ui_categories():
                    if category == "dimensions":
                        with FormRow():
                            with gr.Column(elem_id="img2img_column_size", scale=4):
                                selected_scale_tab = gr.Number(value=0, visible=False, interactive=False)

                                with gr.Tabs(elem_id="img2img_tabs_resize"):
                                    with gr.Tab(label="Resize to", id="to", elem_id="img2img_tab_resize_to") as tab_scale_to:
                                        with gr.Row():
                                            width = gr.Slider(minimum=256, maximum=4096, step=8, label="Width", value=512, elem_id="img2img_width")
                                            res_switch_btn = ToolButton(value=switch_values_symbol, elem_id="img2img_res_switch_btn", tooltip="Switch width/height")
                                            #does this button have value?
                                        with gr.Row():
                                            height = gr.Slider(minimum=256, maximum=4096, step=8, label="Height", value=512, elem_id="img2img_height")
                                            detect_image_size_btn = ToolButton(value=detect_image_size_symbol, elem_id="img2img_detect_image_size_btn", tooltip="Auto detect size from img2img")

                                        res_switch_btn.click(fn=lambda w, h: (h, w), inputs=[width, height], outputs=[width, height], show_progress="hidden", queue=False)
                                        detect_image_size_btn.click(
                                            fn=lambda w, h, s: (roundM(w,s) or gr.skip(), roundM(h,s) or gr.skip()),
                                            js="currentImg2imgSourceResolution",
                                            inputs=[dummy_component, dummy_component, gr.State(width.step)],
                                            outputs=[width, height],
                                            show_progress="hidden",
                                        )

                                    with gr.Tab(label="Resize by", id="by", elem_id="img2img_tab_resize_by") as tab_scale_by:
                                        scale_by = gr.Slider(info="(no image)", minimum=0.05, maximum=4.0, step=0.01, label="Scale", value=1.0, elem_id="img2img_scale")
                                        scale_by_html = FormHTML("", elem_id="img2img_scale_resolution_preview", visible=False)
                                        # FormHTML for compatibility with ForgeCouple

                                    with gr.Tab(label="Preserve aspect ratio", id="md", elem_id="img2img_tab_resize_by") as tab_scale_md:
                                        max_dim = gr.Slider(info="(no image)", minimum=256, maximum=4096, step=8, label="Maximum dimension", value=512, elem_id="img2img_max_dim")

                                    on_change_args = dict(
                                        fn=resize_from_to_html,
                                        js="currentImg2imgSourceResolution",
                                        inputs=[dummy_component, dummy_component, scale_by, max_dim],
                                        outputs=[scale_by, max_dim, scale_by_html],
                                        show_progress="hidden",
                                    )

                                    scale_by.change(**on_change_args)
                                    max_dim.change(**on_change_args)

                                    def updateWH (img, step):
                                        if img and shared.opts.img2img_autosize:
                                            return roundM(img.size[0], step), roundM(img.size[1], step)
                                        else:
                                            return gr.skip(), gr.skip()

                                    img_sources = [init_img.background, init_img_inpaint]
                                    for i in img_sources:
                                        i.change(fn=updateWH, inputs=[i, gr.State(width.step)], outputs=[width, height], show_progress="hidden").then(**on_change_args)

                            def tab_batch_no_size():
                                return gr.Slider(info="😊"), gr.Slider(info="😇")

                            tab_img2img.select       (fn=lambda: 0, show_progress="hidden", inputs=None, outputs=img2img_selected_tab).then(**on_change_args)
                            tab_inpaint_upload.select(fn=lambda: 1, show_progress="hidden", inputs=None, outputs=img2img_selected_tab).then(**on_change_args)
                            tab_batch.select         (fn=lambda: 2, show_progress="hidden", inputs=None, outputs=img2img_selected_tab).then(fn=tab_batch_no_size, inputs=None, outputs=[scale_by, max_dim], show_progress="hidden")

                            tab_scale_to.select(fn=lambda: 0, inputs=None, outputs=[selected_scale_tab])
                            tab_scale_by.select(fn=lambda: 1, inputs=None, outputs=[selected_scale_tab])
                            tab_scale_md.select(fn=lambda: 2, inputs=None, outputs=[selected_scale_tab])

                            with gr.Column(elem_id="img2img_column_batch"):
                                batch_count = gr.Slider(minimum=1, step=1, label="Batch count", value=1, elem_id="img2img_batch_count")
                                batch_size = gr.Slider(minimum=1, maximum=8, step=1, label="Batch size", value=1, elem_id="img2img_batch_size")

                    elif category == "cfg":
                        with gr.Row():
                            distilled_cfg_scale = gr.Slider(minimum=0.0, maximum=30.0, step=0.1, label="Distilled CFG scale", value=3.5, elem_id="img2img_distilled_cfg_scale", visible=False)
                            cfg_scale = gr.Slider(minimum=1.0, maximum=30.0, step=0.1, label="CFG scale", value=7.0, elem_id="img2img_cfg_scale")
                            image_cfg_scale = gr.Slider(minimum=0, maximum=3.0, step=0.05, label="Image CFG scale", value=1.5, elem_id="img2img_image_cfg_scale", visible=False)
                            cfg_scale.change(lambda x: gr.update(interactive=(x != 1)), inputs=[cfg_scale], outputs=[toprow.negative_prompt], show_progress="hidden")
                            denoising_strength = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label="Denoising strength", value=0.75, elem_id="img2img_denoising_strength")

                    elif category == "checkboxes":
                        with FormRow(elem_classes="checkboxes-row", variant="compact"):
                            pass

                    elif category == "accordions":
                        with gr.Row(elem_id="img2img_accordions", elem_classes="accordions"):
                            scripts.scripts_img2img.setup_ui_for_section(category)

                    elif category == "override_settings":
                        with FormRow(elem_id="img2img_override_settings_row") as row:
                            override_settings = create_override_settings_dropdown("img2img", row)

                    elif category == "scripts":
                        with FormGroup(elem_id="img2img_script_container"):
                            custom_inputs = scripts.scripts_img2img.setup_ui()

                    elif category == "inpaint":
                        with FormRow():
                            mask_blur = gr.Slider(label="Mask blur", minimum=0, maximum=64, step=1, value=4, elem_id="img2img_mask_blur")
                            mask_alpha = gr.Slider(label="Mask transparency", elem_id="img2img_mask_alpha")
                            inpaint_full_res_padding = gr.Slider(label="Mask padding", minimum=0, maximum=256, step=4, value=32, elem_id="img2img_inpaint_full_res_padding")

                        with FormRow():
                            inpainting_mask_invert = gr.Dropdown(label="Mask mode", choices=["Inpaint masked", "Inpaint not masked"], value="Inpaint masked", type="index", elem_id="img2img_mask_mode", filterable=False)
                            inpainting_fill = gr.Dropdown(label="Masked content", choices=["fill", "original", "latent noise", "latent nothing", "lama", "MAT"], value="original", type="index", elem_id="img2img_inpainting_fill", filterable=False)
                            inpaint_full_res = gr.Dropdown(label="Inpaint area", choices=["Whole picture", "Only masked"], type="index", value="Whole picture", elem_id="img2img_inpaint_full_res", filterable=False)

                    if category not in {"accordions"}:
                        scripts.scripts_img2img.setup_ui_for_section(category)


            output_panel_i = ui_common.create_output_panel("img2img", opts.outdir_img2img_samples, toprow)

            submit_img2img_inputs = [
                dummy_component,
                img2img_selected_tab,
                toprow.prompt,
                toprow.negative_prompt,
                toprow.ui_styles.dropdown,
                init_img.background,
                init_img.foreground,
                i2i_method,
                init_img_inpaint,
                init_mask_inpaint,
                mask_blur,
                mask_alpha,
                inpainting_fill,
                batch_count,
                batch_size,
                cfg_scale,
                distilled_cfg_scale,
                image_cfg_scale,
                denoising_strength,
                selected_scale_tab,
                height,
                width,
                scale_by,
                max_dim,
                resize_mode,
                inpaint_full_res,
                inpaint_full_res_padding,
                inpainting_mask_invert,
                img2img_batch_input_dir,
                img2img_batch_output_dir,
                img2img_batch_inpaint_mask_dir,
                override_settings,
                img2img_batch_use_png_info,
                img2img_batch_png_info_props,
                img2img_batch_png_info_dir,
                img2img_batch_source_type,
                img2img_batch_upload,
            ] + custom_inputs

            img2img_args = dict(
                fn=wrap_gradio_gpu_call(modules.img2img.img2img, extra_outputs=[None, "", ""]),
                js="submit_img2img",
                inputs=submit_img2img_inputs,
                outputs=[
                    output_panel_i.gallery,
                    output_panel_i.generation_info,
                    output_panel_i.infotext,
                    output_panel_i.html_log,
                ],
                show_progress="hidden",
            )

            interrogate_args = dict(
                js="get_img2img_tab_index",
                inputs=[
                    dummy_component,
                    img2img_batch_input_dir,
                    img2img_batch_output_dir,
                    init_img.background,
                    init_img_inpaint,
                ],
                outputs=[toprow.prompt, dummy_component],
            )

            toprow.prompt.submit(**img2img_args)
            toprow.submit.click(**img2img_args)

            toprow.button_deepbooru.click(
                fn=lambda *args: process_interrogate(interrogate_deepbooru, *args),
                **interrogate_args,
            )

            steps = scripts.scripts_img2img.script("Sampler").steps

            if not opts.disable_token_counters:
                toprow.ui_styles.dropdown.change(fn=wrap_queued_call(update_token_counter), inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], show_progress="hidden")
                toprow.ui_styles.dropdown.change(fn=wrap_queued_call(update_negative_prompt_token_counter), inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], show_progress="hidden")
                toprow.token_button.click(fn=wrap_queued_call(update_token_counter), inputs=[toprow.prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.token_counter], show_progress="hidden")
                toprow.negative_token_button.click(fn=wrap_queued_call(update_negative_prompt_token_counter), inputs=[toprow.negative_prompt, steps, toprow.ui_styles.dropdown], outputs=[toprow.negative_token_counter], show_progress="hidden")

            img2img_paste_fields = [
                (toprow.prompt, "Prompt"),
                (toprow.negative_prompt, "Negative prompt"),
                (cfg_scale, "CFG scale"),
                (distilled_cfg_scale, "Distilled CFG scale"),
                (image_cfg_scale, "Image CFG scale"),
                (width, "Size-1"),
                (height, "Size-2"),
                (batch_size, "Batch size"),
                (toprow.ui_styles.dropdown, lambda d: d["Styles array"] if isinstance(d.get("Styles array"), list) else gr.skip()),
                (denoising_strength, "Denoising strength"),
                (mask_blur, "Mask blur"),
                (inpainting_mask_invert, "Mask mode"),
                (inpainting_fill, "Masked content"),
                (inpaint_full_res, "Inpaint area"),
                (inpaint_full_res_padding, "Masked area padding"),
                *scripts.scripts_img2img.infotext_fields
            ]
            infotext_utils.add_paste_fields("img2img", init_img.background, img2img_paste_fields, override_settings)
            infotext_utils.register_paste_params_button(infotext_utils.ParamBinding(
                paste_button=toprow.paste, tabname="img2img", source_text_component=toprow.prompt, source_image_component=None,
            ))

    with gr.Blocks(analytics_enabled=False) as space_interface:
        forge_space.main_entry()

    scripts.scripts_current = None

    with gr.Blocks(analytics_enabled=False) as extras_interface:
        ui_postprocessing.create_ui()

    with gr.Blocks(analytics_enabled=False) as pnginfo_interface:
        with gr.Row(equal_height=False):
            image = gr.Image(elem_id="pnginfo_image", label="Source", source="upload", interactive=True, type="pil", height="50vh")

            with gr.Column(variant="panel"):
                generation_info = gr.Textbox(visible=False, elem_id="pnginfo_generation_info", interactive=False)
                with gr.Row():
                    buttons = infotext_utils.create_buttons(["txt2img", "img2img", "extras"])
                for tabname, button in buttons.items():
                    infotext_utils.register_paste_params_button(infotext_utils.ParamBinding(
                        paste_button=button, tabname=tabname, source_text_component=generation_info, source_image_component=image,
                    ))

                html2 = gr.HTML()

        image.change(
            fn=wrap_gradio_call_no_job(modules.extras.run_pnginfo),
            inputs=[image],
            outputs=[generation_info, html2],
        )

    modelmerger_ui = ui_checkpoint_merger.UiCheckpointMerger()

    if shared.opts.use_ui_config_json:
        loadsave = ui_loadsave.UiLoadsave(cmd_opts.ui_config_file)
        ui_settings_from_file = loadsave.ui_settings.copy()
    else:
        loadsave = None
    settings.create_ui(loadsave, dummy_component)

    interfaces = [
        (txt2img_interface, "Txt2img", "txt2img"),
        (img2img_interface, "Img2img", "img2img"),
        (space_interface, "Spaces", "space"),
        (extras_interface, "Extras", "extras"),
        (pnginfo_interface, "PNG Info", "pnginfo"),
        (modelmerger_ui.blocks, "Checkpoint Merger", "modelmerger"),
    ]

    interfaces += script_callbacks.ui_tabs_callback()
    interfaces += [(settings.interface, "Settings", "settings")]

    extensions_interface = ui_extensions.create_ui()
    interfaces += [(extensions_interface, "Extensions", "extensions")]

    shared.tab_names = []
    for _interface, label, _ifid in interfaces:
        shared.tab_names.append(label)

    with gr.Blocks(theme=shared.gradio_theme, analytics_enabled=False, title="ersatzForge", head=canvas_head) as demo:
        with Modal(visible=False, elem_id="extra_networks_modal") as modal:
            extra_tabs = gr.Tabs(elem_id="txt2img_extra_tabs", elem_classes=["extra-networks"])
            extra_tabs.__enter__()
            extra_networks_ui = ui_extra_networks.create_ui(txt2img_interface, "txt2img")
            ui_extra_networks.setup_ui(extra_networks_ui, output_panel_t.gallery, output_panel_i.gallery)

            # with gr.Tab("Misc.", id="txt2img_misc") as en_tab_misc:
                # with gr.Row():
                    # with gr.Column():
                        # markdown_input = gr.Textbox(label="Markdown input", value="", lines=11, elem_classes=["prompt"])

                    # with gr.Column():
                        # go_button = gr.Button("Check markdown")
                        # markdown_output = gr.Markdown("", height="60vh")

                        # go_button.click(fn=lambda x:x, inputs=markdown_input, outputs=markdown_output, show_progress="hidden")

            with gr.Tab("JSON builder") as en_tab_json_builder:
                gr.HTML(show_label=False, elem_id="sd-forge-json-builder")

            shared.extranetworks_full = False
            def extranetworks_full_toggle():
                shared.extranetworks_full ^= True
                return "⮟" if shared.extranetworks_full else "⮝"

            full_extranetworks = ToolButton("⮝", elem_id="button_full_extranetworks", tooltip="Toggle show Extra Networks modal fullsize")
            full_extranetworks.click(fn=extranetworks_full_toggle, js="toggle_extra_networks_full", inputs=None, outputs=[full_extranetworks], show_progress="hidden")

            en_tab_json_builder.select(fn=None, js="function(){ extraNetworksShowControlsForPage('txt2img', 'no_match'); }", inputs=None, outputs=None, show_progress="hidden")

            # prompt history ?
            extra_tabs.__exit__()

        shared.modal_visible = False
        show_quicksettings = ToolButton("⇔", elem_id="button_show_quicksettings", tooltip="Toggle Quicksettings / Tabs")
        smol_quicksettings = ToolButton("↤", elem_id="button_smol_quicksettings", tooltip="Toggle reduced Quicksettings")

        quicksettings_row = settings.add_quicksettings(show_quicksettings, smol_quicksettings)

        def modal_toggle():
            shared.modal_visible ^= True
            return gr.update(visible=shared.modal_visible)

        def modal_hidden():
            shared.modal_visible = False

        modal.blur(fn=modal_hidden, inputs=None, outputs=None, show_progress="hidden")
        modal_show_btn_txt2img.click(fn=modal_toggle, inputs=None, outputs=[modal], show_progress="hidden")
        modal_show_btn_img2img.click(fn=modal_toggle, inputs=None, outputs=[modal], show_progress="hidden")

        infotext_utils.connect_paste_params_buttons()

        with gr.Tabs(elem_id="tabs") as tabs:
            tab_order = {k: i for i, k in enumerate(opts.ui_tab_order)}
            sorted_interfaces = sorted(interfaces, key=lambda x: tab_order.get(x[1], 9999))

            for interface, label, ifid in sorted_interfaces:
                if label in shared.opts.hidden_tabs and label not in ["Txt2img", "Img2img"]:
                    continue
                with gr.TabItem(label, id=ifid, elem_id=f"tab_{ifid}"):
                    interface.render()

                if shared.opts.use_ui_config_json:
                    if ifid not in ["extensions", "settings"]:
                        loadsave.add_block(interface, ifid)

            if shared.opts.use_ui_config_json:
                loadsave.add_component(f"webui/Tabs@{tabs.elem_id}", tabs)
                loadsave.setup_ui()

        def tab_changed(evt: gr.SelectData):
            if evt.value not in ["Txt2img", "Img2img"]:
                shared.modal_visible = False
                return gr.update(visible=False)
 
            return gr.skip()

        tabs.select(tab_changed, inputs=None, outputs=[modal], show_progress="hidden")

        settings.add_functionality(demo)

        # update_image_cfg_scale_visibility = lambda: gr.update(visible=False)
        # settings.text_settings.change(fn=update_image_cfg_scale_visibility, inputs=None, outputs=[image_cfg_scale])
        # demo.load(fn=update_image_cfg_scale_visibility, inputs=None, outputs=[image_cfg_scale])

        modelmerger_ui.setup_ui(dummy_component=dummy_component, sd_model_checkpoint_component=main_entry.ui_checkpoint)

        main_entry.forge_main_entry()

    if shared.opts.use_ui_config_json:
        if ui_settings_from_file != loadsave.ui_settings:
            loadsave.dump_defaults()
        demo.ui_loadsave = loadsave

    return demo


def setup_ui_api(app):
    from pydantic import BaseModel, Field

    class QuicksettingsHint(BaseModel):
        name: str = Field(title="Name of the quicksettings field")
        label: str = Field(title="Label of the quicksettings field")

    def quicksettings_hint():
        return [QuicksettingsHint(name=k, label=v.label) for k, v in opts.data_labels.items()]

    app.add_api_route("/internal/quicksettings-hint", quicksettings_hint, methods=["GET"], response_model=list[QuicksettingsHint])

    app.add_api_route("/internal/ping", lambda: {}, methods=["GET"])

    app.add_api_route("/internal/profile-startup", lambda: timer.startup_record, methods=["GET"])

    def download_sysinfo(attachment=False):
        from fastapi.responses import PlainTextResponse

        text = sysinfo.get()
        filename = f"sysinfo-{datetime.datetime.utcnow().strftime('%Y-%m-%d-%H-%M')}.json"

        return PlainTextResponse(text, headers={'Content-Disposition': f'{"attachment" if attachment else "inline"}; filename="{filename}"'})

    app.add_api_route("/internal/sysinfo", download_sysinfo, methods=["GET"])
    app.add_api_route("/internal/sysinfo-download", lambda: download_sysinfo(attachment=True), methods=["GET"])

    import fastapi.staticfiles
    app.mount("/webui-assets", fastapi.staticfiles.StaticFiles(directory=launch_utils.repo_dir("stable-diffusion-webui-assets")), name="webui-assets")
