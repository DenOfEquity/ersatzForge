from __future__ import annotations
import json
import os
import gc
import sys
from dataclasses import dataclass, field

import torch
import numpy as np
from PIL import Image, ImageOps
import random
import cv2
from skimage import exposure
from typing import Any
from blendmodes.blend import blendLayers, BlendType

from modules import devices, errors, extra_networks, face_restoration, images, infotext_utils, masking, paths, profiling, prompt_parser, rng, scripts, sd_models, sd_samplers, sd_samplers_common, sd_vae_approx, shared
from modules.shared import opts, state
from modules.sysinfo import set_config
import modules.processing_scripts.comments as comments

from modules_forge.utils import apply_circular_forge
from modules_forge import main_entry
from backend.modules.k_prediction import rescale_zero_terminal_snr_sigmas
from backend.args import dynamic_args

from modules import latent_upscale_nn

opt_f = 8


def setup_color_correction(image):
    correction_target = cv2.cvtColor(np.asarray(image.copy()), cv2.COLOR_RGB2LAB)
    return correction_target


def apply_color_correction(correction, original_image):
    image = Image.fromarray(cv2.cvtColor(exposure.match_histograms(
        cv2.cvtColor(
            np.asarray(original_image),
            cv2.COLOR_RGB2LAB
        ),
        correction,
        channel_axis=2
    ), cv2.COLOR_LAB2RGB).astype("uint8"))

    image = blendLayers(image, original_image, BlendType.LUMINOSITY)

    return image.convert("RGB")


def uncrop(image, dest_size, paste_loc):
    x, y, w, h = paste_loc
    base_image = Image.new("RGBA", dest_size)
    image = images.resize_image(1, image, w, h)
    base_image.paste(image, (x, y))
    image = base_image

    return image


def apply_overlay(image, paste_loc, overlay):
    if paste_loc is not None:
        image = uncrop(image, (overlay.width, overlay.height), paste_loc)

    image = image.convert("RGBA")
    image.alpha_composite(overlay)
    image = image.convert("RGB")

    return image

def create_binary_mask(image, round=True):
    if image.mode == "RGBA" and image.getextrema()[-1] != (255, 255):
        image = image.split()[-1].convert("L")
        if round:
            image = image.point(lambda x: 255 if x > 128 else 0)
    else:
        image = image.convert("L")
    return image


@dataclass(repr=False)
class StableDiffusionProcessing:
    sd_model: object = None
    outpath_samples: str = None
    outpath_grids: str = None
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = None
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0
    seed_resize_from_h: int = -1
    seed_resize_from_w: int = -1
    # seed_enable_extras: bool = True # ignored: needs to stay for back compatibility?
    sampler_name: str = None
    scheduler: str = None
    batch_size: int = 1
    n_iter: int = 1
    steps: int = 50
    cfg_scale: float = 7.0
    distilled_cfg_scale: float = 3.5
    width: int = 512
    height: int = 512
    tiling: bool = None
    do_not_save_samples: bool = False
    do_not_save_grid: bool = False
    extra_generation_params: dict[str, Any] = None
    overlay_images: list = None
    eta: float = None
    s_min_uncond: float = None
    s_churn: float = None
    s_tmin: float = None
    s_tmax: float = None
    s_noise: float = None

    do_not_reload_embeddings: bool = False
    denoising_strength: float = None
    ddim_discretize: str = None
    override_settings: dict[str, Any] = None
    override_settings_restore_afterwards: bool = True
    refiner_checkpoint: str = None
    refiner_switch_at: float = None
    disable_extra_networks: bool = False
    firstpass_image: Image = None

    scripts_value: scripts.ScriptRunner = field(default=None, init=False)
    script_args_value: list = field(default=None, init=False)
    scripts_setup_complete: bool = field(default=False, init=False)

    cond_cache = []

    comments: dict = None
    sampler: sd_samplers_common.Sampler | None = field(default=None, init=False)
    is_using_inpainting_conditioning: bool = field(default=False, init=False)
    paste_to: tuple | None = field(default=None, init=False)

    is_hr_pass: bool = field(default=False, init=False)

    c: tuple = field(default=None, init=False)
    uc: tuple = field(default=None, init=False)

    rng: rng.ImageRNG | None = field(default=None, init=False)
    step_multiplier: int = field(default=1, init=False)
    color_corrections: list = field(default=None, init=False)

    all_prompts: list = field(default=None, init=False)
    all_negative_prompts: list = field(default=None, init=False)
    all_seeds: list = field(default=None, init=False)
    all_subseeds: list = field(default=None, init=False)
    iteration: int = field(default=0, init=False)
    main_prompt: str = field(default=None, init=False)
    main_negative_prompt: str = field(default=None, init=False)

    prompts: list = field(default=None, init=False)
    negative_prompts: list = field(default=None, init=False)
    seeds: list = field(default=None, init=False)
    subseeds: list = field(default=None, init=False)
    extra_network_data: dict = field(default=None, init=False)

    user: str = field(default=None, init=False)

    sd_model_name: str = field(default=None, init=False)
    sd_model_hash: str = field(default=None, init=False)

    is_api: bool = field(default=False, init=False)

    def clear_prompt_cache(self):
        self.cond_cache = []

    def __post_init__(self):
        self.comments = {}

        if self.styles is None:
            self.styles = []

        self.sampler_noise_scheduler_override = None

        self.extra_generation_params = self.extra_generation_params or {}
        self.override_settings = self.override_settings or {}
        self.script_args = self.script_args or {}

        self.refiner_checkpoint_info = None

        self.extra_result_images = []
        self.modified_noise = None

    def fill_fields_from_opts(self):
        self.s_min_uncond = self.process_opts["s_min_uncond"]
        self.s_churn = self.process_opts["s_churn"]
        self.s_tmin = self.process_opts["s_tmin"]
        self.s_tmax = self.process_opts["s_tmax"] or float('inf')
        self.s_noise = self.process_opts["s_noise"]

    @property
    def sd_model(self):
        return shared.sd_model

    @sd_model.setter
    def sd_model(self, value):
        pass

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    def setup_scripts(self):
        self.scripts_setup_complete = True

        self.scripts.setup_scrips(self, is_ui=not self.is_api)

    def comment(self, text):
        self.comments[text] = 1

    def txt2img_image_conditioning(self, x, width=None, height=None):
        self.is_using_inpainting_conditioning = self.sd_model.is_inpaint

        width = width or self.width
        height = height or self.height

        if self.sd_model.is_inpaint:  # sd1/xl inpainting models
            # The "masked-image" in this case will just be all 0.5 since the entire image is masked.
            image_conditioning = torch.ones(x.shape[0], 3, height, width, device=x.device) * 0.5
            image_conditioning = sd_samplers_common.images_tensor_to_samples(image_conditioning, sd_samplers_common.approximation_indexes.get(self.process_opts["sd_vae_encode_method"]))

            # Add the fake full 1s mask to the first dimension.
            image_conditioning = torch.nn.functional.pad(image_conditioning, (0, 0, 0, 0, 1, 0), value=1.0)
            image_conditioning = image_conditioning.to(x.dtype)

            return image_conditioning
        else:
            # Dummy zero conditioning if we're not using inpainting or unclip models.
            return x.new_zeros(x.shape[0], 5, 1, 1, dtype=x.dtype, device=x.device)

    def depth2img_image_conditioning(self, source_image):
        raise NotImplementedError('NotImplementedError: depth2img_image_conditioning')

    # def edit_image_conditioning(self, source_image):
        # conditioning_image = shared.sd_model.encode_first_stage(source_image).mode()

        # return conditioning_image

    # def unclip_image_conditioning(self, source_image):
        # c_adm = self.sd_model.embedder(source_image)
        # if self.sd_model.noise_augmentor is not None:
            # noise_level = 0 # TODO: Allow other noise levels?
            # c_adm, noise_level_emb = self.sd_model.noise_augmentor(c_adm, noise_level=repeat(torch.tensor([noise_level]).to(c_adm.device), '1 -> b', b=c_adm.shape[0]))
            # c_adm = torch.cat((c_adm, noise_level_emb), 1)
        # return c_adm

    def inpainting_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        self.is_using_inpainting_conditioning = True

        # Handle the different mask inputs
        if image_mask is not None:
            if torch.is_tensor(image_mask):
                conditioning_mask = image_mask
            else:
                conditioning_mask = np.array(image_mask.convert("L"), dtype=np.float32) / 255.0
                conditioning_mask = torch.from_numpy(conditioning_mask[None, None])

                if round_image_mask:
                    # Caller is requesting a discretized mask as input, so we round to either 1.0 or 0.0
                    conditioning_mask = torch.round(conditioning_mask)

        else:
            conditioning_mask = source_image.new_ones(1, 1, *source_image.shape[-2:])

        # Create another latent image, this time with a masked version of the original input.
        # Smoothly interpolate between the masked and unmasked latent conditioning image using a parameter.
        conditioning_mask = conditioning_mask.to(device=source_image.device, dtype=source_image.dtype)
        conditioning_image = torch.lerp(
            source_image,
            source_image * (1.0 - conditioning_mask),
            getattr(self, "inpainting_mask_weight", self.process_opts["inpainting_mask_weight"])
        )

        # Encode the new masked image using first stage of network.
        conditioning_image = self.sd_model.encode_first_stage(conditioning_image)

        # Create the concatenated conditioning tensor to be fed to `c_concat`
        conditioning_mask = torch.nn.functional.interpolate(conditioning_mask, size=latent_image.shape[-2:])
        conditioning_mask = conditioning_mask.expand(conditioning_image.shape[0], -1, -1, -1)
        image_conditioning = torch.cat([conditioning_mask, conditioning_image], dim=1)
        # image_conditioning = image_conditioning.to(shared.device).type(self.sd_model.dtype)

        return image_conditioning

    def img2img_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        source_image = devices.cond_cast_float(source_image)

        # if self.sd_model.cond_stage_key == "edit":
        #     return self.edit_image_conditioning(source_image)

        if self.sd_model.is_inpaint:
            return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask, round_image_mask=round_image_mask)

        # if self.sampler.conditioning_key == "crossattn-adm":
        #     return self.unclip_image_conditioning(source_image)

        # Dummy zero conditioning if we're not using inpainting or depth model.
        return latent_image.new_zeros(latent_image.shape[0], 5, 1, 1)

    def init(self, all_prompts, all_seeds, all_subseeds):
        pass

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        raise NotImplementedError()

    def close(self):
        self.sampler = None
        self.c = None
        self.uc = None
        if not opts.persistent_cond_cache:
            self.cond_cache = []

    def get_token_merging_ratio(self, for_hr=False):
        if for_hr:
            return self.process_opts["token_merging_ratio_hr"] or self.process_opts["token_merging_ratio"]
        return self.process_opts["token_merging_ratio"]

    def setup_prompts(self):
        if isinstance(self.prompt,list):
            self.all_prompts = self.prompt
        elif isinstance(self.negative_prompt, list):
            self.all_prompts = [self.prompt] * len(self.negative_prompt)
        else:
            self.all_prompts = self.batch_size * self.n_iter * [self.prompt]

        if isinstance(self.negative_prompt, list):
            self.all_negative_prompts = self.negative_prompt
        else:
            self.all_negative_prompts = [self.negative_prompt] * len(self.all_prompts)

        if len(self.all_prompts) != len(self.all_negative_prompts):
            raise RuntimeError(f"Received a different number of prompts ({len(self.all_prompts)}) and negative prompts ({len(self.all_negative_prompts)})")

        self.all_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_prompts]
        self.all_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_negative_prompts]

        self.main_prompt = self.all_prompts[0]
        self.main_negative_prompt = self.all_negative_prompts[0]

    def cached_params(self, required_prompts, steps, extra_network_data, is_negative, hires_steps=None, use_old_scheduling=False):
        """Returns parameters that invalidate the cond cache if changed"""

        return hash((
            str(required_prompts),
            self.distilled_cfg_scale,
            self.hr_distilled_cfg,
            steps,
            hires_steps,
            use_old_scheduling,
            self.process_opts["CLIP_stop_at_last_layers"],
            str(shared.sd_model.sd_checkpoint_info),
            str(self.process_opts["forge_additional_modules"]),
            str(extra_network_data),
            self.process_opts["sdxl_crop_left"],
            self.process_opts["sdxl_crop_top"],
            self.process_opts["emphasis"],
            self.process_opts["use_ELLA"],
            self.process_opts["use_negPiP"],
            is_negative
        ))

    def get_conds_with_caching(self, function, required_prompts, steps, extra_network_data, hires_steps=None, is_negative=False):
        """
        Returns the result of calling function(shared.sd_model, required_prompts, steps)
        using a cache to store the result if the same arguments have been used before.

        cache is an array containing two elements. The first element is a tuple
        representing the previously used arguments, or None if no arguments
        have been used before. The second element is where the previously
        computed result is stored.

        self.cond_cache is a list with items described above.
        """

        if self.process_opts["use_old_scheduling"]:
            old_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, False)
            new_schedules = prompt_parser.get_learned_conditioning_prompt_schedules(required_prompts, steps, hires_steps, True)
            if old_schedules != new_schedules:
                self.extra_generation_params["Old prompt editing timelines"] = True

        if extra_network_data:
            extra_network_data = [end.items for end in extra_network_data["lora"]]

        cached_params = self.cached_params(required_prompts, steps, extra_network_data, is_negative, hires_steps, self.process_opts["use_old_scheduling"])

        if opts.persistent_cond_cache:
            for cache in self.cond_cache:
                if cached_params == cache[0]:
                    return cache[1]

        new_cache = [cached_params, None]
        with devices.autocast():
            new_cache[1] = function(shared.sd_model, required_prompts, steps, hires_steps, self.process_opts["use_old_scheduling"])

        self.cond_cache.append(new_cache)
        if len(self.cond_cache) > 4: # increase?
            self.cond_cache.pop(0)

        return new_cache[1]

    def setup_conds(self):
        prompts = prompt_parser.SdConditioning(self.prompts, width=self.width, height=self.height, distilled_cfg_scale=self.distilled_cfg_scale)
        negative_prompts = prompt_parser.SdConditioning(self.negative_prompts, width=self.width, height=self.height, is_negative_prompt=True, distilled_cfg_scale=self.distilled_cfg_scale)

        sampler_config = sd_samplers.find_sampler_config(self.sampler_name)
        total_steps = sampler_config.total_steps(self.steps) if sampler_config else self.steps
        self.step_multiplier = total_steps // self.steps
        self.firstpass_steps = total_steps

        shared.sd_model.set_shift(self.width*self.height // (opt_f*opt_f))
        shared.sd_model.set_clip_skip(int(self.process_opts["CLIP_stop_at_last_layers"]))

        if self.cfg_scale == 1:
            self.uc = None
        else:
            self.uc = self.get_conds_with_caching(prompt_parser.get_learned_conditioning, negative_prompts, total_steps, self.extra_network_data, is_negative=True)

        self.c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, self.extra_network_data)

    def parse_extra_network_prompts(self):
        self.prompts, self.extra_network_data = extra_networks.parse_prompts(self.prompts)

    def check_autosave(self) -> bool:
        if hasattr(self, "resize_mode"): # Img2img
            return getattr(opts, "img2img_save", True)
        else:                            # Txt2img; Extras uses different code path
            return getattr(opts, "txt2img_save", True)
        return True

    def save_samples(self) -> bool:
        """Returns whether generated images need to be written to disk"""
        return self.check_autosave() and opts.samples_save and not self.do_not_save_samples and not state.interrupted and not state.skipped


class Processed:
    def __init__(self, p: StableDiffusionProcessing, images_list, seed=-1, info="", subseed=None, all_prompts=None, all_negative_prompts=None, all_seeds=None, all_subseeds=None, index_of_first_image=0, infotexts=None, comments="", extra_images_list=[]):
        self.images = images_list
        self.extra_images = extra_images_list
        self.prompt = p.prompt
        self.negative_prompt = p.negative_prompt
        self.seed = seed
        self.subseed = subseed
        self.subseed_strength = p.subseed_strength
        self.info = info
        self.comments = "".join(f"{comment}\n" for comment in p.comments)
        self.width = p.width
        self.height = p.height
        self.sampler_name = p.sampler_name
        self.cfg_scale = p.cfg_scale
        self.image_cfg_scale = getattr(p, "image_cfg_scale", None)
        self.steps = p.steps
        self.batch_size = p.batch_size
        self.face_restoration_model = p.process_opts["face_restoration_model"]
        self.sd_model_name = p.sd_model_name
        self.sd_model_hash = p.sd_model_hash
        self.seed_resize_from_w = p.seed_resize_from_w
        self.seed_resize_from_h = p.seed_resize_from_h
        self.denoising_strength = getattr(p, "denoising_strength", None)
        self.extra_generation_params = p.extra_generation_params
        self.index_of_first_image = index_of_first_image
        self.styles = p.styles
        self.job_timestamp = state.job_timestamp
        self.clip_skip = int(p.process_opts["CLIP_stop_at_last_layers"])

        self.eta = p.eta
        self.ddim_discretize = p.ddim_discretize
        self.s_churn = p.s_churn
        self.s_tmin = p.s_tmin
        self.s_tmax = p.s_tmax
        self.s_noise = p.s_noise
        self.s_min_uncond = p.s_min_uncond
        self.sampler_noise_scheduler_override = p.sampler_noise_scheduler_override
        self.prompt = self.prompt if not isinstance(self.prompt, list) else self.prompt[0]
        self.negative_prompt = self.negative_prompt if not isinstance(self.negative_prompt, list) else self.negative_prompt[0]
        self.seed = int(self.seed if not isinstance(self.seed, list) else self.seed[0]) if self.seed is not None else -1
        self.subseed = int(self.subseed if not isinstance(self.subseed, list) else self.subseed[0]) if self.subseed is not None else -1
        self.is_using_inpainting_conditioning = p.is_using_inpainting_conditioning

        self.all_prompts = all_prompts or p.all_prompts or [self.prompt]
        self.all_negative_prompts = all_negative_prompts or p.all_negative_prompts or [self.negative_prompt]
        self.all_seeds = all_seeds or p.all_seeds or [self.seed]
        self.all_subseeds = all_subseeds or p.all_subseeds or [self.subseed]
        self.infotexts = infotexts or [info] * len(images_list)

    def js(self):
        obj = {
            "prompt": self.all_prompts[0],
            "all_prompts": self.all_prompts,
            "negative_prompt": self.all_negative_prompts[0],
            "all_negative_prompts": self.all_negative_prompts,
            "seed": self.seed,
            "all_seeds": self.all_seeds,
            "subseed": self.subseed,
            "all_subseeds": self.all_subseeds,
            "subseed_strength": self.subseed_strength,
            "width": self.width,
            "height": self.height,
            "sampler_name": self.sampler_name,
            "cfg_scale": self.cfg_scale,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "face_restoration_model": self.face_restoration_model if self.face_restoration_model not in ["None", None] else None,
            "sd_model_name": self.sd_model_name,
            "sd_model_hash": self.sd_model_hash,
            "seed_resize_from_w": self.seed_resize_from_w,
            "seed_resize_from_h": self.seed_resize_from_h,
            "denoising_strength": self.denoising_strength,
            "extra_generation_params": self.extra_generation_params,
            "index_of_first_image": self.index_of_first_image,
            "infotexts": self.infotexts,
            "styles": self.styles,
            "job_timestamp": self.job_timestamp,
            "clip_skip": self.clip_skip,
            "is_using_inpainting_conditioning": self.is_using_inpainting_conditioning,
        }

        return json.dumps(obj, default=lambda o: None)

    def infotext(self, p: StableDiffusionProcessing, index):
        return create_infotext(p, self.all_prompts, self.all_seeds, self.all_subseeds, position_in_batch=index % self.batch_size, iteration=index // self.batch_size)


def create_random_tensors(shape, seeds, subseeds=None, subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0, p=None):
    g = rng.ImageRNG(shape, seeds, subseeds=subseeds, subseed_strength=subseed_strength, seed_resize_from_h=seed_resize_from_h, seed_resize_from_w=seed_resize_from_w)
    return g.next()


class DecodedSamples(list):
    already_decoded = True


def decode_latent_batch(batch, target_device=None):
    samples = DecodedSamples()
    samples_pytorch = sd_samplers_common.decode_first_stage(batch).to(target_device)

    for x in samples_pytorch:
        samples.append(x)

    return samples


# option to use Textbox for Seed is removed, but keep string handling here as extensions may use this function.
def get_fixed_seed(seed):
    def _clamp(s):
        if s == -1:
            return random.randint(0, 4294967295)
        return s & 4294967295

    if seed == '' or seed is None:
        seed = -1
    elif isinstance(seed, str):
        try:
            seed = int(seed)
        except Exception:
            seed = -1

    if isinstance(seed, list):
        return [_clamp(s) for s in seed]
    else:
        return _clamp(seed)


def fix_seed(p):
    p.seed = get_fixed_seed(p.seed)
    p.subseed = get_fixed_seed(p.subseed)


def create_infotext(p, all_prompts, all_seeds, all_subseeds, iteration=0, position_in_batch=0, use_main_prompt=False, index=None, all_negative_prompts=None):
    """
    this function is used to generate the infotext that is stored in the generated images, it contains the parameters that are required to generate the image
    Args:
        p: StableDiffusionProcessing
        all_prompts: list[str]
        all_seeds: list[int]
        all_subseeds: list[int]
        iteration: int
        position_in_batch: int
        use_main_prompt: bool
        index: int
        all_negative_prompts: list[str]

    Returns: str

    Extra generation params
    p.extra_generation_params dictionary allows for additional parameters to be added to the infotext
    this can be use by the base webui or extensions.
    To add a new entry, add a new key value pair, the dictionary key will be used as the key of the parameter in the infotext
    the value generation_params can be defined as:
        - str | None
        - List[str|None]
        - callable func(**kwargs) -> str | None

    When defined as a string, it will be used as without extra processing; this is this most common use case.

    Defining as a list allows for parameter that changes across images in the job, for example, the 'Seed' parameter.
    The list should have the same length as the total number of images in the entire job.

    Defining as a callable function allows parameter cannot be generated earlier or when extra logic is required.
    For example 'HiRes prompt', due to reasons the hr_prompt might be changed by process in the pipeline or extensions
    and may vary across different images, defining as a static string or list would not work.

    The function takes locals() as **kwargs, as such will have access to variables like 'p' and 'index'.
    the base signature of the function should be:
        func(**kwargs) -> str | None
    optionally it can have additional arguments that will be used in the function:
        func(p, index, **kwargs) -> str | None
    note: for better future compatibility even though this function will have access to all variables in the locals(),
        it is recommended to only use the arguments present in the function signature of create_infotext.
    For actual implementation examples, see StableDiffusionProcessingTxt2Img.init > get_hr_prompt.
    """

    if use_main_prompt:
        index = 0
    elif index is None:
        index = position_in_batch + iteration * p.batch_size

    if all_negative_prompts is None:
        all_negative_prompts = p.all_negative_prompts

    clip_skip = int(getattr(p, "clip_skip", p.process_opts["CLIP_stop_at_last_layers"]))
    enable_hr = getattr(p, "enable_hr", False)
    token_merging_ratio = p.get_token_merging_ratio()
    token_merging_ratio_hr = p.get_token_merging_ratio(for_hr=True)

    prompt_text = p.main_prompt if use_main_prompt else all_prompts[index]
    negative_prompt = p.main_negative_prompt if use_main_prompt else all_negative_prompts[index]

    if sd_samplers_common.is_sampler_using_eta_noise_seed_delta(p):
        uses_ensd = p.process_opts["eta_noise_seed_delta"] or None
    else:
        uses_ensd = None

    timesteps_samplers = ("DDIM", "DDIM CFG++", "PLMS", "UniPC")

    generation_params = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Schedule type": p.scheduler if p.sampler_name not in timesteps_samplers else None,
        "CFG scale": p.cfg_scale
    }

    if p.sampler_name == "DEIS":
        generation_params["DEIS variant"] = p.process_opts["deis_mode"]
        generation_params["DEIS order"] = p.process_opts["deis_order"]
    elif p.sampler_name == 'DPM++ 2M SDE':
        generation_params["2M SDE variant"] = p.process_opts["dpmpp_2m_sde_mode"]
    elif p.sampler_name == "LCM":
        generation_params["LCM order"] = p.process_opts["lcm_order"]
        generation_params["LCM noise"] = p.process_opts["lcm_noise"] if p.process_opts["lcm_noise"] < 1.0 else None
    elif p.sampler_name == "UniPC":
        generation_params["UniPC variant"] = p.process_opts["uni_pc_variant"]
        generation_params["UniPC order"] = p.process_opts["uni_pc_order"]
        generation_params["UniPC skip type"] = p.process_opts["uni_pc_skip_type"]
        generation_params["UniPC lower order final"] = p.process_opts["uni_pc_lower_order_final"]
    elif p.sampler_name == "Adaptive-ODE":
        generation_params["Adaptive-ODE solver"] = p.process_opts["adaptive_ode_solver"]
        generation_params["Adaptive-ODE rtol"] = p.process_opts["adaptive_ode_rtol"]
        generation_params["Adaptive-ODE atol"] = p.process_opts["adaptive_ode_atol"]
    elif p.sampler_name == "Fixed-ODE":
        generation_params["Fixed-ODE solver"] = p.process_opts["fixed_ode_solver"]

    if p.sampler_name in ("DEIS", "DPM++ 2M", "DPM++ SDE", "DPM++ 2M SDE", "DPM++ 3M SDE", "DPM++ 2S a", "Euler", "Euler a", "Euler a na", "Extended Reverse-Time SDE", "Heun", "LCM", "SSPRK3") and p.process_opts["TAG_t_guidance"] != 1.0:
        generation_params["TAG_t"] = p.process_opts["TAG_t_guidance"]
        generation_params["TAG_r"] = p.process_opts["TAG_r_guidance"]
        generation_params["TAG_start"] = p.process_opts["TAG_start"]
        generation_params["TAG_stop"] = p.process_opts["TAG_stop"]
        

    # if HiRes fix was used, p.firstpass_use_distilled_cfg_scale is appropriately set, otherwise it doesn't exist
    firstpass_use_distilled_cfg_scale = getattr(p,"firstpass_use_distilled_cfg_scale", p.sd_model.use_distilled_cfg_scale)
    if firstpass_use_distilled_cfg_scale:
        generation_params["Distilled CFG scale"] = p.distilled_cfg_scale

    noise_source_type = rng.get_noise_source_type()

    generation_params.update({
        "Image CFG scale": getattr(p, "image_cfg_scale", None),
        "Seed": p.all_seeds[0] if use_main_prompt else all_seeds[index],
        "Face restoration": p.process_opts["face_restoration_model"] if p.process_opts["face_restoration_model"] not in ["None", None] else None,
        "Size": f"{p.width}x{p.height}",
        "Model hash": p.sd_model_hash if p.process_opts["add_model_hash_to_info"] else None,
        "Model": p.sd_model_name if p.process_opts["add_model_name_to_info"] else None,
        "Variation seed": (None if p.subseed_strength == 0 else (p.all_subseeds[0] if use_main_prompt else all_subseeds[index])),
        "Variation seed strength": (None if p.subseed_strength == 0 else p.subseed_strength),
        "Seed resize from": (None if p.seed_resize_from_w <= 0 or p.seed_resize_from_h <= 0 else f"{p.seed_resize_from_w}x{p.seed_resize_from_h}"),
        "Denoising strength": p.extra_generation_params.get("Denoising strength"),
        "Conditional mask weight": getattr(p, "inpainting_mask_weight", p.process_opts["inpainting_mask_weight"]) if p.is_using_inpainting_conditioning else None,
        "Clip skip": None if clip_skip <= 1 else clip_skip,
        "ENSD": p.process_opts["eta_noise_seed_delta"] if uses_ensd else None,
        "Init image hash": getattr(p, "init_img_hash", None),
        "Tiling": p.tiling if p.tiling != "None" and (shared.sd_model.is_sd1 or shared.sd_model.is_sd2 or shared.sd_model.is_sdxl) else None,
        **p.extra_generation_params,
        "ELLA": p.process_opts["use_ELLA"] if shared.sd_model.is_sd1 else None,
        "Epsilon scaling": p.process_opts["epsilon_scaling"] if p.process_opts["epsilon_scaling"] != 1.0 else None,
        "Epsilon modulation": True if p.process_opts["epsilon_modulation"] and p.process_opts["epsilon_scaling"] != 1.0 else None,
        "Prediction scaling": p.process_opts["prediction_scaling"] if p.process_opts["prediction_scaling"] != 1.0 else None,
        "CFG normalization": p.process_opts["cfg_normalization"] or None,
        "CFG rescale": p.process_opts["cfg_rescale"] or None,
        "negPiP": p.process_opts["use_negPiP"] if shared.sd_model.is_cosmos_predict2 or shared.sd_model.is_krea2 or shared.sd_model.is_flux2 or shared.sd_model.is_lumina2 or shared.sd_model.is_qwen21 or shared.sd_model.is_moss else None,
        "SDXL Shift": p.process_opts["sdxl_flow_shift"] if dynamic_args.get("SDXL_flow", False) else None,
        "RNG": noise_source_type if noise_source_type != "GPU" else None,
    })
    if noise_source_type in ("Perlin", "Perlin (GPU)"):
        generation_params.update({
            "Perlin detail": p.process_opts["perlin_detail"],
            "Perlin octaves": p.process_opts["perlin_octaves"],
            "Perlin persistence": p.process_opts["perlin_persist"],
        })

    if p.process_opts["emphasis"] != "Original":
        generation_params.update({"Emphasis": p.process_opts["emphasis"], })

    if p.sd_model.is_sd1 or p.sd_model.is_sd2 or p.sd_model.is_sdxl:
        if token_merging_ratio > 0:
            generation_params.update({ "Token merging ratio": token_merging_ratio, })
        if enable_hr and token_merging_ratio_hr > 0:
            generation_params.update({ "Token merging ratio hr": token_merging_ratio_hr, })

    def shift_setting(option, infotext):
        shift = p.process_opts.get(option, "").strip()
        if shift != "":
            shift = shift.split(",")[0:2]
            shift = ", ".join(s.strip() for s in shift)
            generation_params.update({ infotext: shift })

    if p.sd_model.is_flux:
        if p.sd_model.is_schnell:
            shift_setting("shift_schnell", "Shift Schnell")
        else:
            shift_setting("shift_flux", "Shift Flux")

        if p.process_opts["dynamicPE_flux"] > 0:
            generation_params.update({ "dynamicPE flux": p.process_opts["dynamicPE_flux"], })
        elif p.process_opts["scalePE_flux"] > 0:
            generation_params.update({ "scalePE flux": p.process_opts["scalePE_flux"], })
    elif p.sd_model.is_lumina2:
        shift_setting("shift_zimage", "Shift ZImage")

        if p.process_opts["dynamicPE_lumina2"] > 0:
            generation_params.update({ "dynamicPE lumina2": p.process_opts["dynamicPE_lumina2"], })
        elif p.process_opts["scalePE_lumina2"] > 0:
            generation_params.update({ "scalePE lumina2": p.process_opts["scalePE_lumina2"], })
    elif p.sd_model.is_ernie:
        shift_setting("shift_ernie", "Shift ERNIE")

        if p.process_opts["scalePE_ernie"] > 0:
            generation_params.update({ "scalePE ernie": p.process_opts["scalePE_ernie"], })
    elif p.sd_model.is_krea2:
        shift_setting("shift_krea2", "Shift Krea2")
    elif p.sd_model.is_qwen21:
        shift_setting("shift_qwen2.1", "Shift Qwen2_1")
    elif p.sd_model.is_cosmos_predict2:
        shift_setting("shift_anima", "Shift Anima")
    elif p.sd_model.is_flux2:
        shift_setting("shift_klein", "Shift Klein")
    elif p.sd_model.is_sd3:
        shift_setting("shift_sd3", "Shift SD3")
    elif p.sd_model.is_moss:
        shift_setting("shift_moss", "Shift MOSS")

    if p.process_opts["sd_vae_decode_method"] != "Full":
        generation_params.update({ "VAE Decoder": p.process_opts["sd_vae_decode_method"], })

    if p.process_opts["forge_unet_storage_dtype"] != "Automatic (fp16 LoRA)":
        generation_params["Diffusion in Low Bits"] = p.process_opts["forge_unet_storage_dtype"]

    for i, m in enumerate(p.process_opts["forge_additional_modules"]):
        for name, file in main_entry.module_list.items():
            if m == file:
                generation_params[f"Module {i+1}"] = name
                break

    if use_main_prompt:
        if "HiRes prompt" in generation_params and hasattr(p, "hr_main_prompt"):
            generation_params["HiRes prompt"] = p.hr_main_prompt
        if "HiRes negative prompt" in generation_params and hasattr(p, "hr_main_negative_prompt"):
            generation_params["HiRes negative prompt"] = p.hr_main_negative_prompt
        generation_params.pop("Wildcard prompt", None)
        generation_params.pop("Wildcard negative prompt", None)
        generation_params.pop("Wildcard hr prompt", None)
        generation_params.pop("Wildcard hr negative prompt", None)

    for key, value in generation_params.items():
        try:
            if isinstance(value, list):
                generation_params[key] = value[index]
            elif callable(value):
                generation_params[key] = value(**locals())
        except Exception:
            errors.report(f'Error creating infotext for key "{key}"', exc_info=True)
            generation_params[key] = None

    generation_params_text = ", ".join([k if k == v else f"{k}: {infotext_utils.quote(v)}" for k, v in generation_params.items() if v is not None])

    negative_prompt_text = f"\nNegative prompt: {negative_prompt}" if negative_prompt and p.cfg_scale > 1 else ""

    return f"{prompt_text}{negative_prompt_text}\n{generation_params_text}".strip()


def manage_model(p: StableDiffusionProcessing):
    p.sd_model = None # will be re-set by loader
    p.sd_model, just_reloaded = sd_models.forge_model_reload()

    # set up 'opt_f', not all models use 8x8 latent
    global opt_f
    if hasattr(shared.sd_model.forge_objects.vae, "downscale_ratio"):
        opt_f = int(shared.sd_model.forge_objects.vae.downscale_ratio)
    elif hasattr(shared.sd_model.forge_objects.vae, "scale_factor_spatial"):
        opt_f = int(shared.sd_model.forge_objects.vae.scale_factor_spatial)
    elif hasattr(shared.sd_model.forge_objects.vae, "down_block_types"):
        opt_f = int(2 ** (len(shared.sd_model.forge_objects.vae.down_block_types) - 1))
    else:
        opt_f = 8

    # fix width and height
    factor = 8 if sd_models.model_data.sd_model.is_webui_legacy_model() else 16
    p.width  = factor * ((p.width  + (factor // 2)) // factor)
    p.height = factor * ((p.height + (factor // 2)) // factor)

    if main_entry.need_global_unload and not just_reloaded:
        sd_models.unload_model_weights()
    main_entry.need_global_unload = False


def process_images(p: StableDiffusionProcessing) -> Processed:
    """applies settings overrides (if any) before processing images, then restores settings as applicable."""
    if p.scripts is not None:
        p.scripts.before_process(p)

    stored_opts = {k: opts.data[k] if k in opts.data else opts.get_default(k) for k in p.override_settings.keys() if k in opts.data}

    try:
        # if no checkpoint override or the override checkpoint can't be found, remove override entry and load opts checkpoint
        # and if after running refiner, the refiner model is not unloaded - webui swaps back to main model here, if model over is present it will be reloaded afterwards
        if sd_models.checkpoint_aliases.get(p.override_settings.get("sd_model_checkpoint")) is None:
            p.override_settings.pop("sd_model_checkpoint", None)

        # apply any options overrides
        set_config(p.override_settings, is_api=True, run_callbacks=False, save_config=False)
        p.process_opts = shared.opts.data.copy()

        # load/reload model and manage prompt cache as needed
        if getattr(p, "txt2img_upscale", False):
            # avoid model load from hiresfix quickbutton, as it could be redundant
            pass
        else:
            manage_model(p)

        # backwards compatibility, fix sampler and scheduler if invalid
        sd_samplers.fix_p_invalid_sampler_and_scheduler(p)

        with profiling.Profiler():
            res = process_images_inner(p)

    finally:
        # restore original options
        if p.override_settings_restore_afterwards:
            set_config(stored_opts, save_config=False)
        p.process_opts = None

        gc.collect()

    return res


def process_images_inner(p: StableDiffusionProcessing) -> Processed:
    """this is the main loop that both txt2img and img2img use; it calls func_init once inside all the scopes and func_sample once per batch"""

    if isinstance(p.prompt, list):
        assert(len(p.prompt) > 0)
    else:
        assert p.prompt is not None

    devices.torch_gc()

    seed = get_fixed_seed(p.seed)
    subseed = get_fixed_seed(p.subseed)

    if p.tiling is None:
        p.tiling = p.process_opts["tiling"]

    if p.refiner_checkpoint not in (None, "", "None", "none", "[STOP]"):
        p.refiner_checkpoint_info = sd_models.get_closet_checkpoint_match(p.refiner_checkpoint)
        if p.refiner_checkpoint_info is None:
            raise Exception(f"[Refiner] Could not find checkpoint with name {p.refiner_checkpoint}")

    p.sd_model_name = shared.sd_model.sd_checkpoint_info.name_for_extra
    p.sd_model_hash = shared.sd_model.sd_model_hash

    apply_circular_forge(p.sd_model, p.tiling)

    p.fill_fields_from_opts()
    p.setup_prompts()

    if isinstance(seed, list):
        p.all_seeds = seed
    else:
        p.all_seeds = [int(seed) + (x if p.subseed_strength == 0 else 0) for x in range(len(p.all_prompts))]

    if isinstance(subseed, list):
        p.all_subseeds = subseed
    else:
        p.all_subseeds = [int(subseed) + x for x in range(len(p.all_prompts))]

    if p.scripts is not None:
        p.scripts.process(p)

    infotexts = []
    output_images = []
    with torch.inference_mode():
        with devices.autocast():
            p.init(p.all_prompts, p.all_seeds, p.all_subseeds)

            # for OSX, loading the model during sampling changes the generated picture, so it is loaded here
            if opts.show_progress_every_n_steps != 0 and opts.show_progress_type == "Approx NN":
                sd_vae_approx.model()

        if state.job_count == -1:
            state.job_count = p.n_iter

        for n in range(p.n_iter):
            p.iteration = n

            if state.skipped:
                state.skipped = False

            if state.interrupted or state.stopping_generation:
                break

            if not getattr(p, "txt2img_upscale", False) or p.hr_checkpoint_name is None:
                # hiresfix quickbutton may not need reload of firstpass model
                manage_model(p)

            p.sd_model.forge_objects = p.sd_model.forge_objects_original.shallow_copy()

            gc.collect()
            torch.cuda.empty_cache()

            p.prompts = [comments.strip_comments(prompt) for prompt in p.all_prompts[n * p.batch_size:(n + 1) * p.batch_size]]
            p.negative_prompts = [comments.strip_comments(prompt) for prompt in p.all_negative_prompts[n * p.batch_size:(n + 1) * p.batch_size]]
            p.seeds = p.all_seeds[n * p.batch_size:(n + 1) * p.batch_size]
            p.subseeds = p.all_subseeds[n * p.batch_size:(n + 1) * p.batch_size]

            latent_channels = shared.sd_model.forge_objects.vae.latent_channels

            p.rng = rng.ImageRNG((latent_channels, p.height // opt_f, p.width // opt_f), p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)

            if p.scripts is not None:
                p.scripts.before_process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            if len(p.prompts) == 0:
                break

            p.parse_extra_network_prompts()

            if not p.disable_extra_networks:
                extra_networks.activate(p, p.extra_network_data)

            p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()

            if p.scripts is not None:
                p.scripts.process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            if getattr(p, "txt2img_upscale", False):
                pass # conds will be done later - doing it now uses the firstpass model which could be incorrect
            else:
                p.setup_conds()

            if p.n_iter > 1:
                shared.state.job = f"Batch {n+1} out of {p.n_iter}"

            sigmas_backup = None
            if p.process_opts["sd_noise_schedule"] == "Zero Terminal SNR" or getattr(p.sd_model.model_config, "ztsnr", False):
                p.extra_generation_params["Noise Schedule"] = "Zero Terminal SNR"
                sigmas_backup = p.sd_model.forge_objects.unet.model.predictor.sigmas
                p.sd_model.forge_objects.unet.model.predictor.set_sigmas(rescale_zero_terminal_snr_sigmas(p.sd_model.forge_objects.unet.model.predictor.sigmas))

            try:
                samples_ddim = p.sample(conditioning=p.c, unconditional_conditioning=p.uc, seeds=p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, prompts=p.prompts)
            finally:
                if sigmas_backup is not None:
                    p.sd_model.forge_objects.unet.model.predictor.set_sigmas(sigmas_backup)

            if samples_ddim is None:
                break

            # build all infotexts after sampling: Settings changed during sampling can be incorrect in infotext
            # but many extensions suboptimally set extra_generation_params in process_before_every_sampling
            # also Scheduler settings
            def infotext(index=0, use_main_prompt=False):
                return create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds, use_main_prompt=use_main_prompt, index=index, all_negative_prompts=p.all_negative_prompts)

            for it in range(len(p.seeds)):
                infotexts.append(infotext(it + n * p.batch_size)) 

            if p.scripts is not None and not (state.interrupted or state.stopping_generation):
                ps = scripts.PostSampleArgs(samples_ddim)
                p.scripts.post_sample(p, ps)
                samples_ddim = ps.samples

            if getattr(samples_ddim, "already_decoded", False):
                x_samples_ddim = samples_ddim
            else:
                devices.test_for_nans(samples_ddim, "unet")

                x_samples_ddim = decode_latent_batch(samples_ddim, target_device=devices.cpu)

            x_samples_ddim = torch.stack(x_samples_ddim).to(torch.float32)
            x_samples_ddim = torch.clamp((x_samples_ddim + 1.0) / 2.0, min=0.0, max=1.0)

            del samples_ddim

            devices.torch_gc()

            state.nextjob()

            if p.scripts is not None:
                # avoid postprocessing if generation interrupted
                if not (state.interrupted or state.stopping_generation):
                    p.scripts.postprocess_batch(p, x_samples_ddim, batch_number=n)

                p.prompts = p.all_prompts[n * p.batch_size:(n + 1) * p.batch_size]
                p.negative_prompts = p.all_negative_prompts[n * p.batch_size:(n + 1) * p.batch_size]

                # controlnet uses postprocess_batch_list, including for unpatching, so can't avoid after interrupt
                batch_params = scripts.PostprocessBatchListArgs(list(x_samples_ddim))
                p.scripts.postprocess_batch_list(p, batch_params, batch_number=n)
                x_samples_ddim = batch_params.images

            save_samples = p.save_samples()

            for i, x_sample in enumerate(x_samples_ddim):
                p.batch_index = i

                x_sample = 255. * np.moveaxis(x_sample.cpu().numpy(), 0, 2)
                x_sample = x_sample.astype(np.uint8)

                # avoid postprocessing if generation interrupted
                if not (state.interrupted or state.stopping_generation):
                    if save_samples and opts.save_images_before_postprocess:
                        images.save_image(Image.fromarray(x_sample), p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotexts[i + n * p.batch_size], p=p, suffix="-before-postprocess")

                    if p.process_opts["face_restoration_model"] != "None" and p.process_opts["face_restoration_before_scripts"] and not (state.interrupted or state.stopping_generation):
                        devices.torch_gc()
                        x_sample = face_restoration.restore_faces(x_sample)
                        devices.torch_gc()

                    image = Image.fromarray(x_sample)

                    if not p.process_opts["overlay_inpaint"]:
                        overlay_image = None
                    elif getattr(p, "overlay_images", None) is not None and i < len(p.overlay_images):
                        overlay_image = p.overlay_images[i]
                    else:
                        overlay_image = None

                    if p.scripts is not None and overlay_image is not None:
                        mask_for_overlay = getattr(p, "mask_for_overlay", None)
                        ppmo = scripts.PostProcessMaskOverlayArgs(i, mask_for_overlay, overlay_image)
                        p.scripts.postprocess_maskoverlay(p, ppmo)
                        mask_for_overlay, overlay_image = ppmo.mask_for_overlay, ppmo.overlay_image
                        image = apply_overlay(image, p.paste_to, overlay_image)

                    if p.scripts is not None:
                        pp = scripts.PostprocessImageArgs(image, i + p.iteration * p.batch_size)
                        p.scripts.postprocess_image_after_composite(p, pp)
                        image = pp.image

                    if p.scripts is not None:
                        pp = scripts.PostprocessImageArgs(image, i + p.iteration * p.batch_size)
                        pp.info = {}
                        p.scripts.postprocess_image(p, pp)
                        image = pp.image
                        pp_params_text = "\n" + ", ".join([f"{k}: {v}" for k, v in pp.info.items() if v is not None])
                        infotexts[i + n * p.batch_size] += pp_params_text

                    if p.process_opts["face_restoration_model"] != "None" and not p.process_opts["face_restoration_before_scripts"]:
                        devices.torch_gc()
                        image = Image.fromarray(face_restoration.restore_faces(np.array(image)))
                        devices.torch_gc()

                    if p.color_corrections is not None and i < len(p.color_corrections):
                        image = apply_color_correction(p.color_corrections[i], image)
                else:
                    image = Image.fromarray(x_sample)

                if save_samples:
                    images.save_image(image, p.outpath_samples, "", p.seeds[i], p.prompts[i], opts.samples_format, info=infotexts[i + n * p.batch_size], p=p)

                if opts.enable_pnginfo:
                    image.info["parameters"] = infotexts[i + n * p.batch_size]

                output_images.append(image)

            del x_samples_ddim

            devices.torch_gc()

            # params.txt should be saved late, due to scripts.process_batch, HiResFix
            if n == 0 and not (shared.cmd_opts.no_prompt_history or state.interrupted or state.stopping_generation):
                if hasattr(p, "resize_mode"):
                    filename = "params-i2i.txt"
                else:
                    filename = "params-t2i.txt"

                with open(os.path.join(paths.data_path, filename), "w", encoding="utf8") as file:
                    # also write append a permanent log? datetime: infotext
                    file.write(infotexts[0])

    if not infotexts:
        infotexts.append(Processed(p, []).infotext(p, 0))

    p.color_corrections = None

    index_of_first_image = 0
    unwanted_grid_because_of_img_count = len(output_images) < 2 and opts.grid_only_if_multiple
    if (opts.return_grid or opts.grid_save) and not p.do_not_save_grid and not unwanted_grid_because_of_img_count:
        grid = images.image_grid(output_images, p.batch_size)
        text = infotext(use_main_prompt=True)
        if opts.enable_pnginfo:
            grid.info["parameters"] = text

        if (opts.grid_save and p.check_autosave()):
            images.save_image(grid, p.outpath_grids, "grid", p.all_seeds[0], p.all_prompts[0], opts.grid_format, info=text, p=p, grid=True)
        # elif opts.return_grid: # gallery can break if grid not directly saved
            # from modules.ui_tempdir import save_pil_to_file
            # filename = save_pil_to_file(grid)
            # grid.already_saved_as = filename

        if opts.return_grid:
            infotexts.insert(0, text)
            output_images.insert(0, grid)
            index_of_first_image = 1


    if not p.disable_extra_networks and p.extra_network_data:
        extra_networks.deactivate(p, p.extra_network_data)

    devices.torch_gc()

    res = Processed(
        p,
        images_list=output_images,
        seed=p.all_seeds[0],
        info=infotexts[0],
        subseed=p.all_subseeds[0],
        index_of_first_image=index_of_first_image,
        infotexts=infotexts,
        extra_images_list=p.extra_result_images,
    )

    if p.scripts is not None:
        p.scripts.postprocess(p, res)

    return res


def process_extra_images(processed:Processed):
    """used by API processing functions to ensure extra images are PIL image objects"""
    extra_images = []
    for img in processed.extra_images:
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        if not Image.isImageType(img):
            continue
        extra_images.append(img)
    processed.extra_images = extra_images


@dataclass(repr=False)
class StableDiffusionProcessingTxt2Img(StableDiffusionProcessing):
    enable_hr: bool = False
    denoising_strength: float = 0.75
    firstphase_width: int = 0
    firstphase_height: int = 0
    hr_scale: float = 2.0
    hr_upscaler: str = None
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint_name: str = None
    hr_additional_modules: list = field(default=None)
    hr_sampler_name: str = None
    hr_scheduler: str = None
    hr_prompt: str = ''
    hr_negative_prompt: str = ''
    hr_cfg: float = 1.0
    hr_distilled_cfg: float = 3.5
    force_task_id: str = None

    hr_checkpoint_info: dict = field(default=None, init=False)
    hr_upscale_to_x: int = field(default=0, init=False)
    hr_upscale_to_y: int = field(default=0, init=False)
    truncate_x: int = field(default=0, init=False)
    truncate_y: int = field(default=0, init=False)
    applied_old_hires_behavior_to: tuple = field(default=None, init=False)  # unused, but need for backcompat
    latent_scale_mode: dict = field(default=None, init=False)
    hr_c: tuple | None = field(default=None, init=False)
    hr_uc: tuple | None = field(default=None, init=False)
    all_hr_prompts: list = field(default=None, init=False)
    all_hr_negative_prompts: list = field(default=None, init=False)
    hr_prompts: list = field(default=None, init=False)
    hr_negative_prompts: list = field(default=None, init=False)
    hr_extra_network_data: list = field(default=None, init=False)

    def __post_init__(self):
        super().__post_init__()

        if self.firstphase_width != 0 or self.firstphase_height != 0:
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height
            self.width = self.firstphase_width
            self.height = self.firstphase_height

    def calculate_target_resolution(self):
        if self.hr_resize_x == 0 and self.hr_resize_y == 0:
            self.extra_generation_params["HiRes upscale"] = self.hr_scale
            self.hr_upscale_to_x = int(self.width * self.hr_scale)
            self.hr_upscale_to_y = int(self.height * self.hr_scale)
        else:
            self.extra_generation_params["HiRes resize"] = f"{self.hr_resize_x}x{self.hr_resize_y}"

            if self.hr_resize_y == 0:
                self.hr_upscale_to_x = self.hr_resize_x
                self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
            elif self.hr_resize_x == 0:
                self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                self.hr_upscale_to_y = self.hr_resize_y
            else:
                target_w = self.hr_resize_x
                target_h = self.hr_resize_y
                src_ratio = self.width / self.height
                dst_ratio = self.hr_resize_x / self.hr_resize_y

                if src_ratio < dst_ratio:
                    self.hr_upscale_to_x = self.hr_resize_x
                    self.hr_upscale_to_y = self.hr_resize_x * self.height // self.width
                    self.truncate_y = target_h
                else:
                    self.hr_upscale_to_x = self.hr_resize_y * self.width // self.height
                    self.hr_upscale_to_y = self.hr_resize_y
                    self.truncate_x = target_w

        # if used x2 upscaling VAE, factor that in to result dimensions
        if not getattr(self, 'txt2img_upscale', False): # prevent upscale button remultiplying the dimensions
            vae_upscale = int(shared.sd_model.forge_objects.vae.decode_upscale)
            self.hr_upscale_to_x *= vae_upscale
            self.hr_upscale_to_y *= vae_upscale

        # fix width and height
        factor = 8 if sd_models.model_data.sd_model.is_webui_legacy_model() else 16
        self.hr_upscale_to_x = factor * ((self.hr_upscale_to_x + (factor // 2)) // factor)
        self.hr_upscale_to_y = factor * ((self.hr_upscale_to_y + (factor // 2)) // factor)
        # finish truncate calculation
        if self.truncate_x != 0:
            crop = factor * ((self.truncate_x + (factor // 2)) // factor)
            self.truncate_x = (self.hr_upscale_to_x - crop) // opt_f
        if self.truncate_y != 0:
            crop = factor * ((self.truncate_y + (factor // 2)) // factor)
            self.truncate_y = (self.hr_upscale_to_y - crop) // opt_f


    def init(self, all_prompts, all_seeds, all_subseeds):
        if self.enable_hr:
            self.extra_generation_params["Denoising strength"] = self.denoising_strength

            if self.hr_checkpoint_name and self.hr_checkpoint_name != 'Use same checkpoint':
                self.hr_checkpoint_info = sd_models.get_closet_checkpoint_match(self.hr_checkpoint_name)

                if self.hr_checkpoint_info is None:
                    raise Exception(f'Could not find checkpoint with name {self.hr_checkpoint_name}')

                self.extra_generation_params["HiRes checkpoint"] = self.hr_checkpoint_info.name_for_extra

            if isinstance(self.hr_additional_modules, list):
                if self.hr_additional_modules == []:
                    self.extra_generation_params['HiRes Module 1'] = 'Built-in'
                elif 'Use same choices' in self.hr_additional_modules:
                    self.extra_generation_params['HiRes Module 1'] = 'Use same choices'
                else:
                    for i, m in enumerate(self.hr_additional_modules):
                        for name, file in main_entry.module_list.items():
                            if m == file:
                                generation_params[f'HiRes Module {i+1}'] = name
                                break

            if self.hr_sampler_name is not None and self.hr_sampler_name != self.sampler_name:
                self.extra_generation_params["HiRes sampler"] = self.hr_sampler_name

            def get_hr_prompt(p, index, prompt_text, **kwargs):
                hr_prompt = p.all_hr_prompts[index]
                return hr_prompt if hr_prompt != prompt_text else None

            def get_hr_negative_prompt(p, index, negative_prompt, **kwargs):
                hr_negative_prompt = p.all_hr_negative_prompts[index]
                return hr_negative_prompt if hr_negative_prompt != negative_prompt else None

            self.extra_generation_params["HiRes prompt"] = get_hr_prompt
            if self.hr_cfg > 1:
                self.extra_generation_params["HiRes negative prompt"] = get_hr_negative_prompt

            self.extra_generation_params["HiRes CFG scale"] = self.hr_cfg
            self.extra_generation_params["HiRes Distilled CFG scale"] = None  # set after potential HiRes model load

            self.extra_generation_params["HiRes schedule type"] = None  # to be set in sd_samplers_kdiffusion.py

            if self.hr_scheduler is None:
                self.hr_scheduler = self.scheduler

            self.latent_scale_mode = shared.latent_upscale_modes.get(self.hr_upscaler, None) if self.hr_upscaler is not None else "Lanczos"
            if self.enable_hr and self.latent_scale_mode is None:
                if not any(x.name == self.hr_upscaler for x in shared.sd_upscalers):
                    raise Exception(f"could not find upscaler named {self.hr_upscaler}")

            self.calculate_target_resolution()

            if not state.processing_has_refined_job_count:
                if state.job_count == -1:
                    state.job_count = self.n_iter
                if getattr(self, "txt2img_upscale", False):
                    self.n_iter = 1
                    total_steps = (self.hr_second_pass_steps or self.steps) * state.job_count
                else:
                    total_steps = (self.steps + (self.hr_second_pass_steps or self.steps)) * state.job_count

                shared.total_tqdm.updateTotal(total_steps)
                state.job_count = state.job_count * 2
                state.processing_has_refined_job_count = True

            if self.hr_second_pass_steps:
                self.extra_generation_params["HiRes steps"] = self.hr_second_pass_steps

            if self.hr_upscaler is not None:
                self.extra_generation_params["HiRes upscaler"] = self.hr_upscaler

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)

        if self.firstpass_image is not None and self.enable_hr:
            # here we don't need to generate image, we just take self.firstpass_image and prepare it for HiRes fix
            if self.latent_scale_mode is None:
                image = np.array(self.firstpass_image, dtype=np.float32) / 255.0 * 2.0 - 1.0
                image = np.moveaxis(image, 2, 0)

                samples = None
                decoded_samples = torch.asarray(np.expand_dims(image, 0))
            else:
                image = np.array(self.firstpass_image, dtype=np.float32) / 255.0
                image = np.moveaxis(image, 2, 0)
                image = torch.from_numpy(np.expand_dims(image, axis=0))
                image = image.to(shared.device, dtype=torch.float32)

                samples = sd_samplers_common.images_tensor_to_samples(image, sd_samplers_common.approximation_indexes.get(self.process_opts["sd_vae_encode_method"]), self.sd_model)
                decoded_samples = None
                devices.torch_gc()

        else:
            # here we generate an image normally
            x = self.rng.next()

            self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
            sd_models.apply_token_merging(self.sd_model, self.get_token_merging_ratio())

            if self.scripts is not None:
                self.scripts.process_before_every_sampling(self, x=x, noise=x, c=conditioning, uc=unconditional_conditioning)

            if self.modified_noise is not None:
                x = self.modified_noise
                self.modified_noise = None

            samples = self.sampler.sample(self, x, conditioning, unconditional_conditioning, image_conditioning=self.txt2img_image_conditioning(x))
            del x

            if not self.enable_hr:
                return samples

            devices.torch_gc()

            if self.latent_scale_mode is None:
                decoded_samples = torch.stack(decode_latent_batch(samples, target_device=devices.cpu)).to(dtype=torch.float32)
            else:
                decoded_samples = None

        # load HiRes model and modules
        fp_checkpoint = self.process_opts["sd_model_checkpoint"]
        fp_additional_modules = self.process_opts["forge_additional_modules"]

        reload = False
        if self.hr_additional_modules is not None and "Use same choices" not in self.hr_additional_modules:
            modules_changed = main_entry.modules_change(self.hr_additional_modules, save=False, refresh=False)
        else:
            modules_changed = main_entry.modules_change(fp_additional_modules, save=False, refresh=False)
        if modules_changed:
            reload = True

        if self.hr_checkpoint_name and self.hr_checkpoint_name != "Use same checkpoint":
            checkpoint_changed = main_entry.checkpoint_change(self.hr_checkpoint_name, save=False, refresh=False)
            if checkpoint_changed:
                self.firstpass_use_distilled_cfg_scale = self.sd_model.use_distilled_cfg_scale
                reload = True

        if reload:
            try:
                main_entry.refresh_model_loading_parameters()
                manage_model(self)
            finally:
                main_entry.modules_change(fp_additional_modules, save=False, refresh=False)
                main_entry.checkpoint_change(fp_checkpoint, save=False, refresh=False)
                main_entry.refresh_model_loading_parameters()

        if self.sd_model.use_distilled_cfg_scale:
            self.extra_generation_params["HiRes Distilled CFG scale"] = self.hr_distilled_cfg

        return self.sample_hr_pass(samples, decoded_samples, seeds, subseeds, subseed_strength, prompts)


    def sample_hr_pass(self, samples, decoded_samples, seeds, subseeds, subseed_strength, prompts):
        if shared.state.interrupted:
            return samples

        self.is_hr_pass = True
        target_width = self.hr_upscale_to_x
        target_height = self.hr_upscale_to_y

        # may still need to fix width and height - using quick button when main model is changed
        factor = 8 if sd_models.model_data.sd_model.is_webui_legacy_model() else 16
        target_width  = factor * ((target_width  + (factor // 2)) // factor)
        target_height = factor * ((target_height + (factor // 2)) // factor)

        def save_intermediate(image, index):
            """saves image before applying HiRes fix, if enabled in options; takes as an argument either an image or batch with latent space images"""

            if not self.save_samples() or not opts.save_images_before_highres_fix:
                return

            if not isinstance(image, Image.Image):
                image = sd_samplers_common.sample_to_image(image, index, approximation=0)

            info = create_infotext(self, self.all_prompts, self.all_seeds, self.all_subseeds, iteration=self.iteration, position_in_batch=index)
            images.save_image(image, self.outpath_samples, "", seeds[index], prompts[index], opts.samples_format, info=info, p=self, suffix="-before-highres-fix")

        hr_sampler_name = self.hr_sampler_name or self.sampler_name

        self.hr_sampler = sd_samplers.create_sampler(hr_sampler_name, self.sd_model)

        if self.latent_scale_mode is not None:
            for i in range(samples.shape[0]):
                save_intermediate(samples, i)

            if self.latent_scale_mode["mode"] == "NNet":
                if (self.sd_model.is_sd1 or self.sd_model.is_sd2 or self.sd_model.is_sdxl) and \
                    not getattr(self.sd_model, "is_mugen", False) and \
                    self.hr_scale in [1.25, 1.5, 2.0, 2.25, 2.5, 3.0, 4.0]:
                    # use City96 NeuralNet latent upscalers: https://github.com/city96/SD-Latent-Upscaler/
                    version = "xl" if self.sd_model.is_sdxl else "v1"
                    latent_scale = 0.13025 if self.sd_model.is_sdxl else 0.18215

                    # alternatively, if using NNet, just get as close as possible to intended output size
                    # but don't limit to exact match

                    while self.hr_scale > 1.0:
                        if self.hr_scale == 1.25:
                            scale = "1.25"
                        elif self.hr_scale in [1.5, 2.25]:
                            scale = "1.5"
                        elif self.hr_scale in [2.0, 2.5, 3.0, 4.0]:
                            scale = "2.0"

                        samples = latent_upscale_nn.upscale(samples / latent_scale, version, scale) * latent_scale
                        self.hr_scale /= float(scale)
                    
                elif (self.sd_model.is_ernie or self.sd_model.is_flux2 or self.sd_model.is_moss or (self.sd_model.is_sdxl and getattr(self.sd_model, "is_mugen", False))) and \
                    self.hr_scale in [2.0, 4.0]:
                    # use TensorForger's flux2 latent upscaler: https://github.com/tensorforger/comfyui-flow-upscaler
                    if self.hr_scale == 4.0:
                        samples = latent_upscale_nn.upscale_f2(samples)
                    samples = latent_upscale_nn.upscale_f2(samples)

                else: # fall-back to basic
                    self.comment("Unsupported Latent (NNet) upscale factor, used Latent (antialiased) instead. Use [1.25, 1.5, 2.0, 2.25, 2.5, 3.0, 4.0] for SD1/2/XL. Or [2.0, 4.0] for models using Flux.2 VAE.")
                    self.hr_upscaler = "Latent (antialiased)"
                    self.latent_scale_mode = shared.latent_upscale_modes[self.hr_upscaler]
                    self.extra_generation_params["HiRes upscaler"] = self.hr_upscaler

            # note: not elif because potential fall-back above
            if self.latent_scale_mode["mode"] != "NNet":
                samples = torch.nn.functional.interpolate(samples, size=(target_height // opt_f, target_width // opt_f), mode=self.latent_scale_mode["mode"], antialias=self.latent_scale_mode["antialias"])

            # Avoid making the inpainting conditioning unless necessary as
            # this does need some extra compute to decode / encode the image again.
            if getattr(self, "inpainting_mask_weight", self.process_opts["inpainting_mask_weight"]) < 1.0:
                image_conditioning = self.img2img_image_conditioning(sd_samplers_common.decode_first_stage(samples), samples)
            else:
                image_conditioning = self.txt2img_image_conditioning(samples)
        else:
            lowres_samples = torch.clamp((decoded_samples + 1.0) / 2.0, min=0.0, max=1.0)

            batch_images = []
            for i, x_sample in enumerate(lowres_samples):
                x_sample = 255. * np.moveaxis(x_sample.cpu().numpy(), 0, 2)
                x_sample = x_sample.astype(np.uint8)
                image = Image.fromarray(x_sample)

                save_intermediate(image, i)

                image = images.resize_image(0, image, target_width, target_height, upscaler_name=self.hr_upscaler)
                image = np.array(image, dtype=np.float32) / 255.0
                image = np.moveaxis(image, 2, 0)
                batch_images.append(image)

            decoded_samples = torch.from_numpy(np.array(batch_images))
            decoded_samples = decoded_samples.to(shared.device, dtype=torch.float32)

            samples = sd_samplers_common.images_tensor_to_samples(decoded_samples, sd_samplers_common.approximation_indexes.get(self.process_opts["sd_vae_encode_method"]))

            image_conditioning = self.img2img_image_conditioning(decoded_samples, samples)

        shared.state.nextjob()

        if self.truncate_x:
            samples = samples[:, :, :, self.truncate_x//2:samples.shape[3]-(self.truncate_x+1)//2]
        elif self.truncate_y:
            samples = samples[:, :, self.truncate_y//2:samples.shape[2]-(self.truncate_y+1)//2, :]

        self.rng = rng.ImageRNG(samples.shape[1:], self.seeds, subseeds=self.subseeds, subseed_strength=self.subseed_strength, seed_resize_from_h=self.seed_resize_from_h, seed_resize_from_w=self.seed_resize_from_w)
        noise = self.rng.next()

        # GC now before running the next img2img to prevent running out of memory
        devices.torch_gc()

        if not self.disable_extra_networks:
            with devices.autocast():
                extra_networks.activate(self, self.hr_extra_network_data)

        with devices.autocast():
            self.calculate_hr_conds()

        self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
        sd_models.apply_token_merging(self.sd_model, self.get_token_merging_ratio(for_hr=True), hr=True)

        if self.scripts is not None:
            self.scripts.before_hr(self)
            self.scripts.process_before_every_sampling(self, x=samples, noise=noise, c=self.hr_c, uc=self.hr_uc)

        if self.modified_noise is not None:
            noise = self.modified_noise
            self.modified_noise = None

        samples = self.hr_sampler.sample_img2img(self, samples, noise, self.hr_c, self.hr_uc, steps=self.hr_second_pass_steps or self.steps, image_conditioning=image_conditioning)

        self.hr_sampler = None
        devices.torch_gc()

        decoded_samples = decode_latent_batch(samples, target_device=devices.cpu) # have to decode here as high res model can be different

        self.is_hr_pass = False
        return decoded_samples

    def close(self):
        super().close()
        self.hr_c = None
        self.hr_uc = None

    def setup_prompts(self):
        super().setup_prompts()

        if not self.enable_hr:
            return

        if self.hr_prompt == '':
            self.hr_prompt = self.prompt

        if self.hr_negative_prompt == '':
            self.hr_negative_prompt = self.negative_prompt

        if isinstance(self.hr_prompt, list):
            self.all_hr_prompts = self.hr_prompt
        else:
            self.all_hr_prompts = self.batch_size * self.n_iter * [self.hr_prompt]

        if isinstance(self.hr_negative_prompt, list):
            self.all_hr_negative_prompts = self.hr_negative_prompt
        else:
            self.all_hr_negative_prompts = self.batch_size * self.n_iter * [self.hr_negative_prompt]

        self.all_hr_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_hr_prompts]
        self.all_hr_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_hr_negative_prompts]

        self.hr_main_prompt = self.all_hr_prompts[0]
        self.hr_main_negative_prompt = self.all_hr_negative_prompts[0]

    def calculate_hr_conds(self):
        if self.hr_c is not None:
            return

        hr_prompts = prompt_parser.SdConditioning(self.hr_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, distilled_cfg_scale=self.hr_distilled_cfg)
        hr_negative_prompts = prompt_parser.SdConditioning(self.hr_negative_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, is_negative_prompt=True, distilled_cfg_scale=self.hr_distilled_cfg)

        sampler_config = sd_samplers.find_sampler_config(self.hr_sampler_name or self.sampler_name)
        steps = self.hr_second_pass_steps or self.steps
        total_steps = sampler_config.total_steps(steps) if sampler_config else steps

        shared.sd_model.set_shift(self.hr_upscale_to_x*self.hr_upscale_to_y // (opt_f*opt_f))
        shared.sd_model.set_clip_skip(int(self.process_opts["CLIP_stop_at_last_layers"]))

        if self.hr_cfg == 1:
            self.hr_uc = None
        else:
            self.hr_uc = self.get_conds_with_caching(prompt_parser.get_learned_conditioning, hr_negative_prompts, self.firstpass_steps, self.hr_extra_network_data, total_steps, is_negative=True)

        self.hr_c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, hr_prompts, self.firstpass_steps, self.hr_extra_network_data, total_steps)

    def setup_conds(self):
        if self.is_hr_pass:
            # if we are in hr pass right now, the call is being made from the refiner, and we don't need to setup firstpass conds or switch model
            self.hr_c = None
            self.calculate_hr_conds()
            return

        super().setup_conds()

        self.hr_uc = None
        self.hr_c = None

        if self.enable_hr and self.hr_checkpoint_info is None: #? same checkpoint
            if self.process_opts["hires_fix_use_firstpass_conds"]:
                self.calculate_hr_conds()
            else:
                with devices.autocast():
                    extra_networks.activate(self, self.hr_extra_network_data)

                self.calculate_hr_conds()

                with devices.autocast(): ##? why this?
                    extra_networks.activate(self, self.extra_network_data)

    def parse_extra_network_prompts(self):
        res = super().parse_extra_network_prompts()

        if self.enable_hr:
            self.hr_prompts = [comments.strip_comments(prompt) for prompt in self.all_hr_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]]
            self.hr_negative_prompts = [comments.strip_comments(prompt) for prompt in self.all_hr_negative_prompts[self.iteration * self.batch_size:(self.iteration + 1) * self.batch_size]]

            self.hr_prompts, self.hr_extra_network_data = extra_networks.parse_prompts(self.hr_prompts)

        return res


@dataclass(repr=False)
class StableDiffusionProcessingImg2Img(StableDiffusionProcessing):
    init_images: list = None
    resize_mode: int = 0
    denoising_strength: float = 0.75
    image_cfg_scale: float = None
    mask: Any = None
    mask_blur_x: int = 4
    mask_blur_y: int = 4
    mask_blur: int = None
    mask_round: bool = True
    inpainting_fill: int = 0
    inpaint_full_res: bool = True
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: int = 0
    initial_noise_multiplier: float = None
    latent_mask: Image = None
    force_task_id: str = None

    hr_distilled_cfg: float = 3.5       #   needed here for cached_params

    image_mask: Any = field(default=None, init=False)

    nmask: torch.Tensor = field(default=None, init=False)
    image_conditioning: torch.Tensor = field(default=None, init=False)
    init_img_hash: str = field(default=None, init=False)
    mask_for_overlay: Image = field(default=None, init=False)
    init_latent: torch.Tensor = field(default=None, init=False)

    def __post_init__(self):
        super().__post_init__()

        self.image_mask = self.mask
        self.mask = None

    @property
    def mask_blur(self):
        if self.mask_blur_x == self.mask_blur_y:
            return self.mask_blur_x
        return None

    @mask_blur.setter
    def mask_blur(self, value):
        if isinstance(value, int):
            self.mask_blur_x = value
            self.mask_blur_y = value

    def init(self, all_prompts, all_seeds, all_subseeds):
        self.extra_generation_params["Denoising strength"] = self.denoising_strength

        self.image_cfg_scale: float = None

        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)
        crop_region = None

        image_mask = self.image_mask

        if image_mask is not None:
            # image_mask is passed in as RGBA by Gradio to support alpha masks,
            # but we still want to support binary masks.
            image_mask = create_binary_mask(image_mask, round=self.mask_round)

            if self.inpainting_mask_invert:
                image_mask = ImageOps.invert(image_mask)
                self.extra_generation_params["Mask mode"] = "Inpaint not masked"

            if self.mask_blur_x > 0:
                np_mask = np.array(image_mask)
                kernel_size = 2 * int(2.5 * self.mask_blur_x + 0.5) + 1
                np_mask = cv2.GaussianBlur(np_mask, (kernel_size, 1), self.mask_blur_x)
                image_mask = Image.fromarray(np_mask)

            if self.mask_blur_y > 0:
                np_mask = np.array(image_mask)
                kernel_size = 2 * int(2.5 * self.mask_blur_y + 0.5) + 1
                np_mask = cv2.GaussianBlur(np_mask, (1, kernel_size), self.mask_blur_y)
                image_mask = Image.fromarray(np_mask)

            if self.mask_blur_x > 0 or self.mask_blur_y > 0:
                self.extra_generation_params["Mask blur"] = self.mask_blur

            if self.inpaint_full_res:
                self.mask_for_overlay = image_mask
                mask = image_mask.convert('L')
                crop_region = masking.get_crop_region_v2(mask, self.inpaint_full_res_padding)
                if crop_region:
                    crop_region = masking.expand_crop_region(crop_region, self.width, self.height, mask.width, mask.height)
                    x1, y1, x2, y2 = crop_region
                    mask = mask.crop(crop_region)
                    image_mask = images.resize_image(2, mask, self.width, self.height)
                    self.paste_to = (x1, y1, x2-x1, y2-y1)
                    self.extra_generation_params["Inpaint area"] = "Only masked"
                    self.extra_generation_params["Masked area padding"] = self.inpaint_full_res_padding
                else:
                    crop_region = None
                    image_mask = None
                    self.mask_for_overlay = None
                    self.inpaint_full_res = False
                    message = 'Unable to perform "Inpaint Only mask" because mask is blank, switch to img2img mode.'
                    self.comment(message)
                    print(message)
            else:
                image_mask = images.resize_image(self.resize_mode, image_mask, self.width, self.height)
                np_mask = np.array(image_mask, dtype=np.float32)
                np_mask = np.clip(np_mask * 2, 0, 255).astype(np.uint8)
                self.mask_for_overlay = Image.fromarray(np_mask)

            self.overlay_images = []

        latent_mask = self.latent_mask if self.latent_mask is not None else image_mask

        if self.scripts is not None:
            self.scripts.before_process_init_images(self, dict(crop_region=crop_region, image_mask=image_mask))

        add_color_corrections = self.process_opts["img2img_color_correction"] and self.color_corrections is None
        if add_color_corrections:
            self.color_corrections = []
        imgs = []
        for img in self.init_images:
            if self.sd_model.is_qwen21:
                image = img
            elif (self.sd_model.is_cosmos_predict2 or self.sd_model.is_flux2) and self.sd_model.forge_objects.vae.first_stage_model.in_channels == 4:
                image = img
            else:
                image = images.flatten(img, opts.img2img_background_color)

            if crop_region is None and self.resize_mode != 3:
                image = images.resize_image(self.resize_mode, image, self.width, self.height)

            if image_mask is not None:
                if self.mask_for_overlay.size != (image.width, image.height):
                    self.mask_for_overlay = images.resize_image(self.resize_mode, self.mask_for_overlay, image.width, image.height)
                image_masked = Image.new('RGBa', (image.width, image.height))
                image_masked.paste(image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(self.mask_for_overlay.convert('L')))

                self.overlay_images.append(image_masked.convert('RGBA'))

            # crop_region is not None if we are doing inpaint full res
            if crop_region is not None:
                image = image.crop(crop_region)
                image = images.resize_image(2, image, self.width, self.height)

            if image_mask is not None:
                if self.inpainting_fill != 1:
                    if self.inpainting_fill == 5:
                        image = shared.process_MAT(image, latent_mask)
                        self.extra_generation_params["Masked content"] = 'MAT'

                    elif self.inpainting_fill == 4:
                        image = shared.process_lama(image, latent_mask)
                        self.extra_generation_params["Masked content"] = 'lama'
                   
                    image = masking.fill(image, latent_mask)

                    if self.inpainting_fill == 0:
                        self.extra_generation_params["Masked content"] = 'fill'

            if add_color_corrections:
                self.color_corrections.append(setup_color_correction(image))

            image = np.array(image, dtype=np.float32) / 255.0
            image = np.moveaxis(image, 2, 0)

            imgs.append(image)

        if len(imgs) == 1:
            batch_images = np.expand_dims(imgs[0], axis=0).repeat(self.batch_size, axis=0)
            if self.overlay_images is not None:
                self.overlay_images = self.overlay_images * self.batch_size

            if self.color_corrections is not None and len(self.color_corrections) == 1:
                self.color_corrections = self.color_corrections * self.batch_size

        elif len(imgs) <= self.batch_size:
            self.batch_size = len(imgs)
            batch_images = np.array(imgs)
        else:
            raise RuntimeError(f"bad number of images passed: {len(imgs)}; expecting {self.batch_size} or less")

        image = torch.from_numpy(batch_images)
        image = image.to(shared.device, dtype=torch.float32)

        if self.process_opts["sd_vae_encode_method"] != "Full":
            self.extra_generation_params['VAE Encoder'] = self.process_opts["sd_vae_encode_method"]

        self.init_latent = sd_samplers_common.images_tensor_to_samples(image, sd_samplers_common.approximation_indexes.get(self.process_opts["sd_vae_encode_method"]), self.sd_model)
        devices.torch_gc()

        if self.resize_mode == 3:
            self.init_latent = torch.nn.functional.interpolate(self.init_latent, size=(self.height // opt_f, self.width // opt_f), mode="bilinear")

        if image_mask is not None:
            init_mask = latent_mask
            latmask = init_mask.convert('RGB').resize((self.init_latent.shape[3], self.init_latent.shape[2]))
            latmask = np.moveaxis(np.array(latmask, dtype=np.float32), 2, 0) / 255
            latmask = latmask[0]
            if self.mask_round:
                latmask = np.around(latmask)
            latmask = np.tile(latmask[None], (self.init_latent.shape[1], 1, 1))

            self.mask = torch.asarray(1.0 - latmask).to(shared.device).type(devices.dtype)
            self.nmask = torch.asarray(latmask).to(shared.device).type(devices.dtype)

            # this needs to be fixed to be done in sample() using actual seeds for batches
            if self.inpainting_fill == 2:
                self.init_latent = self.init_latent * self.mask + create_random_tensors(self.init_latent.shape[1:], all_seeds[0:self.init_latent.shape[0]]) * self.nmask
                self.extra_generation_params["Masked content"] = 'latent noise'

            elif self.inpainting_fill == 3:
                self.init_latent = self.init_latent * self.mask
                self.extra_generation_params["Masked content"] = 'latent nothing'

        self.image_conditioning = self.img2img_image_conditioning(image * 2 - 1, self.init_latent, image_mask, self.mask_round)

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        x = self.rng.next()

        self.initial_noise_multiplier = self.process_opts["initial_noise_multiplier"] if self.initial_noise_multiplier is None else self.initial_noise_multiplier

        if self.initial_noise_multiplier != 1.0:
            self.extra_generation_params["Noise multiplier"] = self.initial_noise_multiplier
            x *= self.initial_noise_multiplier

        self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
        sd_models.apply_token_merging(self.sd_model, self.get_token_merging_ratio())

        if self.scripts is not None:
            self.scripts.process_before_every_sampling(self,
                                                       x=self.init_latent,
                                                       noise=x,
                                                       c=conditioning,
                                                       uc=unconditional_conditioning)

        if self.modified_noise is not None:
            x = self.modified_noise
            self.modified_noise = None

        samples = self.sampler.sample_img2img(self, self.init_latent, x, conditioning, unconditional_conditioning, image_conditioning=self.image_conditioning)

        if self.mask is not None:
            blended_samples = samples * self.nmask + self.init_latent * self.mask

            if self.scripts is not None:
                mba = scripts.MaskBlendArgs(samples, self.nmask, self.init_latent, self.mask, blended_samples)
                self.scripts.on_mask_blend(self, mba)
                blended_samples = mba.blended_latent

            samples = blended_samples

        del x
        devices.torch_gc()

        return samples

    def get_token_merging_ratio(self, for_hr=False):
        return ("token_merging_ratio" in self.override_settings and self.process_opts["token_merging_ratio"]) or self.process_opts["token_merging_ratio_img2img"] or self.process_opts["token_merging_ratio"]
