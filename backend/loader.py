import os
import torch
import logging
import importlib

import backend.args
import huggingface_guess

from diffusers import DiffusionPipeline
from transformers import modeling_utils

from backend import memory_management
from backend.utils import read_arbitrary_config, load_torch_file, beautiful_print_gguf_state_dict_statics
from backend.state_dict import try_filter_state_dict, load_state_dict, state_dict_prefix_replace
from backend.operations import using_forge_operations
from backend.nn.vae import IntegratedAutoencoderKL, AutoencoderKLFlux2
from backend.nn.vae_wan22 import AutoencoderKLWan22
from backend.nn.vae_qwen21 import AutoencoderQwen21
from backend.nn.clip import IntegratedCLIP
from backend.nn.unet import IntegratedUNet2DConditionModel

from backend.diffusion_engine.sd15 import StableDiffusion
from backend.diffusion_engine.sd20 import StableDiffusion2
from backend.diffusion_engine.sdxl import StableDiffusionXL, StableDiffusionXLRefiner
from backend.diffusion_engine.sd35 import StableDiffusion3
from backend.diffusion_engine.flux import Flux
from backend.diffusion_engine.flux2 import Flux2
from backend.diffusion_engine.chroma import Chroma
from backend.diffusion_engine.chromaDCT import ChromaDCT
from backend.diffusion_engine.cosmos import Cosmos
from backend.diffusion_engine.wan import Wan
from backend.diffusion_engine.lumina2 import Lumina2, Zimage
from backend.diffusion_engine.anima import Anima
from backend.diffusion_engine.ernie import ERNIE
from backend.diffusion_engine.krea2 import Krea2
from backend.diffusion_engine.qwen21 import Qwen21
from backend.diffusion_engine.moss import MOSS

import modules_forge.colour_code as cc


possible_models = [StableDiffusion, StableDiffusion2, StableDiffusionXLRefiner, StableDiffusionXL, StableDiffusion3, ChromaDCT, Chroma, Flux2, Flux, Cosmos, Wan, Zimage, Lumina2, Anima, ERNIE, Krea2, Qwen21, MOSS]


logging.getLogger("diffusers").setLevel(logging.ERROR)
dir_path = os.path.dirname(__file__)


def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
    config_path = os.path.join(repo_path, component_name)

    if component_name in ["feature_extractor", "safety_checker"]:
        return None

    if lib_name in ["transformers", "diffusers"]:
        if component_name in ["scheduler"]:
            cls = getattr(importlib.import_module(lib_name), cls_name)
            return cls.from_pretrained(os.path.join(repo_path, component_name))
        if component_name.startswith("tokenizer"):
            cls = getattr(importlib.import_module(lib_name), cls_name)
            comp = cls.from_pretrained(os.path.join(repo_path, component_name))
            comp._eventual_warn_about_too_long_sequence = lambda *args, **kwargs: None
            return comp

        if cls_name == "AutoencoderKL":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing VAE!"

            config = IntegratedAutoencoderKL.load_config(config_path)

            with modeling_utils.no_init_weights():
                with using_forge_operations(device=memory_management.cpu, computation_dtype=memory_management.vae_dtype(), dtype=memory_management.vae_dtype()):
                    model = IntegratedAutoencoderKL.from_config(config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model

        if cls_name == "AutoencoderKLFlux2":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Flux2 VAE!"

            config = AutoencoderKLFlux2.load_config(config_path)

            # check for small model
            config["block_out_channels_decoder"] = [96, 192, 384, 384] if state_dict["decoder.conv_in.bias"].shape[0] == 384 else config["block_out_channels"]

            # check for RGBA vae
            if state_dict["decoder.conv_out.bias"].shape[0] == 4:
                config["in_channels"] = 4
                config["out_channels"] = 4

            # check for MOSSFET extra resnets
            if "decoder.up.3.block.22.conv1.bias" in state_dict: # note converted key names, reversed block order
                config["mossfet_extra_resnets"] = [2, 6, 10, 20]

            with modeling_utils.no_init_weights():
                with using_forge_operations(device=memory_management.cpu, computation_dtype=memory_management.vae_dtype(), dtype=memory_management.vae_dtype()):
                    model = AutoencoderKLFlux2.from_config(config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model

        if cls_name == "AutoencoderKLWan":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Wan2.1 VAE!"

            # check name+shape of key to optionally use Anzhc's 2D (single frame) model - quick test decoding 1024x1536, saved ~2GB peak VRAM
            key2 = "decoder.mid_block.resnets.0.norm1.gamma"
            if key2 in state_dict and state_dict[key2].shape == torch.Size([384, 1, 1]):
                from backend.nn.vae_wan import AutoencoderQwen2D as Wan21VAE
                out_channels = 3
            else:
                from backend.nn.vae_wan import AutoencoderKLWan as Wan21VAE
                out_channels = state_dict["decoder.head.2.bias"].shape[0] # 3 for standard; 12 for spacepxl's x2 upscaling VAE; 4 for RGBA vae

            config = Wan21VAE.load_config(config_path)
            config["out_channels"] = out_channels

            with modeling_utils.no_init_weights():
                with using_forge_operations(device=memory_management.cpu, computation_dtype=memory_management.vae_dtype(), dtype=memory_management.vae_dtype()):
                    model = Wan21VAE.from_config(config)

            load_state_dict(model, state_dict)
            return model

        if cls_name == "AutoencoderKLWan22":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Wan2.2 VAE!"

            config = AutoencoderKLWan22.load_config(config_path)

            with modeling_utils.no_init_weights():
                with using_forge_operations(device=memory_management.cpu, computation_dtype=memory_management.vae_dtype(), dtype=memory_management.vae_dtype()):
                    model = AutoencoderKLWan22.from_config(config)

            load_state_dict(model, state_dict)
            return model

        if cls_name == "AutoencoderQwen21":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Qwen Image 2.1 VAE!"

            config = AutoencoderQwen21.load_config(config_path)

            with modeling_utils.no_init_weights():
                with using_forge_operations(device=memory_management.cpu, computation_dtype=memory_management.vae_dtype(), dtype=memory_management.vae_dtype()):
                    model = AutoencoderQwen21.from_config(config)

            load_state_dict(model, state_dict)
            return model

        def state_dict_info(state_dict_dtype, storage_dtype, model_text=""):
            if state_dict_dtype in ["nf4", "fp4", "gguf"]:
                print(f"{cc.SETTING2}Using detected {model_text} data type: {state_dict_dtype}{cc.RESET}")
                storage_dtype = state_dict_dtype
                if state_dict_dtype == "gguf":
                    beautiful_print_gguf_state_dict_statics(state_dict)
                elif state_dict_dtype in ["nf4", "fp4"]:
                    print("Using pre-quant state dict!")
            else:
                print(f"{cc.SETTING2}Using stored {model_text} data type{cc.RESET}")

            return storage_dtype


        if component_name.startswith("text_encoder") and cls_name in ["CLIPTextModel", "CLIPTextModelWithProjection"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing CLIP text encoder!"

            from transformers import CLIPTextConfig, CLIPTextModel
            config = CLIPTextConfig.from_pretrained(config_path)

            config.max_position_embeddings = state_dict["transformer.text_model.embeddings.position_embedding.weight"].shape[0]

            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, None, "CLIP")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = IntegratedCLIP(CLIPTextModel, config, add_text_projection=True)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = IntegratedCLIP(CLIPTextModel, config, add_text_projection=True)

            load_state_dict(model, state_dict, ignore_errors=[
                "transformer.text_projection.weight",
                "transformer.text_model.embeddings.position_ids",
                "logit_scale",
            ], ignore_end="scaled_fp8", log_name=cls_name)

            return model

        if cls_name == "Gemma2Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Gemma2 text encoder!"

            from backend.nn.llm.llama import Gemma2_2B

            config = read_arbitrary_config(config_path)

            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, None, "Gemma2")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = Gemma2_2B(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = Gemma2_2B(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=[], ignore_end="scaled_fp8")

            return model

        if cls_name == "Mistral3Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Ministral3_3B text encoder!"

            from backend.nn.llm.llama import Ministral3_3B

            config = read_arbitrary_config(config_path)

            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, None, "Ministral")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = Ministral3_3B(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = Ministral3_3B(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=[], ignore_end="scaled_fp8")

            return model

        if cls_name in ["Qwen3Model", "Qwen3VLModel", "Qwen3ForCausalLM"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Qwen3-VL text encoder!" if cls_name == "Qwen3VLModel" else "Missing Qwen3 text encoder!"

            config = read_arbitrary_config(config_path)

            if config["hidden_size"] == 4096:
                if cls_name == "Qwen3VLModel":
                    from backend.nn.llm.llama import Qwen3VL_8B as Qwen3
                else:
                    if guess.huggingface_repo == "black-forest-labs/FLUX.2-klein-9B": # only need layers 0-27 for Klein9B
                        config["layers_hack"] = 28
                    from backend.nn.llm.llama import Qwen3_8B as Qwen3
            elif config["hidden_size"] == 2560:
                if cls_name == "Qwen3VLModel":
                    from backend.nn.llm.llama import Qwen3VL_4B as Qwen3
                else:
                    if guess.huggingface_repo == "black-forest-labs/FLUX.2-klein-4B": # only need layers 0-27 for Klein4B
                        config["layers_hack"] = 28
                    from backend.nn.llm.llama import Qwen3_4B as Qwen3
            else:
                from backend.nn.llm.llama import Qwen3_06B as Qwen3

            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, None, "Qwen3")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = Qwen3(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = Qwen3(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=[], ignore_end="scaled_fp8")

            return model

        if cls_name == "Qwen3_5Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing Qwen3.5 text encoder!"

            config = read_arbitrary_config(config_path)

            from backend.nn.llm.qwen3_5 import Qwen35TextModel

            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, None, "Qwen3.5")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = Qwen35TextModel(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = Qwen35TextModel(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=[], ignore_end="scaled_fp8")

            return model

        if cls_name in ["T5EncoderModel", "UMT5EncoderModel"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "Missing T5 text encoder!" if cls_name == "T5EncoderModel" else "Missing UMT5 text encoder!"

            from backend.nn.t5 import IntegratedT5
            config = read_arbitrary_config(config_path)

            # detect distilled T5 by LifuWang
            match state_dict["transformer.encoder.block.0.layer.0.SelfAttention.k.weight"].shape[0]:
                case 384:   #   small (shape is [384,512])
                    config["d_ff"] = 1024
                    config["d_model"] = 512
                    config["num_heads"] = 6
                    config["num_layers"] = 8
                    config["num_decoder_layers"] = 8
                    # config["dense_act_fn"] = "gelu_new"
                    config["project_in_dim"] = 512
                    config["project_out_dim"] = 4096
                case 768:   #   base
                    config["d_ff"] = 2048
                    config["d_model"] = 768
                    config["num_heads"] = 12
                    config["num_layers"] = 12
                    config["num_decoder_layers"] = 12
                    # config["dense_act_fn"] = "gelu_new"
                    config["project_in_dim"] = 768
                    config["project_out_dim"] = 4096
                case 1024:   #   large
                    config["d_ff"] = 2816
                    config["d_model"] = 1024
                    config["num_heads"] = 16
                    config["num_layers"] = 24
                    config["num_decoder_layers"] = 24
                    # config["dense_act_fn"] = "gelu_new"
                    config["project_in_dim"] = 1024
                    config["project_out_dim"] = 4096
                case 2048:   #   xl
                    config["d_ff"] = 5120
                    config["d_model"] = 2048
                    config["num_heads"] = 32
                    config["num_layers"] = 24
                    config["num_decoder_layers"] = 24
                    # config["dense_act_fn"] = "gelu_new"
                    config["project_in_dim"] = 2048
                    config["project_out_dim"] = 4096
                case _:     # default xxl
                    pass

            storage_dtype = memory_management.text_encoder_dtype()
            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            storage_dtype = state_dict_info(state_dict_dtype, storage_dtype, "T5")
            computation_dtype=memory_management.text_encoder_dtype()

            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = IntegratedT5(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = IntegratedT5(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=["transformer.encoder.embed_tokens.weight", "logit_scale"], ignore_end="scaled_fp8")

            return model

        if cls_name in ["UNet2DConditionModel", "FluxTransformer2DModel", "Flux2Transformer2DModel", "SD3Transformer2DModel", "ChromaTransformer2DModel", "ChromaDCT", "CosmosTransformer3DModel", "WanTransformer3DModel", "Lumina2Transformer2DModel", "ERNIEImageModel", "Krea2Transformer2DModel", "QwenImage21Transformer2DModel", "MOSSImageTransformer"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have model state dict!"

            model_loader = None
            if cls_name == "UNet2DConditionModel":
                model_loader = lambda c: IntegratedUNet2DConditionModel.from_config(c)
            elif cls_name == "FluxTransformer2DModel":
                from backend.nn.flux import IntegratedFluxTransformer2DModel
                model_loader = lambda c: IntegratedFluxTransformer2DModel(**c)
            elif cls_name == "Flux2Transformer2DModel":
                from backend.nn.flux2 import IntegratedFlux2Transformer2DModel
                model_loader = lambda c: IntegratedFlux2Transformer2DModel(**c)
            elif cls_name == "ERNIEImageModel":
                from backend.nn.ernie import ERNIEImageModel
                model_loader = lambda c: ERNIEImageModel(**c)
            elif cls_name == "ChromaDCT":
                from backend.nn.chromaDCT import IntegratedChromaDCTTransformer2DModel
                model_loader = lambda c: IntegratedChromaDCTTransformer2DModel(**c)
            elif cls_name == "ChromaTransformer2DModel":
                from backend.nn.chroma import IntegratedChromaTransformer2DModel
                model_loader = lambda c: IntegratedChromaTransformer2DModel(**c)
            elif cls_name == "SD3Transformer2DModel":
                from backend.nn.mmditx import MMDiTX
                model_loader = lambda c: MMDiTX(**c)
            elif cls_name == "CosmosTransformer3DModel":
                from backend.nn.cosmos_predict2 import MiniTrainDIT
                model_loader = lambda c: MiniTrainDIT(**c)
            elif cls_name == "WanTransformer3DModel":
                from backend.nn.wan import WanModel
                model_loader = lambda c: WanModel(**c)
            elif cls_name == "Krea2Transformer2DModel":
                from backend.nn.krea2 import SingleStreamDiT
                ctrl_patched = "first_ctrl.weight" in state_dict
                model_loader = lambda c: SingleStreamDiT(**c, ctrl_patched=ctrl_patched)
            elif cls_name == "QwenImage21Transformer2DModel":
                from backend.nn.qwen21 import QwenImage21Transformer2DModel
                model_loader = lambda c: QwenImage21Transformer2DModel(**c)
            elif cls_name == "MOSSImageTransformer":
                from backend.nn.moss import MossImageDiT
                model_loader = lambda c: MossImageDiT(**c)
            elif cls_name == "Lumina2Transformer2DModel":
                from backend.nn.lumina2 import Lumina2DiT
                
                # convert diffusers
                if "noise_refiner.0.attention.norm_k.weight" in state_dict:
                    MAP_BASIC = [
                        ("final_layer.linear.weight", "all_final_layer.2-1.linear.weight"),
                        ("final_layer.linear.bias", "all_final_layer.2-1.linear.bias"),
                        ("final_layer.adaLN_modulation.1.weight", "all_final_layer.2-1.adaLN_modulation.1.weight"),
                        ("final_layer.adaLN_modulation.1.bias", "all_final_layer.2-1.adaLN_modulation.1.bias"),
                        ("x_embedder.weight", "all_x_embedder.2-1.weight"),
                        ("x_embedder.bias", "all_x_embedder.2-1.bias"),
                    ]

                    for c, diffusers in MAP_BASIC:
                        state_dict[c] = state_dict.pop(diffusers)

                    for y in ["context_refiner.0", "context_refiner.1", "noise_refiner.0", "noise_refiner.1"]:
                        state_dict[f"{y}.attention.k_norm.weight"] = state_dict.pop(f"{y}.attention.norm_k.weight")
                        state_dict[f"{y}.attention.q_norm.weight"] = state_dict.pop(f"{y}.attention.norm_q.weight")
                        state_dict[f"{y}.attention.out.weight"]    = state_dict.pop(f"{y}.attention.to_out.0.weight")

                        q = state_dict.pop(f"{y}.attention.to_q.weight")
                        k = state_dict.pop(f"{y}.attention.to_k.weight")
                        v = state_dict.pop(f"{y}.attention.to_v.weight")
                        state_dict[f"{y}.attention.qkv.weight"] = torch.cat((q, k, v), dim=0)

                    for y in range(30):
                        state_dict[f"layers.{y}.attention.k_norm.weight"] = state_dict.pop(f"layers.{y}.attention.norm_k.weight")
                        state_dict[f"layers.{y}.attention.q_norm.weight"] = state_dict.pop(f"layers.{y}.attention.norm_q.weight")
                        state_dict[f"layers.{y}.attention.out.weight"]    = state_dict.pop(f"layers.{y}.attention.to_out.0.weight")

                        q = state_dict.pop(f"layers.{y}.attention.to_q.weight")
                        k = state_dict.pop(f"layers.{y}.attention.to_k.weight")
                        v = state_dict.pop(f"layers.{y}.attention.to_v.weight")
                        state_dict[f"layers.{y}.attention.qkv.weight"] = torch.cat((q, k, v), dim=0)

                
                # detect broken control fun 2.0, via Comfy
                broken = False
                ref_weight = state_dict.get("control_noise_refiner.0.after_proj.weight", None)
                if ref_weight is not None and torch.count_nonzero(ref_weight.cuda()) == 0:
                    broken = True

                model_loader = lambda c: Lumina2DiT(**c, num_keys=len(state_dict), Z_image_control_2_0_broken=broken)

            unet_config = guess.unet_config.copy()
            state_dict_parameters = memory_management.state_dict_parameters(state_dict)
            state_dict_size = memory_management.state_dict_size(state_dict)
            state_dict_dtype = memory_management.state_dict_dtype(state_dict)

            unet_storage_dtype_overwrite = backend.args.dynamic_args.get("forge_unet_storage_dtype")
            if unet_storage_dtype_overwrite is not None:
                storage_dtype = unet_storage_dtype_overwrite
            else:
                storage_dtype = memory_management.unet_dtype(supported_dtypes=guess.supported_inference_dtypes)
                storage_dtype = state_dict_info(state_dict_dtype, storage_dtype, "UNet" if cls_name == "UNet2DConditionModel" else "Transformer")

            load_device = memory_management.get_torch_device()
            computation_dtype = memory_management.get_computation_dtype(load_device, parameters=state_dict_parameters, supported_dtypes=guess.supported_inference_dtypes)
            offload_device = memory_management.unet_offload_device()

            initial_device = memory_management.unet_initial_load_device(model_size=state_dict_size)
            if storage_dtype in ["nf4", "fp4", "gguf"]:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=initial_device, computation_dtype=computation_dtype, dtype=None, bnb_dtype=storage_dtype):
                        model = model_loader(unet_config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=initial_device, computation_dtype=computation_dtype, dtype=storage_dtype):
                        model = model_loader(unet_config)

            load_state_dict(model, state_dict, ignore_errors=["scaled_fp8"], ignore_end="_extra_state")

            if hasattr(model, "_internal_dict"):
                model._internal_dict = unet_config
            else:
                model.config = unet_config

            model.storage_dtype = storage_dtype
            model.computation_dtype = computation_dtype
            model.load_device = load_device
            model.initial_device = initial_device
            model.offload_device = offload_device

            return model

    print(f"{cc.WARNING}Skipped: {component_name} = {lib_name}.{cls_name}{cc.RESET}")
    return None


def replace_state_dict(sd, asd, guess):
    vae_key_prefix = guess.vae_key_prefix[0]
    text_encoder_key_prefix = guess.text_encoder_key_prefix[0]

    if "enc.blk.0.attn_k.weight" in asd:
        wierd_t5_format_from_city96 = {
            "enc.": "encoder.",
            ".blk.": ".block.",
            "token_embd": "shared",
            "output_norm": "final_layer_norm",
            "attn_q": "layer.0.SelfAttention.q",
            "attn_k": "layer.0.SelfAttention.k",
            "attn_v": "layer.0.SelfAttention.v",
            "attn_o": "layer.0.SelfAttention.o",
            "attn_norm": "layer.0.layer_norm",
            "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
            "ffn_up": "layer.1.DenseReluDense.wi_1",
            "ffn_down": "layer.1.DenseReluDense.wo",
            "ffn_gate": "layer.1.DenseReluDense.wi_0",
            "ffn_norm": "layer.1.layer_norm",
        }
        wierd_t5_pre_quant_keys_from_city96 = ["shared.weight"]
        asd_new = {}
        for k, v in asd.items():
            for s, d in wierd_t5_format_from_city96.items():
                k = k.replace(s, d)
            asd_new[k] = v
        for k in wierd_t5_pre_quant_keys_from_city96:
            asd_new[k] = asd_new[k].dequantize_as_pytorch_parameter()
        asd.clear()
        asd = asd_new

    if "blk.0.attn_norm.weight" in asd:
        gguf_llm_format = {  # city96
            "blk.":                "model.layers.",
            "attn_norm":           "input_layernorm",
            "attn_q_norm.":        "self_attn.q_norm.",
            "attn_k_norm.":        "self_attn.k_norm.",
            "attn_v_norm.":        "self_attn.v_norm.",
            "attn_qkv":            "linear_attn.in_proj_qkv",
            "attn_q.":             "self_attn.q_proj.",
            "attn_k.":             "self_attn.k_proj.",
            "attn_v.":             "self_attn.v_proj.",
            "attn_output":         "self_attn.o_proj",
            "ffn_up":              "mlp.up_proj",
            "ffn_down":            "mlp.down_proj",
            "ffn_gate":            "mlp.gate_proj",
            "ffn_norm":            "post_attention_layernorm",
            "post_attention_norm": "post_attention_layernorm",

            "attn_gate":           "linear_attn.in_proj_z",
            "ssm_dt.bias":         "linear_attn.dt_bias",
            "ssm_alpha":           "linear_attn.in_proj_a",
            "ssm_beta":            "linear_attn.in_proj_b",
            "ssm_conv1d":          "linear_attn.conv1d",
            "ssm_norm":            "linear_attn.norm",
            "ssm_out":             "linear_attn.out_proj",
            "ssm_a":               "linear_attn.A_log",
        }

        # llama.cpp GGUF for qwen3.5 includes several mods/pre-calcs which need undone, one of which is the easy-to-detect conv1d.squeeze(1)
        # (including extra check for qwen3.5 9b as that's the only size variant used)
        is_llama_qwen35 = ("blk.0.ssm_conv1d.weight" in asd and asd["blk.0.ssm_conv1d.weight"].ndim == 2 and asd["token_embd.weight"].shape[0] == 248320)

        asd_new = {}
        for k, v in asd.items():
            if k == "output.weight":
                continue
            elif k == "token_embd.weight":
                asd_new["model.embed_tokens.weight"] = v
                continue
            elif k == "output_norm.weight":
                if is_llama_qwen35:
                    asd_new["model.norm.weight"] = v - 1.0 # part 1a
                else:
                    asd_new["model.norm.weight"] = v
                continue

            if is_llama_qwen35: # part 1b
                if k.endswith(("attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight")):
                    v = v - 1.0
                elif k.endswith("ssm_conv1d.weight"):
                    v = v.unsqueeze(1)
                elif k.endswith("ssm_a"):
                    v = torch.log(-v)

            for s, d in gguf_llm_format.items():
                k = k.replace(s, d)
            asd_new[k] = v

        if is_llama_qwen35: # part 2 (via https://github.com/city96/ComfyUI-GGUF/pull/490 by billysams21)
            # V heads were reordered from grouped (by K head) to tiled order, undo it
            num_k_heads = 16
            for key in [k for k in asd_new.keys() if k.endswith("linear_attn.A_log")]:
                prefix = key[:-len("A_log")]
                num_v_heads = asd_new[key].shape[0]
                head_v_dim = asd_new[f"{prefix}norm.weight"].shape[0]
                perm = lambda d: torch.arange(num_v_heads * d).reshape(num_v_heads // num_k_heads, num_k_heads, d).transpose(0, 1).flatten()
                v_perm = perm(head_v_dim)

                # V is the tail of qkv / conv1d and all of z. Rows can be permuted on quantized data directly
                for name in ("in_proj_qkv.weight", "conv1d.weight", "in_proj_z.weight"):
                    t = asd_new[f"{prefix}{name}"]
                    offset = t.shape[0] - v_perm.shape[0]
                    t.data = t.data[torch.cat([torch.arange(offset), offset + v_perm])]
                for name in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
                    t = asd_new[f"{prefix}{name}"]
                    t.data = t.data[perm(1)]
                # columns can't be permuted inside quantized blocks
                asd_new[f"{prefix}out_proj.weight"] = asd_new[f"{prefix}out_proj.weight"].dequantize_as_pytorch_parameter()[:, v_perm]

        asd.clear()
        asd = asd_new


    ##  identify model type
    flux_test_key = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
    flux_test_key2 = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.weight"
    sd3_test_key = "model.diffusion_model.final_layer.adaLN_modulation.1.bias"
    legacy_test_key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"
    cosmos_test_key = "net.blocks.0.adaln_modulation_cross_attn.1.weight"
    wan_test_key = "model.diffusion_model.head.modulation"
# could use guess.huggingface_repo


    model_type = "-"
    if legacy_test_key in sd:
        match sd[legacy_test_key].shape[1]:
            case 768:
                model_type = "sd1"
            case 1024:
                model_type = "sd2"
            case 1280:
                model_type = "xlrf"     # sdxl refiner model
            case 2048:
                model_type = "sdxl"
    elif flux_test_key in sd or flux_test_key2 in sd:
        model_type = "flux"
    elif sd3_test_key in sd:
        model_type = "sd3"
    elif cosmos_test_key in sd:
        model_type = "csms"
    elif wan_test_key in sd:
        model_type = "wan"

    ##  prefixes used by various model types for CLIP-L
    prefix_L = {
        "-"   : None,
        "sd1" : "cond_stage_model.transformer.",
        "sd2" : None,
        "xlrf": None,
        "sdxl": "conditioner.embedders.0.transformer.",
        "flux": "text_encoders.clip_l.transformer.",
        "sd3" : "text_encoders.clip_l.transformer.",
        "csms": None,
        "wan":  None,
    }
    ##  prefixes used by various model types for CLIP-G
    prefix_G = {
        "-"   : None,
        "sd1" : None,
        "sd2" : None,
        "xlrf": "conditioner.embedders.0.model.transformer.",
        "sdxl": "conditioner.embedders.1.model.transformer.",
        "flux": None,
        "sd3" : "text_encoders.clip_g.transformer.",
        "csms": None,
        "wan":  None,
    }
    ##  prefixes used by various model types for CLIP-H
    prefix_H = {
        "-"   : None,
        "sd1" : None,
        "sd2" : "conditioner.embedders.0.model.",
        "xlrf": None,
        "sdxl": None,
        "flux": None,
        "sd3" : None,
        "csms": None,
        "wan":  None,
    }


    ##  VAE format 0 (extracted from model, could be sd1, sd2, sdxl, sd3).
    if "first_stage_model.decoder.conv_in.weight" in asd:
        channels = asd["first_stage_model.decoder.conv_in.weight"].shape[1]
        if model_type == "sd1" or model_type == "sd2" or model_type == "xlrf" or model_type == "sdxl":
            if channels == 4:
                for k, v in asd.items():
                    sd[k] = v
        elif model_type == "sd3":
            if channels == 16:
                for k, v in asd.items():
                    sd[k] = v

    ##  CLIP-H
    CLIP_H = {     #   key to identify source model             old_prefix
        "cond_stage_model.model.ln_final.weight"            : "cond_stage_model.model.",
#        "text_model.encoder.layers.0.layer_norm1.bias"      : "text_model".    # would need converting
        }
    for CLIP_key in CLIP_H.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1024:
            new_prefix = prefix_H[model_type]
            old_prefix = CLIP_H[CLIP_key]

            if new_prefix is not None:
                for k, v in asd.items():
                    new_k = k.replace(old_prefix, new_prefix)
                    sd[new_k] = v

    ##  CLIP-G
    CLIP_G = {     #   key to identify source model                                                old_prefix
        "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.bias"               : "conditioner.embedders.1.model.transformer.",
        "text_encoders.clip_g.transformer.text_model.encoder.layers.0.layer_norm1.bias" : "text_encoders.clip_g.transformer.",
        "text_model.encoder.layers.0.layer_norm1.bias"                                  : "",
        "transformer.resblocks.0.ln_1.bias"                                             : "transformer.",
    }
    for CLIP_key in CLIP_G.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1280:
            new_prefix = prefix_G[model_type]
            old_prefix = CLIP_G[CLIP_key]

            if new_prefix is not None:
                if "resblocks" not in CLIP_key and model_type != "sd3": # need to convert
                    def convert_transformers(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "{}text_model.embeddings.position_embedding.weight" : "{}positional_embedding",
                            "{}text_model.embeddings.token_embedding.weight"    : "{}token_embedding.weight",
                            "{}text_model.final_layer_norm.weight"              : "{}ln_final.weight",
                            "{}text_model.final_layer_norm.bias"                : "{}ln_final.bias",
                            "text_projection.weight"                            : "{}text_projection",
                        }
                        resblock_to_replace = {
                            "layer_norm1"           : "ln_1",
                            "layer_norm2"           : "ln_2",
                            "mlp.fc1"               : "mlp.c_fc",
                            "mlp.fc2"               : "mlp.c_proj",
                            "self_attn.out_proj"    : "attn.out_proj" ,
                        }

                        for x in keys_to_replace:   #   remove trailing 'transformer.' from new prefix
                            k = x.format(prefix_from)
                            statedict[keys_to_replace[x].format(prefix_to[:-12])] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}resblocks.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.q_proj", y)
                                weightsQ = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.k_proj", y)
                                weightsK = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.v_proj", y)
                                weightsV = statedict.pop(k_from)

                                k_to = "{}resblocks.{}.attn.in_proj_{}".format(prefix_to, resblock, y)

                                statedict[k_to] = torch.cat((weightsQ, weightsK, weightsV))
                        return statedict

                    asd = convert_transformers(asd, old_prefix, new_prefix, 32)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    keys_to_replace = {
                        "positional_embedding"   : "text_model.embeddings.position_embedding.weight",
                        "token_embedding.weight" : "text_model.embeddings.token_embedding.weight",
                        "ln_final.weight"        : "text_model.final_layer_norm.weight",
                        "ln_final.bias"          : "text_model.final_layer_norm.bias",
                        "text_projection"        : "text_projection.weight",
                    }
                    for k, v in asd.items():
                        if k.startswith(old_prefix):
                            new_k = new_prefix + k[len(old_prefix):]
                            sd[new_k] = v
                        elif k in keys_to_replace:
                            new_k = new_prefix + keys_to_replace[k]
                            sd[new_k] = v

    ##  CLIP-L
    CLIP_L = {     #   key to identify source model                                                    old_prefix
        "cond_stage_model.transformer.text_model.encoder.layers.0.layer_norm1.bias"         : "cond_stage_model.transformer.",
        "conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.bias"  : "conditioner.embedders.0.transformer.",
        "text_encoders.clip_l.transformer.text_model.encoder.layers.0.layer_norm1.bias"     : "text_encoders.clip_l.transformer.",
        "text_model.encoder.layers.0.layer_norm1.bias"                                      : "",
        "transformer.resblocks.0.ln_1.bias"                                                 : "transformer.",
    }

    for CLIP_key in CLIP_L.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 768:
            new_prefix = prefix_L[model_type]
            old_prefix = CLIP_L[CLIP_key]

            if "text_projection" in asd:
                asd["text_projection.weight"] = asd.pop("text_projection")

            if new_prefix is not None:
                if "resblocks" in CLIP_key: # need to convert
                    def transformers_convert(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "positional_embedding"      : "{}text_model.embeddings.position_embedding.weight",
                            "token_embedding.weight"    : "{}text_model.embeddings.token_embedding.weight",
                            "ln_final.weight"           : "{}text_model.final_layer_norm.weight",
                            "ln_final.bias"             : "{}text_model.final_layer_norm.bias",
                            # "text_projection"           : "text_projection.weight",
                        }
                        resblock_to_replace = {
                            "ln_1"          : "layer_norm1",
                            "ln_2"          : "layer_norm2",
                            "mlp.c_fc"      : "mlp.fc1",
                            "mlp.c_proj"    : "mlp.fc2",
                            "attn.out_proj" : "self_attn.out_proj",
                        }

                        for k in keys_to_replace:
                            statedict[keys_to_replace[k].format(prefix_to)] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}resblocks.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, y)
                                weights = statedict.pop(k_from)
                                shape_from = weights.shape[0] // 3
                                for x in range(3):
                                    p = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, p[x], y)
                                    statedict[k_to] = weights[shape_from*x:shape_from*(x + 1)]
                        return statedict

                    asd = transformers_convert(asd, old_prefix, new_prefix, 12)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    keys_to_replace = {
                        "positional_embedding"   : "text_model.embeddings.position_embedding.weight",
                        "token_embedding.weight" : "text_model.embeddings.token_embedding.weight",
                        "ln_final.weight"        : "text_model.final_layer_norm.weight",
                        "ln_final.bias"          : "text_model.final_layer_norm.bias",
                        # "text_projection"        : "text_projection.weight",
                    }
                    for k, v in asd.items():
                        if k.startswith(old_prefix):
                            new_k = new_prefix + k[len(old_prefix):]
                            sd[new_k] = v
                        elif k in keys_to_replace:
                            new_k = new_prefix + keys_to_replace[k]
                            sd[new_k] = v

    # T5
    if model_type in ["flux", "sd3", "csms", "wan"]:
        if "encoder.block.0.layer.0.SelfAttention.k.weight" in asd:
            t5key = "umt5xxl" if asd["shared.weight"].shape[0] == 256384 else "t5xxl"
            keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}{t5key}.")]
            for k in keys_to_delete:
                del sd[k]
            for k, v in asd.items():
                if k == "spiece_model":
                    continue
                sd[f"{text_encoder_key_prefix}{t5key}.transformer.{k}"] = v

        if "encoder.encoder.block.0.layer.0.SelfAttention.k.weight" in asd:
            t5key = "umt5xxl" if asd["shared.weight"].shape[0] == 256384 else "t5xxl"
            keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}{t5key}.")]
            for k in keys_to_delete:
                del sd[k]
            for k, v in asd.items():
                if k == "spiece_model":
                    continue
                sd[f"{text_encoder_key_prefix}{t5key}.transformer.{k.replace('encoder.', '', 1)}"] = v


    #   flux 2
    if "decoder.post_quant_conv.weight" in asd:
        asd = state_dict_prefix_replace(asd, {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."})
    #   diffusers convert
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in asd:
        from huggingface_guess.diffusers_convert import convert_vae_state_dict

        asd = convert_vae_state_dict(asd)


    if "decoder.conv_in.weight" in asd:
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v
    if "decoder.middle.0.residual.0.gamma" in asd: #flux vae, sd3, wan vae - TODO: add model check?
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v

    if "decoder.conv1.bias" in asd and model_type in ["csms", "wan"]:    # Wan VAE, used by Cosmos predict2
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v

    if "model.layers.0.post_feedforward_layernorm.weight" in asd:   #Gemma2 2B (lumina2)
        assert "model.layers.0.self_attn.q_norm.weight" not in asd
        for k, v in asd.items():
            if k == "spiece_model":
                continue
            sd[f"{text_encoder_key_prefix}gemma2_2b.{k}"] = v

    if "model.layers.0.linear_attn.in_proj_qkv.weight" in asd: # Qwen3.5 (MOSS)
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen35_9b.{k}"] = v
    elif "model.language_model.layers.0.linear_attn.in_proj_qkv.weight" in asd: # Qwen3.5 (MOSS)
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen35_9b.model.{k[21:]}"] = v

    elif "model.layers.0.input_layernorm.weight" in asd:   #Qwen3 8B[VL] (Klein9B) [QwenImage2.1], 4B[VL] (Z Image, Klein4B) [Krea2], 06B (Anima), ministral3_3b (ERNIE)
        size = asd["model.layers.0.post_attention_layernorm.weight"].shape[0]
        if size == 4096:
            size_str = "qwen3_8b"
        elif size == 3072:
            size_str = "ministral3_3b"
            asd.pop("tekken_model", None)
        elif size == 2560:
            size_str = "qwen3_4b"
        elif size == 1024:
            size_str = "qwen3_06b"
        else:
            size_str = None

        if size_str:
            if "FLUX.2-klein" in guess.huggingface_repo: # only need layers 0-27 for Klein 4B and 9B
                for k in list(asd.keys()):
                    if k.startswith("model.layers."):
                        layer = int(k.split(".")[2])
                        if layer > 27:
                            asd.pop(k)
                    elif k == "model.norm.weight":
                        asd.pop(k)


            for k, v in asd.items():
                if k.startswith("model.visual."):
                    continue
                if k.startswith("vision_tower."):
                    continue
                if k.startswith("multi_modal_projector."):
                    continue
                    
                sd[f"{text_encoder_key_prefix}{size_str}.{k}"] = v


    # ResAdapter (bytedance) unet patch (sd1.5 or sdxl)
    if "down_blocks.0.resnets.0.norm1.bias" in asd:
        if (len(asd) == 88 and model_type == "sd1") or (len(asd) == 68 and model_type == "sdxl"):
            pk = {
                ".norm1.weight": ".in_layers.0.weight",
                ".norm1.bias":   ".in_layers.0.bias",
                ".norm2.weight": ".out_layers.0.weight",
                ".norm2.bias":   ".out_layers.0.bias"
                }

            for k in pk:
                for x in range(4 if model_type == "sd1" else 3):
                    for y in range(2):
                        k_i = "down_blocks."  + str(x)           + ".resnets." + str(y) + k
                        k_o = "input_blocks." + str(3*x + y + 1) + ".0"                 + pk[k]
                        sd["model.diffusion_model." + k_o] = asd.pop(k_i)

                    for y in range(3):
                        k_i = "up_blocks."     + str(x)       + ".resnets." + str(y) + k
                        k_o = "output_blocks." + str(3*x + y) + ".0"                 + pk[k]
                        sd["model.diffusion_model." + k_o] = asd.pop(k_i)

                for x in range(2):
                    k_i = "mid_block.resnets." + str(x)   + k
                    k_o = "middle_block."      + str(2*x) + pk[k]
                    sd["model.diffusion_model." + k_o] = asd.pop(k_i)


# zimage turbo controlnet
    if "control_all_x_embedder.2-1.bias" in asd: #"control_layers.0.adaLN_modulation.0.bias"
        sd["model.diffusion_model.control_x_embedder.bias"] = asd.pop("control_all_x_embedder.2-1.bias")
        sd["model.diffusion_model.control_x_embedder.weight"] = asd.pop("control_all_x_embedder.2-1.weight")

        for y in range(2):
            sd[f"model.diffusion_model.control_noise_refiner.{y}.attention.k_norm.weight"] = asd.pop(f"control_noise_refiner.{y}.attention.norm_k.weight")
            sd[f"model.diffusion_model.control_noise_refiner.{y}.attention.q_norm.weight"] = asd.pop(f"control_noise_refiner.{y}.attention.norm_q.weight")
            sd[f"model.diffusion_model.control_noise_refiner.{y}.attention.out.weight"]    = asd.pop(f"control_noise_refiner.{y}.attention.to_out.0.weight")

            q = asd.pop(f"control_noise_refiner.{y}.attention.to_q.weight")
            k = asd.pop(f"control_noise_refiner.{y}.attention.to_k.weight")
            v = asd.pop(f"control_noise_refiner.{y}.attention.to_v.weight")
            sd[f"model.diffusion_model.control_noise_refiner.{y}.attention.qkv.weight"] = torch.cat((q, k, v), dim=0)

        if "control_layers.14.adaLN_modulation.0.bias" in asd:
            layers = 15
        elif "control_layers.5.adaLN_modulation.0.bias" in asd:
            layers = 6
        else:
            layers = 3

        for y in range(layers):
            sd[f"model.diffusion_model.control_layers.{y}.attention.k_norm.weight"] = asd.pop(f"control_layers.{y}.attention.norm_k.weight")
            sd[f"model.diffusion_model.control_layers.{y}.attention.q_norm.weight"] = asd.pop(f"control_layers.{y}.attention.norm_q.weight")
            sd[f"model.diffusion_model.control_layers.{y}.attention.out.weight"]    = asd.pop(f"control_layers.{y}.attention.to_out.0.weight")

            q = asd.pop(f"control_layers.{y}.attention.to_q.weight")
            k = asd.pop(f"control_layers.{y}.attention.to_k.weight")
            v = asd.pop(f"control_layers.{y}.attention.to_v.weight")
            sd[f"model.diffusion_model.control_layers.{y}.attention.qkv.weight"] = torch.cat((q, k, v), dim=0)

        for k, v in asd.items():
            if k.startswith("control_"):
                sd["model.diffusion_model." + k] = asd[k]


# krea2 depth control lora loaded thru ControlNet as ReferenceControlLoraPatcher
    # if "model.diffusion_model.first.bias" in sd and "model.diffusion_model.first_ctrl.bias" not in sd:
        # sd["model.diffusion_model.first_ctrl.bias"] = torch.zeros(6144, dtype=torch.float32, requires_grad=False)
        # sd["model.diffusion_model.first_ctrl.weight"] = torch.zeros(6144, 128, dtype=torch.float32, requires_grad=False)


# faster to load and less memory, and actually works: modifications in operations.ForgeOperations.Linear to handle .A/.B pairs
    if "Krea2" in guess.huggingface_repo:
        if "first.bias" in asd and "blocks.0.attn.gate.A" in asd: # Krea2 (depth) control lora by Tanmay Patil, loaded directly into model
            sd["model.diffusion_model.first_ctrl.bias"]   = asd.pop("first.bias")     # note different name, to allow bypass
            sd["model.diffusion_model.first_ctrl.weight"] = asd.pop("first.weight")

            for k in list(asd.keys()):
                sd["model.diffusion_model." + k] = asd.pop(k)

        elif "diffusion_model.blocks.0.attn.gate.lora_A.weight" in asd: # generic (no alpha) LoRA, but specifically edit w/ reference
            for k in list(asd.keys()):
                # _k = "model." + k.replace(".lora_A.weight", ".A", 1).replace(".lora_B.weight", ".B", 1)
                if k.endswith((".lora_A.weight", ".lora_B.weight")):
                    _k = "model." + k[:-13] + k[-8]
                    sd[_k] = asd.pop(k)

    return sd


def preprocess_state_dict(sd):
    for k in list(sd.keys()):
        if k.endswith(".comfy_quant"):
            sd.pop(k)
        elif k.endswith("._weight_qdata"):
            sd[k[:-13] + "weight"] = sd.pop(k)
        elif k.endswith("._weight_scale"):
            sd[k[:-13] + "weight_scale"] = sd.pop(k)

    if not any(k.startswith(("model.diffusion_model", "net.")) for k in sd.keys()):
        sd = {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    return sd


def split_state_dict(sd, additional_state_dicts: list = None):
    print(f"{cc.LOAD}Loading model:{cc.RESET} {sd}")
    sd = load_torch_file(sd)
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    if isinstance(additional_state_dicts, list):
        for asd in additional_state_dicts:
            print(f"{cc.LOAD}Loading module:{cc.RESET} {asd}")
            asd = load_torch_file(asd)

            for k in list(asd.keys()):
                if k.startswith("model.language_model."):
                    asd[k.replace("model.language_model.", "model.", 1)] = asd.pop(k)
                if k.endswith(".comfy_quant"):
                    asd.pop(k)

            sd = replace_state_dict(sd, asd, guess)
            del asd

    guess.clip_target = guess.clip_target(sd)
    guess.model_type = guess.model_type(sd)
    guess.ztsnr = "ztsnr" in sd

    sd = guess.process_vae_state_dict(sd)

    state_dict = {
        guess.unet_target: try_filter_state_dict(sd, guess.unet_key_prefix),
        guess.vae_target: try_filter_state_dict(sd, guess.vae_key_prefix)
    }

    sd = guess.process_clip_state_dict(sd)

    for k, v in guess.clip_target.items():
        state_dict[v] = try_filter_state_dict(sd, [k + "."])

    state_dict["ignore"] = sd

    if "Anima" in guess.huggingface_repo:
        # move LLMAdapter from transformer to text_encoder
        keys = list(state_dict["transformer"].keys())
        for k in keys:
            if k.startswith("llm_adapter"):
                state_dict["text_encoder"][k] = state_dict["transformer"].pop(k)

    print_dict = {k: len(v) for k, v in state_dict.items()}
    print(f"StateDict Keys: {print_dict}")

    del state_dict["ignore"]

    return state_dict, guess


@torch.inference_mode()
def forge_loader(sd, additional_state_dicts=None):
    try:
        state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts)
    except:
        raise ValueError("Failed to recognize model type!")

    repo_name = estimated_config.huggingface_repo

    local_path = os.path.join(dir_path, "huggingface", repo_name)
    config: dict = DiffusionPipeline.load_config(local_path)
    huggingface_components = {}
    for component_name, v in config.items():
        if isinstance(v, list) and len(v) == 2:
            lib_name, cls_name = v
            component_sd = state_dicts.get(component_name, None)
            component = load_huggingface_component(estimated_config, component_name, lib_name, cls_name, local_path, component_sd)
            if component_sd is not None:
                del state_dicts[component_name]
            if component is not None:
                huggingface_components[component_name] = component

    yaml_config = None
    yaml_config_prediction_type = None

    try:
        import yaml
        from pathlib import Path
        config_filename = os.path.splitext(sd)[0] + ".yaml"
        if Path(config_filename).is_file():
            with open(config_filename, "r") as stream:
                yaml_config = yaml.safe_load(stream)
    except ImportError:
        pass

    # Fix Huggingface prediction type using .yaml config or estimated config detection
    prediction_types = {
        "EPS"         : "epsilon",
        "V_PREDICTION": "v_prediction",
        "EDM"         : "edm",
    }

    has_prediction_type = "scheduler" in huggingface_components and hasattr(huggingface_components["scheduler"], "config") and "prediction_type" in huggingface_components["scheduler"].config

    if yaml_config is not None:
        yaml_config_prediction_type: str = (
                yaml_config.get("model", {}).get("params", {}).get("parameterization", "")
            or  yaml_config.get("model", {}).get("params", {}).get("denoiser_config", {}).get("params", {}).get("scaling_config", {}).get("target", "")
        )
        if yaml_config_prediction_type == "v" or yaml_config_prediction_type.endswith(".VScaling"):
            yaml_config_prediction_type = "v_prediction"
        else:
            # Use estimated prediction config if no suitable prediction type found
            yaml_config_prediction_type = ""

    if has_prediction_type:
        if yaml_config_prediction_type:
            huggingface_components["scheduler"].config.prediction_type = yaml_config_prediction_type
        else:
            huggingface_components["scheduler"].config.prediction_type = prediction_types.get(estimated_config.model_type.name, huggingface_components["scheduler"].config.prediction_type)

    model_filename = sd.lower()
    # SDXL flow models
    backend.args.dynamic_args.update({"SDXL_flow" : False})
    flow_names = backend.args.dynamic_args.get("sdxl_flow_models", "").split(",")
    for name in flow_names:
        n = name.strip().lower()
        if len(n) >= 4 and n in model_filename:
            backend.args.dynamic_args.update({"SDXL_flow" : True})
            break

    for M in possible_models:
        if any(isinstance(estimated_config, x) for x in M.matched_guesses):
            return M(estimated_config=estimated_config, huggingface_components=huggingface_components)

    print(f"{cc.ERROR}Failed to recognize model type!{cc.RESET}")
    return None
