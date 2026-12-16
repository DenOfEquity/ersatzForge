import torch
import uuid

from backend import memory_management, attention
from backend.modules.k_prediction import k_prediction_from_diffusers_scheduler

class KModel(torch.nn.Module):
    def __init__(self, model, diffusers_scheduler, k_predictor=None, config=None):
        super().__init__()

        self.config = config

        self.storage_dtype = model.storage_dtype
        self.computation_dtype = model.computation_dtype

        print(f'K-Model Created: {dict(storage_dtype=self.storage_dtype, computation_dtype=self.computation_dtype)}')

        self.diffusion_model = model.eval()

        if k_predictor is None:
            self.predictor = k_prediction_from_diffusers_scheduler(diffusers_scheduler)
        else:
            self.predictor = k_predictor

        self.uuid = 'uuid_' + uuid.uuid4().hex

    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        sigma = t
        xc = self.predictor.calculate_input(sigma, x)
        if c_concat is not None:
            xc = torch.cat([xc] + [c_concat], dim=1)

        context = c_crossattn
        dtype = self.computation_dtype

        xc = xc.to(dtype)
        t = self.predictor.timestep(t).to(torch.float32)
        context = context.to(dtype)
        extra_conds = {}
        for o in kwargs:
            extra = kwargs[o]
            if hasattr(extra, "dtype"):
                if extra.dtype != torch.int and extra.dtype != torch.long:
                    extra = extra.to(dtype)
            extra_conds[o] = extra

        model_output = self.diffusion_model(xc, t, context=context, control=control, transformer_options=transformer_options, **extra_conds).to(torch.float32)
        return self.predictor.calculate_denoised(sigma, model_output, x)

    def memory_required(self, input_shape):
        dtype_size = memory_management.dtype_size(self.computation_dtype)
        if attention.get_attn_precision() == torch.float32:
            dtype_size = 4

        # memory requirements for different image sizes needs more than a linear scaling factor
        # also cond size is relevant, tested with 300+ token prompts
        match (self.diffusion_model.__class__.__name__):
            case "IntegratedChromaDCTTransformer2DModel": # untested
                scaler = (2.55 / 3.0) / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.75)
            case "IntegratedChromaTransformer2DModel":
                scaler = 2.55 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.75)
            case "Lumina2DiT":
                scaler = 1.95 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.4)
            case "IntegratedFlux2Transformer2DModel":
                scaler = 1.45
            case "IntegratedFluxTransformer2DModel":
                scaler = 2.3 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.75)
            case "ERNIEImageModel":
                scaler = 1.0 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.55)
            case "MiniTrainDIT":
                scaler = 1.6 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.75)
            case "IntegratedUNet2DConditionModel": # under estimates for sd1.5, but that seems a fair tradeoff
                scaler = 5.8 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.6)
                if input_shape[1] == 32: # mugen SDXL
                    scaler /= 4 # retest
            case "SingleStreamDiT": # test with smaller sizes
                scaler = 2.2 / (((input_shape[2] / 128) * (input_shape[3] / 128)) ** 0.75)
            case "QwenImage21Transformer2DModel": # to be calculated
                scaler = 1.75
            case "MossImageDiT":
                scaler = 0.85
            case _:
                scaler = 1.65

        mem_required = scaler * input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3] * dtype_size * 1024

        return mem_required
