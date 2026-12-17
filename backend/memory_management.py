# Forge2: Cherry-picked some good parts from ComfyUI with some bad parts fixed
# since: much tweaking, adjustmenting, fixing, additioning, reworking - no-one to blame but me at this point

import time
import psutil
import torch
import platform

from enum import Enum
from backend import stream, utils
from backend.args import args, dynamic_args

import modules_forge.colour_code as cc

cpu = torch.device('cpu')


class VRAMState(Enum):
    DISABLED = 0  # No vram present: no need to move models to vram
    NO_VRAM = 1  # Very low vram: enable all the options to save vram
    LOW_VRAM = 2
    NORMAL_VRAM = 3
    HIGH_VRAM = 4
    SHARED = 5  # No dedicated vram: memory shared between CPU and GPU but models still need to be moved between both.
    VERY_LOW_VRAM = 6 # special case set by neverOOM, keeps nn.Linear modules on CPU


class CPUState(Enum):
    GPU = 0
    CPU = 1
    MPS = 2


class Partial(Enum):
    DISABLED = 0
    LOAD = 1
    UNLOAD = 2
    UNLOAD_KEEP_PATCHES = 3


# Determine VRAM State
controlnet_on_cpu = False
tiled_conv2d = 0

vram_state = VRAMState.NORMAL_VRAM
set_vram_to = VRAMState.NORMAL_VRAM
cpu_state = CPUState.GPU

xpu_available = False

if args.pytorch_deterministic:
    print("Using deterministic algorithms for pytorch")
    torch.use_deterministic_algorithms(True, warn_only=True)

directml_enabled = False
if args.directml is not None:
    import torch_directml

    directml_enabled = True
    device_index = args.directml
    if device_index < 0:
        directml_device = torch_directml.device()
    else:
        directml_device = torch_directml.device(device_index)
    print("Using directml with device: {}".format(torch_directml.device_name(device_index)))

try:
    import intel_extension_for_pytorch as ipex

    if torch.xpu.is_available():
        xpu_available = True
except:
    pass

try:
    if torch.backends.mps.is_available():
        cpu_state = CPUState.MPS
        import torch.mps
except:
    pass

if args.always_cpu:
    cpu_state = CPUState.CPU


def is_intel_xpu():
    global cpu_state
    global xpu_available
    if cpu_state == CPUState.GPU:
        if xpu_available:
            return True
    return False


def get_torch_device():
    global directml_enabled
    global cpu_state
    if directml_enabled:
        global directml_device
        return directml_device
    if cpu_state == CPUState.MPS:
        return torch.device("mps")
    if cpu_state == CPUState.CPU:
        return torch.device("cpu")
    else:
        if is_intel_xpu():
            return torch.device("xpu", torch.xpu.current_device())
        else:
            return torch.device(torch.cuda.current_device())


def get_total_memory(dev=None, torch_total_too=False):
    global directml_enabled
    if dev is None:
        dev = get_torch_device()

    if hasattr(dev, 'type') and (dev.type == 'cpu' or dev.type == 'mps'):
        mem_total = psutil.virtual_memory().total
        mem_total_torch = mem_total
    else:
        if directml_enabled:
            mem_total = 1024 * 1024 * 1024  # TODO
            mem_total_torch = mem_total
        elif is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_reserved = stats['reserved_bytes.all.current']
            mem_total_torch = mem_reserved
            mem_total = torch.xpu.get_device_properties(dev).total_memory
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_reserved = stats['reserved_bytes.all.current']
            _, mem_total_cuda = torch.cuda.mem_get_info(dev)
            mem_total_torch = mem_reserved
            mem_total = mem_total_cuda

    if torch_total_too:
        return (mem_total, mem_total_torch)
    else:
        return mem_total


total_vram = get_total_memory(get_torch_device()) / (1024 * 1024)
total_ram = psutil.virtual_memory().total / (1024 * 1024)
print(f"{cc.INFO}Total VRAM {total_vram:0.0f} MB, total RAM {total_ram:0.0f} MB{cc.RESET}")

try:
    print(f"{cc.INFO}pytorch version: {torch.version.__version__}{cc.RESET}")
except:
    pass

try:
    OOM_EXCEPTION = torch.cuda.OutOfMemoryError
except:
    OOM_EXCEPTION = Exception

if directml_enabled:
    OOM_EXCEPTION = Exception

XFORMERS_VERSION = ""
XFORMERS_ENABLED_VAE = True
if args.disable_xformers:
    XFORMERS_IS_AVAILABLE = False
else:
    try:
        import xformers

        XFORMERS_IS_AVAILABLE = True
        try:
            XFORMERS_IS_AVAILABLE = xformers._has_cpp_library
        except:
            pass
        try:
            XFORMERS_VERSION = xformers.version.__version__
            print(f"{cc.INFO}xformers version: {XFORMERS_VERSION}{cc.RESET}")
            if XFORMERS_VERSION.startswith("0.0.18"):
                print(f"{cc.WARNING}WARNING: This version of xformers has a major bug where you will get black images when generating high resolution images.{cc.RESET}")
                XFORMERS_ENABLED_VAE = False
        except:
            pass
    except:
        XFORMERS_IS_AVAILABLE = False


def is_nvidia():
    global cpu_state
    if cpu_state == CPUState.GPU:
        if torch.version.cuda:
            return True
    return False


ENABLE_PYTORCH_ATTENTION = False
if args.attention_pytorch:
    ENABLE_PYTORCH_ATTENTION = True
    XFORMERS_IS_AVAILABLE = False

VAE_DTYPES = [torch.float32]

try:
    if is_nvidia():
        torch_version = torch.version.__version__
        if int(torch_version[0]) >= 2:
            if not ENABLE_PYTORCH_ATTENTION and not args.attention_split and not args.attention_quad:
                ENABLE_PYTORCH_ATTENTION = True
            if torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 8:
                VAE_DTYPES = [torch.bfloat16] + VAE_DTYPES
    if is_intel_xpu():
        if not args.attention_split and not args.attention_quad:
            ENABLE_PYTORCH_ATTENTION = True
except:
    pass

if is_intel_xpu():
    VAE_DTYPES = [torch.bfloat16] + VAE_DTYPES

if args.vae_in_cpu:
    VAE_DTYPES = [torch.float32]

VAE_ALWAYS_TILED = False

if ENABLE_PYTORCH_ATTENTION:
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

if args.always_low_vram:
    set_vram_to = VRAMState.LOW_VRAM
elif args.always_no_vram:
    set_vram_to = VRAMState.NO_VRAM
elif args.always_high_vram or args.always_gpu:
    vram_state = VRAMState.HIGH_VRAM

FORCE_FP32 = False
FORCE_FP16 = False
if args.all_in_fp32:
    print(f"{cc.WARNING}Forcing FP32{cc.RESET}")
    FORCE_FP32 = True

if args.all_in_fp16:
    print(f"{cc.WARNING}Forcing FP16{cc.RESET}")
    FORCE_FP16 = True

if set_vram_to in (VRAMState.LOW_VRAM, VRAMState.NO_VRAM):
    vram_state = set_vram_to

if cpu_state != CPUState.GPU:
    vram_state = VRAMState.DISABLED

if cpu_state == CPUState.MPS:
    vram_state = VRAMState.SHARED

print(f"{cc.SETTING}Set VRAM state to: {vram_state.name}{cc.RESET}")

ALWAYS_VRAM_OFFLOAD = args.always_offload_from_vram

if ALWAYS_VRAM_OFFLOAD:
    print(f"{cc.SETTING}Always offload VRAM{cc.RESET}")

PIN_SHARED_MEMORY = args.pin_shared_memory

if PIN_SHARED_MEMORY:
    print(f"{cc.SETTING}Always pin shared GPU memory{cc.RESET}")


def get_torch_device_name(device):
    if hasattr(device, 'type'):
        if device.type == "cuda":
            try:
                allocator_backend = torch.cuda.get_allocator_backend()
            except:
                allocator_backend = ""
            return "{} {} : {}".format(device, torch.cuda.get_device_name(device), allocator_backend)
        else:
            return "{}".format(device.type)
    elif is_intel_xpu():
        return "{} {}".format(device, torch.xpu.get_device_name(device))
    else:
        return "CUDA {}: {}".format(device, torch.cuda.get_device_name(device))


try:
    torch_device_name = get_torch_device_name(get_torch_device())
    print(f"{cc.SETTING}Device: {torch_device_name}{cc.RESET}")
except:
    torch_device_name = ''
    print(f"{cc.WARNING}Could not pick default device.{cc.RESET}")

if 'rtx' in torch_device_name.lower():
    if not args.cuda_malloc:
        print(f"{cc.INFO}Hint: your device supports --cuda-malloc for potential speed improvements.{cc.RESET}")

# this is loaded to inference device, not loaded from disk
# models unloaded can still be in RAM
current_loaded_models = []


def state_dict_size(sd, exclude_device=None):
    module_mem = 0
    for k in sd:
        t = sd[k]

        if exclude_device is not None:
            if t.device == exclude_device:
                continue

        module_mem += t.nelement() * t.element_size()
    return module_mem


def state_dict_parameters(sd):
    module_mem = 0
    for _k, v in sd.items():
        module_mem += v.nelement()
    return module_mem


def state_dict_dtype(state_dict):
    for k, v in state_dict.items():
        if hasattr(v, "gguf_cls"):
            return "gguf"
        if "bitsandbytes__nf4" in k:
            return "nf4"
        if "bitsandbytes__fp4" in k:
            return "fp4"

    return None


def bake_gguf_model(model):
    if getattr(model, 'storage_dtype', '') != 'gguf':
        return
    if getattr(model, 'gguf_baked', False):
        return

    for p in model.parameters():
        gguf_cls = getattr(p, 'gguf_cls', None)
        if gguf_cls is not None:
            gguf_cls.bake(p)

    soft_empty_cache()

    model.gguf_baked = True
    return model


def module_size(module, exclude_device=None, include_device=None):
    module_mem = 0
    weight_mem = 0
    weight_patterns = ['weight']

    for k, p in module.named_parameters():
        t = p.data

        if exclude_device is not None:
            if t.device == exclude_device:
                continue

        if include_device is not None:
            if t.device != include_device:
                continue

        element_size = t.element_size()

        if getattr(p, 'quant_type', None) in ['fp4', 'nf4']:
            if element_size > 1:
                # not quanted yet
                element_size = 0.55  # a bit more than 0.5 because of quant state parameters
            else:
                # quanted
                element_size = 1.1  # a bit more than 1 because of quant state parameters

        module_mem += t.nelement() * element_size

        if k in weight_patterns:
            weight_mem += t.nelement() * element_size

    return module_mem, weight_mem


def module_move(module, device, recursive=True, excluded_patterns=[]):
    if recursive:
        return module.to(device=device)

    for k, p in module.named_parameters(recurse=False, remove_duplicate=True):
        if k in excluded_patterns:
            continue
        setattr(module, k, utils.tensor2parameter(p.to(device=device)))

    return module


def build_module_profile(model, gpu_memory_available):
    global vram_state

    all_modules = []
    cpu_modules = []
    gpu_modules = []
    gpu_modules_only_extras = []
    mem_counter = 0
    linear_save = 0

    for m in model.modules():
        if hasattr(m, "force_gpu"): # could tag modules with a priority, instead of just force - but seems low value
            # print ("module *suggested* for GPU.")
            if not hasattr(m, "total_mem"):
                m.total_mem, m.weight_mem = module_size(m)
            gpu_modules.append(m)
            mem_counter += m.total_mem
        elif vram_state == VRAMState.VERY_LOW_VRAM and m.__class__.__name__.lower() == 'linear':
            if not hasattr(m, "total_mem"):
                m.total_mem, m.weight_mem = module_size(m)
            linear_save += m.total_mem
            cpu_modules.append(m)
        elif hasattr(m, "parameters_manual_cast"):
            if not hasattr(m, "total_mem"):
                m.total_mem, m.weight_mem = module_size(m)
            all_modules.append(m)
        elif hasattr(m, "weight"):
            if not hasattr(m, "total_mem"):
                m.total_mem, m.weight_mem = module_size(m)
            if mem_counter + m.total_mem < gpu_memory_available:
                gpu_modules.append(m)
                mem_counter += m.total_mem
            else:
                all_modules.append(m)

    for m in sorted(all_modules, key=lambda x: x.total_mem):
        if mem_counter + m.total_mem < gpu_memory_available:
            gpu_modules.append(m)
            all_modules.remove(m)
            mem_counter += m.total_mem

    for m in sorted(all_modules, key=lambda x: (x.total_mem - x.weight_mem)):
        if mem_counter + m.total_mem - m.weight_mem < gpu_memory_available:
            gpu_modules_only_extras.append(m)
            all_modules.remove(m)
            mem_counter += m.total_mem - m.weight_mem

    cpu_modules += all_modules

    if linear_save > 0:
        print(f"{cc.SETTING2}Setting 'Offload nn.Linear modules' has saved {linear_save/(1024*1024):.2f} MB{cc.RESET}")

    return gpu_modules, gpu_modules_only_extras, cpu_modules


class LoadedModel:
    def __init__(self, model):
        self.model = model
        self.model_accelerated = False
        self.device = model.load_device
        self.inclusive_memory = 0
        self.exclusive_memory = 0

    def model_load(self, memory_for_inference=0, keep_loaded=[], partial=Partial.DISABLED):
        global vram_state, controlnet_on_cpu, signal_empty_cache

        torch_dev = self.model.load_device

        self.inclusive_memory, _ = module_size(self.model.model, include_device=self.device)
        self.exclusive_memory, _ = module_size(self.model.model, exclude_device=self.device)

        if is_device_cpu(torch_dev):
            vram_set_state = VRAMState.DISABLED
        else:
            vram_set_state = vram_state

        if partial == Partial.UNLOAD:
            self.model.model_patches_to(self.model.offload_device)            
        elif vram_set_state not in (VRAMState.DISABLED, VRAMState.NO_VRAM, VRAMState.VERY_LOW_VRAM):
            self.model.model_patches_to(self.device)

        try:
            self.real_model = self.model.forge_patch_model(None)
            self.model.current_device = self.model.load_device
        except Exception as e:
            self.model_unload()
            raise e

        bake_gguf_model(self.real_model)
        soft_empty_cache()

        if partial == Partial.DISABLED:
            print(f"{cc.INFO}[Memory Management] {cc.INFO2}[LOAD] {cc.LOAD}{self.model.model.__class__.__name__}{cc.RESET}, ", end="")

        need_cpu_swap = False

        # if 'Autoencoder' in self.model.model.__class__.__name__:
            ## not necessary for any currently supported VAEs
            # if VAE contains layers not supported by ForgeOperations then VAE must be fully on one device
            # free_memory(memory_for_inference, self.device, keep_loaded=keep_loaded)
            # need_cpu_swap = False
        if self.device == torch.device("cpu"):
            gpu_memory_available = 0
            need_cpu_swap = True
        elif vram_set_state == VRAMState.NO_VRAM:
            gpu_memory_available = 0
            need_cpu_swap = True
        elif "ControlNet" in self.model.model.__class__.__name__ and controlnet_on_cpu:
            gpu_memory_available = 0
            need_cpu_swap = True

        elif vram_set_state in [VRAMState.VERY_LOW_VRAM, VRAMState.LOW_VRAM, VRAMState.NORMAL_VRAM]:
            model_require = self.exclusive_memory
            previously_loaded = self.inclusive_memory

            extra_memory = 0
            this_online_lora = dynamic_args['online_lora'] and (len(self.model.lora_patches) > 0)
            if this_online_lora and hasattr(self.model.model, 'diffusion_model'):
                match self.model.model.diffusion_model.__class__.__name__:
                    case "IntegratedFluxTransformer2DModel":
                        extra_memory += (1024 * 1024 * 1024 * 1.125)
                    case "IntegratedChromaTransformer2DModel":
                        extra_memory += (1024 * 1024 * 1024 * 1.125)
                    case _:
                        pass

            if getattr(self.real_model, 'gguf_baked', False):    # reserve a little more for GGUF quants
                extra_memory += (1024 * 1024 * 1024 * 0.5)

            current_free_mem = get_free_memory(torch_dev)
            if partial != Partial.UNLOAD:
                print(f"Free GPU: {current_free_mem / (1024 * 1024):.2f} MB, Model Require: {model_require / (1024 * 1024):.2f} MB, Previously Loaded: {previously_loaded / (1024 * 1024):.2f} MB, Inference Require: {memory_for_inference / (1024 * 1024):.2f} MB, Extra: {extra_memory / (1024 * 1024):.2f} MB, ", end="")
            if vram_set_state == VRAMState.VERY_LOW_VRAM:
                total_required_memory = memory_for_inference + extra_memory
                need_cpu_swap = True
            elif partial == Partial.LOAD:
                total_required_memory = memory_for_inference + extra_memory + self.exclusive_memory
                need_cpu_swap = True
            elif partial in (Partial.UNLOAD, Partial.UNLOAD_KEEP_PATCHES): # already freed
                total_required_memory = 0
                need_cpu_swap = True
            elif self.exclusive_memory == 0 and self.inclusive_memory > 0: # initial model load already loaded to torch device
                total_required_memory = memory_for_inference + extra_memory
                need_cpu_swap = (total_required_memory > current_free_mem)
            else:
                total_required_memory = memory_for_inference + extra_memory + self.exclusive_memory + self.inclusive_memory

            if total_required_memory > 0:
                free_memory(total_required_memory, self.device, keep_loaded=keep_loaded)
            gpu_memory_available = get_free_memory(torch_dev) - memory_for_inference - extra_memory + previously_loaded
            if not need_cpu_swap:
                need_cpu_swap = (gpu_memory_available < model_require + previously_loaded)
        else:
            free_memory(memory_for_inference, self.device, keep_loaded=keep_loaded)


        if not need_cpu_swap:
            self.real_model = self.model.forge_patch_model(self.device)
            if partial != Partial.UNLOAD:
                print(f"Loaded to {str(self.device)}.")
        else:
            gpu_modules, gpu_modules_only_extras, cpu_modules = build_module_profile(self.real_model, gpu_memory_available)
            pin_memory = PIN_SHARED_MEMORY and is_device_cpu(self.model.offload_device)

            mem_counter = 0
            swap_counter = 0

            for m in gpu_modules:
                if hasattr(m, "prev_parameters_manual_cast") and hasattr(m, "parameters_manual_cast"):
                    m.parameters_manual_cast = m.prev_parameters_manual_cast
                    del m.prev_parameters_manual_cast
                m.to(self.device)
                mem_counter += m.total_mem

            for m in cpu_modules:
                if not hasattr(m, "prev_parameters_manual_cast") and hasattr(m, "parameters_manual_cast"):
                    m.prev_parameters_manual_cast = m.parameters_manual_cast
                    m.parameters_manual_cast = True
                m.to(self.model.offload_device)
                if pin_memory:
                    m._apply(lambda x: x.pin_memory())
                swap_counter += m.total_mem

            for m in gpu_modules_only_extras:
                if not hasattr(m, "prev_parameters_manual_cast") and hasattr(m, "parameters_manual_cast"):
                    m.prev_parameters_manual_cast = m.parameters_manual_cast
                    m.parameters_manual_cast = True
                module_move(m, device=self.device, recursive=False, excluded_patterns=['weight'])
                if hasattr(m, 'weight') and m.weight is not None:
                    if pin_memory:
                        m.weight = utils.tensor2parameter(m.weight.to(self.model.offload_device).pin_memory())
                    else:
                        m.weight = utils.tensor2parameter(m.weight.to(self.model.offload_device))
                mem_counter += m.total_mem - m.weight_mem
                swap_counter += m.weight_mem

            swap_flag = 'Shared' if PIN_SHARED_MEMORY else 'CPU'
            method_flag = 'asynchronous' if stream.should_use_stream() else 'blocked'
            if partial != Partial.UNLOAD:
                print(f"{swap_flag} Swap Loaded ({method_flag} method): {swap_counter / (1024 * 1024):.2f} MB, GPU Loaded: {mem_counter / (1024 * 1024):.2f} MB.")

            self.model_accelerated = True

            global signal_empty_cache
            signal_empty_cache = True

        self.model.refresh_loras()

        if is_intel_xpu() and not args.disable_ipex_hijack:
            self.real_model = torch.xpu.optimize(self.real_model.eval(), inplace=True, auto_kernel_selection=True, graph_mode=True)

        return self.real_model

    def model_unload(self, avoid_model_moving=False):
        if self.model_accelerated:
            for m in self.real_model.modules():
                if hasattr(m, "prev_parameters_manual_cast"):
                    m.parameters_manual_cast = m.prev_parameters_manual_cast
                    del m.prev_parameters_manual_cast

            self.model_accelerated = False

        if avoid_model_moving:
            self.model.forge_unpatch_model()
        else:
            self.model.forge_unpatch_model(self.model.offload_device)
            self.model.model_patches_to(self.model.offload_device)

    def __eq__(self, other):
        return self.model is other.model


extra_inference_memory = 0 * 1024 * 1024 * 1024

def unload_model_clones(model):
    to_unload = []
    for i in range(len(current_loaded_models)):
        if model.is_clone(current_loaded_models[i].model):
            to_unload = [i] + to_unload

    for i in to_unload:
        current_loaded_models.pop(i).model_unload(avoid_model_moving=True)

    if len(to_unload) > 0:
        soft_empty_cache()


def free_memory(memory_required, device, keep_loaded=[]):
    free_memory = get_free_memory(device)
    if keep_loaded == []:
        keep_loaded_names = "None"
    else:
        keep_loaded_names = ", ".join([x.model.model.__class__.__name__ for x in keep_loaded])

    unloaded_model = False
    offload_everything = memory_required == 1e30 or ALWAYS_VRAM_OFFLOAD or vram_state == VRAMState.NO_VRAM
    if offload_everything:
        print(f"{cc.INFO2}[Keep loaded: {cc.LOAD}{keep_loaded_names}]{cc.RESET} Trying to free all memory for {device} ... ", end="")
        i = len(current_loaded_models) - 1
        while i >= 0:
            if current_loaded_models[i] not in keep_loaded:
                print(f"{cc.INFO2}[UNLOAD] {cc.LOAD}{current_loaded_models[i].model.model.__class__.__name__}{cc.RESET}, ", end="")
                current_loaded_models.pop(i).model_unload()
                unloaded_model = True
            i -= 1
    elif all(clm in keep_loaded or clm.device != device for clm in current_loaded_models):
        return
    elif free_memory < memory_required:
        print(f"{cc.INFO2}[Keep loaded: {cc.LOAD}{keep_loaded_names}]{cc.RESET} Trying to free {memory_required / (1024 * 1024):.2f} MB for {device} ... ", end="")
        i = len(current_loaded_models) - 1
        while i >= 0 and free_memory < memory_required:
            if current_loaded_models[i] not in keep_loaded and current_loaded_models[i].device == device:
                print(f"{cc.INFO2}[UNLOAD] {cc.LOAD}{current_loaded_models[i].model.model.__class__.__name__}{cc.RESET}, ", end="")
                current_loaded_models.pop(i).model_unload()
                unloaded_model = True
                free_memory = get_free_memory(device)
            i -= 1
    else:
        return

    if unloaded_model:
        soft_empty_cache()
    elif vram_state != VRAMState.HIGH_VRAM:
        mem_free_total, mem_free_torch = get_free_memory(device, torch_free_too=True)
        if mem_free_torch > mem_free_total * 0.25:
            soft_empty_cache()

    print(f"Current free memory is {free_memory / (1024 * 1024):.2f} MB ... Done.")

    return


def load_models_gpu(models, memory_required=0, hard_memory_preservation=0):
    global extra_inference_memory
    execution_start_time = time.perf_counter()

    if memory_required == 0:
        memory_required = 1 * 1024 * 1024 * 1024

    memory_for_inference = memory_required + extra_inference_memory + hard_memory_preservation
    allowed_partial_models = ["KModel", "ControlNet"] # cannot include models with layer types not supported by ForgeOperations

    models_to_load = []
    models_already_loaded = []
    extra_memory = 0
    for x in models:
        loaded_model = LoadedModel(x)
        matched = False

        # check for clones - model patched by SAG/PAG/APG/FreeU whatever - can use already loaded;
        # LoRA changes - must offload/reload; may be possible to patch/refresh inline but didn't seem to work well
        for i in range(len(current_loaded_models)):
            if x.model.__class__.__name__ != current_loaded_models[i].model.model.__class__.__name__:
                continue

            if x.model.__class__.__name__ in allowed_partial_models:
                if hasattr(x, "model"):
                    x_uuid = getattr(x.model, "uuid", 0)
                if hasattr(current_loaded_models[i].model, "model"):
                    c_uuid = getattr(current_loaded_models[i].model.model, "uuid", 1)
            else:
                x_uuid = 0
                c_uuid = 1

            # clone check fails if model is partially loaded
            if (x.is_clone(current_loaded_models[i].model) or x_uuid == c_uuid) and \
                    x.lora_patches.keys() == current_loaded_models[i].model.lora_patches.keys():
                models_already_loaded.append(current_loaded_models[i])
                matched = True

                this_online_lora = dynamic_args['online_lora'] and (len(x.lora_patches) > 0)
                if this_online_lora and hasattr(loaded_model.model.model, 'diffusion_model'):
                    match loaded_model.model.model.diffusion_model.__class__.__name__:
                        case "IntegratedFluxTransformer2DModel":
                            extra_memory += (1024 * 1024 * 1024 * 1.125)
                        case "IntegratedChromaTransformer2DModel":
                            extra_memory += (1024 * 1024 * 1024 * 1.125)
                        case _:
                            pass

                if getattr(current_loaded_models[i].real_model, 'gguf_baked', False):
                    extra_memory += (1024 * 1024 * 1024 * 0.5)

                break

        if not matched:
            models_to_load.append(loaded_model)

    for load_model in models_to_load:
        unload_model_clones(load_model.model)

    just_unloaded_models = []

    ## potential partial unload : not if trying to load now; only for allowed model types
    # total_memory_needed = 128*1024*1024 + memory_for_inference+extra_memory
    total_memory_needed = memory_for_inference + extra_memory
    for m in models_to_load:
        if m.device != torch.device("cpu"):
            total_memory_needed += module_size(m.model.model)[0]

    i = len(current_loaded_models) - 1
    while i >= 0:
        m = current_loaded_models[i]
        if m.device != torch.device("cpu") and m.model.model.__class__.__name__ in allowed_partial_models:
            available_memory = get_free_memory(m.device)
            inclusive_memory = module_size(m.model.model, include_device=m.device)[0]
            if inclusive_memory > 0 and available_memory < total_memory_needed:
                print(f"{cc.INFO}[Memory Management] {cc.INFO2}[(partial)] {cc.LOAD}{m.model.model.__class__.__name__}{cc.RESET}, ", end="")
                partial_method = Partial.UNLOAD if m not in models_already_loaded else Partial.UNLOAD_KEEP_PATCHES
                m.model_load(total_memory_needed, current_loaded_models, partial=partial_method)
                just_unloaded_models.append(m)
                inclusive_memory = module_size(m.model.model, include_device=m.device)[0]
                if inclusive_memory == 0:
                    print(f"{cc.INFO2}(full unload){cc.RESET}, ", end="")
                    current_loaded_models.pop(i).model_unload()
                soft_empty_cache() # automatic memory management only works if you do it manually
        i -= 1

    ## potential partial load/reload
    if vram_state not in (VRAMState.DISABLED, VRAMState.NO_VRAM, VRAMState.VERY_LOW_VRAM):
        for m in models_already_loaded:
            if m.device != torch.device("cpu") and m.model.model.__class__.__name__ in allowed_partial_models and m not in just_unloaded_models:
                available_memory = get_free_memory(m.device)
                exclusive_memory = module_size(m.model.model, exclude_device=m.device)[0]
                if exclusive_memory > 0 and available_memory > total_memory_needed:
                    print(f"{cc.INFO}[Memory Management] {cc.INFO2}[(partial)] {cc.LOAD}{m.model.model.__class__.__name__}{cc.RESET}, ", end="")
                    m.model_load(memory_for_inference, models_already_loaded, partial=Partial.LOAD)

    ## load new, will fully unload other models if necessary
    for load_model in models_to_load:
        load_model.model_load(memory_for_inference, models_to_load+models_already_loaded)
        current_loaded_models.append(load_model)

    if (moving_time := time.perf_counter() - execution_start_time) > 0.1:
        print(f"Moving model(s) / cleanup has taken {moving_time:.2f} seconds.")

    return


def load_model_gpu(model):
    return load_models_gpu([model])


def dtype_size(dtype):
    dtype_size = 4
    if dtype == torch.float16 or dtype == torch.bfloat16:
        dtype_size = 2
    elif dtype == torch.float32:
        dtype_size = 4
    else:
        dtype_size = dtype.itemsize
    return dtype_size


def unet_offload_device():
    if vram_state == VRAMState.HIGH_VRAM:
        return get_torch_device()
    else:
        return torch.device("cpu")


def unet_initial_load_device(model_size):
    torch_dev = get_torch_device()
    if vram_state == VRAMState.HIGH_VRAM:
        return torch_dev

    cpu_dev = torch.device("cpu")
    if ALWAYS_VRAM_OFFLOAD:
        return cpu_dev

    if vram_state in (VRAMState.DISABLED, VRAMState.SHARED, VRAMState.NO_VRAM, VRAMState.VERY_LOW_VRAM):
        return cpu_dev

    mem_dev = get_free_memory(torch_dev)
    if  model_size < mem_dev:
        return torch_dev
    else:
        return cpu_dev


# this is storage
def unet_dtype(device=None, supported_dtypes=[torch.float16, torch.bfloat16, torch.float32]):
    if args.unet_in_bf16:
        return torch.bfloat16

    if args.unet_in_fp16:
        return torch.float16

    if args.unet_in_fp8_e4m3fn:
        return torch.float8_e4m3fn

    if args.unet_in_fp8_e5m2:
        return torch.float8_e5m2

    return None

def get_computation_dtype(inference_device, parameters=0, supported_dtypes=[torch.float16, torch.bfloat16, torch.float32]):
    for candidate in supported_dtypes:
        if candidate == torch.float16:
            if should_use_fp16(inference_device, model_params=parameters, prioritize_performance=True, manual_cast=False):
                return candidate
        if candidate == torch.bfloat16:
            if should_use_bf16(inference_device, model_params=parameters, prioritize_performance=True, manual_cast=False):
                return candidate

    return torch.float32


def text_encoder_offload_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")

def text_encoder_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")


# this is forced computation_dtype
def text_encoder_dtype(device=None):
    if args.clip_in_fp8_e4m3fn:
        return torch.float8_e4m3fn
    elif args.clip_in_fp8_e5m2:
        return torch.float8_e5m2
    elif args.clip_in_fp16:
        return torch.float16
    elif args.clip_in_fp32:
        return torch.float32

    if is_device_cpu(device):
        return torch.float16

    return torch.float16


def intermediate_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")


# VAE patcher uses these functions for setup, then sets self.device=get_torch_device()
# so VAE *runs on* torch device, but is *loaded on* CPU = more VRAM for decode; no performance cost if VAE is one-pass
# may break with future VAEs if they use custom layers (already fixed wan2.1/2.2, qwen2.1)

def vae_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")

def vae_offload_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")


# this is forced computation dtype
def vae_dtype(device=None, allowed_dtypes=[]):
    global VAE_DTYPES
    if args.vae_in_fp16:
        return torch.float16
    elif args.vae_in_bf16:
        return torch.bfloat16
    elif args.vae_in_fp32:
        return torch.float32

    for d in allowed_dtypes:
        if d == torch.float16 and should_use_fp16(device, prioritize_performance=False):
            return d
        if d in VAE_DTYPES:
            return d

    return VAE_DTYPES[0]


print(f"VAE dtype preferences: {VAE_DTYPES} -> {vae_dtype()}")


def get_autocast_device(dev):
    if hasattr(dev, 'type'):
        return dev.type
    return "cuda"


def supports_dtype(device, dtype):  # TODO
    if dtype == torch.float32:
        return True
    if is_device_cpu(device):
        return False
    if dtype == torch.float16:
        return True
    if dtype == torch.bfloat16:
        return True
    return False


def supports_cast(device, dtype):  # TODO
    if dtype == torch.float32:
        return True
    if dtype == torch.float16:
        return True
    if directml_enabled:  # TODO: test this
        return False
    if dtype == torch.bfloat16:
        return True
    if is_device_mps(device):
        return False
    if dtype == torch.float8_e4m3fn:
        return True
    if dtype == torch.float8_e5m2:
        return True
    return False


def pick_weight_dtype(dtype, fallback_dtype, device=None):
    if dtype is None:
        dtype = fallback_dtype
    elif dtype_size(dtype) > dtype_size(fallback_dtype):
        dtype = fallback_dtype

    if not supports_cast(device, dtype):
        dtype = fallback_dtype

    return dtype


def device_supports_non_blocking(device):
    if is_device_mps(device):
        return False  # pytorch bug? mps doesn't support non blocking
    if is_intel_xpu():
        return False
    if args.pytorch_deterministic:  # TODO: figure out why deterministic breaks non blocking from gpu to cpu (previews)
        return False
    if directml_enabled:
        return False
    return True


def device_should_use_non_blocking(device):
    if not device_supports_non_blocking(device):
        return False
    return False
    # return True #TODO: figure out why this causes memory issues on Nvidia and possibly others


def cast_to_device(tensor, device, dtype, copy=False):
    device_supports_cast = False
    if tensor.dtype == torch.float32 or tensor.dtype == torch.float16:
        device_supports_cast = True
    elif tensor.dtype == torch.bfloat16:
        if hasattr(device, 'type') and device.type.startswith("cuda"):
            device_supports_cast = True
        elif is_intel_xpu():
            device_supports_cast = True

    non_blocking = device_should_use_non_blocking(device)

    if device_supports_cast:
        if copy:
            if tensor.device == device:
                return tensor.to(dtype, copy=copy, non_blocking=non_blocking)
            return tensor.to(device, copy=copy, non_blocking=non_blocking).to(dtype, non_blocking=non_blocking)
        else:
            return tensor.to(device, non_blocking=non_blocking).to(dtype, non_blocking=non_blocking)
    else:
        return tensor.to(device, dtype, copy=copy, non_blocking=non_blocking)


def sage_attention_enabled():
    return args.use_sage_attention


def flash_attention_enabled():
    return args.use_flash_attention


def xformers_enabled():
    global directml_enabled
    global cpu_state
    if cpu_state != CPUState.GPU:
        return False
    if is_intel_xpu():
        return False
    if directml_enabled:
        return False
    return XFORMERS_IS_AVAILABLE


def xformers_enabled_vae():
    enabled = xformers_enabled()
    if not enabled:
        return False

    return XFORMERS_ENABLED_VAE


def pytorch_attention_enabled():
    global ENABLE_PYTORCH_ATTENTION
    return ENABLE_PYTORCH_ATTENTION


def force_upcast_attention_dtype():
    upcast = args.force_upcast_attention
    try:
        if platform.mac_ver()[0] in ['14.5']:  # black image bug on OSX Sonoma 14.5
            upcast = True
    except:
        pass
    if upcast:
        return torch.float32
    else:
        return None


def get_free_memory(dev=None, torch_free_too=False):
    global directml_enabled
    if dev is None:
        dev = get_torch_device()

    if hasattr(dev, 'type') and (dev.type == 'cpu' or dev.type == 'mps'):
        mem_free_total = psutil.virtual_memory().available
        mem_free_torch = mem_free_total
    else:
        if directml_enabled:
            mem_free_total = 1024 * 1024 * 1024
            mem_free_torch = mem_free_total
        elif is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_active = stats['active_bytes.all.current']
            mem_reserved = stats['reserved_bytes.all.current']
            mem_free_torch = mem_reserved - mem_active
            mem_free_xpu = torch.xpu.get_device_properties(dev).total_memory
            # mem_free_total = mem_free_xpu - mem_reserved + mem_free_torch
            mem_free_total = mem_free_xpu - mem_reserved
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_active = stats['active_bytes.all.current']
            mem_reserved = stats['reserved_bytes.all.current']
            mem_free_torch = mem_reserved - mem_active
            mem_free_cuda, mem_total_cuda = torch.cuda.mem_get_info(dev)
            # mem_free_total = mem_free_cuda + mem_free_torch
            mem_free_total = mem_total_cuda - mem_reserved

    if torch_free_too:
        return (mem_free_total, mem_free_torch)
    else:
        return mem_free_total


def cpu_mode():
    global cpu_state
    return cpu_state == CPUState.CPU


def mps_mode():
    global cpu_state
    return cpu_state == CPUState.MPS


def is_device_type(device, type):
    if hasattr(device, 'type'):
        if (device.type == type):
            return True
    return False


def is_device_cpu(device):
    return is_device_type(device, 'cpu')


def is_device_mps(device):
    return is_device_type(device, 'mps')


def is_device_cuda(device):
    return is_device_type(device, 'cuda')


def should_use_fp16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
    global directml_enabled

    if device is not None:
        if is_device_cpu(device):
            return False

    if FORCE_FP16:
        return True

    if FORCE_FP32:
        return False

    if device is not None:
        if is_device_mps(device):
            return True

    if directml_enabled:
        return False

    if mps_mode():
        return True

    if cpu_mode():
        return False

    if is_intel_xpu():
        return True

    if torch.version.hip:
        return True

    props = torch.cuda.get_device_properties("cuda")
    if props.major >= 8:
        return True

    if props.major < 6:
        return False

    nvidia_10_series = ["1080", "1070", "titan x", "p3000", "p3200", "p4000", "p4200", "p5000", "p5200", "p6000", "1060", "1050", "p40", "p100", "p6", "p4"]
    for x in nvidia_10_series:
        if x in props.name.lower():
            if manual_cast:
                # For storage dtype
                free_model_memory = (get_free_memory() * 0.9 - extra_inference_memory)
                if (not prioritize_performance) or model_params * 4 > free_model_memory:
                    return True
            else:
                # For computation dtype
                return False  # Flux on 1080 can store model in fp16 to reduce swap, but computation must be fp32, otherwise super slow.

    if props.major < 7:
        return False

    # FP16 is just broken on these cards
    nvidia_16_series = ["1660", "1650", "1630", "T500", "T550", "T600", "MX550", "MX450", "CMP 30HX", "T2000", "T1000", "T1200"]
    for x in nvidia_16_series:
        if x in props.name:
            return False

    return True


def should_use_bf16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
    if device is not None:
        if is_device_cpu(device):  # TODO ? bf16 works on CPU but is extremely slow
            return False

    if FORCE_FP32:
        return False

    if device is not None:
        if is_device_mps(device):
            return True

    if directml_enabled:
        return False

    if mps_mode():
        return True

    if cpu_mode():
        return False

    if is_intel_xpu():
        return True

    if device is None:
        device = torch.device("cuda")

    props = torch.cuda.get_device_properties(device)
    if props.major >= 8:
        return True

    if torch.cuda.is_bf16_supported():
        # This device is an old enough device but bf16 somewhat reports supported.
        # So in this case bf16 should only be used as storge dtype
        if manual_cast:
            # For storage dtype
            free_model_memory = (get_free_memory() * 0.9 - extra_inference_memory)
            if (not prioritize_performance) or model_params * 4 > free_model_memory:
                return True

    return False


def can_install_bnb():
    try:
        if not torch.cuda.is_available():
            return False

        cuda_version = tuple(int(x) for x in torch.version.cuda.split('.'))

        if cuda_version >= (11, 7):
            return True

        return False
    except:
        return False


signal_empty_cache = False


def soft_empty_cache(force=False):
    global cpu_state, signal_empty_cache
    if cpu_state == CPUState.MPS:
        torch.mps.empty_cache()
    elif is_intel_xpu():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        if force or is_nvidia():  # This seems to make things worse on ROCm so I only do it for cuda
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    signal_empty_cache = False
    return


def unload_all_models():
    if current_loaded_models != []:
        free_memory(1e30, get_torch_device())
