"""Selects the compute device: NVIDIA (cuda), Intel Arc (xpu) or cpu."""
import ctypes
import os
import sys

import torch
import torch.nn.functional as F


def select_device():
    """Use CHATTERBOX_DEVICE if set, otherwise the first available GPU, otherwise the CPU."""
    available = {'cuda': torch.cuda.is_available(), 'xpu': torch.xpu.is_available(), 'cpu': True}
    requested = os.environ.get('CHATTERBOX_DEVICE', '').strip().lower() or 'auto'
    if requested == 'auto':
        return next(name for name, usable in available.items() if usable)
    if requested not in available:
        raise ValueError(f'CHATTERBOX_DEVICE must be auto, cuda, xpu or cpu, not {requested!r}')
    if not available[requested]:
        raise RuntimeError(f'CHATTERBOX_DEVICE={requested} is not available with PyTorch {torch.__version__}')
    return requested


DEVICE = select_device()
# torch.cuda and torch.xpu share the functions used here.
_gpu = {'cuda': torch.cuda, 'xpu': torch.xpu}.get(DEVICE)


def prevent_throttling():
    """Opt out of Windows power throttling, which slows programs without a visible window (about 5x here)."""
    if sys.platform != 'win32':
        return
    process_power_throttling, execution_speed = 4, 0x1
    # PROCESS_POWER_THROTTLING_STATE: Version, ControlMask, StateMask (0 = never throttle)
    throttling = (ctypes.c_ulong * 3)(1, execution_speed, 0)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    if not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), process_power_throttling,
                                          throttling, ctypes.sizeof(throttling)):
        print(f'Could not disable power throttling (error {ctypes.get_last_error()})', file=sys.stderr)


# Intel GPUs compile code for every new input length, so the vocoder gets lengths in steps of 2 seconds.
VOCODER_STEP = 100  # mel frames
MEL_SILENCE = -11.5


def pad_vocoder(hift_inference):
    def padded(speech_feat, cache_source=None):
        frames = speech_feat.shape[-1]
        padding = -frames % VOCODER_STEP
        wav, source = hift_inference(F.pad(speech_feat, (0, padding), value=MEL_SILENCE), cache_source)
        samples = wav.shape[-1] // (frames + padding) * frames
        return wav[..., :samples], source[..., :samples]
    return padded


def optimize(model):
    """Adapt a loaded model to Intel Arc."""
    if DEVICE == 'xpu':
        # Memory bandwidth limits the token transformer, so halve its size.
        model.t3.tfmr.to(torch.bfloat16)
        model.s3gen.hift_inference = pad_vocoder(model.s3gen.hift_inference)


def release_memory():
    if DEVICE == 'cuda':
        torch.backends.cuda.cufft_plan_cache.clear()
    if _gpu:
        _gpu.empty_cache()


def memory_status():
    return {
        'gpu': _gpu.get_device_name(0) if _gpu else None,
        'gpu_allocated_mb': round(_gpu.memory_allocated() / 1024**2, 1) if _gpu else 0.0,
        'gpu_reserved_mb': round(_gpu.memory_reserved() / 1024**2, 1) if _gpu else 0.0,
    }
