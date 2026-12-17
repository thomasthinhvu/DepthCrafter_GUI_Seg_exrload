"""VRAM protection for CUDA runs.

Two parts:
1. A cap on the CUDA caching allocator (default 90% of VRAM, and never more than what
   other apps leave free). Without a cap, on Windows (WDDM) the driver quietly spills
   allocations into shared system memory. The run then gets very slow and the desktop lags,
   and nothing fails. With the cap the allocator raises an out-of-memory error instead, and
   the caller can react to it.
2. A step-down ladder for out-of-memory errors: smaller sliding window first, then a smaller
   decode chunk. The shot keeps going with the smaller settings instead of failing or hanging.

Non-CUDA devices (MPS, CPU) do nothing here.
"""

import logging

import torch

_logger = logging.getLogger(__name__)

DEFAULT_VRAM_LIMIT_PERCENT = 90
MIN_VRAM_LIMIT_PERCENT = 50
MAX_VRAM_LIMIT_PERCENT = 100
MIN_WINDOW_SIZE = 16
MIN_DECODE_CHUNK = 1


def clamp_vram_limit_percent(value) -> int:
    """Return a usable VRAM limit percentage, falling back to the default for bad input."""
    try:
        percent = int(round(float(value)))
    except (TypeError, ValueError):
        return DEFAULT_VRAM_LIMIT_PERCENT
    return max(MIN_VRAM_LIMIT_PERCENT, min(MAX_VRAM_LIMIT_PERCENT, percent))


def apply_vram_limit(device: str, percent) -> float:
    """Cap the CUDA allocator at `percent` of total VRAM.

    The cap is also lowered to what is free after other apps, so a busy desktop does not get
    overcommitted. Returns the cap in GB, or None when nothing was applied.
    """
    if device != "cuda" or not torch.cuda.is_available():
        return None

    percent = clamp_vram_limit_percent(percent)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_by_others = total_bytes - free_bytes  # measured before this process loads the model
    cap_bytes = min(total_bytes * percent / 100.0, total_bytes - used_by_others)
    fraction = max(0.05, min(1.0, cap_bytes / total_bytes))
    torch.cuda.set_per_process_memory_fraction(fraction)

    cap_gb = fraction * total_bytes / 1e9
    _logger.info(
        f"VRAM limit: {fraction * 100:.0f}% of {total_bytes / 1e9:.1f} GB "
        f"({cap_gb:.1f} GB; {used_by_others / 1e9:.1f} GB already used by other apps)."
    )
    return cap_gb


AUTO_OFFLOAD_MIN_VRAM_GB = 20.0


def resolve_cpu_offload(device: str, requested):
    """Turn the CPU Offload setting into a concrete mode.

    "auto" keeps the whole model on the GPU when the card has at least 20 GB (RTX 3090 and 4090
    class). Offloading there only adds transfer time. Smaller cards get "model". Explicit
    settings are returned unchanged.
    """
    if requested != "auto":
        return requested
    if device != "cuda" or not torch.cuda.is_available():
        return "none"
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return "none" if total_gb >= AUTO_OFFLOAD_MIN_VRAM_GB else "model"


def is_cuda_oom(exc: BaseException) -> bool:
    """True when the exception is a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def next_lower_settings(window_size: int, overlap: int, decode_chunk: int):
    """One step down the VRAM ladder.

    Halves the sliding window (down to MIN_WINDOW_SIZE) and sets the overlap to a quarter of
    the new window. The overlap is never 0 after a step: segment jobs run with overlap 0, and
    hard seams between windows would show in the depth. Once the window is at its floor,
    halves the decode chunk instead. Returns (window_size, overlap, decode_chunk), or None
    when no step is left.
    """
    if window_size > MIN_WINDOW_SIZE:
        new_window = max(MIN_WINDOW_SIZE, window_size // 2)
        return new_window, new_window // 4, decode_chunk
    if decode_chunk > MIN_DECODE_CHUNK:
        return window_size, overlap, max(MIN_DECODE_CHUNK, decode_chunk // 2)
    return None


def release_cuda_memory() -> None:
    """Drop cached blocks after an out-of-memory error so the retry starts from a clean pool."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def reset_vram_peak() -> None:
    """Start a fresh peak measurement, e.g. at the start of each shot."""
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def log_vram_peak(tag: str) -> None:
    """Log the peak VRAM used since the last reset, so slow or failing shots can be diagnosed."""
    if not torch.cuda.is_available():
        return
    try:
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        _logger.info(f"VRAM peak ({tag}): {peak_gb:.2f} GB allocated, {reserved_gb:.2f} GB reserved.")
    except Exception:
        pass
