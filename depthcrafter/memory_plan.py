"""Decide when a clip is too long for full-video mode in system RAM.

Full-video mode keeps the decoded depth of the whole clip in RAM until it is written out.
Segment mode writes each segment to disk as soon as it is done, so RAM stays small. The cost
of segment mode is a hard seam at each boundary (segments do not overlap). So "Auto" only
switches to segments when the full clip would not fit comfortably in RAM.

VRAM is not decided here: the sliding window in the pipeline bounds VRAM in both modes.
"""

import ctypes
import os
import sys
from typing import Optional

# Segments are used when the estimated full-video peak is above this share of total RAM.
AUTO_SEGMENT_RAM_FRACTION = 0.5

# Rough peak per output pixel and frame: fp32 RGB decode (12 bytes) plus the numpy copy made
# while postprocessing (about 12 bytes). This is an estimate, not a measurement.
BYTES_PER_PIXEL_FRAME = 24


def system_ram_bytes() -> Optional[int]:
    """Total physical RAM in bytes, or None when it cannot be read."""
    try:
        if sys.platform == "win32":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullTotalPhys)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def full_video_peak_bytes(frames: int, height: int, width: int) -> int:
    """Estimated peak RAM for holding the whole clip's depth in full-video mode."""
    return int(frames) * int(height) * int(width) * BYTES_PER_PIXEL_FRAME


def needs_segments_for_ram(frames: int, height: int, width: int, total_ram: Optional[int] = None) -> bool:
    """True when full-video mode would need more than AUTO_SEGMENT_RAM_FRACTION of total RAM.

    If the RAM size is unknown, returns False: full-video mode stays the default.
    """
    if total_ram is None:
        total_ram = system_ram_bytes()
    if not total_ram or frames <= 0 or height <= 0 or width <= 0:
        return False
    return full_video_peak_bytes(frames, height, width) > AUTO_SEGMENT_RAM_FRACTION * total_ram
