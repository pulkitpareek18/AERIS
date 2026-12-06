"""Loader for the HF 'WiFi CSI Human Activities' dataset (Nexmon/Broadcom CSI).

Files are saved_csi_raw/*.npy, each a complex64 array shaped
(antennas, time, subcarriers). The dataset was captured with Nexmon CSI on an
Asus RT-AC86U (Broadcom), two rooms (r1, r2), labels: empty / sitting /
standing / walking. This is much closer to the Pi's Nexmon data than the Intel
presence_movement set, so it is ideal cross-room/cross-label training material.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from aeris_ml.preprocessing import extract_cir


LABEL_MAP = {
    "empty": ("empty", 0.0, 0.0),
    "sit": ("inside", 1.0, 0.0),
    "sitting": ("inside", 1.0, 0.0),
    "standing": ("inside", 1.0, 0.0),
    "walk": ("inside", 1.0, 0.0),
    "walking": ("inside", 1.0, 0.0),
}


def _parse_name(stem: str) -> tuple[str, str] | None:
    """'r1_walking_3' -> ('r1','walking'); 'r2_sit_2' -> ('r2','sit')."""
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    room = parts[0]
    action = parts[1]
    return room, action


def iter_hf_csi_pdfs(
    root: str | Path,
    window_t: int = 100,
    step_t: int = 50,
):
    """Yield (room, presence, counts, pdp_window[ant,sub]) per temporal window.

    Uses raw complex CSI -> PDP (phase sanitize + IFFT), windowed across time.
    """
    root = Path(root)
    for path in sorted(root.glob("*.npy")):
        parsed = _parse_name(path.stem)
        if not parsed:
            continue
        room, action = parsed
        info = LABEL_MAP.get(action)
        if not info:
            continue
        presence, count_in, count_out = info
        arr = np.load(path, mmap_mode="r")  # (antennas, time, subcarriers)
        if arr.ndim != 3:
            continue
        ants, T, S = arr.shape
        if T < window_t:
            continue
        for start in range(0, T - window_t + 1, step_t):
            # window: (antennas, window, subcarriers) -> (time, antennas, subcarriers)
            w = np.asarray(arr[:, start:start + window_t, :]).astype(np.complex64)
            w = np.transpose(w, (1, 0, 2))  # (time, ant, sub)
            pdp = extract_cir(w, apply_window=True)  # (time, ant, sub)
            pdp = pdp.mean(axis=0).astype(np.float32)  # (ant, sub)
            yield {
                "room": room,
                "presence": presence,
                "count_in": count_in,
                "count_out": count_out,
                "pdp": pdp,
                "source": path.stem,
            }
