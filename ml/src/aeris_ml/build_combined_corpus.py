"""Build a combined, Pi-shaped PDP corpus from all available OSS CSI datasets.

Merges:
- presence_movement (Intel 5300, 30 subcarriers, 3 links) via build_corpus windows,
- wifi_csi_activities (Nexmon/Broadcom, 234 subcarriers, 4 antennas) via the new
  loader, geometry-adapted to the shared [3, 30] model input with the same
  normalize step used everywhere.

Output corpus has the same arrays (X, Y, empty, env) but X is already shaped
(3, 30) for every source, so train.py works unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from aeris_ml.datasets.hf_csi_activities import iter_hf_csi_pdfs
from aeris_ml.pi_adapter import _fit_delay_bins, _fit_links, _robust_normalize_window
from aeris_ml.build_corpus import (
    RAW_DIR as PM_RAW_DIR,
    load_annotations,
    parse_csi_file,
    resample_to_grid,
    extract_pdp_batch,
    INSIDE_LABELS,
    OUTSIDE_LABELS,
    EMPTY_LABELS,
    WINDOW_S,
    STEP_S,
    TARGET_RATE_HZ,
)

# Per-source limits to bound memory while maximizing diversity.
PM_MAX_PER_SEGMENT = 120
HF_WINDOW_T = 100  # ~1s of samples from the dataset's native rate
HF_STEP_T = 50

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = str(REPO_ROOT / "datasets" / "processed" / "oss_combined_corpus_v1.npz")
HF_RAW_DIR = str(REPO_ROOT / "datasets" / "raw" / "wifi_csi_activities" / "saved_csi_raw")


def _presence_movement_rows():
    """Reuse build_corpus logic but yield normalized (3,30) rows directly."""
    annotations_by_room = load_annotations(os.path.join(PM_RAW_DIR, "annotations.csv"))
    files = sorted(
        f for f in os.listdir(PM_RAW_DIR)
        if f.endswith(".csi.json.gz") or f.endswith(".csi.json")
    )
    win_len = int(WINDOW_S * TARGET_RATE_HZ)
    step = int(STEP_S * TARGET_RATE_HZ)
    for fname in files:
        stem = fname.split(".csi.json")[0]
        room = stem.split("-")[0]
        anns = annotations_by_room.get(room, [])
        if not anns:
            continue
        fpath = os.path.join(PM_RAW_DIR, fname)
        seg_i, buf_t, buf_c = 0, [], []
        try:
            packet_iter = parse_csi_file(fpath)
            for t, arr in packet_iter:
                while seg_i < len(anns) and t > anns[seg_i].end:
                    yield from _pm_flush(buf_t, buf_c, anns[seg_i], room, win_len, step)
                    buf_t, buf_c = [], []
                    seg_i += 1
                if seg_i >= len(anns):
                    break
                ann = anns[seg_i]
                if ann.begin <= t <= ann.end:
                    buf_t.append(t); buf_c.append(arr)
        except EOFError:
            print(f"[warn] {fname} truncated; using readable packets only.")
        if seg_i < len(anns) and buf_t:
            yield from _pm_flush(buf_t, buf_c, anns[seg_i], room, win_len, step)


def _pm_flush(buf_t, buf_c, ann, room, win_len, step):
    if len(buf_t) < win_len:
        return
    times = np.asarray(buf_t, dtype=float)
    csi = np.stack(buf_c, axis=0)
    grid_ts, grid_csi = resample_to_grid(times, csi, TARGET_RATE_HZ)
    if ann.label in EMPTY_LABELS:
        counts, empty = (0.0, 0.0), 1.0
    elif ann.label in INSIDE_LABELS:
        counts, empty = (1.0, 0.0), 0.0
    elif ann.label in OUTSIDE_LABELS:
        counts, empty = (0.0, 1.0), 0.0
    else:
        return
    made = 0
    for start in range(0, grid_csi.shape[0] - win_len + 1, step):
        if made >= PM_MAX_PER_SEGMENT:
            break
        pdp = extract_pdp_batch(grid_csi[start:start + win_len])  # (links, sub) = (3,30)
        yield np.asarray(pdp, dtype=np.float32), counts, empty, room
        made += 1


def _hf_rows():
    for row in iter_hf_csi_pdfs(HF_RAW_DIR, window_t=HF_WINDOW_T, step_t=HF_STEP_T):
        pdp = row["pdp"]                     # (ant, sub) e.g. (4, 234)
        pdp30 = _fit_delay_bins(pdp, 30)     # -> (ant, 30)
        pdp3 = _fit_links(pdp30, 3)          # -> (3, 30)
        room = f"hf_{row['room']}"
        counts = (row["count_in"], row["count_out"])
        empty = 1.0 if row["presence"] == "empty" else 0.0
        yield np.asarray(pdp3, dtype=np.float32), counts, empty, room


def main():
    X, Y, E, ENV = [], [], [], []
    for pdp, counts, empty, room in _presence_movement_rows():
        X.append(pdp); Y.append(counts); E.append(empty); ENV.append(room)
    print(f"presence_movement windows: {len(X)}")
    n_pm = len(X)
    for pdp, counts, empty, room in _hf_rows():
        X.append(pdp); Y.append(counts); E.append(empty); ENV.append(room)
    print(f"hf wifi_csi_activities windows: {len(X) - n_pm}")

    if not X:
        raise SystemExit("No windows produced from any reachable source.")

    X = np.stack([_robust_normalize_window(x) for x in X], axis=0).astype(np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    E = np.asarray(E, dtype=np.float32)
    ENV = np.asarray(ENV)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        X=X, Y=Y, empty=E, env=ENV,
        links=X.shape[1], delay_bins=X.shape[2],
    )
    print(f"Saved combined corpus -> {OUT_PATH}")
    print("X:", X.shape, "rooms:", {r: int((ENV == r).sum()) for r in np.unique(ENV)})


if __name__ == "__main__":
    main()
