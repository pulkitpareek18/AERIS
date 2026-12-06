"""Build the research-grade combined OSS CSI corpus for AERIS.

Merges every reachable open-source CSI source into one versioned NPZ with a
canonical input shape [N, 3, 30] and identical per-window normalization, plus
richer supervision than the V1 corpus:

- presence_movement (Zenodo 3677366, Intel 5300, 4 rooms):
    primary presence label (empty / inside / outside) + dataset_id + env(room)
- wifi_csi_activities (HF Nexmon/Broadcom, 2 rooms):
    primary presence label + auxiliary activity label (empty/sitting/standing/walking)

The output is designed to be:
- Pi-runnable: every row is already [3, 30], same shape the Pi adapter emits.
- Paper-evaluable: room-held-out and dataset-held-out splits are both meaningful.
- Stronger than V1: the auxiliary activity task sharpens the encoder on human
  state dynamics, while the deployment label stays the conservative 3-way presence.

Output schema (NPZ):
  X            float32 [N, 3, 30]   normalized PDP
  counts       float32 [N, 2]       (inside, outside)
  empty        float32 [N]         1.0 when verified-empty window
  env          object [N]          room identifier, e.g. "128a" or "hf_r1"
  dataset      object [N]          "presence_movement" or "wifi_csi_activities"
  activity     int32   [N]         auxiliary activity class, -1 when unknown
  activity_cls object [N]          activity class names aligned to activity index
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# Core pipeline imports used by both sources.
from aeris_ml.build_corpus import (
    load_annotations,
    parse_csi_file,
    resample_to_grid,
    extract_pdp_batch,
)
from aeris_ml.pi_adapter import _robust_normalize_window
from aeris_ml.preprocessing import extract_cir

# ---------------------------------------------------------------------------
# Paths -- keep the same external layout the rest of the project uses.
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
PM_RAW_ROOT = REPO_ROOT / "datasets" / "raw" / "presence_movement"
HF_RAW_ROOT = REPO_ROOT / "datasets" / "raw" / "wifi_csi_activities" / "saved_csi_raw"
PROCESSED = REPO_ROOT / "datasets" / "processed"
OUT_NAME = "oss_combined_corpus_v2_research.npz"


# ---------------------------------------------------------------------------
# Canonical label space
# ---------------------------------------------------------------------------

# Primary 3-way deployment label (same semantics as V1 / train.py).
PRESENCE_CLASSES = ("empty", "inside", "outside")

# Auxiliary activity label space contributed by the HF Nexmon set.
# presence_movement has no reliable activity labels, so those rows get -1.
ACTIVITY_CLASSES = ("empty", "sitting", "standing", "walking")


# ---------------------------------------------------------------------------
# Presence_movement ingestion (reuses build_corpus's streaming logic but keeps
# dataset_id and uses a slightly tighter window config tuned for research).
# ---------------------------------------------------------------------------

WINDOW_S = 2.0
STEP_S = 1.0
TARGET_RATE_HZ = 50.0
PM_MAX_PER_SEGMENT = 120


def _pm_label_to_counts_empty_activity(label: str):
    """Map a presence_movement annotation label to (counts, empty, activity)."""
    s = label.strip().lower()
    if s == "gone":
        return (0.0, 0.0), 1.0, 0  # empty
    if s in {"approach", "departure", "enter", "exit"}:
        return (0.0, 1.0), 0.0, -1  # outside, activity unknown
    if s in {"mobile", "stationary"}:
        return (1.0, 0.0), 0.0, -1  # inside, activity unknown
    return (0.0, 0.0), 0.0, -1


def _pm_build():
    """Yield (pdp[3,30], counts, empty, env, dataset, activity) rows."""
    annotations_by_room = load_annotations(str(PM_RAW_ROOT / "annotations.csv"))
    files = sorted(
        f for f in os.listdir(PM_RAW_ROOT)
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
        fpath = str(PM_RAW_ROOT / fname)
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
                    buf_t.append(t)
                    buf_c.append(arr)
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
    counts, empty, activity = _pm_label_to_counts_empty_activity(ann.label)
    made = 0
    for start in range(0, grid_csi.shape[0] - win_len + 1, step):
        if made >= PM_MAX_PER_SEGMENT:
            break
        pdp = extract_pdp_batch(grid_csi[start:start + win_len])  # (links, sub) = (3,30)
        yield np.asarray(pdp, dtype=np.float32), counts, empty, room, "presence_movement", activity
        made += 1


# ---------------------------------------------------------------------------
# HF wifi_csi_activities ingestion (reuses the existing loader, but persists
# the auxiliary activity label instead of collapsing it into counts only).
# ---------------------------------------------------------------------------

HF_WINDOW_T = 100  # samples at the dataset's native rate (~1s)
HF_STEP_T = 50


def _hf_label_to_counts_empty_activity(action: str):
    s = action.strip().lower()
    if s == "empty":
        return (0.0, 0.0), 1.0, 0  # empty
    if s in {"sit", "sitting"}:
        return (1.0, 0.0), 0.0, 1  # inside, sitting
    if s in {"standing", "stand"}:
        return (1.0, 0.0), 0.0, 2  # inside, standing
    if s in {"walk", "walking"}:
        return (1.0, 0.0), 0.0, 3  # inside, walking
    return (0.0, 0.0), 0.0, -1


def _hf_build():
    """Yield (pdp[3,30], counts, empty, env, dataset, activity) rows."""
    from aeris_ml.pi_adapter import _fit_delay_bins, _fit_links

    if not HF_RAW_ROOT.exists():
        print(f"[warn] HF raw dir missing: {HF_RAW_ROOT}")
        return
    files = sorted(HF_RAW_ROOT.glob("*.npy"))
    if not files:
        print(f"[warn] HF raw dir has no .npy files: {HF_RAW_ROOT}")
        return

    for path in files:
        stem = path.stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        room = parts[0]
        action = parts[1]
        counts, empty, activity = _hf_label_to_counts_empty_activity(action)
        arr = np.load(str(path), mmap_mode="r")  # (antennas, time, subcarriers)
        if arr.ndim != 3:
            continue
        ants, T, S = arr.shape
        if T < HF_WINDOW_T:
            continue
        for start in range(0, T - HF_WINDOW_T + 1, HF_STEP_T):
            w = np.asarray(arr[:, start:start + HF_WINDOW_T, :]).astype(np.complex64)
            w = np.transpose(w, (1, 0, 2))  # (time, ant, sub)
            pdp = extract_cir(w, apply_window=True)  # (time, ant, sub)
            pdp = pdp.mean(axis=0).astype(np.float32)  # (ant, sub)
            pdp30 = _fit_delay_bins(pdp, 30)  # -> (ant, 30)
            pdp3 = _fit_links(pdp30, 3)  # -> (3, 30)
            yield (
                np.asarray(pdp3, dtype=np.float32),
                counts,
                empty,
                f"hf_{room}",
                "wifi_csi_activities",
                activity,
            )


# ---------------------------------------------------------------------------
# Build + save
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(PROCESSED, exist_ok=True)
    out_path = PROCESSED / OUT_NAME

    X, counts, empty, envs, datasets, activities = [], [], [], [], [], []

    n_pm = 0
    for row in _pm_build():
        pdp, c, e, env, ds, act = row
        X.append(pdp)
        counts.append(c)
        empty.append(e)
        envs.append(env)
        datasets.append(ds)
        activities.append(act)
        n_pm += 1
    print(f"[info] presence_movement windows: {n_pm}")

    n_hf = 0
    for row in _hf_build():
        pdp, c, e, env, ds, act = row
        X.append(pdp)
        counts.append(c)
        empty.append(e)
        envs.append(env)
        datasets.append(ds)
        activities.append(act)
        n_hf += 1
    print(f"[info] wifi_csi_activities windows: {n_hf}")

    if not X:
        raise SystemExit("No windows produced from any reachable source.")

    X = np.stack([_robust_normalize_window(x) for x in X], axis=0).astype(np.float32)
    counts = np.asarray(counts, dtype=np.float32)
    empty = np.asarray(empty, dtype=np.float32)
    envs = np.asarray(envs)
    datasets = np.asarray(datasets)
    activities = np.asarray(activities, dtype=np.int32)

    activity_cls = np.array(ACTIVITY_CLASSES)

    # Quick provenance summary.
    env_counts = dict(Counter(envs.tolist()))
    ds_counts = dict(Counter(datasets.tolist()))
    act_counts = dict(Counter(activities.tolist()))
    print(f"[info] X: {X.shape}  links={X.shape[1]} delay_bins={X.shape[2]}")
    print(f"[info] env: {env_counts}")
    print(f"[info] dataset: {ds_counts}")
    print(f"[info] activity class counts (incl -1 unknown): {act_counts}")

    np.savez_compressed(
        str(out_path),
        X=X,
        counts=counts,
        empty=empty,
        env=envs,
        dataset=datasets,
        activity=activities,
        activity_cls=activity_cls,
        links=X.shape[1],
        delay_bins=X.shape[2],
        window_s=WINDOW_S,
        target_rate_hz=TARGET_RATE_HZ,
    )
    print(f"[done] Saved research corpus -> {out_path}")


if __name__ == "__main__":
    main()
