"""
Direct-test harness for the Pi recorder sessions we actually captured.

This is a deliberately small, deterministic evaluation script. It does two things
the earlier ad-hoc runs did not do cleanly:

1. It reads the real AERIS session directories from disk (PCAP + metadata + labels
   + quality), runs them through the project's own CSI->PDP->pi_adapter pipeline, and
   evaluates the requested checkpoint against timestamped ground truth derived from the
   session's own schedule/labels.

2. It records the *actual* failure signature explicitly: if the pretrained model
   collapses to always predicting one class, or if the empty/inside distributions
   overlap heavily, that is written plainly into the JSON instead of being hidden
   behind a single accuracy number.

It is NOT a general training harness. It exists so the paper can cite a specific
real-Pi eval with a specific checkpoint, a specific session, and a specific failure
mode on disk.
"""
from __future__ import annotations

import csv
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aeris_ml.datasets.aeris_pcap import AerisPcapDataset
from aeris_ml.models import PRESENCE_CLASSES, SpatialPerceptionNetV2
from aeris_ml.preprocessing import generate_windows, packet_gap_report
from aeris_ml.pi_adapter import adapt_pi_csi_window
from aeris_ml.schema import CsiRecord

SESSION_LABEL_MAP = {
    "enter": "inside",
    "exit": "inside",
    "movement": "inside",
    "across_left_to_right": "inside",
    "across_right_to_left": "inside",
    "empty": "empty",
    "empty_calibration": "empty",
    "warmup": "empty",
    "transition_enter": "inside",
    "transition_exit": "inside",
}


def _presence_label_from_schedule_row(row: dict[str, Any]) -> str | None:
    label = str(row.get("label") or row.get("walking_type") or "").strip().lower()
    if not label:
        return None
    return SESSION_LABEL_MAP.get(label)


def _presence_label_from_csv_label(label: str) -> str | None:
    label = str(label or "").strip().lower()
    if not label:
        return None
    if label in ("empty",):
        return "empty"
    if label in ("inside", "enter", "exit", "movement", "walking",
                 "across_left_to_right", "across_right_to_left"):
        return "inside"
    return None


def _load_session_label_sources(
    session_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    schedule_json = session_dir / "metadata.json"
    labels_csv = session_dir / "labels.csv"
    schedule_rows: list[dict[str, Any]] = []
    if schedule_json.exists():
        try:
            payload = json.loads(schedule_json.read_text())
            schedule_rows = list(payload.get("schedule", []))
        except (json.JSONDecodeError, ValueError):
            schedule_rows = []

    label_rows: list[dict[str, Any]] = []
    if labels_csv.exists():
        with labels_csv.open(newline="", encoding="utf-8") as handle:
            label_rows = list(csv.DictReader(handle))

    return schedule_rows, label_rows


def _match_window_label(
    center: float,
    schedule_rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    label_mode: str,
) -> int | None:
    empty_idx = PRESENCE_CLASSES.index("empty")
    inside_idx = PRESENCE_CLASSES.index("inside")

    if label_mode in ("auto", "schedule") and schedule_rows:
        for row in schedule_rows:
            lbl = _presence_label_from_schedule_row(row)
            if lbl is None:
                continue
            sched_start = float(row.get("start_s", row.get("begin_time", 0.0)) or 0.0)
            sched_end = float(row.get("end_s", row.get("end_time", 0.0)) or 0.0)
            if sched_start > 0 and sched_end > sched_start and sched_start <= center < sched_end:
                return empty_idx if lbl == "empty" else inside_idx

    if label_mode in ("auto", "csv") and label_rows:
        for row in label_rows:
            begin = float(row.get("start_s", row.get("begin_epoch", 0.0)) or 0.0)
            end = float(row.get("end_s", row.get("end_epoch", 0.0)) or 0.0)
            if begin <= 0 or end <= begin:
                continue
            csv_label = str(row.get("label", "")).strip().lower()
            if begin <= center < end:
                mapped = _presence_label_from_csv_label(csv_label)
                if mapped is not None:
                    return empty_idx if mapped == "empty" else inside_idx

    return None


def _collect_labeled_windows(
    record: CsiRecord,
    session_dir: Path,
    label_mode: str = "auto",
) -> tuple[list[CsiRecord], np.ndarray, np.ndarray, int]:
    """Return matched (windows, window_centers_s, label_indices, total_windows)."""
    schedule_rows, label_rows = _load_session_label_sources(session_dir)
    windows: list[CsiRecord] = []
    centers: list[float] = []
    labels: list[int] = []
    total_windows = 0

    for window in generate_windows(record, window_s=2.0, step_s=0.5, min_fraction=0.5):
        total_windows += 1
        start_s = float(window.metadata.get("window_start_s", 0.0))
        end_s = float(window.metadata.get("window_end_s", 0.0))
        center = 0.5 * (start_s + end_s)
        label_idx = _match_window_label(center, schedule_rows, label_rows, label_mode)
        if label_idx is None:
            continue
        windows.append(window)
        centers.append(center)
        labels.append(label_idx)

    return windows, np.array(centers, dtype=float), np.array(labels, dtype=int), total_windows


def _derive_window_labels(
    record: CsiRecord,
    session_dir: Path,
    label_mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (window_center_s, label_index) for every labeled window."""
    _windows, centers, labels, _total = _collect_labeled_windows(
        record, session_dir, label_mode=label_mode
    )
    return centers, labels


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu")


def _build_model(ckpt: dict[str, Any]) -> SpatialPerceptionNetV2:
    arch = ckpt.get("arch")
    is_v2 = arch in ("v2", "SpatialPerceptionNetV2")
    if not is_v2:
        raise NotImplementedError(
            f"This direct-test harness targets SpatialPerceptionNetV2, but the checkpoint "
            f"reports arch={arch!r}. Point it at a V2 checkpoint or add V1 support explicitly."
        )
    model = SpatialPerceptionNetV2(
        delay_bins=int(ckpt["delay_bins"]),
        num_links=int(ckpt["num_links"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _predict_probs(
    model: SpatialPerceptionNetV2,
    windows: list[CsiRecord],
    max_windows: int = 1000,
) -> np.ndarray:
    out_probs: list[np.ndarray] = []
    for window in windows[:max_windows]:
        pdp = adapt_pi_csi_window(window.csi)
        x = torch.tensor(pdp, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            presence_logits, _, _ = model(x)
            probs = torch.softmax(presence_logits, dim=-1).numpy()[0]
        out_probs.append(probs)
    if not out_probs:
        return np.empty((0, len(PRESENCE_CLASSES)))
    return np.stack(out_probs, axis=0)


def _binary_roc_auc(y_true_pos: np.ndarray, scores: np.ndarray) -> float:
    """Compute binary ROC AUC using sklearn if present, else exact rank-sum."""
    pos = np.asarray(y_true_pos, dtype=bool)
    sc = np.asarray(scores, dtype=float)
    n_pos = int(pos.sum())
    n_neg = int(pos.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(pos, sc))
    except ImportError:
        order = np.argsort(sc, kind="mergesort")
        sorted_sc = sc[order]
        ranks = np.empty_like(sorted_sc, dtype=float)
        i = 0
        n = sorted_sc.size
        while i < n:
            j = i + 1
            while j < n and sorted_sc[j] == sorted_sc[i]:
                j += 1
            avg_rank = 0.5 * ((i + 1) + j)
            ranks[i:j] = avg_rank
            i = j
        unsorted_ranks = np.empty_like(ranks)
        unsorted_ranks[order] = ranks
        pos_rank_sum = unsorted_ranks[pos].sum()
        return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    for i, name in enumerate(PRESENCE_CLASSES):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "support": int((y_true == i).sum())}
    acc = float((y_pred == y_true).mean()) if y_true.size else 0.0

    active = np.isin(y_true, [PRESENCE_CLASSES.index("empty"), PRESENCE_CLASSES.index("inside")])
    if active.sum() >= 2:
        pos = y_true[active] == PRESENCE_CLASSES.index("inside")
        inside_prob = y_prob[active, PRESENCE_CLASSES.index("inside")]
        binauc = _binary_roc_auc(pos, inside_prob)
    else:
        binauc = float("nan")

    return {"accuracy": acc, "per_class": per_class, "binary_presence_rocauc": binauc}


def _empty_inside_overlap(prob_empty: np.ndarray, empty_mask: np.ndarray) -> dict[str, Any]:
    empty_prob = prob_empty[empty_mask]
    inside_prob = prob_empty[~empty_mask]
    if empty_prob.size == 0 or inside_prob.size == 0:
        return {"note": "one of the classes had no valid windows"}
    return {
        "empty_mean_prob_empty": float(np.mean(empty_prob)),
        "empty_std_prob_empty": float(np.std(empty_prob)),
        "inside_mean_prob_empty": float(np.mean(inside_prob)),
        "inside_std_prob_empty": float(np.std(inside_prob)),
        "overlap_delta": float(np.mean(inside_prob) - np.mean(empty_prob)),
    }


def _parse_args() -> Any:
    ap = ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--label-mode",
        default="auto",
        choices=["schedule", "csv", "auto"],
        help=(
            "How to derive per-window ground truth from the session. "
            "auto picks schedule first, then CSV labels. "
            "Many real sessions only store per-phase timing in labels.csv, "
            "so schedule-only mode can return nothing if the schedule lacks start_s/end_s."
        ),
    )
    return ap.parse_args()


def main() -> None:
    args = _parse_args()

    session_dir = Path(args.session_dir)
    ckpt_path = Path(args.checkpoint)
    ckpt = _load_checkpoint(ckpt_path)
    model = _build_model(ckpt).to(args.device)

    loader = AerisPcapDataset(session_dir)
    record = next(loader.iter_recordings())

    raw_quality = record.metadata.get("aeris_quality", {})
    quality_status = str(raw_quality.get("quality_status", "UNKNOWN")).upper()
    if raw_quality:
        pcap_quality = {
            "packet_count": int(raw_quality.get("packet_count", 0) or 0),
            "packet_rate_hz": float(raw_quality.get("packet_rate_hz", 0.0) or 0.0),
            "maximum_gap_s": float(raw_quality.get("maximum_gap_s", 0.0) or 0.0),
            "quality_status": quality_status,
            "quality_pass": bool(raw_quality.get("quality_pass", False)),
        }
    else:
        gaps = packet_gap_report(record.timestamps, excessive_gap_s=1.0)
        pcap_quality = {
            "packet_count": int(record.timestamps.size),
            "packet_rate_hz": float(record.sampling_rate_hz or 0.0),
            "maximum_gap_s": float(gaps["max_s"]),
            "quality_status": "UNKNOWN",
            "quality_pass": False,
            "quality_from_recorder_json": False,
        }

    label_mode = args.label_mode or "auto"
    labeled_windows, _window_centers, y_true, total_windows = _collect_labeled_windows(
        record, session_dir, label_mode=label_mode
    )
    if y_true.size == 0:
        raise RuntimeError(
            "Could not derive any window labels from this session. "
            "Try --label-mode csv if the session has only labels.csv and no usable schedule."
        )

    y_prob = _predict_probs(model, labeled_windows)
    if y_prob.size == 0:
        raise RuntimeError("Model produced no window probabilities.")
    y_true = y_true[: y_prob.shape[0]]

    y_pred = y_prob.argmax(axis=-1)
    metrics = _classification_metrics(y_true, y_pred, y_prob)

    prob_empty = y_prob[:, PRESENCE_CLASSES.index("empty")]
    empty_mask = y_true == PRESENCE_CLASSES.index("empty")
    overlap = _empty_inside_overlap(prob_empty, empty_mask)

    presence_dist = {name: int((y_true == i).sum()) for i, name in enumerate(PRESENCE_CLASSES)}
    chanspec = record.metadata.get("pcap", {}).get("chanspec")

    result: dict[str, Any] = {
        "tag": "direct_test",
        "ckpt_path": str(ckpt_path),
        "ckpt_name": ckpt_path.name,
        "session_dir": str(session_dir),
        "session_id": record.session_id,
        "location_code": record.environment_id,
        "participant_code": record.subject_id,
        "scenario": record.los_nlos,
        "radio": {
            "channel": int(chanspec) if chanspec is not None else None,
            "bandwidth_mhz": record.bandwidth_mhz,
            "ssid": record.metadata.get("aeris_metadata", {}).get("radio", {}).get("ssid"),
        },
        "n_windows_total": int(total_windows),
        "n_windows_used": int(y_true.size),
        "presence_distribution": presence_dist,
        "accuracy": metrics["accuracy"],
        "per_class": metrics["per_class"],
        "binary_presence_rocauc": metrics["binary_presence_rocauc"],
        "empty_class_index": int(PRESENCE_CLASSES.index("empty")),
        "inside_class_index": int(PRESENCE_CLASSES.index("inside")),
        "prob_empty_overlap": overlap,
        "pcap_quality": pcap_quality,
        "device": args.device,
        "label_mode": label_mode,
        "holdout": ckpt.get("holdout_mode") or ckpt.get("holdout_room") or None,
        "model_class": ckpt.get("arch"),
        "note": _failure_note(metrics, overlap, pcap_quality),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    if not pcap_quality["quality_pass"]:
        print("WARNING: recorder itself marked this session as quality-failing.", file=sys.stderr)


def _failure_note(metrics: dict[str, Any], overlap: dict[str, Any], quality: dict[str, Any]) -> str:
    acc = metrics.get("accuracy", 0.0)
    empty_rec = metrics.get("per_class", {}).get("empty", {}).get("recall", 0.0)
    inside_rec = metrics.get("per_class", {}).get("inside", {}).get("recall", 0.0)
    overlap_delta = overlap.get("overlap_delta", 0.0)
    notes: list[str] = []
    if acc < 0.3:
        notes.append(f"overall accuracy is low ({acc:.3f})")
    if empty_rec == 0.0 and inside_rec > 0.1:
        notes.append("model collapsed to always-inside on this session")
    if isinstance(overlap_delta, float) and overlap_delta > -0.02:
        notes.append("empty and inside prob_empty distributions overlap almost completely")
    if not quality.get("quality_pass"):
        notes.append("recorder marked the capture itself as quality-failing")
    if not notes:
        notes.append("no strong single-failure signature detected in this short eval")
    return "; ".join(notes)


if __name__ == "__main__":
    main()
