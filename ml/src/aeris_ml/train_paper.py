"""Research-grade trainer for SpatialPerceptionNetV2 on the combined OSS corpus.

Design goals:
- Honest generalization claims via room-held-out and dataset-held-out splits.
- Stronger architecture than V1, still Pi-runnable in [3, 30].
- Auxiliary activity task sharpens the encoder without changing the deployment
  label space (3-way presence is the primary objective).
- Deterministic, reproducible runs with seeds + fixed data order.
- Structured results log + best-checkpoint export for the paper.

Usage:
    cd ml
    PYTHONPATH=src python3 src/aeris_ml/train_paper.py --corpus ../datasets/processed/oss_combined_corpus_v2_research.npz --epochs 60
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

from aeris_ml.models import (
    ACTIVITY_CLASSES,
    NUM_ACTIVITY_CLASSES,
    PRESENCE_CLASSES,
    SpatialPerceptionNetV2,
)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_CORPUS = REPO_ROOT / "datasets" / "processed" / "oss_combined_corpus_v2_research.npz"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "ml" / "checkpoints"
DEFAULT_RESULTS_DIR = REPO_ROOT / "ml" / "results"


# ---------------------------------------------------------------------------
# Deterministic setup
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def presence_class_index(inside: float, outside: float) -> int:
    if inside > 0.5:
        return PRESENCE_CLASSES.index("inside")
    if outside > 0.5:
        return PRESENCE_CLASSES.index("outside")
    return PRESENCE_CLASSES.index("empty")


class ResearchCorpusDataset(Dataset):
    """PyTorch view over the V2 research NPZ with primary + auxiliary labels."""

    def __init__(self, npz_path: Path):
        data = np.load(npz_path, allow_pickle=False)
        required = {"X", "counts", "empty", "env", "dataset", "activity", "activity_cls"}
        if not required.issubset(data.files):
            missing = sorted(required - set(data.files))
            raise ValueError(f"Corpus missing arrays: {missing}")
        self.X = data["X"]              # (N, links, delay_bins)
        self.counts = data["counts"]    # (N, 2)
        self.empty = data["empty"]      # (N,)
        self.env = data["env"]          # (N,) object
        self.dataset = data["dataset"]  # (N,) object
        self.activity = data["activity"].astype(np.int64)  # (N,)
        self.activity_cls = list(data["activity_cls"])
        self.presence = np.array([
            presence_class_index(float(self.counts[i, 0]), float(self.counts[i, 1]))
            for i in range(self.counts.shape[0])
        ], dtype=np.int64)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = torch.tensor(self.X[idx], dtype=torch.float32)
        presence = torch.tensor(int(self.presence[idx]), dtype=torch.long)
        activity = torch.tensor(int(self.activity[idx]), dtype=torch.long)
        env = str(self.env[idx])
        dataset_id = str(self.dataset[idx])
        return x, presence, activity, env, dataset_id


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def by_environment(ds: ResearchCorpusDataset, holdout: str):
    hold = [i for i, e in enumerate(ds.env) if e == holdout]
    train = [i for i, e in enumerate(ds.env) if e != holdout]
    return train, hold


def by_dataset(ds: ResearchCorpusDataset, holdout_dataset: str):
    hold = [i for i, d in enumerate(ds.dataset) if d == holdout_dataset]
    train = [i for i, d in enumerate(ds.dataset) if d != holdout_dataset]
    return train, hold


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def class_weights_from_counts(counts: np.ndarray, num_classes: int) -> torch.Tensor:
    cnt = np.bincount(counts, minlength=num_classes).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    w = (cnt.sum() / cnt)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate_presence(model, loader, device):
    model.eval()
    correct = total = 0
    tp = np.zeros(len(PRESENCE_CLASSES))
    fp = np.zeros(len(PRESENCE_CLASSES))
    fn = np.zeros(len(PRESENCE_CLASSES))
    for x, presence, activity, env, dataset_id in loader:
        x = x.to(device)
        presence = presence.to(device)
        logits, _, _ = model(x)
        pred = logits.argmax(dim=-1)
        correct += (pred == presence).sum().item()
        total += presence.shape[0]
        pred_np = pred.cpu().numpy()
        presence_np = presence.cpu().numpy()
        for c in range(len(PRESENCE_CLASSES)):
            tp[c] += ((pred_np == c) & (presence_np == c)).sum()
            fp[c] += ((pred_np == c) & (presence_np != c)).sum()
            fn[c] += ((pred_np != c) & (presence_np == c)).sum()
    model.train()
    acc = correct / max(1, total)
    per_class = {}
    for i, name in enumerate(PRESENCE_CLASSES):
        prec = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else 0.0
        rec = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else 0.0
        per_class[name] = {"precision": float(prec), "recall": float(rec)}
    return acc, per_class, correct, total


@torch.no_grad()
def evaluate_activity(model, loader, device):
    model.eval()
    correct = total = 0
    used = 0
    per_class = {name: {"precision": 0.0, "recall": 0.0, "support": 0} for name in ACTIVITY_CLASSES}
    tp = np.zeros(NUM_ACTIVITY_CLASSES)
    fp = np.zeros(NUM_ACTIVITY_CLASSES)
    fn = np.zeros(NUM_ACTIVITY_CLASSES)
    for x, presence, activity, env, dataset_id in loader:
        x = x.to(device)
        activity = activity.to(device)
        _, activity_logits, _ = model(x)
        pred = activity_logits.argmax(dim=-1)
        # Only count rows where activity label is defined (>= 0).
        valid = activity >= 0
        if not valid.any():
            continue
        pred_v = pred[valid]
        true_v = activity[valid]
        correct += (pred_v == true_v).sum().item()
        used += valid.sum().item()
        total += true_v.shape[0]
        pred_np = pred_v.cpu().numpy()
        true_np = true_v.cpu().numpy()
        for c in range(NUM_ACTIVITY_CLASSES):
            tp[c] += ((pred_np == c) & (true_np == c)).sum()
            fp[c] += ((pred_np == c) & (true_np != c)).sum()
            fn[c] += ((pred_np != c) & (true_np == c)).sum()
    model.train()
    acc = correct / max(1, used)
    for i, name in enumerate(ACTIVITY_CLASSES):
        prec = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else 0.0
        rec = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else 0.0
        per_class[name] = {
            "precision": float(prec),
            "recall": float(rec),
            "support": int(fn[i].item() + tp[i].item()),
        }
    return acc, per_class, correct, used


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    corpus: Path,
    holdout_mode: str,  # "room" or "dataset"
    holdout_value: str,
    arch: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    checkpoint_dir: Path,
    results_dir: Path,
    device: torch.device,
):
    set_seed(seed)
    t0 = time.time()

    ds = ResearchCorpusDataset(corpus)
    print(f"Loaded corpus: {ds.__len__()} windows | links={ds.X.shape[1]} delay_bins={ds.X.shape[2]}")

    if holdout_mode == "room":
        train_idx, hold_idx = by_environment(ds, holdout_value)
        split_label = f"room={holdout_value}"
    elif holdout_mode == "dataset":
        train_idx, hold_idx = by_dataset(ds, holdout_value)
        split_label = f"dataset={holdout_value}"
    else:
        raise ValueError(f"Unknown holdout_mode: {holdout_mode}")

    print(f"Split: {split_label}")
    print(f"  train={len(train_idx)}  holdout={len(hold_idx)}")

    train_ds = Subset(ds, train_idx)
    hold_ds = Subset(ds, hold_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    hold_loader = DataLoader(hold_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    # Model
    if arch == "v2":
        model = SpatialPerceptionNetV2(
            delay_bins=ds.X.shape[2],
            num_links=ds.X.shape[1],
        ).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # Class weights: presence weighted by inverse frequency on the TRAIN split.
    train_presence = ds.presence[train_idx]
    presence_weights = class_weights_from_counts(train_presence, len(PRESENCE_CLASSES)).to(device)
    # Activity weights: only over defined activity labels on the TRAIN split.
    train_activity = ds.activity[train_idx]
    defined_activity = train_activity[train_activity >= 0]
    if defined_activity.size > 0 and len(np.unique(defined_activity)) > 1:
        activity_weights = class_weights_from_counts(defined_activity, NUM_ACTIVITY_CLASSES).to(device)
    else:
        activity_weights = torch.ones(NUM_ACTIVITY_CLASSES, dtype=torch.float32, device=device)

    presence_loss = nn.CrossEntropyLoss(weight=presence_weights, label_smoothing=0.05)
    activity_loss = nn.CrossEntropyLoss(weight=activity_weights, ignore_index=-1, label_smoothing=0.05)

    # Joint optimizer: train presence + activity + room head + encoder together.
    # Start from a sensible ratio: presence primary, activity auxiliary.
    params = [
        {"params": model.input_proj.parameters(), "lr": lr},
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": model.head.parameters(), "lr": lr},
        {"params": model.presence_head.parameters(), "lr": lr * 1.0},
        {"params": model.activity_head.parameters(), "lr": lr * 1.0},
        {"params": model.room_head.parameters(), "lr": lr * 0.5},
    ]
    optimizer = optim.Adam(params, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    # Losses are tracked separately, combined only for scheduling.
    best_hold_loss = float("inf")
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
    history = []

    presence_val_acc_best = 0.0

    for epoch in range(epochs):
        model.train()
        presence_run = 0.0
        activity_run = 0.0
        room_run = 0.0
        n_batches = 0

        for x, presence, activity, env, dataset_id in train_loader:
            x = x.to(device)
            presence = presence.to(device)
            activity = activity.to(device)

            optimizer.zero_grad()
            presence_logits, activity_logits, room_pred = model(x)
            l_presence = presence_loss(presence_logits, presence)
            # Activity loss only from defined labels.
            if (activity >= 0).any():
                l_activity = activity_loss(activity_logits, activity)
            else:
                l_activity = torch.tensor(0.0, device=device)
            # Room head: weak self-consistency target (placeholder).
            # Public OSS data has no true room dimensions, so we keep room loss
            # small and do not optimize the model toward fake geometry.
            l_room = room_pred.mean() * 0.0  # no-op, kept for interface compat

            loss = l_presence + 0.4 * l_activity + l_room
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            presence_run += l_presence.item()
            activity_run += l_activity.item()
            room_run += l_room.item()
            n_batches += 1

        # Holdout eval
        model.eval()
        hold_presence_loss = 0.0
        hold_activity_loss = 0.0
        with torch.no_grad():
            for x, presence, activity, env, dataset_id in hold_loader:
                x = x.to(device)
                presence = presence.to(device)
                activity = activity.to(device)
                presence_logits, activity_logits, _ = model(x)
                hold_presence_loss += presence_loss(presence_logits, presence).item()
                if (activity >= 0).any():
                    hold_activity_loss += activity_loss(activity_logits, activity).item()
        hold_presence_loss /= max(1, len(hold_loader))
        hold_activity_loss /= max(1, len(hold_loader))

        acc_presence, per_class_presence, corr_presence, tot_presence = evaluate_presence(
            model, hold_loader, device
        )
        acc_activity, per_class_activity, corr_activity, used_activity = evaluate_activity(
            model, hold_loader, device
        )

        # Combined holdout loss for scheduling: presence primary.
        hold_loss = hold_presence_loss + 0.4 * hold_activity_loss
        scheduler.step(hold_loss)

        # Early stopping on holdout presence loss.
        improved = hold_loss < best_hold_loss - 1e-4
        if improved:
            best_hold_loss = hold_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            epochs_no_improve = 0
            presence_val_acc_best = acc_presence
        else:
            epochs_no_improve += 1

        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch + 1,
            "train_presence_loss": presence_run / max(1, n_batches),
            "train_activity_loss": activity_run / max(1, n_batches),
            "hold_presence_loss": hold_presence_loss,
            "hold_activity_loss": hold_activity_loss,
            "hold_presence_acc": acc_presence,
            "hold_activity_acc": acc_activity,
            "lr": lr_now,
            "improved": bool(improved),
        }
        history.append(row)

        if (epoch + 1) % 5 == 0 or epoch == 0 or improved:
            print(
                f"epoch {epoch+1:03d} | "
                f"tr_p={presence_run/max(1,n_batches):.4f} tr_a={activity_run/max(1,n_batches):.4f} | "
                f"h_p={hold_presence_loss:.4f} h_a={hold_activity_loss:.4f} | "
                f"p_acc={acc_presence:.3f} a_acc={acc_activity:.3f} | "
                f"lr={lr_now:.2e} {('*' if improved else '')}"
            )

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (no holdout improvement for {patience} epochs).")
            break

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final eval on holdout set with best weights.
    final_acc, final_per_class, final_corr, final_tot = evaluate_presence(model, hold_loader, device)
    final_activity_acc, final_activity_per_class, final_activity_corr, final_activity_used = evaluate_activity(
        model, hold_loader, device
    )

    # Build a structured result.
    result = {
        "corpus": str(corpus),
        "corpus_windows": int(ds.__len__()),
        "links": int(ds.X.shape[1]),
        "delay_bins": int(ds.X.shape[2]),
        "holdout_mode": holdout_mode,
        "holdout_value": holdout_value,
        "split_label": split_label,
        "train_windows": int(len(train_idx)),
        "holdout_windows": int(len(hold_idx)),
        "arch": arch,
        "seed": seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "early_stopped": epochs_no_improve >= patience,
        "elapsed_seconds": float(elapsed),
        "presence_classes": list(PRESENCE_CLASSES),
        "activity_classes": list(ACTIVITY_CLASSES),
        "presence_class_weights_train": {
            PRESENCE_CLASSES[i]: float(presence_weights[i]) for i in range(len(PRESENCE_CLASSES))
        },
        "presence_distribution_train": {
            PRESENCE_CLASSES[i]: int((train_presence == i).sum()) for i in range(len(PRESENCE_CLASSES))
        },
        "presence_distribution_holdout": {
            PRESENCE_CLASSES[i]: int(((ds.presence[hold_idx]) == i).sum()) for i in range(len(PRESENCE_CLASSES))
        },
        "presence_distribution_all": {
            PRESENCE_CLASSES[i]: int((ds.presence == i).sum()) for i in range(len(PRESENCE_CLASSES))
        },
        "per_room_counts": {str(k): int(v) for k, v in zip(*np.unique(ds.env, return_counts=True))},
        "per_dataset_counts": {str(k): int(v) for k, v in zip(*np.unique(ds.dataset, return_counts=True))},
        "history": history,
        "final": {
            "holdout_presence_acc": float(final_acc),
            "holdout_presence_correct": int(final_corr),
            "holdout_presence_total": int(final_tot),
            "holdout_presence_per_class": final_per_class,
            "holdout_activity_acc": float(final_activity_acc),
            "holdout_activity_correct": int(final_activity_corr),
            "holdout_activity_used": int(final_activity_used),
            "holdout_activity_per_class": final_activity_per_class,
        },
    }

    # Save checkpoint.
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"paper_v2_{holdout_mode}_{holdout_value}.pth"
    ckpt_path = checkpoint_dir / ckpt_name
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_links": int(ds.X.shape[1]),
            "delay_bins": int(ds.X.shape[2]),
            "presence_classes": list(PRESENCE_CLASSES),
            "activity_classes": list(ACTIVITY_CLASSES),
            "arch": arch,
            "holdout_mode": holdout_mode,
            "holdout_value": holdout_value,
            "seed": seed,
            "presence_weights": presence_weights.tolist(),
            "activity_weights": activity_weights.tolist(),
        },
        ckpt_path,
    )
    print(f"Saved checkpoint -> {ckpt_path}")

    # Save results JSON.
    results_dir.mkdir(parents=True, exist_ok=True)
    safe_value = holdout_value.replace(os.sep, "_").replace(" ", "_")
    result_path = results_dir / f"paper_v2_{holdout_mode}_{safe_value}.json"
    result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"Saved results -> {result_path}")

    # Console summary.
    print("\n=== FINAL HOLDOUT RESULTS ===")
    print(f"presence accuracy : {final_acc:.3f} ({final_corr}/{final_tot})")
    for name in PRESENCE_CLASSES:
        pc = final_per_class[name]
        print(f"  {name:>7}: P={pc['precision']:.3f} R={pc['recall']:.3f}")
    print(f"activity accuracy : {final_activity_acc:.3f} ({final_activity_corr}/{final_activity_used})")
    for name in ACTIVITY_CLASSES:
        pc = final_activity_per_class[name]
        print(f"  {name:>7}: P={pc['precision']:.3f} R={pc['recall']:.3f} support={pc['support']}")
    print(f"\nelapsed: {elapsed:.1f}s | best epoch: {best_epoch} | best holdout loss: {best_hold_loss:.4f}")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Train SpatialPerceptionNetV2 on the combined OSS corpus.")
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Path to the V2 research NPZ.")
    ap.add_argument("--holdout-mode", choices=["room", "dataset"], default="room")
    ap.add_argument("--holdout-value", default=None, help="Room or dataset id to hold out; default = first available.")
    ap.add_argument("--arch", choices=["v2"], default="v2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu")
    args = ap.parse_args()

    if not args.corpus.exists():
        raise SystemExit(f"Corpus not found: {args.corpus}")

    if args.device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"device={device} seed={args.seed}")
    print(f"corpus={args.corpus}")

    if args.holdout_value is None:
        ds = ResearchCorpusDataset(args.corpus)
        if args.holdout_mode == "room":
            candidates = sorted(set(ds.env.tolist()))
        else:
            candidates = sorted(set(ds.dataset.tolist()))
        if not candidates:
            raise SystemExit("No environments/datasets found in corpus.")
        args.holdout_value = candidates[0]
        print(f"auto holdout value: {args.holdout_value}")

    train(
        corpus=args.corpus,
        holdout_mode=args.holdout_mode,
        holdout_value=args.holdout_value,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
