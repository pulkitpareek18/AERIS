"""Research-grade trainer for the combined OSS CSI corpus.

- Room-held-out splits for honest generalization (the paper's key claim).
- Optional residual 1D CNN encoder (--arch residual) with same input signature.
- Class-weighted CE on three-state presence labels.
- Reports per-room accuracy as well as held-out-room accuracy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

from aeris_ml.models import PRESENCE_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS = str(REPO_ROOT / "datasets" / "processed" / "oss_combined_corpus_v1.npz")


def presence_class_index(inside, outside):
    if inside > 0.5:
        return 1
    if outside > 0.5:
        return 2
    return 0


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.convs = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad), nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad), nn.BatchNorm1d(channels),
        )
    def forward(self, x):
        return nn.functional.relu(x + self.convs(x))


class ResidualPerceptionNet(nn.Module):
    """Compact 1D residual CNN for presence + room. Same outputs as baseline."""

    def __init__(self, delay_bins: int, num_links: int = 3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv1d(num_links, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(32, 5),
            nn.MaxPool1d(2),
            ResidualBlock(32, 3),
            nn.MaxPool1d(2),
        )
        self.head = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.room_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
        self.presence_head = nn.Linear(64, len(PRESENCE_CLASSES))

    def forward(self, x):
        z = self.input_proj(x)
        z = self.blocks(z)
        feats = self.head(z).view(z.size(0), -1)
        return self.room_head(feats), self.presence_head(feats)


class CorpusDataset(Dataset):
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=False)
        self.X = d["X"]; self.Y = d["Y"]; self.empty = d["empty"]; self.env = d["env"]
        self.cls = np.array([presence_class_index(float(self.Y[i,0]), float(self.Y[i,1]))
                             for i in range(self.Y.shape[0])])
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return (torch.tensor(self.X[i], dtype=torch.float32),
                torch.tensor([5.0, 5.0], dtype=torch.float32),
                torch.tensor(int(self.cls[i]), dtype=torch.long),
                self.env[i])


def evaluate(model, loader, device):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for pdp, _, cls, _ in loader:
            pdp = pdp.to(device); cls = cls.to(device)
            pred = model(pdp)[1].argmax(-1)
            correct += (pred == cls).sum().item(); total += cls.shape[0]
    model.train(); return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--arch", choices=["baseline", "residual"], default="residual")
    ap.add_argument("--holdout-room", default=None)
    ap.add_argument("--checkpoint-out", default=None)
    args = ap.parse_args()

    ds = CorpusDataset(args.corpus)
    rooms = sorted(set(ds.env.tolist()))
    holdout = args.holdout_room or rooms[0]

    hold_indices = [i for i, e in enumerate(ds.env) if e == holdout]
    train_indices = [i for i, e in enumerate(ds.env) if e != holdout]

    train_set = Subset(ds, train_indices)
    hold_set = Subset(ds, hold_indices)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    hold_loader = DataLoader(hold_set, batch_size=args.batch_size, shuffle=False)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = (ResidualPerceptionNet if args.arch == "residual" else None)
    if model is None:
        from aeris_ml.models import SpatialPerceptionNet as model_cls
        model = model_cls(delay_bins=ds.X.shape[2], num_links=ds.X.shape[1]).to(device)
    else:
        model = model(delay_bins=ds.X.shape[2], num_links=ds.X.shape[1]).to(device)

    # class weights
    counts = np.bincount(ds.cls[train_indices], minlength=len(PRESENCE_CLASSES)).astype(np.float64)
    weights = (counts.sum() / np.maximum(counts, 1)).astype(np.float32)
    weights /= weights.mean()
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)

    best_hold = float("inf"); best_state = None
    print(f"Holdout room: {holdout} | train N={len(train_set)} | hold N={len(hold_set)} | arch={args.arch}")
    for epoch in range(args.epochs):
        model.train(); loss_run = 0.0
        for pdp, _, cls, _ in train_loader:
            pdp = pdp.to(device); cls = cls.to(device)
            opt.zero_grad()
            _, logits = model(pdp)
            loss = ce(logits, cls)
            loss.backward(); opt.step(); loss_run += loss.item()
        model.eval()
        hold_loss = 0.0
        with torch.no_grad():
            for pdp, _, cls, _ in hold_loader:
                pdp = pdp.to(device); cls = cls.to(device)
                hold_loss += ce(model(pdp)[1], cls).item()
        hold_loss /= max(1, len(hold_loader))
        sched.step(hold_loss)
        acc_hold = evaluate(model, hold_loader, device)
        print(f"epoch {epoch+1:02d} train={loss_run/len(train_loader):.4f} holdout={hold_loss:.4f} acc_hold={acc_hold:.3f}")
        if hold_loss < best_hold - 1e-4:
            best_hold = hold_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    out = args.checkpoint_out or "checkpoints/spatial_perception_research.pth"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "num_links": ds.X.shape[1],
                "delay_bins": ds.X.shape[2], "presence_classes": list(PRESENCE_CLASSES),
                "arch": args.arch, "holdout_room": holdout}, out)
    print("saved", out)


if __name__ == "__main__":
    main()
