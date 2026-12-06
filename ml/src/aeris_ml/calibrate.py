"""One-shot Pi deployment calibration ('autocorrect').

Usage (after collecting ~10s of verified-empty room data from the Pi and
converting it to the same windowed PDP format as the corpus):

    PYTHONPATH=src python -m aeris_ml.calibrate \
        --checkpoint checkpoints/spatial_perception_v1.pth \
        --calibration path/to/empty_room_pdp.npz \
        --room-width 6.0 --room-depth 4.0 \
        --out checkpoints/spatial_perception_calibrated.pth

The calibration NPZ must contain an `X` array of shape (N, num_links, delay_bins)
with the SAME per-window normalization used to build the training corpus
(median/IQR per window). See build_corpus.build_corpus for reference.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from aeris_ml.models import SpatialPerceptionNet, SpatialPerceptionNetV2
from aeris_ml.pi_adapter import _robust_normalize_window


def normalize_pdp(X: np.ndarray) -> np.ndarray:
    """Per-window median/IQR normalization for batched calibration input.

    Each sample ``X[i]`` is normalized independently so the resulting feature space
    matches the per-window normalization the Pi adapter and training pipeline use.
    Do NOT use a single batch-wide statistic here.
    """
    out = np.empty_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        out[i] = _robust_normalize_window(X[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--calibration", required=True,
                    help=                     "NPZ with `X` empty-room PDP windows in the SAME feature space "
                         "as deployment (per-window normalized [N, links, delay_bins]). "
                         "If the file contains raw CSI instead of PDP windows, the "
                         "calibration target is undefined.")
    ap.add_argument("--room-width", type=float, default=None)
    ap.add_argument("--room-depth", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--normalize", action="store_true",
                    help="Apply median/IQR normalization to raw PDP windows")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_arch = ckpt.get("arch")
    if ckpt_arch in (None, "SpatialPerceptionNet", "v1", "baseline"):
        model = SpatialPerceptionNet(delay_bins=ckpt["delay_bins"], num_links=ckpt["num_links"])
    elif ckpt_arch in ("v2", "SpatialPerceptionNetV2"):
        model = SpatialPerceptionNetV2(delay_bins=ckpt["delay_bins"], num_links=ckpt["num_links"])
    else:
        raise ValueError(f"Unsupported checkpoint arch={ckpt_arch!r} for calibration.")
    model.load_state_dict(ckpt["state_dict"])

    data = np.load(args.calibration)
    X = data["X"].astype(np.float32)

    # Safety check: the calibration array must already be in the precise windowed
    # PDP shape the model consumes. Reject a single averaged frame or a raw CSI
    # tensor because those would make the empty-room objective meaningless.
    if X.ndim != 3:
        raise ValueError(
            f"Expected calibration array shape [N, links, delay_bins]; got {list(X.shape)}. "
            "If your NPZ contains raw CSI or a single averaged frame, convert it to "
            "windowed per-window PDP first."
        )

    if args.normalize:
        X = normalize_pdp(X)

    cal = torch.tensor(X, dtype=torch.float32)

    dims = None
    if args.room_width is not None and args.room_depth is not None:
        dims = (args.room_width, args.room_depth)

    losses = model.autocorrect_calibration(
        cal, target_room_dims=dims, epochs=args.epochs, lr=args.lr)

    torch.save({**ckpt, "state_dict": model.state_dict(),
                "calibrated": True, "calibration_losses": losses}, args.out)
    print("Calibration complete:", losses)
    print(f"Saved calibrated model to {args.out}")


if __name__ == "__main__":
    main()
