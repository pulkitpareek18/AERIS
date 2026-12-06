"""AERIS perception models.

This module keeps both the V1 baseline (SpatialPerceptionNet) and the stronger
research-grade architecture (SpatialPerceptionNetV2) so existing live paths keep
working while the paper trains and exports from V2.

Both models accept the canonical Pi-shaped input [batch, num_links, delay_bins]
and produce model-agnostic outputs that the live server, calibrator, and trainer
can consume without adapters.
"""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Shared label space
# ---------------------------------------------------------------------------

# Mutually-exclusive presence states for the primary deployment classifier.
PRESENCE_CLASSES = ("empty", "inside", "outside")

# Auxiliary activity classes contributed by the HF Nexmon set.
# presence_movement rows have no reliable activity label (-1 ignored in loss).
ACTIVITY_CLASSES = ("empty", "sitting", "standing", "walking")
NUM_ACTIVITY_CLASSES = len(ACTIVITY_CLASSES)


# ---------------------------------------------------------------------------
# Small reusable blocks
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """Two 1D convs with a pre-activation residual connection."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.net = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.net(x))


class SEBlock(nn.Module):
    """Squeeze-and-excitation over the time axis for a [B, C, T] tensor."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.net = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 1)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 1), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.net(w).view(b, c, 1)
        return x * w


# ---------------------------------------------------------------------------
# V2: stronger research-grade architecture
# ---------------------------------------------------------------------------

class SpatialPerceptionNetV2(nn.Module):
    """Compact residual 1D-CNN for Wi-Fi presence + auxiliary activity.

    Input:  (batch, num_links, delay_bins)  -- e.g. (B, 3, 30) from the Pi.
    Outputs, as a tuple:
      presence_logits : (B, 3)  -> {empty, inside, outside}
      activity_logits : (B, 4)  -> {empty, sitting, standing, walking}
      room_preds      : (B, 2)  -> [width, depth] placeholder (no OSS room-dim labels)

    The activity head is trained only where labels exist (auxiliary task), so the
    same checkpoint can be trained on the combined OSS corpus and still exported
    for Pi deployment without adapters.

    IMPORTANT: the forward signature is (presence, activity, room) so it is
    backward-compatible with any live path that unpacks the model tuple. V1
    returned (room, presence) only; V2 returns (presence, activity, room).
    """

    def __init__(
        self,
        delay_bins: int,
        num_links: int = 3,
        channels: int = 48,
        num_blocks: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.delay_bins = delay_bins
        self.num_links = num_links

        self.input_proj = nn.Sequential(
            nn.Conv1d(num_links, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )

        blocks = []
        for i in range(num_blocks):
            dilation = 1 if i == 0 else 2
            blocks.append(ResidualBlock(channels, kernel_size=3, dilation=dilation))
            blocks.append(SEBlock(channels))
            if i < num_blocks - 1:
                blocks.append(nn.MaxPool1d(2))
        self.encoder = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.presence_head = nn.Linear(channels * 2, len(PRESENCE_CLASSES))
        self.activity_head = nn.Linear(channels * 2, NUM_ACTIVITY_CLASSES)
        self.room_head = nn.Sequential(
            nn.Linear(channels * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.input_proj(x)
        z = self.encoder(z)
        feats = self.head(z).view(z.size(0), -1)
        presence_logits = self.presence_head(feats)
        activity_logits = self.activity_head(feats)
        room_preds = self.room_head(feats)
        return presence_logits, activity_logits, room_preds

    # ------------------------------------------------------------------
    # Compatibility helpers shared with the live/calibrate path
    # ------------------------------------------------------------------

    def counts_from_logits(self, presence_logits: torch.Tensor) -> torch.Tensor:
        """Convert presence logits to (inside, outside) soft counts for the dashboard."""
        probs = torch.softmax(presence_logits, dim=-1)
        inside = probs[:, PRESENCE_CLASSES.index("inside")]
        outside = probs[:, PRESENCE_CLASSES.index("outside")]
        return torch.stack([inside, outside], dim=-1)

    @torch.no_grad()
    def predict(self, pdp_input: torch.Tensor):
        """Inference helper -> (room_dims, presence_probs, (inside, outside))."""
        self.eval()
        presence_logits, _, room_dims = self.forward(pdp_input)
        probs = torch.softmax(presence_logits, dim=-1)
        return room_dims, probs, self.counts_from_logits(presence_logits)

    def autocorrect_calibration(
        self,
        calibration_pdp: torch.Tensor,
        target_room_dims: Union[Tuple[float, float], None] = None,
        epochs: int = 50,
        lr: float = 1e-4,
        device: Union[torch.device, str, None] = None,
    ) -> dict:
        """
        Few-shot domain adaptation for a new Pi deployment room.

        Feed ~10 seconds of *verified empty room* PDP windows from the Pi.
        The presence_head is FROZEN (so the empty/inside/outside physics learned
        from the open-source corpus is preserved), while the spatial encoder and
        room_head are fine-tuned so the model re-learns this room's static
        background reflections and pushes empty-room predictions toward 'empty'.

        IMPORTANT: ``calibration_pdp`` must be in the SAME per-window normalized
        feature space the deployment adapter produces (shape ``[N, links, delay_bins]``
        or a single window ``[links, delay_bins]``). If you pass raw CSI, an
        amplitude-only tensor, or a differently-normalized PDP, the empty-room
        objective is optimizing a different distribution than deployment sees and the
        calibration will not help the live classifier.
        """
        if device is None:
            device = next(self.parameters()).device
        device = torch.device(device)
        x = calibration_pdp.to(device, dtype=torch.float32)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(
                f"Expected calibration tensor shape [N, links, delay_bins] or [links, delay_bins]; "
                f"got {list(x.shape)}. Do not pass raw CSI or un-windowed features here."
            )

        for p in self.parameters():
            p.requires_grad = False
        for p in self.input_proj.parameters():
            p.requires_grad = True
        for p in self.encoder.parameters():
            p.requires_grad = True
        for p in self.room_head.parameters():
            p.requires_grad = True

        trainable = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)
        mse = nn.MSELoss()
        ce = nn.CrossEntropyLoss()

        empty_class = PRESENCE_CLASSES.index("empty")
        empty_targets = torch.full((x.size(0),), empty_class, dtype=torch.long, device=device)

        if target_room_dims is not None:
            room_target = torch.tensor(
                [list(target_room_dims)] * x.size(0), dtype=torch.float32, device=device
            )
        else:
            self.eval()
            with torch.no_grad():
                _, _, room_pred = self.forward(x)
                room_target = room_pred.detach()

        self.train()
        if x.size(0) == 1:
            # BatchNorm1d raises ValueError on batch_size == 1 in train mode.
            for mod in self.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        last = {}
        for _ in range(epochs):
            optimizer.zero_grad()
            presence_logits, _, pred_room = self.forward(x)
            loss_room = mse(pred_room, room_target)
            loss_empty = ce(presence_logits, empty_targets)
            loss = loss_room + loss_empty
            loss.backward()
            optimizer.step()
            last = {
                "room_loss": float(loss_room.item()),
                "empty_loss": float(loss_empty.item()),
                "total_loss": float(loss.item()),
            }

        for p in self.input_proj.parameters():
            p.requires_grad = False
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.room_head.parameters():
            p.requires_grad = False
        self.eval()
        return last


# ---------------------------------------------------------------------------
# V1 baseline kept for backward compatibility
# ---------------------------------------------------------------------------

class SpatialPerceptionNet(nn.Module):
    """
    Simultaneous Room Dimension Estimation and Through-Wall presence sensing.

    Uses the Time-Domain Power Delay Profile (PDP) as input.
    Input tensor shape: (batch, num_links, delay_bins).

    Outputs:
      room_dims        : (batch, 2) -> [width, depth] regression
      presence_logits  : (batch, 3) -> {empty, inside, outside} classification
    """

    def __init__(self, delay_bins: int, num_links: int = 1):
        super().__init__()
        self.delay_bins = delay_bins
        self.num_links = num_links

        self.spatial_encoder = nn.Sequential(
            nn.Conv1d(num_links, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.AdaptiveAvgPool1d(1),
        )

        self.room_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)
        )
        self.presence_head = nn.Linear(64, len(PRESENCE_CLASSES))

    def forward(self, pdp_input: torch.Tensor):
        features = self.spatial_encoder(pdp_input)
        features = features.view(features.size(0), -1)
        room_dims = self.room_head(features)
        presence_logits = self.presence_head(features)
        return room_dims, presence_logits

    def counts_from_logits(self, presence_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(presence_logits, dim=-1)
        inside = probs[:, PRESENCE_CLASSES.index("inside")]
        outside = probs[:, PRESENCE_CLASSES.index("outside")]
        return torch.stack([inside, outside], dim=-1)

    @torch.no_grad()
    def predict(self, pdp_input: torch.Tensor):
        self.eval()
        room_dims, logits = self.forward(pdp_input)
        probs = torch.softmax(logits, dim=-1)
        return room_dims, probs, self.counts_from_logits(logits)

    def autocorrect_calibration(
        self,
        calibration_pdp: torch.Tensor,
        target_room_dims: Union[Tuple[float, float], None] = None,
        epochs: int = 50,
        lr: float = 1e-4,
        device: Union[torch.device, str, None] = None,
    ) -> dict:
        if device is None:
            device = next(self.parameters()).device
        device = torch.device(device)
        x = calibration_pdp.to(device, dtype=torch.float32)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(
                f"Expected calibration tensor shape [N, links, delay_bins] or [links, delay_bins]; "
                f"got {list(x.shape)}. Do not pass raw CSI or un-windowed features here."
            )

        for p in self.parameters():
            p.requires_grad = False
        for p in self.spatial_encoder.parameters():
            p.requires_grad = True
        for p in self.room_head.parameters():
            p.requires_grad = True

        trainable = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)
        mse = nn.MSELoss()
        ce = nn.CrossEntropyLoss()

        empty_class = PRESENCE_CLASSES.index("empty")
        empty_targets = torch.full((x.size(0),), empty_class, dtype=torch.long, device=device)

        if target_room_dims is not None:
            room_target = torch.tensor(
                [list(target_room_dims)] * x.size(0), dtype=torch.float32, device=device
            )
        else:
            self.eval()
            with torch.no_grad():
                room_target = self.room_head(
                    self.spatial_encoder(x).view(x.size(0), -1)
                ).detach()

        self.train()
        if x.size(0) == 1:
            # BatchNorm1d raises ValueError on batch_size == 1 in train mode.
            for mod in self.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        last = {}
        for _ in range(epochs):
            optimizer.zero_grad()
            pred_room, pred_logits = self.forward(x)
            loss_room = mse(pred_room, room_target)
            loss_empty = ce(pred_logits, empty_targets)
            loss = loss_room + loss_empty
            loss.backward()
            optimizer.step()
            last = {
                "room_loss": float(loss_room.item()),
                "empty_loss": float(loss_empty.item()),
                "total_loss": float(loss.item()),
            }

        for p in self.spatial_encoder.parameters():
            p.requires_grad = False
        for p in self.room_head.parameters():
            p.requires_grad = False
        self.eval()
        return last
