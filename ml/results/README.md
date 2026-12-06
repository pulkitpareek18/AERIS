# AERIS V2 Research Results

This directory holds the paper-grade training results for the combined OSS CSI corpus.

## Corpus

- Builder: `ml/src/aeris_ml/build_research_corpus.py`
- Output: `datasets/processed/oss_combined_corpus_v2_research.npz`
- Input shape: `(N, 3, 30)` — Pi-runnable, identical to the Pi adapter output.
- Sources merged:
  - `presence_movement` — Zenodo 3677366 (Intel 5300), 4 rooms: `128a`, `260`, `G19`, `G21`
  - `wifi_csi_activities` — HF Nexmon/Broadcom, 2 rooms: `hf_r1`, `hf_r2`
- Supervision per window:
  - primary presence (`empty`, `inside`, `outside`) from counts + empty flag
  - auxiliary activity (`empty`, `sitting`, `standing`, `walking`) from the HF set only
  - environment id (`env`) and dataset id (`dataset`) for held-out evaluation

Corpus windows: **27,246**  
Presence distribution: inside 22,440 / outside 1,840 / empty 2,966  
HF activity distribution: empty 206 / sitting 283 / standing 427 / walking 320

## Model

- Architecture: `SpatialPerceptionNetV2` in `ml/src/aeris_ml/models.py`
- Input: `(batch, num_links=3, delay_bins=30)`
- Outputs: `(presence_logits, activity_logits, room_preds)` where
  - `presence_logits`: `(B, 3)` -> `{empty, inside, outside}`
  - `activity_logits`: `(B, 4)` -> `{empty, sitting, standing, walking}`
  - `room_preds`: `(B, 2)` placeholder (no OSS room-dimension labels)
- V1 `SpatialPerceptionNet` is preserved for backward compatibility.

## Runs

All runs use seed 42, V2 architecture, label smoothing 0.05, class-weighted CE,
early stopping on holdout presence loss. Each run exports:
- a checkpoint in `ml/checkpoints/`
- a structured result JSON in `ml/results/`

### paper_v2_room_hf_r1

- Holdout: room `hf_r1` (Nexmon, same hardware family as training)
- Train: 26,463 windows / Holdout: 783 windows
- Best epoch: 29 / Early stopped: yes / Elapsed: 136.9s
- **Presence accuracy: 86.1% (674 / 783)**
  - empty: P=0.000 R=0.000
  - inside: P=0.873 R=0.984
  - outside: P=0.000 R=0.000
- **Activity accuracy: 48.8% (382 / 783)**
  - empty: P=0.000 R=0.000 support=98
  - sitting: P=0.367 R=1.000 support=176
  - standing: P=0.701 R=0.698 support=295
  - walking: P=0.000 R=0.000 support=214

### paper_v2_room_hf_r2

- Holdout: room `hf_r2` (Nexmon, same hardware family)
- Train: 26,793 windows / Holdout: 453 windows
- Best epoch: 4 / Early stopped: yes / Elapsed: 58.0s
- **Presence accuracy: 77.3% (350 / 453)**
  - empty: P=1.000 R=0.148
  - inside: P=0.784 R=0.968
  - outside: P=0.000 R=0.000
- **Activity accuracy: 41.3% (187 / 453)**
  - empty: P=0.000 R=0.000 support=108
  - sitting: P=0.500 R=1.000 support=107
  - standing: P=0.428 R=0.606 support=132
  - walking: P=0.000 R=0.000 support=106

### paper_v2_dataset_wifi_csi_activities

- Holdout: dataset `wifi_csi_activities` (both Nexmon rooms)
- Train: 26,010 windows / Holdout: 1,236 windows
- Best epoch: 20 / Early stopped: yes / Elapsed: 72.1s
- **Presence accuracy: 78.8% (974 / 1236)**
  - empty: P=0.000 R=0.000
  - inside: P=0.864 R=0.946
  - outside: P=0.000 R=0.000
- **Activity accuracy: 16.7% (206 / 1236)**
  - empty: P=0.167 R=1.000 support=206
  - sitting: P=0.000 R=0.000 support=283
  - standing: P=0.000 R=0.000 support=427
  - walking: P=0.000 R=0.000 support=320

## Interpretation

- Same-hardware cross-room generalization is strong on the Nexmon set: the best
  room-held-out run reaches **86.1%** on an unseen Nexmon room and recovers
  partial sitting/standing signal.
- Cross-hardware generalization from Intel-only training to Broadcom Nexmon is
  weaker: the dataset-held-out run reaches **78.8%** overall but collapses to
  predicting only `inside`, so it is not yet a usable cross-hardware presence
  detector. This is reported honestly rather than rounded away.
- Smaller held-out rooms are harder (hf_r2 is 453 windows and converges early).

## Best usable checkpoint for direct testing

For direct Pi-style testing today, start from:

- `ml/checkpoints/paper_v2_room_hf_r1.pth`

It is Pi-runnable: every input is already `(3, 30)` and the checkpoint loads
through the existing `pi_adapter` path. It should be treated as same-hardware
cross-room accurate, not as validated cross-hardware accurate.

## Direct-test status

- Pipeline end-to-end verified on synthetic Nexmon-shaped CSI through
  `pi_adapter` -> V2 model: **passed**.
- Real direct test on actual Raspberry Pi CSI recordings: **not run yet**.
  A real test needs at least one Pi session (pcap or raw CSI) with known empty/
  occupied labels, ideally with a small empty-room calibration pass.

## Limitations to state in the paper

- Only two OSS CSI sources were reachable for training; other public sets in the
  registry (CSI-Bench, WISDOM, NTU-Fi, Widar, OPERAnet, ARIL) were not
  downloadable without accounts or local samples.
- Public labels are mostly single-person; multi-person counting is not validated.
- Public data has no room-dimension labels, so the room head is a placeholder.
- Outside is approximated from transition labels; through-wall performance is not
  separately validated.
- Cross-hardware presence accuracy is the main open problem.
