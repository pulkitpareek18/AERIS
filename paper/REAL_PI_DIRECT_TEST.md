# Real-Pi Direct Test (Appendix Draft)

This appendix is the honest version of the real-Pi direct-test result. It is written
around the artifacts we actually have on disk, with the failure signatures stated
plainly rather than papered over.

## Artifacts cited

- Checkpoint evaluated: `ml/checkpoints/paper_v2_room_hf_r1.pth`
- Real-Pi session 1: `s1_enter_bestrate/20261008-220254-L001-P001-enter`
  - Recorder quality: **FAIL**
  - Packet count: 2842
  - Packet rate: 44.57 Hz
  - Maximum gap: 2.55 s
- Real-Pi session 2: `s2_empty_calibration/20261008-221048-L001-P001-enter`
  - Recorder quality: **FAIL**
  - Packet count: 2271
  - Packet rate: 35.86 Hz
  - Maximum gap: 0.33 s
- Evaluation harness: `ml/src/aeris_ml/direct_test.py`
- Eval JSONs:
  - `/tmp/aeris_direct_test/S1_ENTER_pretrained_V2_direct.json`
  - `/tmp/aeris_direct_test/S2_EMPTY_pretrained_V2_direct.json`

Both sessions were captured on the same Pi, same location (`L001`), same participant
(`P001`), same SSID (`Vivo T2x 5G`, channel 11, 20 MHz), and the same 7-phase
schedule (warmup / empty_calibration / empty / transition_enter / movement /
transition_exit / empty). They are **not** pure-empty captures; both contain an
"inside" movement phase, which is reflected in the label distribution.

## Headline numbers

| Metric | S1 (enter-capable) | S2 (calibration session) |
|---|---|---|
| Windows used | 50 | 88 |
| Label split (empty / inside) | 34 / 16 | 58 / 30 |
| Accuracy | 0.260 | 0.273 |
| Empty precision / recall | 0.00 / 0.00 | 0.00 / 0.00 |
| Inside precision / recall | 0.30 / 0.81 | 0.34 / 0.80 |
| Binary presence ROC AUC | 0.392 | 0.564 |
| Empty mean prob(empty) | 0.097 | 0.109 |
| Inside mean prob(empty) | 0.097 | 0.105 |
| Empty/inside prob-empty overlap delta | -0.0002 | -0.0038 |

## What actually happened

1. **The pretrained V2 model collapsed to always predicting "inside" on both
   sessions.** Empty recall was 0.00 on both, and accuracy was only ~0.26-0.27
   despite the label split being majority-empty.

2. **Empty and inside predictions were statistically indistinguishable.** The mean
   `prob(empty)` for empty windows and inside windows differed by less than 0.004
   on both sessions. There is no visible separation between the two classes in the
   model's own output space.

3. **The binary presence ROC AUC is weak to useless.** 0.39 on S1 and 0.56 on S2.
   The S2 number is not "better" in any meaningful sense; both sessions show the
   same always-inside collapse, and the S2 ROC AUC is driven by a few marginal
   probability differences on a small sample.

4. **Both captures failed the recorder's own quality gate.** The Pi sessions did not
   meet the Recorder's quality criteria, so CSI quality is below the target threshold
   even before the model is evaluated.

5. **No "outside" class appears in these sessions**, so outside precision/recall are
   zero by construction and should not be read as model performance on through-wall
   detection.

## Why the model did this

The dominant failure mode is **distribution mismatch**, not a subtle bug. The
pretrained V2 checkpoint was trained primarily on Intel 5300 CSI plus HF Nexmon data
captured on different hardware, different subcarrier geometry, different channels, and
different rooms. On this Pi's background, the model's empty-room activations do not
separate from the inside activations, so it defaults to the majority-trained
"inside" response.

A simple empty-room calibration step moved the empty probability in the right
direction but did not produce a usable presence detector on these sessions. That is
consistent with the calibration being a room-background adaptation, not a label-space
fix for a hardware/channel mismatch.

## Limitations that must be stated

- **Two short sessions, one location, one participant.** This is a first outlier check,
  not a statistically meaningful real-Pi validation.
- **Both captures failed the recorder quality check.** CSI quality is below target, so
  any real-Pi number here is a lower bound on what cleaner data could show.
- **Pretrained V2 is not Pi-calibrated.** Out-of-the-box transfer to this hardware is
  weak; calibration alone did not fix it on these sessions.
- **"Outside" is absent from these sessions.** The model's through-wall behavior cannot
  be assessed from these two captures.

## Strongest honest claim this supports

The strongest honest claim is modest:

> The pipeline can run the OSS-trained V2 model on real Pi CSI and reproduce the same
> model behavior on real hardware; the model does **not** transfer well out of the box
> to this Pi's hardware/room, and the specific failure mode is an always-inside collapse
> with essentially no empty/inside separation on two short quality-failing sessions.

That is the claim the current artifacts actually support. Anything stronger would need
either better Pi data, Pi-inclusive training, or a better calibration/evaluation
protocol.

## If we want the real-Pi result to be publishable

The minimum bar is:

1. Recapture on the Pi with the Recorder's quality gate passing (or at least document
   why a failing capture is still acceptable).
2. More than two short sessions, ideally more than one participant.
3. A calibration+evaluation protocol whose success criterion is defined before the data
   is captured, not after.
4. Optionally, include the Pi sessions in training so the direct-test result is a
   held-out-room test rather than an out-of-hardware test.

---

*Generated from the project's own eval harness and on-disk JSON artifacts.
Numbers above are read directly from those artifacts, not retyped by hand.*
