from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - python3 without venv torch
    torch = None

from aeris_ml.datasets.hf_csi_activities import iter_hf_csi_pdfs
from aeris_ml.labels import CommonLabel
from aeris_ml.pi_adapter import _robust_normalize_window, adapt_pi_csi_window
from aeris_ml.schema import CsiRecord


def _ipv4_udp_packet(payload: bytes) -> bytes:
    ethernet = b"\xaa" * 6 + b"\xbb" * 6 + b"\x08\x00"
    total_length = 20 + 8 + len(payload)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_length,
        0,
        0,
        64,
        17,
        0,
        b"\x0a\x00\x00\x01",
        b"\x0a\x00\x00\x02",
    )
    udp = struct.pack("!HHHH", 12345, 5500, 8 + len(payload), 0)
    return ethernet + ip + udp + payload


def _nexmon_payload(sequence: int, values: np.ndarray) -> bytes:
    source = bytes.fromhex("001122334455")
    header = b"\x11\x11" + source + struct.pack("<HHHH", sequence, 0, 0x1000, 0x4345)
    pairs = np.column_stack([values.astype("<i2"), np.zeros(values.shape[0], dtype="<i2")])
    return header + pairs.astype("<i2").tobytes()


class TestAdapterAndDatasets(unittest.TestCase):
    def test_robust_normalize_window_requires_2d_and_matches_scalar_stats(self) -> None:
        raw = np.arange(90, dtype=np.float32).reshape(3, 30)
        norm = _robust_normalize_window(raw)
        self.assertEqual(norm.shape, (3, 30))
        self.assertEqual(norm.dtype, np.float32)
        expected_med = float(np.median(raw))
        expected_iqr = float(np.percentile(raw, 75) - np.percentile(raw, 25))
        np.testing.assert_allclose(norm, (raw - expected_med) / expected_iqr, rtol=1e-5, atol=1e-5)

        with self.assertRaises(ValueError):
            _robust_normalize_window(np.zeros((2, 3, 30), dtype=np.float32))

    def test_adapt_pi_csi_window_handles_1_2_3_links(self) -> None:
        rng = np.random.default_rng(7)
        for links in (1, 2, 3):
            csi = (rng.normal(size=(10, links, 64)) + 1j * rng.normal(size=(10, links, 64))).astype(
                np.complex64
            )
            out = adapt_pi_csi_window(csi)
            self.assertEqual(out.shape, (3, 30))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out)))

    def test_hf_csi_activities_loader(self) -> None:
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arr = (rng.normal(size=(4, 150, 64)) + 1j * rng.normal(size=(4, 150, 64))).astype(
                np.complex64
            )
            np.save(root / "r1_walking_1.npy", arr)
            np.save(root / "r1_empty_1.npy", arr)
            rows = list(iter_hf_csi_pdfs(root, window_t=100, step_t=50))
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["presence"] for r in rows}, {"empty", "inside"})
            self.assertTrue(all(r["pdp"].shape == (4, 64) for r in rows))


@unittest.skipIf(torch is None, "PyTorch is not installed in this Python interpreter")
class TestV2ModelsCalibrationAndEval(unittest.TestCase):
    def test_v1_and_v2_forward_and_calibration(self) -> None:
        from aeris_ml.models import SpatialPerceptionNet, SpatialPerceptionNetV2

        x = torch.randn(4, 3, 30)
        v1 = SpatialPerceptionNet(delay_bins=30, num_links=3)
        rd1, logits1 = v1(x)
        self.assertEqual(tuple(rd1.shape), (4, 2))
        self.assertEqual(tuple(logits1.shape), (4, 3))
        v1_losses = v1.autocorrect_calibration(x, target_room_dims=(5.0, 4.0), epochs=2)
        self.assertIn("total_loss", v1_losses)
        self.assertTrue(all(not p.requires_grad for p in v1.spatial_encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in v1.room_head.parameters()))

        v2 = SpatialPerceptionNetV2(delay_bins=30, num_links=3)
        p_logits, a_logits, rd2 = v2(x)
        self.assertEqual(tuple(p_logits.shape), (4, 3))
        self.assertEqual(tuple(a_logits.shape), (4, 4))
        self.assertEqual(tuple(rd2.shape), (4, 2))

        rd_pred, probs, counts = v2.predict(x)
        self.assertEqual(tuple(rd_pred.shape), (4, 2))
        self.assertEqual(tuple(probs.shape), (4, 3))
        self.assertEqual(tuple(counts.shape), (4, 2))

        # Batched calibration
        v2_losses = v2.autocorrect_calibration(x, target_room_dims=(6.0, 4.0), epochs=2)
        self.assertIn("empty_loss", v2_losses)
        # Single-window calibration must not crash in BatchNorm1d
        single = torch.randn(3, 30)
        v2_single_losses = v2.autocorrect_calibration(single, epochs=2)
        self.assertIn("total_loss", v2_single_losses)
        self.assertFalse(v2.training)

    def test_calibrate_cli_supports_v2_and_validates_shape(self) -> None:
        from aeris_ml.calibrate import main as calibrate_main, normalize_pdp
        from aeris_ml.models import SpatialPerceptionNetV2

        raw_batch = np.random.default_rng(3).normal(size=(5, 3, 30)).astype(np.float32)
        norm_batch = normalize_pdp(raw_batch)
        self.assertEqual(norm_batch.shape, (5, 3, 30))
        np.testing.assert_allclose(norm_batch[0], _robust_normalize_window(raw_batch[0]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_in = root / "v2.pth"
            ckpt_out = root / "v2_cal.pth"
            cal_npz = root / "cal.npz"
            bad_npz = root / "bad.npz"

            model = SpatialPerceptionNetV2(delay_bins=30, num_links=3)
            torch.save(
                {"state_dict": model.state_dict(), "delay_bins": 30, "num_links": 3, "arch": "v2"},
                ckpt_in,
            )
            np.savez(cal_npz, X=raw_batch)
            np.savez(bad_npz, X=raw_batch[0])  # 2D should be rejected before normalize

            old_argv = sys.argv
            try:
                sys.argv = [
                    "calibrate",
                    "--checkpoint", str(ckpt_in),
                    "--calibration", str(bad_npz),
                    "--normalize",
                    "--out", str(ckpt_out),
                ]
                with self.assertRaises(ValueError) as ctx:
                    calibrate_main()
                self.assertIn("Expected calibration array shape", str(ctx.exception))

                sys.argv = [
                    "calibrate",
                    "--checkpoint", str(ckpt_in),
                    "--calibration", str(cal_npz),
                    "--normalize",
                    "--epochs", "2",
                    "--out", str(ckpt_out),
                ]
                calibrate_main()
            finally:
                sys.argv = old_argv

            saved = torch.load(ckpt_out, map_location="cpu")
            self.assertTrue(saved["calibrated"])
            self.assertEqual(saved["arch"], "v2")

    def test_live_server_rejects_v2_checkpoint_loudly(self) -> None:
        from aeris_ml.models import SpatialPerceptionNetV2

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "v2.pth"
            model = SpatialPerceptionNetV2(delay_bins=30, num_links=3)
            torch.save(
                {"state_dict": model.state_dict(), "delay_bins": 30, "num_links": 3, "arch": "v2"},
                ckpt_path,
            )
            env = dict(os.environ)
            ml_src = str(Path(__file__).resolve().parents[1] / "src")
            env["PYTHONPATH"] = ml_src
            env["AERIS_CHECKPOINT"] = str(ckpt_path)
            proc = subprocess.run(
                [sys.executable, "-c", "import aeris_ml.live_server"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("CheckpointArchitectureError", proc.stderr)

    def test_direct_test_window_alignment_and_rocauc(self) -> None:
        from aeris_ml.direct_test import (
            _binary_roc_auc,
            _collect_labeled_windows,
            _predict_probs,
            main as direct_test_main,
        )
        from aeris_ml.models import SpatialPerceptionNetV2

        # Exact ROC AUC including ties
        pos = np.array([True, False, True, False, True])
        scores = np.array([0.9, 0.5, 0.5, 0.1, 0.8])
        # Pairs (pos, neg): (0.9 vs 0.5, 0.1)->2; (0.5 vs 0.5, 0.1)->1.5; (0.8 vs 0.5, 0.1)->2 => 5.5 / 6
        self.assertAlmostEqual(_binary_roc_auc(pos, scores), 5.5 / 6.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "20261008-120000-L001-P001-enter"
            session.mkdir()

            # Build 10s of packets at 20 Hz; warmup (0..2s) is unlabeled, then empty (2..5s), inside (5..9s)
            pcap_header = b"\xd4\xc3\xb2\xa1" + struct.pack("<HHIIII", 2, 4, 0, 0, 65535, 1)
            records = []
            values = np.arange(1, 65, dtype=np.int16)
            for idx in range(200):
                ts = 100.0 + idx * 0.05
                packet = _ipv4_udp_packet(_nexmon_payload(idx + 1, values + (idx % 5)))
                sec = int(ts)
                usec = int(round((ts - sec) * 1_000_000))
                records.append(struct.pack("<IIII", sec, usec, len(packet), len(packet)) + packet)
            (session / "capture.pcap").write_bytes(pcap_header + b"".join(records))
            (session / "metadata.json").write_text(
                json.dumps({"session_id": session.name, "walking_type": "enter"}),
                encoding="utf-8",
            )
            (session / "labels.csv").write_text(
                "phase_index,label,start_s,end_s\n"
                "0,warmup_unlabeled,0.0,2.0\n"
                "1,empty,2.0,5.0\n"
                "2,movement,5.0,9.0\n",
                encoding="utf-8",
            )
            (session / "quality.json").write_text(
                json.dumps({"quality_status": "PASS", "quality_pass": True}),
                encoding="utf-8",
            )

            ckpt_path = root / "v2.pth"
            out_json = root / "out.json"
            model = SpatialPerceptionNetV2(delay_bins=30, num_links=3)
            torch.save(
                {"state_dict": model.state_dict(), "delay_bins": 30, "num_links": 3, "arch": "v2"},
                ckpt_path,
            )

            from aeris_ml.datasets.aeris_pcap import AerisPcapDataset
            record = next(AerisPcapDataset(session).iter_recordings())
            windows, centers, y_true, total = _collect_labeled_windows(record, session, label_mode="csv")
            self.assertGreater(total, len(windows))  # unlabeled warmup windows were skipped
            self.assertTrue(np.all(centers >= 2.0))
            self.assertEqual(len(windows), y_true.size)
            probs = _predict_probs(model, windows)
            self.assertEqual(probs.shape[0], y_true.size)

            old_argv = sys.argv
            try:
                sys.argv = [
                    "direct_test",
                    "--checkpoint", str(ckpt_path),
                    "--session-dir", str(session),
                    "--label-mode", "csv",
                    "--out", str(out_json),
                ]
                direct_test_main()
            finally:
                sys.argv = old_argv

            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["n_windows_used"], len(windows))
            self.assertEqual(res["n_windows_total"], total)
            self.assertEqual(res["radio"]["channel"], 0x1000)


if __name__ == "__main__":
    unittest.main()
