#!/usr/bin/env python3
"""
AMC Phase 3 — Reusable Preprocessing & Inference Module

Loads the existing trained PyTorch checkpoint (models/checkpoints/best_amc_cnn.pt)
without modifying, retraining, or overwriting it.

Preprocessing contract (MUST match dataset/generate_dataset.py exactly):
    frame / sqrt(mean(|frame|^2) + 1e-12)
where |frame|^2 = I^2 + Q^2 for a [2, 1024] complex baseband I/Q frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import AMCCNN1D

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "best_amc_cnn.pt"
EXPECTED_CLASSES: List[str] = ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM"]
EXPECTED_SHAPE: Tuple[int, int] = (2, 1024)
NORM_EPS = 1e-12


def normalize_iq(frame: np.ndarray) -> np.ndarray:
    """
    Apply per-example unit RMS power normalization matching Phase 2 training:
        frame / sqrt(mean(I^2 + Q^2) + 1e-12)

    Accepts array-like of shape (2, 1024) and returns float32 (2, 1024).
    """
    arr = np.asarray(frame, dtype=np.float32)
    if arr.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Expected I/Q frame shape {EXPECTED_SHAPE}, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input I/Q frame contains NaN or Inf values.")

    # |frame|^2 = I^2 + Q^2 computed in float64 for numerical stability
    i_ch = arr[0].astype(np.float64)
    q_ch = arr[1].astype(np.float64)
    rms = float(np.sqrt(np.mean(i_ch * i_ch + q_ch * q_ch) + NORM_EPS))
    return (arr / rms).astype(np.float32)


@dataclass
class PredictionResult:
    """Structured inference output for one [2, 1024] I/Q frame."""

    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "predicted_class": self.predicted_class,
            "predicted_index": self.predicted_index,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
            "latency_ms": self.latency_ms,
        }


class AMCPredictor:
    """
    Loads the trained AMCCNN1D checkpoint once and serves fast continuous
    inference on single [2, 1024] I/Q frames.
    """

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
        device: str = "cpu",
        warmup: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained checkpoint not found: {self.checkpoint_path}"
            )

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )

        self.class_names: List[str] = list(ckpt.get("class_names", EXPECTED_CLASSES))
        num_classes = int(ckpt.get("num_classes", len(self.class_names)))
        dropout = float(ckpt.get("dropout", 0.3))
        self.checkpoint_epoch: int = int(ckpt.get("epoch", -1))
        self.checkpoint_val_acc: Optional[float] = (
            float(ckpt["val_acc"]) if "val_acc" in ckpt else None
        )
        self.checkpoint_val_loss: Optional[float] = (
            float(ckpt["val_loss"]) if "val_loss" in ckpt else None
        )
        self.parameter_count: int = int(ckpt.get("parameter_count", 0))
        self.preprocessing_note: str = str(
            ckpt.get("preprocessing", "Per-example unit RMS power")
        )

        self.model = AMCCNN1D(num_classes=num_classes, dropout=dropout).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        if warmup:
            self._warmup()

    @torch.no_grad()
    def _warmup(self) -> None:
        dummy = torch.zeros((1, EXPECTED_SHAPE[0], EXPECTED_SHAPE[1]), dtype=torch.float32, device=self.device)
        _ = self.model(dummy)

    @torch.no_grad()
    def predict(self, frame: np.ndarray, normalize: bool = True) -> PredictionResult:
        """
        Classify a single [2, 1024] I/Q frame.

        Args:
            frame: NumPy array of shape (2, 1024), channel 0 = I, channel 1 = Q.
            normalize: Apply exact per-example unit RMS normalization (default True).

        Returns:
            PredictionResult with predicted class, probabilities, confidence, latency_ms.
        """
        t0 = time.perf_counter()

        processed = normalize_iq(frame) if normalize else np.asarray(frame, dtype=np.float32)
        if processed.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"Expected I/Q frame shape {EXPECTED_SHAPE}, got {processed.shape}."
            )

        tensor = torch.from_numpy(processed).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        prob_map = {
            name: float(probs[i]) for i, name in enumerate(self.class_names)
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            predicted_class=pred_class,
            predicted_index=pred_idx,
            confidence=confidence,
            probabilities=prob_map,
            latency_ms=latency_ms,
        )


def _self_test() -> int:
    print("AMC Phase 3 — AMCPredictor Verification")
    predictor = AMCPredictor(device="cpu")
    print(f"  Checkpoint : {predictor.checkpoint_path}")
    print(f"  Device     : {predictor.device}")
    print(f"  Epoch      : {predictor.checkpoint_epoch} (val_acc={predictor.checkpoint_val_acc*100:.2f}%)")
    print(f"  Classes    : {predictor.class_names}")
    print(f"  Preproc    : {predictor.preprocessing_note}")

    data_dir = PROJECT_ROOT / "dataset" / "data"
    x_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(data_dir / "y_test.npy")
    s_test = np.load(data_dir / "snr_test.npy")

    print("\nSingle-frame predictions (high-SNR sample per class from untouched test split):")
    latencies: List[float] = []
    correct = 0
    for cls_idx, cls_name in enumerate(predictor.class_names):
        matches = np.where((y_test == cls_idx) & (s_test >= 12.0))[0]
        idx = int(matches[0])
        # Test arbitrary gain scaling to prove per-example RMS normalization works identically
        raw_frame = np.asarray(x_test[idx], dtype=np.float32) * 3.7
        res = predictor.predict(raw_frame, normalize=True)
        latencies.append(res.latency_ms)
        ok = res.predicted_class == cls_name
        correct += int(ok)
        probs_str = " ".join(f"{k}:{v*100:4.1f}%" for k, v in res.probabilities.items())
        print(
            f"  True={cls_name:<6} SNR={s_test[idx]:+4.0f}dB -> "
            f"Pred={res.predicted_class:<6} ({res.confidence*100:5.1f}%) "
            f"[{'OK' if ok else 'MISS'}] | {res.latency_ms:5.2f} ms | {probs_str}"
        )

    # Continuous unscaled check (25 frames)
    for idx in range(25):
        r = predictor.predict(np.asarray(x_test[idx], dtype=np.float32))
        latencies.append(r.latency_ms)

    print(
        f"\nSummary: {correct}/{len(predictor.class_names)} high-SNR checks correct | "
        f"mean latency={np.mean(latencies):.2f} ms | max={np.max(latencies):.2f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
