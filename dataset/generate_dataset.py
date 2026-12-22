#!/usr/bin/env python3
"""
AMC Phase 2 — Synthetic Digital Modulation I/Q Dataset Generator

Generates a class-balanced, SNR-balanced synthetic baseband I/Q dataset
with realistic communication impairments and zero cross-split data leakage:

  Classes (5):   BPSK, QPSK, 8PSK, 16-QAM, 64-QAM
  Splits:        train = 48,000 (9,600/class)
                 val   =  6,000 (1,200/class)
                 test  =  6,000 (1,200/class)
                 total = 60,000 examples
  SNR Grid (16): -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 dB
  Sample Shape:  [N, 2, 1024] float32  (channel 0 = I, channel 1 = Q)

Signal Pipeline (per independent example):
  1. Draw independent random symbols from unit-average-power constellation.
  2. Upsample by sps = 8 samples/symbol.
  3. Pulse-shape with a Root-Raised-Cosine (RRC) filter (roll-off = 0.35,
     span = 8 symbols, 65 taps, unit energy).
  4. Crop 1,024 samples from the valid (transient-free) region with a random
     symbol-timing offset in [0, sps).
  5. Apply random initial carrier phase in [0, 2*pi) and small random
     frequency offset (CFO) in [-0.0003, +0.0003] cycles/sample.
  6. Normalize clean signal to unit average power, then add complex AWGN
     matching the exact linear SNR.
  7. Apply per-example RMS power normalization so amplitude is ~O(1) across
     all SNR levels without fitting any statistics on validation/test data.

Memory Efficiency:
  Writes directly to NumPy .npy memmap files in small chunks so peak RAM
  stays well under ~100 MB (suitable for an 8 GB RAM laptop).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.format import open_memmap

# ---------------------------------------------------------------------------
# Dataset Specification Constants (shared by train/eval/Phase 3)
# ---------------------------------------------------------------------------
CLASS_NAMES: List[str] = ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM"]
NUM_CLASSES = len(CLASS_NAMES)
SAMPLE_LENGTH = 1024
DEFAULT_SNR_DB: List[float] = [float(s) for s in range(-10, 21, 2)]  # 16 levels

# Default per-split counts (exact multiple of 5 classes * 16 SNRs = 80)
SPLIT_COUNTS: Dict[str, int] = {
    "train": 48_000,  # 9,600/class, 600/(class, SNR)
    "val": 6_000,     # 1,200/class,  75/(class, SNR)
    "test": 6_000,    # 1,200/class,  75/(class, SNR)
}

# Independent RNG seeds derived via SeedSequence (zero stream overlap)
BASE_SEED = 2026

# DSP / Channel Parameters
SPS = 8                 # Samples per symbol (1024 / 8 = 128 symbols per frame)
RRC_BETA = 0.35         # Root-raised-cosine roll-off factor
RRC_SPAN_SYMBOLS = 8    # Filter span in symbols (taps = sps * span + 1 = 65)
MAX_CFO_CYC_PER_SAMP = 0.0003  # ~±110 deg max drift across 1024 samples
NORM_EPS = 1e-12


# ---------------------------------------------------------------------------
# Constellation & Pulse-Shaping Helpers
# ---------------------------------------------------------------------------

def build_constellations() -> Dict[str, np.ndarray]:
    """Return unit-average-power complex constellation alphabets."""
    bpsk = np.array([-1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)

    qpsk = np.array(
        [1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex128
    ) / np.sqrt(2.0)

    k8 = np.arange(8, dtype=np.float64)
    psk8 = np.exp(1j * (2.0 * np.pi * k8 / 8.0))

    levels16 = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
    qam16 = np.array(
        [i + 1j * q for i in levels16 for q in levels16], dtype=np.complex128
    ) / np.sqrt(10.0)

    levels64 = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float64)
    qam64 = np.array(
        [i + 1j * q for i in levels64 for q in levels64], dtype=np.complex128
    ) / np.sqrt(42.0)

    constellations = {
        "BPSK": bpsk,
        "QPSK": qpsk,
        "8PSK": psk8,
        "16-QAM": qam16,
        "64-QAM": qam64,
    }

    # Sanity-check exact unit average symbol power
    for name, const in constellations.items():
        avg_pwr = float(np.mean(np.abs(const) ** 2))
        if abs(avg_pwr - 1.0) > 1e-12:
            raise ValueError(f"{name} constellation average power is {avg_pwr}, expected 1.0")
    return constellations


def design_rrc_filter(sps: int, beta: float, span_symbols: int) -> np.ndarray:
    """
    Design a unit-energy Root-Raised-Cosine (RRC) FIR pulse-shaping filter.

    Handles the two analytical removable singularities:
      - t = 0
      - |t| = T / (4 * beta)
    """
    num_taps = sps * span_symbols + 1
    t = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    t = t / float(sps)  # Normalize time in symbol periods T = 1

    h = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 + beta * (4.0 / np.pi - 1.0)
        elif beta > 0.0 and abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-12:
            term1 = (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
            term2 = (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            h[idx] = (beta / np.sqrt(2.0)) * (term1 + term2)
        else:
            num = (
                np.sin(np.pi * ti * (1.0 - beta))
                + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            )
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den

    # Normalize to unit filter energy
    h /= np.sqrt(np.sum(h ** 2))
    return h


def generate_example(
    rng: np.random.Generator,
    constellation: np.ndarray,
    rrc_taps: np.ndarray,
    snr_db: float,
    sample_length: int = SAMPLE_LENGTH,
    sps: int = SPS,
    max_cfo: float = MAX_CFO_CYC_PER_SAMP,
) -> np.ndarray:
    """
    Generate one normalized [2, sample_length] float32 I/Q waveform.

    Note:
        Using per-example RMS normalization ensures consistent input scale
        across all SNR levels and avoids fitting statistics on test data.
    """
    span_symbols = (len(rrc_taps) - 1) // sps
    # Extra symbols guarantee enough transient-free valid samples + random offset
    num_symbols = (sample_length // sps) + span_symbols + 4

    sym_indices = rng.integers(0, len(constellation), size=num_symbols)
    symbols = constellation[sym_indices]

    upsampled = np.zeros(num_symbols * sps, dtype=np.complex128)
    upsampled[::sps] = symbols

    # Valid-mode convolution avoids zero-padding edge transients completely
    shaped = np.convolve(upsampled, rrc_taps, mode="valid")
    max_offset = len(shaped) - sample_length
    offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
    window = shaped[offset : offset + sample_length].copy()

    # Random initial carrier phase + small realistic carrier frequency offset
    phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
    cfo = float(rng.uniform(-max_cfo, max_cfo))
    n = np.arange(sample_length, dtype=np.float64)
    window *= np.exp(1j * (phase0 + 2.0 * np.pi * cfo * n))

    # Normalize clean signal to unit average power before adding AWGN
    sig_rms = np.sqrt(np.mean(np.abs(window) ** 2) + NORM_EPS)
    window /= sig_rms

    # Add complex circular AWGN at exact target SNR
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = 1.0 / snr_linear
    sigma_per_dim = np.sqrt(noise_power / 2.0)
    noise = sigma_per_dim * (
        rng.standard_normal(sample_length) + 1j * rng.standard_normal(sample_length)
    )
    noisy = window + noise

    # Per-example RMS normalization (matches Phase 3 inference preprocessing)
    noisy_rms = np.sqrt(np.mean(np.abs(noisy) ** 2) + NORM_EPS)
    noisy /= noisy_rms

    out = np.empty((2, sample_length), dtype=np.float32)
    out[0] = noisy.real.astype(np.float32)
    out[1] = noisy.imag.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Split Generation & Verification
# ---------------------------------------------------------------------------

def generate_split(
    split_name: str,
    total_samples: int,
    seed_seq: np.random.SeedSequence,
    out_dir: Path,
    constellations: Dict[str, np.ndarray],
    rrc_taps: np.ndarray,
    snr_grid: List[float],
    chunk_size: int = 500,
) -> Dict[str, object]:
    """Generate one independent dataset split directly into memmapped .npy files."""
    num_snrs = len(snr_grid)
    cells = NUM_CLASSES * num_snrs
    if total_samples % cells != 0:
        raise ValueError(
            f"Split '{split_name}' count ({total_samples}) must be divisible by "
            f"NUM_CLASSES * len(snr_grid) = {cells} for exact balance."
        )

    per_cell = total_samples // cells
    rng = np.random.default_rng(seed_seq)

    # Build perfectly balanced (label, snr) pairs and shuffle within this split
    labels_all = np.empty(total_samples, dtype=np.int64)
    snrs_all = np.empty(total_samples, dtype=np.float32)
    cursor = 0
    for cls_idx in range(NUM_CLASSES):
        for snr_db in snr_grid:
            labels_all[cursor : cursor + per_cell] = cls_idx
            snrs_all[cursor : cursor + per_cell] = np.float32(snr_db)
            cursor += per_cell

    perm = rng.permutation(total_samples)
    labels_all = labels_all[perm]
    snrs_all = snrs_all[perm]

    x_path = out_dir / f"X_{split_name}.npy"
    y_path = out_dir / f"y_{split_name}.npy"
    s_path = out_dir / f"snr_{split_name}.npy"

    x_mm = open_memmap(
        x_path, mode="w+", dtype=np.float32, shape=(total_samples, 2, SAMPLE_LENGTH)
    )

    t0 = time.perf_counter()
    const_list = [constellations[name] for name in CLASS_NAMES]
    for start in range(0, total_samples, chunk_size):
        end = min(start + chunk_size, total_samples)
        for idx in range(start, end):
            cls_idx = int(labels_all[idx])
            snr_db = float(snrs_all[idx])
            x_mm[idx] = generate_example(
                rng=rng,
                constellation=const_list[cls_idx],
                rrc_taps=rrc_taps,
                snr_db=snr_db,
            )
        x_mm.flush()
        if end % 6000 == 0 or end == total_samples:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{split_name:<5}] {end:>6}/{total_samples} samples "
                f"({elapsed:.1f}s elapsed)"
            )

    del x_mm  # Ensure memmap file is flushed and closed
    np.save(y_path, labels_all)
    np.save(s_path, snrs_all)

    # Verify stats from saved arrays via mmap (low memory)
    x_check = np.load(x_path, mmap_mode="r")
    sample_check = np.asarray(x_check[: min(512, total_samples)])
    rms_values = np.sqrt(np.mean(sample_check[:, 0, :] ** 2 + sample_check[:, 1, :] ** 2, axis=1))
    has_nan_or_inf = False
    for start in range(0, total_samples, 2000):
        chunk = np.asarray(x_check[start : min(start + 2000, total_samples)])
        if not np.isfinite(chunk).all():
            has_nan_or_inf = True
            break

    if has_nan_or_inf:
        raise RuntimeError(f"Non-finite values detected in {x_path}")

    class_counts = {
        CLASS_NAMES[c]: int(np.sum(labels_all == c)) for c in range(NUM_CLASSES)
    }
    snr_counts = {
        f"{s:g}": int(np.sum(snrs_all == np.float32(s))) for s in snr_grid
    }
    size_mb = (x_path.stat().st_size + y_path.stat().st_size + s_path.stat().st_size) / (1024 ** 2)

    return {
        "samples": total_samples,
        "shape": [total_samples, 2, SAMPLE_LENGTH],
        "dtype": "float32",
        "files": {
            "X": x_path.name,
            "y": y_path.name,
            "snr": s_path.name,
        },
        "size_mb": round(size_mb, 2),
        "class_counts": class_counts,
        "snr_counts": snr_counts,
        "per_class_per_snr": per_cell,
        "rms_check_mean": round(float(np.mean(rms_values)), 6),
        "rms_check_std": round(float(np.std(rms_values)), 6),
        "generation_seconds": round(time.perf_counter() - t0, 2),
        "finite_verified": True,
    }


def save_sample_visualization(
    data_dir: Path,
    results_dir: Path,
    target_snr_db: float = 16.0,
) -> Path:
    """Save a sanity-check figure of sample I/Q waveforms and constellations at high SNR."""
    x_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
    y_val = np.load(data_dir / "y_val.npy")
    s_val = np.load(data_dir / "snr_val.npy")

    fig, axes = plt.subplots(2, NUM_CLASSES, figsize=(16, 6.2))
    fig.suptitle(
        f"Synthetic Baseband I/Q Sanity Check (Validation Split, SNR = {target_snr_db:+.0f} dB)",
        fontsize=13,
        fontweight="bold",
    )

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        matches = np.where((y_val == cls_idx) & (s_val == np.float32(target_snr_db)))[0]
        idx = int(matches[0])
        iq = np.asarray(x_val[idx])
        i_sig, q_sig = iq[0], iq[1]

        ax_wave = axes[0, cls_idx]
        t_axis = np.arange(160)
        ax_wave.plot(t_axis, i_sig[:160], linewidth=1.0, label="I", color="#1f77b4")
        ax_wave.plot(t_axis, q_sig[:160], linewidth=1.0, label="Q", color="#ff7f0e", alpha=0.85)
        ax_wave.set_title(cls_name, fontweight="bold")
        ax_wave.set_xlabel("Sample")
        if cls_idx == 0:
            ax_wave.set_ylabel("Amplitude (RMS-norm)")
        ax_wave.grid(True, alpha=0.3)
        if cls_idx == 0:
            ax_wave.legend(fontsize=8, loc="upper right")

        ax_const = axes[1, cls_idx]
        ax_const.scatter(i_sig, q_sig, s=5, alpha=0.45, color="#2b5c8f")
        ax_const.set_xlabel("I")
        if cls_idx == 0:
            ax_const.set_ylabel("Q")
        ax_const.set_aspect("equal", adjustable="box")
        ax_const.set_xlim(-2.2, 2.2)
        ax_const.set_ylim(-2.2, 2.2)
        ax_const.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "sample_iq_constellations.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate Phase 2 synthetic digital modulation I/Q dataset."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=project_root / "dataset" / "data",
        help="Output directory for .npy splits and metadata.json.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=project_root / "results",
        help="Directory for sanity-check sample visualization.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BASE_SEED,
        help=f"Base seed for independent SeedSequence streams (default: {BASE_SEED}).",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=SPLIT_COUNTS["train"],
        help=f"Training samples (default: {SPLIT_COUNTS['train']}).",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=SPLIT_COUNTS["val"],
        help=f"Validation samples (default: {SPLIT_COUNTS['val']}).",
    )
    parser.add_argument(
        "--test-samples",
        type=int,
        default=SPLIT_COUNTS["test"],
        help=f"Test samples (default: {SPLIT_COUNTS['test']}).",
    )
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Skip saving sample_iq_constellations.png.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    constellations = build_constellations()
    rrc_taps = design_rrc_filter(sps=SPS, beta=RRC_BETA, span_symbols=RRC_SPAN_SYMBOLS)

    # Spawn three cryptographically independent SeedSequence streams (no overlap)
    parent_ss = np.random.SeedSequence(args.seed)
    split_names = ["train", "val", "test"]
    split_counts = {
        "train": args.train_samples,
        "val": args.val_samples,
        "test": args.test_samples,
    }
    child_seeds = parent_ss.spawn(len(split_names))

    print("AMC Phase 2 — Synthetic I/Q Dataset Generation")
    print(f"  Output dir  : {args.out_dir}")
    print(f"  Classes     : {CLASS_NAMES}")
    print(f"  SNR grid    : {DEFAULT_SNR_DB} dB ({len(DEFAULT_SNR_DB)} levels)")
    print(f"  Signal      : {SAMPLE_LENGTH} complex samples, sps={SPS}, RRC beta={RRC_BETA}, span={RRC_SPAN_SYMBOLS}")
    print(f"  Impairments : random phase [0, 2pi), CFO +/-{MAX_CFO_CYC_PER_SAMP} cyc/samp, AWGN, per-frame RMS norm")
    print(f"  Base seed   : {args.seed} (3 independent SeedSequence streams)")
    print()

    t_all = time.perf_counter()
    splits_meta: Dict[str, object] = {}
    for split_name, child_ss in zip(split_names, child_seeds):
        splits_meta[split_name] = generate_split(
            split_name=split_name,
            total_samples=split_counts[split_name],
            seed_seq=child_ss,
            out_dir=args.out_dir,
            constellations=constellations,
            rrc_taps=rrc_taps,
            snr_grid=DEFAULT_SNR_DB,
        )

    total_size_mb = sum(
        float(splits_meta[k]["size_mb"]) for k in split_names  # type: ignore[index]
    )
    metadata = {
        "project": "AMC Phase 2 — Synthetic Digital Modulation I/Q Dataset",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classes": CLASS_NAMES,
        "class_to_index": {name: i for i, name in enumerate(CLASS_NAMES)},
        "sample_shape": [2, SAMPLE_LENGTH],
        "channels": ["I (real)", "Q (imag)"],
        "dtype": "float32",
        "snr_db_grid": DEFAULT_SNR_DB,
        "dsp": {
            "samples_per_symbol": SPS,
            "rrc_rolloff_beta": RRC_BETA,
            "rrc_span_symbols": RRC_SPAN_SYMBOLS,
            "rrc_num_taps": len(rrc_taps),
            "carrier_phase_range": "Uniform[0, 2*pi)",
            "cfo_cycles_per_sample": [-MAX_CFO_CYC_PER_SAMP, MAX_CFO_CYC_PER_SAMP],
            "noise_model": "Complex circular AWGN",
            "normalization": "Per-example unit RMS power (no cross-split statistics)",
        },
        "leakage_prevention": {
            "base_seed": args.seed,
            "method": "np.random.SeedSequence.spawn(3) — fully independent generation per split",
            "overlapping_windows": False,
        },
        "total_samples": sum(split_counts.values()),
        "total_size_mb": round(total_size_mb, 2),
        "total_generation_seconds": round(time.perf_counter() - t_all, 2),
        "splits": splits_meta,
    }

    meta_path = args.out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nMetadata saved: {meta_path}")

    if not args.skip_plot:
        plot_path = save_sample_visualization(args.out_dir, args.results_dir)
        print(f"Sample visualization saved: {plot_path}")

    print(
        f"\nDONE: {metadata['total_samples']} total samples, "
        f"{metadata['total_size_mb']:.2f} MB on disk, "
        f"{metadata['total_generation_seconds']:.1f}s elapsed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
