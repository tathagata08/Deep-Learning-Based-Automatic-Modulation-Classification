#!/usr/bin/env python3
"""
AMC Phase 3 — Continuous Live Inference CLI Demonstration

Loads the saved AMCCNN1D checkpoint once and continuously classifies one
[2, 1024] I/Q frame at a time without restarting the model.

Modes:
  - simulated (default): Generates fresh RRC-shaped synthetic baseband frames
    on the fly. CLEARLY NOT real RF capture.
  - esp32: Listens on a USB serial port (e.g., COM9) for chunked AMC2 I/Q
    frames transported over Wi-Fi UDP -> ESP32 #2 -> USB serial, reassembles
    each [2, 1024] frame, and classifies it. (Still transported digital I/Q,
    not direct RF ADC capture.)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.generate_dataset import (
    CLASS_NAMES,
    RRC_BETA,
    RRC_SPAN_SYMBOLS,
    SPS,
    build_constellations,
    design_rrc_filter,
    generate_example,
)
from inference.predict import AMCPredictor


def print_frame_result(
    frame_idx: int,
    res,
    mode_label: str,
    true_label: Optional[str] = None,
    snr_db: Optional[float] = None,
) -> None:
    probs_str = " | ".join(
        f"{name}:{res.probabilities[name]*100:5.1f}%" for name in CLASS_NAMES
    )
    if true_label is not None and snr_db is not None:
        match = "OK" if res.predicted_class == true_label else "MISS"
        header = (
            f"[{mode_label}] Frame #{frame_idx:03d} | True={true_label:<6} "
            f"SNR={snr_db:+4.0f}dB | Pred={res.predicted_class:<6} "
            f"({res.confidence*100:5.1f}%) [{match}] | {res.latency_ms:5.2f} ms"
        )
    else:
        header = (
            f"[{mode_label}] Frame #{frame_idx:03d} | "
            f"Pred={res.predicted_class:<6} ({res.confidence*100:5.1f}%) | "
            f"{res.latency_ms:5.2f} ms"
        )
    print(header)
    print(f"    Probs: {probs_str}", flush=True)


def run_simulated_demo(args: argparse.Namespace, predictor: AMCPredictor) -> int:
    print("=================================================================")
    print("  MODE: SIMULATED BASEBAND INPUT (NOT REAL RF CAPTURE)")
    print(f"  Model: AMCCNN1D (best checkpoint, epoch {predictor.checkpoint_epoch}, device={predictor.device})")
    print(f"  Frames: {args.frames} | Interval: {args.interval:.2f}s | Mod: {args.modulation} | SNR: {args.snr:+.0f} dB")
    print("=================================================================\n")

    rng = np.random.default_rng(args.seed)
    constellations = build_constellations()
    rrc_taps = design_rrc_filter(sps=SPS, beta=RRC_BETA, span_symbols=RRC_SPAN_SYMBOLS)

    correct = 0
    latencies = []
    frame_idx = 0

    try:
        while args.frames <= 0 or frame_idx < args.frames:
            if args.modulation == "random":
                true_cls = CLASS_NAMES[int(rng.integers(0, len(CLASS_NAMES)))]
            else:
                true_cls = args.modulation

            frame = generate_example(
                rng=rng,
                constellation=constellations[true_cls],
                rrc_taps=rrc_taps,
                snr_db=args.snr,
            )
            res = predictor.predict(frame, normalize=True)
            latencies.append(res.latency_ms)
            correct += int(res.predicted_class == true_cls)
            frame_idx += 1

            print_frame_result(
                frame_idx=frame_idx,
                res=res,
                mode_label="SIM",
                true_label=true_cls,
                snr_db=args.snr,
            )

            if args.interval > 0 and (args.frames <= 0 or frame_idx < args.frames):
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped by user.")

    if frame_idx > 0:
        acc = (correct / frame_idx) * 100.0
        print(
            f"\nDemo summary: {frame_idx} frames processed | "
            f"accuracy={correct}/{frame_idx} ({acc:.1f}%) | "
            f"mean latency={np.mean(latencies):.2f} ms"
        )
    return 0


def run_esp32_demo(args: argparse.Namespace, predictor: AMCPredictor) -> int:
    from transport.iq_protocol import SerialIQReceiver

    print("=================================================================")
    print("  MODE: ESP32 WI-FI UDP -> SERIAL I/Q TRANSPORT (AMC2)")
    print("  NOTE: Transports quantized digital I/Q frames, NOT direct RF capture.")
    print(f"  Port: {args.port} @ {args.baud} baud | Frame timeout: {args.frame_timeout:.1f}s")
    print("=================================================================\n")

    if not args.port:
        print("ERROR: --port is required in --mode esp32 (e.g., --port COM9).", file=sys.stderr)
        return 1

    try:
        receiver = SerialIQReceiver(
            port=args.port,
            baud=args.baud,
            frame_timeout_s=args.frame_timeout,
        )
    except Exception as exc:
        print(f"ERROR: Could not open {args.port}: {exc}", file=sys.stderr)
        return 1

    frame_idx = 0
    try:
        with receiver:
            print(f"Listening for AMC2 I/Q frames on {args.port}... (Ctrl+C to stop)")
            while args.frames <= 0 or frame_idx < args.frames:
                item = receiver.read_frame(poll_timeout_s=0.5)
                if item is None:
                    continue
                frame_id, iq_frame = item
                res = predictor.predict(iq_frame, normalize=True)
                frame_idx += 1
                print_frame_result(
                    frame_idx=frame_id,
                    res=res,
                    mode_label="ESP32-AMC2",
                )
    except KeyboardInterrupt:
        print("\nStopped by user.")

    print(f"\nTransport stats: {receiver.stats()}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AMC Phase 3 continuous live inference demonstration."
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "esp32"],
        default="simulated",
        help="Input source mode (default: simulated).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Number of frames to process (0 = run until Ctrl+C). Default: 10.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.35,
        help="Delay between simulated frames in seconds (default: 0.35).",
    )
    parser.add_argument(
        "--modulation",
        choices=["random"] + CLASS_NAMES,
        default="random",
        help="Target modulation in simulated mode (default: random).",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=12.0,
        help="SNR in dB for simulated mode (default: 12.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for simulated stream.",
    )
    parser.add_argument(
        "--port",
        help="USB serial port for ESP32 #2 in esp32 mode (e.g., COM9).",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="Serial baud rate (default: 115200).",
    )
    parser.add_argument(
        "--frame-timeout",
        type=float,
        default=3.0,
        help="Incomplete AMC2 frame expiry timeout in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device: 'cpu' (default) or 'auto'.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predictor = AMCPredictor(device=args.device)
    if args.mode == "simulated":
        return run_simulated_demo(args, predictor)
    return run_esp32_demo(args, predictor)


if __name__ == "__main__":
    raise SystemExit(main())
