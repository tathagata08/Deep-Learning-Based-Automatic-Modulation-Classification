#!/usr/bin/env python3
"""
AMC Phase 3 — Streamlit Live Demonstration Dashboard

Displays:
  - Source/connection status and explicit input mode label
    (Simulated Baseband Input vs. ESP32 Wi-Fi UDP -> Serial Transport)
  - Predicted modulation class & confidence percentage
  - Probability distribution across all 5 classes
  - Inference latency (ms) and total processed frame count
  - Live constellation scatter plot (I vs Q)
  - Recent classification history table

Launch:
  streamlit run dashboard/app.py
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import serial.tools.list_ports as list_ports
import streamlit as st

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
from inference.predict import AMCPredictor, normalize_iq
from transport.iq_protocol import SerialIQReceiver

# ---------------------------------------------------------------------------
# Cached Resources (loaded once per Streamlit server process)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_predictor() -> AMCPredictor:
    return AMCPredictor(device="cpu", warmup=True)


@st.cache_resource
def load_dsp_assets():
    return build_constellations(), design_rrc_filter(
        sps=SPS, beta=RRC_BETA, span_symbols=RRC_SPAN_SYMBOLS
    )


def detect_ports() -> List[str]:
    ports = [p.device for p in list_ports.comports()]
    # Prefer COM9 first if present (CH340 ESP32 receiver noted in project)
    if "COM9" in ports:
        ports.remove("COM9")
        ports.insert(0, "COM9")
    return ports


def init_state() -> None:
    defaults = {
        "running_sim": False,
        "esp32_connected": False,
        "esp32_receiver": None,
        "esp32_status": "Disconnected",
        "processed_frames": 0,
        "correct_sim_frames": 0,
        "last_frame": None,
        "last_result": None,
        "last_meta": None,
        "history": deque(maxlen=25),
        "rng": np.random.default_rng(2026),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def disconnect_esp32() -> None:
    rx = st.session_state.get("esp32_receiver")
    if rx is not None:
        try:
            rx.close()
        except Exception:
            pass
    st.session_state.esp32_receiver = None
    st.session_state.esp32_connected = False
    st.session_state.esp32_status = "Disconnected"


def record_prediction(
    frame: np.ndarray,
    res,
    mode: str,
    true_label: Optional[str] = None,
    snr_db: Optional[float] = None,
    frame_id: Optional[int] = None,
) -> None:
    st.session_state.processed_frames += 1
    if true_label is not None and res.predicted_class == true_label:
        st.session_state.correct_sim_frames += 1

    norm_frame = normalize_iq(frame)
    st.session_state.last_frame = norm_frame
    st.session_state.last_result = res
    st.session_state.last_meta = {
        "mode": mode,
        "true_label": true_label,
        "snr_db": snr_db,
        "frame_id": frame_id if frame_id is not None else st.session_state.processed_frames,
    }

    match_str = "—"
    if true_label is not None:
        match_str = "OK" if res.predicted_class == true_label else "MISS"

    st.session_state.history.appendleft(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Frame": frame_id if frame_id is not None else st.session_state.processed_frames,
            "Source": mode,
            "True": true_label if true_label is not None else "—",
            "SNR (dB)": f"{snr_db:+.0f}" if snr_db is not None else "—",
            "Predicted": res.predicted_class,
            "Confidence": f"{res.confidence * 100:.1f}%",
            "Latency (ms)": f"{res.latency_ms:.2f}",
            "Match": match_str,
        }
    )


def run_one_simulated_frame(
    predictor: AMCPredictor,
    constellations,
    rrc_taps,
    modulation: str,
    snr_db: float,
) -> None:
    rng = st.session_state.rng
    true_cls = (
        CLASS_NAMES[int(rng.integers(0, len(CLASS_NAMES)))]
        if modulation == "Random"
        else modulation
    )
    frame = generate_example(
        rng=rng,
        constellation=constellations[true_cls],
        rrc_taps=rrc_taps,
        snr_db=snr_db,
    )
    res = predictor.predict(frame, normalize=True)
    record_prediction(
        frame=frame,
        res=res,
        mode="Simulated",
        true_label=true_cls,
        snr_db=snr_db,
    )


def render_constellation(iq: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.scatter(iq[0], iq[1], s=7, alpha=0.5, color="#1f6feb", edgecolors="none")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def render_probabilities(probs: Dict[str, float], predicted: str):
    classes = list(probs.keys())
    values = [probs[c] * 100.0 for c in classes]
    colors = ["#1f6feb" if c == predicted else "#94a3b8" for c in classes]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bars = ax.barh(classes, values, color=colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Class Probabilities (Softmax)", fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 100.5),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# App Layout
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="AMC Live Classification Dashboard",
        layout="wide",
    )
    init_state()

    predictor = load_predictor()
    constellations, rrc_taps = load_dsp_assets()

    st.title("Automatic Modulation Classification — Live Dashboard")
    st.caption(
        f"Model: AMCCNN1D (best checkpoint epoch {predictor.checkpoint_epoch}, "
        f"{predictor.parameter_count:,} params, device={predictor.device}) | "
        f"Classes: {', '.join(predictor.class_names)}"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Input Source")
        mode = st.radio(
            "Select mode",
            options=["Simulated Baseband", "ESP32 Serial (AMC2)"],
            index=0,
        )

        if mode == "Simulated Baseband":
            if st.session_state.esp32_connected:
                disconnect_esp32()
            st.caption("Generates fresh RRC pulse-shaped synthetic I/Q frames locally (not real RF capture).")
            modulation = st.selectbox(
                "Modulation",
                options=["Random"] + CLASS_NAMES,
                index=0,
            )
            snr_db = st.slider("SNR (dB)", min_value=-10, max_value=20, value=12, step=2)
            interval_s = st.slider("Frame interval (s)", min_value=0.2, max_value=2.0, value=0.6, step=0.2)

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Classify 1 Frame", width="stretch"):
                    run_one_simulated_frame(predictor, constellations, rrc_taps, modulation, float(snr_db))
            with c2:
                label = "Stop Stream" if st.session_state.running_sim else "Start Stream"
                if st.button(label, type="primary", width="stretch"):
                    st.session_state.running_sim = not st.session_state.running_sim
                    st.rerun()

            source_status = "Streaming (Simulated)" if st.session_state.running_sim else "Ready (Simulated)"
        else:
            st.session_state.running_sim = False
            st.caption(
                "Receives chunked int8 AMC2 I/Q frames over Wi-Fi UDP → ESP32 #2 → USB serial. "
                "Requires AMC2 firmware on both ESP32 boards (Phase 1 AMC1 packets are ignored)."
            )
            ports = detect_ports()
            port_choice = st.selectbox(
                "COM Port",
                options=ports if ports else ["(No COM ports detected)"],
                index=0,
            )
            baud = st.number_input("Baud rate", value=115200, step=9600)
            frame_timeout = st.slider("Incomplete frame timeout (s)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)

            if not st.session_state.esp32_connected:
                if st.button("Connect ESP32", type="primary", width="stretch", disabled=not bool(ports)):
                    try:
                        rx = SerialIQReceiver(
                            port=port_choice,
                            baud=int(baud),
                            frame_timeout_s=float(frame_timeout),
                        )
                        rx.open()
                        st.session_state.esp32_receiver = rx
                        st.session_state.esp32_connected = True
                        st.session_state.esp32_status = f"Connected: {port_choice} @ {int(baud)}"
                        st.rerun()
                    except Exception as exc:
                        st.session_state.esp32_status = f"Connection failed: {exc}"
                        st.error(st.session_state.esp32_status)
            else:
                if st.button("Disconnect", width="stretch"):
                    disconnect_esp32()
                    st.rerun()

            source_status = st.session_state.esp32_status

        st.divider()
        if st.button("Reset Stats & History", width="stretch"):
            st.session_state.processed_frames = 0
            st.session_state.correct_sim_frames = 0
            st.session_state.history.clear()
            st.session_state.last_frame = None
            st.session_state.last_result = None
            st.session_state.last_meta = None
            st.rerun()

    # Input mode banner
    if mode == "Simulated Baseband":
        st.info("**Input Mode: SIMULATED BASEBAND** — synthetic RRC-filtered I/Q waveforms (not real RF capture).")
    else:
        st.warning(
            "**Input Mode: ESP32 SERIAL TRANSPORT (AMC2)** — Wi-Fi UDP → USB serial digital I/Q transport "
            "(not direct RF ADC capture). Phase 1 AMC1 test packets are recognized and excluded from classification."
        )

    # Active stream step
    if mode == "Simulated Baseband" and st.session_state.running_sim:
        run_one_simulated_frame(predictor, constellations, rrc_taps, modulation, float(snr_db))
    elif mode == "ESP32 Serial (AMC2)" and st.session_state.esp32_connected:
        rx: SerialIQReceiver = st.session_state.esp32_receiver
        try:
            item = rx.read_frame(poll_timeout_s=0.4)
            if item is not None:
                fid, iq_frame = item
                res = predictor.predict(iq_frame, normalize=True)
                record_prediction(frame=iq_frame, res=res, mode="ESP32-AMC2", frame_id=fid)
        except Exception as exc:
            st.error(f"Serial read error: {exc}")
            disconnect_esp32()

    # KPI Row
    res = st.session_state.last_result
    meta = st.session_state.last_meta
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Source Status", source_status)
    k2.metric("Predicted Modulation", res.predicted_class if res else "—")
    k3.metric("Confidence", f"{res.confidence * 100:.1f}%" if res else "—")
    k4.metric("Inference Latency", f"{res.latency_ms:.2f} ms" if res else "—")
    k5.metric("Processed Frames", str(st.session_state.processed_frames))

    if mode == "ESP32 Serial (AMC2)" and st.session_state.esp32_connected:
        tstats = st.session_state.esp32_receiver.stats()
        st.caption(
            f"Transport counters — chunks rx: {tstats['chunks_received']}, "
            f"invalid: {tstats['chunks_invalid']}, dup: {tstats['chunks_duplicate']}, "
            f"frames complete: {tstats['frames_completed']}, timed out: {tstats['frames_timed_out']}, "
            f"AMC1 packets seen (ignored): {tstats['amc1_lines_seen']}"
        )
        if tstats["amc1_lines_seen"] > 0 and tstats["frames_completed"] == 0:
            st.info(
                "Phase 1 `AMC1` test packets detected on serial. They verify the wireless link "
                "but do not carry I/Q waveforms — switch to Simulated mode or use AMC2-capable firmware."
            )

    # Plots Row
    p1, p2 = st.columns([1.15, 1.0])
    with p1:
        if res is not None:
            fig_prob = render_probabilities(res.probabilities, res.predicted_class)
            st.pyplot(fig_prob)
            plt.close(fig_prob)
        else:
            st.write("Click **Classify 1 Frame** or **Start Stream** to run live inference.")
    with p2:
        if st.session_state.last_frame is not None:
            lbl = meta["mode"] if meta else ""
            if meta and meta.get("true_label") is not None:
                lbl = f"{meta['true_label']} @ {meta['snr_db']:+.0f} dB ({meta['mode']})"
            fig_const = render_constellation(st.session_state.last_frame, f"Constellation — {lbl}")
            st.pyplot(fig_const)
            plt.close(fig_const)

    # Recent history table
    st.subheader("Recent Classification History")
    if st.session_state.history:
        st.dataframe(list(st.session_state.history), width="stretch", hide_index=True)
        if mode == "Simulated Baseband" and st.session_state.processed_frames > 0:
            sim_rows = [r for r in st.session_state.history if r["Source"] == "Simulated"]
            if sim_rows:
                ok_cnt = sum(1 for r in sim_rows if r["Match"] == "OK")
                st.caption(f"Recent simulated accuracy (last {len(sim_rows)} frames): {ok_cnt}/{len(sim_rows)} ({ok_cnt/len(sim_rows)*100:.1f}%)")
    else:
        st.write("No frames classified yet.")

    # Auto-refresh loop when streaming
    if mode == "Simulated Baseband" and st.session_state.running_sim:
        time.sleep(float(interval_s))
        st.rerun()
    elif mode == "ESP32 Serial (AMC2)" and st.session_state.esp32_connected:
        time.sleep(0.15)
        st.rerun()


if __name__ == "__main__":
    main()
