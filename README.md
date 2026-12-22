# Deep Learning-Based Automatic Modulation Classification (AMC)

Final-year B.Tech Electronics & Communication Engineering project combining a **PyTorch 1D CNN**, a **60,000-sample synthetic baseband I/Q dataset**, a **two-board ESP32-WROOM-32 wireless UDP → USB serial transport link**, and a **live Streamlit dashboard**.

> **Important Scope Distinction:** This is a **software-defined baseband AMC system** using physical Wi-Fi UDP transport of generated digital I/Q samples. It does **not** directly capture native 2.4 GHz RF waveforms from the ESP32 Wi-Fi radio.

---

## Project Overview & Objectives

- Classify five digital modulation schemes from 1,024-sample complex baseband I/Q frames: **`BPSK`**, **`QPSK`**, **`8PSK`**, **`16-QAM`**, and **`64-QAM`**.
- Build a leak-free, SNR-balanced synthetic I/Q dataset (`-10 dB` to `+20 dB`) with RRC pulse shaping and realistic carrier impairments.
- Train and evaluate a compact, CPU-friendly PyTorch 1D CNN (`AMCCNN1D`, `69,253` trainable parameters).
- Transport quantized I/Q frames wirelessly across two ESP32-WROOM-32 boards (`Wi-Fi UDP → USB serial`) with zero inter-board wiring or external RF hardware.
- Display live predictions, softmax probabilities, inference latency, constellation plots, and classification history in a localhost Streamlit dashboard.

---

## System Architecture

```text
Synthetic Baseband Gen (ESP32 #1)          Physical Wireless & Serial Transport (AMC2)
  Symbols → RRC (sps=8, β=0.35, 65 taps)     int8 Quantization (4× smaller, 45.1 dB SQNR)
  → Phase, CFO, AWGN                     →   16 UDP chunks × 128 B (192.168.4.1 → .2:4210)
                                         →   ESP32 #2 → USB Serial (CH340, 115200 baud)
                                                        ↓
Laptop Reassembly, Inference & Dashboard
  AMC2 Reassembler → Unit RMS Normalization → AMCCNN1D (best_amc_cnn.pt) → Streamlit UI
```

---

## Repository Structure

```text
AMC_Project/
  firmware/                  # Phase 1: AMC1 link-verification sketches (preserved)
    transmitter/amc_transmitter/amc_transmitter.ino
    receiver/amc_receiver/amc_receiver.ino
  firmware_iq/               # Phase 4: AMC2 I/Q frame transmitter & receiver sketches
    transmitter/amc_iq_transmitter/amc_iq_transmitter.ino
    receiver/amc_iq_receiver/amc_iq_receiver.ino
  python/
    serial_monitor.py        # Phase 1 AMC1 packet-loss & integrity verifier
    requirements.txt         # Standalone pyserial dependency for Phase 1
  dataset/
    generate_dataset.py      # Reproducible 60,000-sample RRC I/Q generator (memmapped)
    data/metadata.json       # Exact dataset specs & stats (.npy excluded from Git)
  models/
    cnn.py                   # AMCCNN1D architecture (69,253 trainable parameters)
    checkpoints/best_amc_cnn.pt   # Trained Epoch 25 checkpoint (287 KB, tracked)
  training/
    train.py                 # CPU-friendly memmapped training script
    evaluate.py              # Untouched test-set evaluation & plotting
  inference/
    predict.py               # Reusable AMCPredictor + exact per-frame RMS normalization
    demo_live.py             # Continuous CLI demo (simulated or ESP32 AMC2)
  transport/
    iq_protocol.py           # AMC2 int8 chunk codec, reassembler & SerialIQReceiver
  dashboard/
    app.py                   # Streamlit live monitoring & classification dashboard
  results/                   # Evaluation JSON/TXT & generated plots
  presentation/              # Final PPTX & PDF presentation
  docs/                      # Final academic project report (DOCX & PDF)
  requirements.txt           # Consolidated Python dependencies (.venv)
  work.md                    # Complete engineering history & handoff log
```

---

## Hardware Requirements

| Component | Role | Details |
|---|---|---|
| **ESP32-WROOM-32 (#1)** | Wireless Transmitter | Powered by USB power bank; SoftAP `AMC_TRANSMITTER` (`192.168.4.1`) |
| **ESP32-WROOM-32 (#2)** | Wireless Receiver | Powered by laptop USB data cable; static IP `192.168.4.2`, UDP port `4210`, CH340 USB-UART |
| **Laptop (Windows)** | Training, Inference & UI | Tested on AMD Ryzen 7 5825U (8C/16T), `7.35 GB` RAM, CPU-only PyTorch |

No external RF modules, sensors, second power bank, additional Wi-Fi router, or physical wires between the ESP32 boards are required.

---

## Software Dependencies & Setup

```powershell
# Create and activate virtual environment (optional if .venv already exists)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Direct dependencies (`requirements.txt`): `numpy>=2.0`, `torch>=2.5`, `matplotlib>=3.9`, `scikit-learn>=1.5`, `pyserial>=3.5`, `streamlit>=1.40` (`scipy` and `pandas` install transitively).

- **CPU-only PyTorch (recommended for laptops without NVIDIA GPUs):**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- **CUDA PyTorch (optional for NVIDIA GPUs):**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  ```

---

## Dataset Generation & CNN Training

> The `.npy` dataset arrays (`~469 MB` total; `X_train.npy` is `375 MB`) are excluded from Git via `.gitignore` to stay well below GitHub's 100 MB per-file limit. Regenerate them identically in **~18 seconds**:

```powershell
.\.venv\Scripts\python.exe dataset\generate_dataset.py
```

- **Classes (5):** `BPSK`, `QPSK`, `8PSK`, `16-QAM`, `64-QAM`
- **Splits (zero leakage via `SeedSequence(2026).spawn(3)`):** `48,000` train / `6,000` val / `6,000` test (`600` / `75` / `75` per `(class, SNR)` cell)
- **Shape & SNR:** `[N, 2, 1024]` `float32`, 16 SNR levels (`-10` to `+20` dB in `2` dB steps)
- **Signal pipeline:** Unit-power constellations → `sps=8` → 65-tap unit-energy RRC filter (`β=0.35`, `span=8`) → random timing offset → random phase `[0, 2π)` → CFO `±0.0003` cyc/samp → AWGN → per-example unit RMS normalization.

Train and evaluate from scratch (optional — the trained checkpoint `models/checkpoints/best_amc_cnn.pt` is already included):

```powershell
.\.venv\Scripts\python.exe -u training\train.py --epochs 25 --batch-size 128 --lr 0.001 --weight-decay 0.0001 --dropout 0.3 --patience 6 --seed 42
.\.venv\Scripts\python.exe -u training\evaluate.py
```

---

## Model Evaluation Results (`results/evaluation_report.txt`)

**Architecture (`AMCCNN1D`):** 3× (`Conv1d` → `BatchNorm1d` → `ReLU` → `MaxPool1d(2)`) (`2→32→64→128`) → `AdaptiveAvgPool1d(1)` → `Linear(128→128) → ReLU → Dropout(0.3) → Linear(128→5)` (**`69,253` trainable parameters**, `287 KB` checkpoint).

**Untouched Test Split (`6,000` samples, `-10` to `+20` dB SNR, Epoch 25 checkpoint):**

| Metric | Value |
|---|---|
| Overall Test Accuracy | **`81.52%`** (val acc `82.10%`, train–val gap `+1.26%`) |
| High-SNR Accuracy (`SNR ≥ +10 dB`) | **`99.11%`** (`100.0%` at `+18` and `+20` dB) |
| Macro Precision / Recall / F1 | `0.8146` / `0.8152` / `0.8144` |
| `BPSK` / `QPSK` / `8PSK` / `16-QAM` / `64-QAM` Acc | `99.42%` / `86.00%` / `81.58%` / `67.58%` / `73.00%` |
| Mean CPU Inference Latency (`predict.py`) | `2.29–2.88 ms` / frame |

Primary low-SNR confusions match physical RF behavior: **`16-QAM ↔ 64-QAM`** (`274` / `215` errors below `+6 dB`) and **`QPSK ↔ 8PSK`** (`99` / `137` errors at `≤ 0 dB`; both reach `100.0%` by `+4 dB`).

---

## Communication Protocols (`AMC1` & `AMC2`)

Both protocols use `115200`-baud USB serial, UDP port `4210`, static IPs (`192.168.4.1` AP → `192.168.4.2` STA), modulo-65536 checksums, and `#`-prefixed diagnostic lines.

| Protocol | Firmware | Packet Format | Payload & Notes |
|---|---|---|---|
| **`AMC1`** (Phase 1) | `firmware/` | `AMC1,seq,payload_hex,checksum` | 32 B deterministic test pattern (`max 78 B`). Link verification only (NOT I/Q data). |
| **`AMC2`** (Phase 4) | `firmware_iq/` | `AMC2,frame_id,chunk_idx,total_chunks,scale_e6,payload_hex,checksum` | 16 chunks × 128 B signed `int8` (`64 I + 64 Q`, `~282 B`/line, mean SQNR `45.1 dB`, `~1 frame/s`). |

---

## Running the Live System & ESP32 Boards

### 1. Flash the ESP32 Boards (Arduino IDE — `ESP32 Dev Module`, `esp32:esp32 3.3.1`)
- **ESP32 #1 (Transmitter):** Flash `firmware_iq/transmitter/amc_iq_transmitter/amc_iq_transmitter.ino`. Disconnect and power from the **power bank**.
- **ESP32 #2 (Receiver):** Flash `firmware_iq/receiver/amc_iq_receiver/amc_iq_receiver.ino`. **Close Arduino IDE Serial Monitor** and keep connected to laptop USB (e.g., `COM9`, CH340).

### 2. Launch Inference or Streamlit Dashboard

```powershell
# Single-frame verification & latency check
.\.venv\Scripts\python.exe inference\predict.py

# Continuous CLI live demo (simulated baseband input)
.\.venv\Scripts\python.exe inference\demo_live.py --frames 10 --interval 0.35 --snr 12

# Continuous CLI live demo (ESP32 AMC2 hardware transport)
.\.venv\Scripts\python.exe inference\demo_live.py --mode esp32 --port COM9 --baud 115200

# Live Streamlit dashboard (opens localhost in browser)
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```

In the dashboard, select **ESP32 Serial (AMC2)**, pick ESP32 #2's COM port, and click **Connect ESP32** (or use **Simulated Baseband** mode as a hardware-free fallback).

---

## Limitations & Future Scope

- **Current limitations:** Transports software-defined baseband I/Q over Wi-Fi UDP (not direct RF ADC capture); `115200`-baud ASCII hex limits rate to `~1 frame/s` with occasional invalid/timed-out chunks over Wi-Fi; synthetic channel omits multipath fading, Doppler spread, and I/Q imbalance; Phase 1 `AMC1` initial hardware test recorded partial packet reception.
- **Future scope:** Replace synthetic TX with an SDR front-end (RTL-SDR / PlutoSDR), switch `AMC2` to Base64 or `921600` baud for higher frame rate, add Rayleigh/Rician fading and new modulations (`OFDM`, `256-QAM`, `GMSK`), and explore longer training or residual 1D CNN architectures.

---

## Presentation & Report

- **Final Slides:** `presentation/AMC_Final_Presentation.pptx` & `presentation/AMC_Final_Presentation.pdf`
- **Academic Report:** `docs/AMC_Project_Report.docx` & `docs/AMC_Project_Report.pdf`
- **Engineering Log:** `work.md`

**Team:** Tathagata Banerjee · Sourav Kumar Sinha · Nakul Das · Aparna Dhyani  
**Project Guide:** Dr. Sachin Sharma
