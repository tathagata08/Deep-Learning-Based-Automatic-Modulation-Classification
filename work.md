# Work Log & Agent Handoff — AMC Project

**Workspace:** `e:\New folder\DL COMM`
**Project:** Deep Learning-Based Automatic Modulation Classification (AMC)
**Last updated:** 2026-12-22

---

## Project-Wide Status Summary

| Phase | Title | Status | Notes |
|---|---|---|---|
| **Phase 1** | ESP32 Wireless Communication & Laptop Integration | **COMPLETED & PHYSICALLY VERIFIED** | 1,000/1,000 valid packets, 0.00% loss, 39.679 s (25.20 pkt/s) on actual hardware |
| **Phase 2** | Synthetic I/Q Dataset Generation & PyTorch CNN | **COMPLETED** | 60k balanced dataset (`469.43 MB`), `AMCCNN1D` (`69,253` params), **`81.52%`** test acc (**`99.11%`** for `SNR >= +10 dB`) |
| **Phase 3** | Live Inference, I/Q Transport & Streamlit Dashboard | **COMPLETED (Software Prototype)** | `predict.py` (`2.88 ms` mean CPU), `demo_live.py`, `AMC2` chunked int8 transport (`45.1 dB` SQNR), Streamlit dashboard verified via `AppTest`; physical `COM9` CH340 not connected during testing |
| **Phase 4** | ESP32 `AMC2` Firmware Transport Integration | **READY (Compiled — HW Test Pending)** | `.venv` repaired + consolidated `requirements.txt`; separate `firmware_iq/` `AMC2` TX/RX compiled cleanly (`esp32:esp32 3.3.1`); no ESP32 attached during session |
| **Phase 5** | Live Hardware Classification | **PENDING** | Stream `AMC2` frames across physical ESP32 #1 → ESP32 #2 → `COM9` → `AMCPredictor` |
| **Phase 6** | Streamlit Dashboard Polish (if needed) | **IN PROGRESS / READY** | Base dashboard built & smoke-tested in `dashboard/app.py`; connect to live `AMC2` hardware next |
| **Phase 7** | End-to-End Testing & Final Demo | **PENDING** | Full hardware → CNN → dashboard verification |

### Fixed Hardware Architecture (Final)
| Component | Final Choice |
|---|---|
| Transmitter | ESP32-WROOM-32 (powered by power bank) |
| Receiver | ESP32-WROOM-32 (powered by laptop USB) |
| ESP32 ↔ ESP32 link | Wi-Fi UDP (no physical wire between boards) |
| Receiver ↔ laptop link | USB serial (`115200` baud) |
| Classifier | PyTorch 1D CNN (CPU) |
| Dashboard | Streamlit (laptop browser, localhost) |

> **Important:** The Phase 1 deterministic `AMC1` test payload is **NOT** a real modulated I/Q waveform and must never be represented as one.

---

# PHASE 1 — ESP32 WIRELESS COMMUNICATION & LAPTOP INTEGRATION (PRESERVED HISTORY)

**Scope constraint:** No deep learning, no modulation classification, no dashboard. Reliability, simplicity, and verifiable UDP→ESP32→USB-serial→Python packet delivery only.

---

## 1. Current State Summary

Phase 1 software implementation is **complete**, both ESP32 sketches **compile cleanly** with `esp32:esp32 3.3.1`, and all **Python unit, CLI, protocol-equivalence, and fault-injection simulations pass**.

**Actual hardware testing between the two physical ESP32-WROOM-32 boards has NOT been performed** in this environment (when inspected, only Bluetooth serial links `COM3`, `COM4`, `COM6`, `COM8` were present — no USB-UART ESP32 boards were attached).

### Post-creation workspace changes observed on disk
After the initial files were generated and compiled, two external changes occurred in `AMC_Project/`:
1. **Arduino IDE sketch subfolders created:** The `.ino` files are now inside matching-name folders required by Arduino IDE:
   - `AMC_Project/firmware/transmitter/amc_transmitter/amc_transmitter.ino`
   - `AMC_Project/firmware/receiver/amc_receiver/amc_receiver.ino`
2. **Python virtual environment created:** `AMC_Project/.venv/` exists (Python 3.13) with `pyserial` installed inside it.

> **Note for next agent:** `AMC_Project/README.md` still mentions the original paths (`firmware/transmitter/amc_transmitter.ino` and `firmware/receiver/amc_receiver.ino`) with a note explaining that Arduino IDE will prompt to create matching subfolders. Update those paths in `README.md` if cleaning up documentation later.

---

## 2. Current File Layout

Excluding `.venv/` and `__pycache__/`:

| Path (relative to `e:\New folder\DL COMM`) | Bytes | Lines | Purpose |
|---|---:|---:|---|
| `AMC_Project/firmware/transmitter/amc_transmitter/amc_transmitter.ino` | 10,668 | 265 | ESP32 #1 (TX) firmware — Wi-Fi AP + deterministic UDP packet sender |
| `AMC_Project/firmware/receiver/amc_receiver/amc_receiver.ino` | 8,823 | 248 | ESP32 #2 (RX) firmware — static-IP STA + UDP listener + USB serial forwarder |
| `AMC_Project/python/serial_monitor.py` | 22,067 | 503 | Python 3 serial reader, strict packet verifier, loss analyzer, CLI report tool |
| `AMC_Project/python/requirements.txt` | 14 | 1 | `pyserial>=3.5` |
| `AMC_Project/README.md` | 5,951 | 105 | Setup, Arduino IDE settings, flashing sequence, Windows CLI commands, troubleshooting |
| `work.md` | *(this file)* | — | Detailed handoff log for other agents |

---

## 3. Fixed Architecture & Protocol Contract

### Hardware Roles
- **ESP32 #1 — Transmitter:** Powered by power bank (USB). Creates Wi-Fi AP. Generates and sends UDP packets. No physical data connection to ESP32 #2.
- **ESP32 #2 — Receiver:** Powered by laptop USB data cable. Connects wirelessly to ESP32 #1's AP. Forwards received packets verbatim over USB serial to the Windows laptop.

### Network & Timing Parameters
| Parameter | Value |
|---|---|
| Wi-Fi SSID | `AMC_TRANSMITTER` |
| Wi-Fi Password | `amc12345` |
| Wi-Fi Channel / Max Clients (TX AP) | Channel `1`, max `2` clients |
| Transmitter IP (AP & Gateway) | `192.168.4.1` |
| Receiver IP (Static STA) | `192.168.4.2` |
| Subnet Mask | `255.255.255.0` |
| UDP Port | `4210` |
| Serial Baud Rate | `115200` |
| Total Test Packets | `1000` (sequence numbers `0` to `999`) |
| Payload Size | `32` bytes (`64` hex characters) |
| Inter-Packet Interval | `20 ms` (~50 pkt/s, ~20 s burst) |
| TX Stabilization Delay After STA Connect | `3000 ms` |

### Wire & Serial Packet Format
ASCII record, newline-terminated (`\n`) over USB serial (no trailing newline required in UDP datagram; RX trims `\r`/`\n` if present):

```text
AMC1,<sequence_number>,<payload_hex>,<checksum>
```

- **Protocol tag:** exact string `AMC1`
- **`sequence_number`:** decimal ASCII digits (`0`–`999`)
- **`payload_hex`:** exact `64` hex characters representing 32 bytes (TX emits uppercase `%02X`; RX and Python accept both upper/lower hex `[0-9A-Fa-f]{64}`)
- **Deterministic payload rule:** `payload[i] = (sequence_number + i) & 0xFF` for `i = 0..31`
- **`checksum`:** decimal integer equal to `sum(payload[0..31]) % 65536` (range `0..65535`; actual max for 32 bytes is `32 * 255 = 8160`)
- **Max packet length (seq 0..999):** `78` ASCII bytes (well within `128`-byte firmware buffers)
- **Sample packet (`seq=15`):**
  ```text
  AMC1,15,0F101112131415161718191A1B1C1D1E1F202122232425262728292A2B2C2D2E,976
  ```
- **Diagnostic separation:** All firmware status/error/progress lines are prefixed with `#` so `serial_monitor.py` ignores them during packet accounting.

---

## 4. Detailed Implementation Breakdown

### 4.1 Transmitter (`amc_transmitter.ino`)
- **Libraries:** `<Arduino.h>`, `<WiFi.h>`, `<WiFiUdp.h>` (ESP32 core built-ins; zero external dependencies).
- **AP configuration:** `WiFi.disconnect(true)`, `WiFi.mode(WIFI_AP)`, `WiFi.setSleep(false)` (disables modem sleep for steadier UDP timing), `WiFi.softAPConfig(AP_IP, AP_GATEWAY, SUBNET_MASK)`, `WiFi.softAP(...)`, checks `WiFi.softAPIP() == AP_IP`, calls `udp.begin(UDP_PORT)`.
- **Non-blocking state machine (`enum TxState`):**
  - `STATE_WAITING_FOR_CLIENT` — waits until `WiFi.softAPgetStationNum() > 0` (logs `# Waiting...` every 5 s).
  - `STATE_STABILIZING` — waits `CLIENT_STABILIZE_MS` (`3000 ms`) after connection so ESP32 #2 finishes static IP + `udp.begin(4210)` before packet 0 is sent; drops back if station disconnects.
  - `STATE_TRANSMITTING` — uses unsigned `millis()` subtraction (`now - lastTxMs >= PACKET_INTERVAL_MS`) to maintain 20 ms cadence without drift or burst catch-up (`if (now - lastTxMs > PACKET_INTERVAL_MS) lastTxMs = now;`). If station disconnects mid-run, increments `disconnectEvents`, pauses at `nextSeq`, and resumes from `nextSeq` upon reconnect (after stabilization). Prints progress every 100 packets and final summary upon completing seq 999.
  - `STATE_DONE` — keeps AP alive without resending duplicate bursts; pressing **EN/RST** runs a fresh `0..999` burst.
- **Packet builder (`buildAmcPacket`):** builds 32-byte payload, uppercase hex string (64 chars + null), checksum `% 65536`, formats with `snprintf` into `char packetBuf[128]`. Checks `beginPacket`, `write` byte count, and `endPacket` return values to track `packetsSentOk` vs `packetsSendFailed`.
- **Important UX note:** If ESP32 #2 connects to ESP32 #1 *before* `serial_monitor.py` is started, ESP32 #1 starts sending after 3 s and early packets will be missed. The intended test procedure is: start `serial_monitor.py` first, then press **EN** on ESP32 #1.

### 4.2 Receiver (`amc_receiver.ino`)
- **Libraries:** `<Arduino.h>`, `<WiFi.h>`, `<WiFiUdp.h>`.
- **STA configuration:** `WiFi.disconnect(false)`, `WiFi.mode(WIFI_STA)`, `WiFi.setAutoReconnect(true)`, `WiFi.setSleep(false)`, `WiFi.config(RECEIVER_IP, GATEWAY_IP, SUBNET_MASK)`, `WiFi.begin(WIFI_SSID, WIFI_PASSWORD)`.
- **Non-blocking Wi-Fi management (`handleWifiState`):**
  - On connect: verifies `WiFi.localIP() == 192.168.4.2` (warns with `# WARN:` if mismatch), prints RSSI and gateway, starts `udp.begin(4210)`.
  - On disconnect: calls `udp.stop()`, clears `udpListening`, retries `WiFi.reconnect()` every 5 s, logs `# Waiting...` every 5 s.
- **UDP reception (`processIncomingUdpPackets`):**
  - Zero artificial `delay()` while online (`delay(20)` only when offline).
  - Loops `while ((packetSize = udp.parsePacket()) > 0)` to drain queued datagrams immediately.
  - Rejects oversized datagrams (`>= 128` bytes), increments `oversizedCount`, drains remaining bytes with `drainCurrentUdpPacket()`, logs `# WARN:`.
  - Reads up to `127` bytes, null-terminates, strips trailing `\r`/`\n`, drains any stray bytes from the same datagram.
  - **`validatePacketStructure`:** Strictly checks `AMC1,` prefix, digits-only seq + `,`, exact 64 ASCII hex chars + `,`, digits-only checksum `0..65535` + `\0`.
  - **Deliberately does NOT validate checksum accuracy or payload determinism:** preserves original seq, payload, and checksum verbatim via `Serial.println(rxBuf)` so Python independently detects and reports corrupted packets.
  - Never fabricates missing packets.
  - Emits a single `# RX STATUS:` summary only after `5000 ms` of idle silence following a burst (so serial output stays uncluttered during active 50 pkt/s reception).
- **Serial bandwidth headroom:** `115200` baud ≈ `11,520` B/s vs. `~78 B * 50 pkt/s ≈ 3,900` B/s (~34% utilization).

### 4.3 Python Verifier (`serial_monitor.py`)
- **Dependencies:** Python 3 stdlib + `pyserial` only. Graceful error message if `pyserial` is missing.
- **Reusable pure API (importable for tests without hardware):**
  - `expected_payload(seq: int) -> bytes`
  - `compute_checksum(payload: bytes) -> int`
  - `build_packet(seq: int, payload: Optional[bytes] = None, checksum: Optional[int] = None) -> str`
  - `parse_and_validate_packet(line: str, expected_count: int = 1000) -> ParseResult`
  - `PacketVerifier(expected_count: int = 1000)` with `.process_line(raw_line, timestamp=None)`, `.is_complete`, `.accounted_count`, `.build_report(stop_reason)`
  - `format_seq_ranges(seqs, max_items=12) -> str` (compacts e.g. `5-6, 12`)
  - `format_report(report: VerificationReport) -> str`
- **CLI flags:**
  - `-p / --port` (required unless `--list-ports`)
  - `-b / --baud` (default `115200`)
  - `-n / --expected` (default `1000`)
  - `-t / --timeout` (overall timeout seconds, default `60.0`; `0` disables)
  - `--idle-timeout` (idle stop after first packet, default `10.0`; `0` disables)
  - `--list-ports` (lists detected COM ports and exits)
  - `--show-diagnostics` (echoes `#` lines as `[ESP32] ...`, still excluded from stats)
  - `--show-packets` (prints status per packet)
  - `--quiet` (prints only final report)
- **Accounting rules (critical invariants):**
  - Blank lines and `#`-prefixed lines are ignored (`diagnostic_lines_ignored` incremented).
  - Non-UTF-8/garbled serial bytes decoded via `errors="replace"` (prevents `UnicodeDecodeError` on ESP32 boot noise).
  - Note: If ESP32 #2 is reset mid-capture, ESP32 ROM bootloader text does **not** start with `#` and is strictly counted as `structure_errors` / `invalid_packets`.
  - `total_received`: all non-empty, non-`#` records.
  - `valid_packets`: `len(seen_valid_seqs)` (unique in-range `0..N-1` passing structure, seq range, checksum, AND payload).
  - `invalid_packets`: count of records failing any validation check (each failing packet increments `invalid_packets` once, even if multiple reasons like bad checksum + bad payload occur; per-category counters `structure_errors`, `seq_range_errors`, `checksum_errors`, `payload_errors` record each reason).
  - `duplicate_packets`: count of valid-structure, in-range records whose `seq` was already seen.
  - `out_of_order_packets`: count of first-seen in-range records where `seq < highest_seq_seen` (duplicates are not double-counted as out-of-order).
  - `missing_packets`: `len([s for s in range(expected_count) if s not in seen_seqs])` — never mistakes a missing packet for received/valid.
  - `packet_loss_pct`: `(missing_packets / expected_count) * 100.0`.
  - `unrecovered_loss_pct`: `((expected_count - valid_packets) / expected_count) * 100.0` (missing + invalid).
  - `effective_rate_pps`: `valid_packets / (last_packet_time - first_packet_time)` when span > 0.
  - **Exit codes:** `0` if zero missing and zero invalid; `2` if capture completed with missing/invalid packets; `1` on CLI/dependency/serial-port errors.
  - **Termination:** stops immediately when `len(seen_seqs) >= expected_count`, on overall timeout, on idle timeout (after ≥1 packet), or on `Ctrl+C` (still prints final report).
  - **Subtle edge case handled:** In the serial loop, `#` lines are counted directly and `continue` before calling `verifier.process_line()`, so `diagnostic_lines_ignored` is not double-counted. If an invalid copy of `seq` arrives first and a valid copy arrives later, `seen_valid_seqs` adds it and `seen_invalid_seqs` discards it, while both `invalid_packets` and `duplicate_packets` remain honestly recorded.

---

## 5. Verification Performed & Results

### Environment Discovered
- Python: `3.13.9` (`C:\Users\tatha\AppData\Local\Programs\Python\Python313\python.exe`), `pyserial 3.5` installed globally (and `.venv/` also present).
- Arduino CLI (bundled with Arduino IDE): `C:\Users\tatha\AppData\Local\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`
- ESP32 Arduino core: `esp32:esp32 3.3.1` (target FQBN: `esp32:esp32:esp32`, "ESP32 Dev Module").
- Connected COM ports at time of testing: `COM3`, `COM4`, `COM6`, `COM8` (all `"Standard Serial over Bluetooth link"` — no ESP32 attached).

### Checks Run & Passed
1. **ESP32 firmware compilation (`arduino-cli compile --fqbn esp32:esp32:esp32 --warnings default`):**
   - Compiled from matching-folder scratch copies prior to Arduino IDE moving the project files.
   - `amc_transmitter.ino`: **exit 0** — `914,383 bytes (69%)` flash, `45,160 bytes (13%)` RAM (`282,520 bytes` free).
   - `amc_receiver.ino`: **exit 0** — `913,539 bytes (69%)` flash, `45,128 bytes (13%)` RAM (`282,552 bytes` free).
   - Note: First-ever compile run took >180 s building the ESP32 3.3.1 core cache; the cached rerun finished cleanly in ~1 min total.
   - Scratch build artifacts remain outside the repo under `C:\Users\tatha\.gemini\antigravity\brain\4dda05a4-c330-439e-8b78-927da152e5cc\scratch\`.
2. **Python syntax check:** `python -m py_compile AMC_Project/python/serial_monitor.py` → exit 0.
3. **CLI smoke tests:** `serial_monitor.py --list-ports` and `serial_monitor.py --help` → exit 0.
4. **C++ ↔ Python protocol equivalence (all 1,000 packets `0..999`):**
   - Mirrored exact C++ `buildAmcPacket` and `validatePacketStructure` logic in Python and compared against `serial_monitor.py`.
   - All 1,000 packets matched byte-for-byte; max ASCII length = `78` bytes (`< 128`).
   - Confirmed lowercase hex is accepted by both RX validator and Python.
   - Confirmed RX validator forwards structurally valid packets with bad checksum or bad payload verbatim while rejecting malformed structures.
5. **Simulated test runs:**
   - **Clean 1,000-packet run** (with 2 `#` diagnostics): `1000` received, `1000` valid, `0` invalid/missing/dup/out-of-order, `2` diagnostics ignored, `0.00%` loss, `19.980 s` window.
   - **Fault-injection run** (20 expected; missing `5, 6, 12`, duplicate `3`, out-of-order `8` after `9`, bad checksum `10`, bad payload `11`, non-`#` line `GARBLED_LINE_NO_HASH`, plus `# Diagnostic line`):
     - `total_received = 19`, `valid_packets = 15`, `invalid_packets = 3`, `missing_packets = 3` (`5-6, 12`), `duplicate_packets = 1` (`3`), `out_of_order_packets = 1` (`8`), `checksum_errors = 1`, `payload_errors = 1`, `structure_errors = 1`, `packet_loss_pct = 15.00%`, `unrecovered_loss_pct = 25.00%`.

---

## 6. Pending Work / Handoff Checklist

### Must be completed on real hardware
- [ ] Flash `amc_transmitter.ino` to ESP32 #1 and `amc_receiver.ino` to ESP32 #2 via Arduino IDE (`ESP32 Dev Module`, 115200 serial baud).
- [ ] Power ESP32 #1 from the power bank (verify power bank does not auto-shutoff on low current draw).
- [ ] Plug ESP32 #2 into laptop USB with a data cable; identify its COM port via:
  ```powershell
  cd "e:\New folder\DL COMM\AMC_Project\python"
  .\..\.venv\Scripts\python.exe serial_monitor.py --list-ports
  ```
- [ ] Close Arduino IDE Serial Monitor so the COM port is free.
- [ ] Run `serial_monitor.py --port <COMx> --show-diagnostics`, then press **EN** on ESP32 #1.
- [ ] Verify Wi-Fi association (`# Local IP : 192.168.4.2`, `# Listening for UDP packets on port 4210`), baseline `1000/1000` valid packets (`0.00%` loss, ~50 pkt/s), range vs. packet loss test, and mid-run disconnect/reconnect behavior.

### Optional cleanup / future phases
- Update the sketch paths in `AMC_Project/README.md` to reflect the Arduino IDE subfolder layout (`firmware/transmitter/amc_transmitter/amc_transmitter.ino` and `firmware/receiver/amc_receiver/amc_receiver.ino`) and mention `AMC_Project\.venv`.
- Do **not** add ML/modulation classification or dashboard code until Phase 1 hardware testing is signed off by the user.

### Known Pitfalls to Watch Out For
- **Bluetooth COM ports:** On this laptop, `COM3`, `COM4`, `COM6`, `COM8` are Bluetooth virtual serial links, not ESP32 boards. Always confirm the USB-UART chip label (CP210x / CH340) in `--list-ports` or Device Manager.
- **Missing early packets (`0..N`):** Usually means `serial_monitor.py` started after ESP32 #1 began transmitting. Start Python first, then reset ESP32 #1 (`EN` button).
- **Spurious structure errors at start:** Caused by resetting ESP32 #2 while Python is already capturing (ROM bootloader output has no `#` prefix). Reset ESP32 #2 before starting `serial_monitor.py`.
- **Re-running tests:** ESP32 #1 sends one 1,000-packet run per boot/reset and then idles in `STATE_DONE` to avoid flooding duplicates. Press **EN** on ESP32 #1 for each new capture.

### Phase 1 Actual Hardware Verification Result (Reported by User)
After flashing both boards and running the physical test (recorded prior to starting Phase 2):

| Metric | Result |
|---|---|
| Expected packets | 1000 |
| Valid unique packets | 1000 |
| Missing packets | 0 |
| Duplicates | 0 |
| Out-of-order | 0 |
| Checksum errors | 0 |
| Payload errors | 0 |
| Packet loss | 0.00% |
| Reception duration | 39.679 seconds |
| Effective reception rate | 25.20 packets/sec |

Phase 1 is **functionally verified on physical hardware** and preserved unchanged.

---

# PHASE 2 — SYNTHETIC I/Q DATASET GENERATION & PYTORCH CNN

**Status:** **COMPLETED** (2026-12-22, ~14:34–17:07 IST; dataset gen `17.93 s`, training wall-clock `149.33 min` incl. laptop sleep pauses, evaluation `25 s`)

## 1. Objectives
1. Generate a class-balanced, SNR-balanced 60,000-example synthetic digital baseband I/Q dataset (`BPSK`, `QPSK`, `8PSK`, `16-QAM`, `64-QAM`) across `-10` to `+20` dB SNR with realistic impairments and zero cross-split leakage.
2. Build a clean, understandable PyTorch 1D CNN (`AMCCNN1D`) suitable for CPU training on an 8 GB RAM laptop.
3. Train with validation monitoring, early stopping, and best-checkpoint saving (never using test data for tuning).
4. Evaluate the best checkpoint strictly once on the untouched test split and save presentation-ready metrics and plots.

## 2. Environment Inspected (2026-12-22)
- **CPU:** AMD Ryzen 7 5825U with Radeon Graphics (8 cores / 16 logical threads)
- **RAM:** `7.35 GB` total, `0.73 GB` free at inspection time → **strict memory-mapped I/O used**
- **Disk (`E:`):** `48.8 GB` free
- **Python (global):** `3.13.9` — `numpy 2.3.2`, `scipy 1.16.1`, `matplotlib 3.10.5`, `scikit-learn 1.7.2`, `torch 2.13.0+cpu` (`cuda: False`, `8` threads), `streamlit 1.68.0`, `pyserial 3.5`
- **Python (`AMC_Project/.venv`):** `3.13.9` — only `pyserial 3.5` installed (Phase 2 used global `python` to avoid duplicating ~1 GB+ of ML wheels; `requirements-phase2.txt` records dependencies).

## 3. Technical Decisions & Dataset Specifications
- **Exact balance per `(class, SNR)` cell:** 5 classes (`BPSK`, `QPSK`, `8PSK`, `16-QAM`, `64-QAM`) × 16 SNR levels (`-10, -8, ..., +20` dB) = 80 cells.
  - Train: `48,000` (`9,600/class`, `600/(class, SNR)`) — `X_train.npy` `393,216,128` B (`375.00 MiB` array; split total `375.55 MB` incl. labels/SNR)
  - Val: `6,000` (`1,200/class`, `75/(class, SNR)`) — `X_val.npy` `49,152,128` B (`46.88 MiB` array; split total `46.94 MB`)
  - Test: `6,000` (`1,200/class`, `75/(class, SNR)`) — `X_test.npy` `49,152,128` B (`46.88 MiB` array; split total `46.94 MB`)
  - Total on disk: **`469.43 MB`** (`60,000` samples, `[N, 2, 1024]`, `float32`, labels `int64`, SNRs `float32`)
- **Signal pipeline (`dataset/generate_dataset.py`):**
  1. Unit-average-power constellations (`BPSK`, `QPSK`, `8PSK`, `16-QAM`, `64-QAM`).
  2. Upsample `sps = 8` samples/symbol (`128` symbols per 1,024-sample window).
  3. Root-Raised-Cosine (RRC) FIR filter (`beta = 0.35`, `span = 8` symbols, `65` taps, unit energy, analytical handling of `t=0` and `|t|=T/(4*beta)`).
  4. Valid-mode convolution (zero edge padding artifacts) + random timing offset in `[0, max_offset]`.
  5. Random initial carrier phase `Uniform[0, 2π)` + mild random CFO `Uniform[-0.0003, +0.0003]` cycles/sample (~±110° max drift across 1,024 samples).
  6. Clean signal normalized to unit average power → complex circular AWGN matching exact linear SNR.
  7. **Per-example unit RMS power normalization** (no cross-split statistics fitted; directly reusable in Phase 3 live inference).
- **Leakage prevention verified:**
  - `np.random.SeedSequence(2026).spawn(3)` — three fully independent streams, zero overlapping windows.
  - Integrity check passed: exact `(class, SNR)` counts across all 80 cells per split, `rms_range = [1.00000, 1.00000]`, zero NaN/Inf, `0` overlapping BLAKE2b hashes across sampled train/val/test examples.
  - Visual sanity check (`results/sample_iq_constellations.png` at `+16 dB`) confirmed textbook RRC-shaped waveforms and constellation envelopes for all 5 classes.

## 4. CNN Architecture (`models/cnn.py` — `AMCCNN1D`)
- Input: `[batch_size, 2, 1024]` (`ch0 = I`, `ch1 = Q`)
- Block 1: `Conv1d(2→32, k=7, p=3, bias=False) → BatchNorm1d(32) → ReLU → MaxPool1d(2)` → `[B, 32, 512]`
- Block 2: `Conv1d(32→64, k=5, p=2, bias=False) → BatchNorm1d(64) → ReLU → MaxPool1d(2)` → `[B, 64, 256]`
- Block 3: `Conv1d(64→128, k=5, p=2, bias=False) → BatchNorm1d(128) → ReLU → MaxPool1d(2)` → `[B, 128, 128]`
- Pooling: `AdaptiveAvgPool1d(1) → Flatten` → `[B, 128]` (time-shift invariant, compact)
- Head: `Linear(128→128) → ReLU → Dropout(0.3) → Linear(128→5)` → `[B, 5]` logits
- Trainable parameters: **`69,253`** (`best_amc_cnn.pt` = `287,341` bytes / `0.274 MB`).

## 5. Files Created / Modified in Phase 2
- **Created:**
  - `AMC_Project/requirements-phase2.txt` (229 B)
  - `AMC_Project/dataset/generate_dataset.py` (19,466 B)
  - `AMC_Project/dataset/data/{X,y,snr}_{train,val,test}.npy` + `metadata.json` (`469.43 MB` total)
  - `AMC_Project/models/cnn.py` (3,766 B)
  - `AMC_Project/models/checkpoints/best_amc_cnn.pt` (287,341 B)
  - `AMC_Project/training/train.py` (12,014 B)
  - `AMC_Project/training/evaluate.py` (14,465 B)
  - `AMC_Project/results/sample_iq_constellations.png` (420,140 B)
  - `AMC_Project/results/training_history.json` (6,654 B)
  - `AMC_Project/results/training_curves.png` (101,699 B)
  - `AMC_Project/results/confusion_matrix.png` (98,935 B)
  - `AMC_Project/results/snr_accuracy.png` (137,253 B)
  - `AMC_Project/results/evaluation_metrics.json` (5,195 B)
  - `AMC_Project/results/evaluation_report.txt` (3,201 B)
- **Modified:**
  - `AMC_Project/README.md` (updated Arduino sketch subfolder paths; added full Phase 2 section & reproduction commands)
  - `work.md` (added project-wide status summary, preserved all Phase 1 content verbatim, appended Phase 1 hardware results & Phase 2 log)
- **Untouched:** All Phase 1 firmware (`amc_transmitter.ino`, `amc_receiver.ino`), `python/serial_monitor.py`, and `python/requirements.txt`.

## 6. Exact Reproduction Commands
```powershell
cd "e:\New folder\DL COMM\AMC_Project"
python dataset\generate_dataset.py
python models\cnn.py
python -u training\train.py --epochs 25 --batch-size 128 --lr 0.001 --weight-decay 0.0001 --dropout 0.3 --patience 6 --seed 42
python -u training\evaluate.py
```

## 7. Actual Training & Evaluation Results

### Training Summary (`training/train.py`, CPU, 8 threads, `batch_size=128`, AdamW + `ReduceLROnPlateau`)
- LR schedule progressed: `1.00e-3` (ep 1–9) → `5.00e-4` (ep 10–15) → `2.50e-4` (ep 16–21) → `1.25e-4` (ep 22–25).
- Best checkpoint saved at **Epoch 25 / 25**:
  - `train_loss = 0.3466`, `train_acc = 83.36%`
  - `val_loss   = 0.3655`, `val_acc   = 82.10%`
  - **Generalization gap (train − val): `+1.26%`** (no overfitting)
- **Runtime note:** Total wall-clock elapsed was `8,959.6 s (149.33 min)` because the laptop slept/paused during epochs 8 (`3,565.3 s`) and 11 (`2,534.0 s`). Active CPU compute time was ~`78–125 s/epoch` (~`40–45 min` active).

### Untouched Test-Set Evaluation (`training/evaluate.py`, `6,000` samples)
- **Overall test accuracy (`-10` to `+20` dB):** **`81.52%`** (val→test gap: `0.58%`)
- **High-SNR accuracy (`>= +10 dB`):** **`99.11%`**
- **Macro Precision / Recall / F1:** `0.8146` / `0.8152` / `0.8144`
- **Weighted Precision / Recall / F1:** `0.8146` / `0.8152` / `0.8144`

| Class | Accuracy | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|---:|
| BPSK | 99.42% | 0.9942 | 0.9942 | 0.9942 | 1200 |
| QPSK | 86.00% | 0.8088 | 0.8600 | 0.8336 | 1200 |
| 8PSK | 81.58% | 0.8199 | 0.8158 | 0.8179 | 1200 |
| 16-QAM | 67.58% | 0.7427 | 0.6758 | 0.7077 | 1200 |
| 64-QAM | 73.00% | 0.7076 | 0.7300 | 0.7186 | 1200 |

**Confusion Matrix (rows = true, cols = predicted):**

| True \ Pred | BPSK | QPSK | 8PSK | 16-QAM | 64-QAM |
|---|---:|---:|---:|---:|---:|
| **BPSK** | 1193 | 2 | 2 | 1 | 2 |
| **QPSK** | 0 | 1032 | 99 | 25 | 44 |
| **8PSK** | 2 | 137 | 979 | 40 | 42 |
| **16-QAM** | 2 | 52 | 61 | 811 | 274 |
| **64-QAM** | 3 | 53 | 53 | 215 | 876 |

**SNR-wise Overall Accuracy:**
- `-10 dB`: `40.3%` | `-8 dB`: `45.1%` | `-6 dB`: `52.5%` | `-4 dB`: `61.6%`
- `-2 dB`: `73.1%` | `0 dB`: `79.2%` | `+2 dB`: `82.7%` | `+4 dB`: `88.5%`
- `+6 dB`: `91.2%` | `+8 dB`: `95.5%` | `+10 dB`: `97.3%` | `+12 dB`: `99.7%`
- `+14 dB`: `98.1%` | `+16 dB`: `99.5%` | `+18 dB`: `100.0%` | `+20 dB`: `100.0%`

**Error Analysis (Why Classes Confuse):**
- **Primary confusion (`16-QAM ↔ 64-QAM`):** `274` `16-QAM→64-QAM` (`22.8%`) and `215` `64-QAM→16-QAM` (`17.9%`). Both share dense square multi-level amplitude constellations; at low-to-moderate SNR (`-10` to `+6 dB`), AWGN smears inner amplitude rings together so optimal ML discrimination itself degrades. Above `+10 dB`, both climb to `90.7%–100.0%`.
- **Secondary confusion (`QPSK ↔ 8PSK`):** `137` `8PSK→QPSK` (`11.4%`) and `99` `QPSK→8PSK` (`8.2%`). Both are constant-modulus circular constellations; at `-10` to `0 dB`, noise and mild CFO blur angular phase spacing. By `+4 dB`, both reach `100.0%`.
- **`BPSK` (`99.42%`):** Remains strongly separable down to `-8 dB` (`100.0%`) because its signal energy lies along a single rotated axis.

## 8. Known Limitations & Notes for Next Agent
- **Epoch 25 was still slightly improving:** Best val loss was hit on the final epoch (`0.3655` vs `0.3670` at ep 23) with a `+1.26%` gap. Training 5–10 extra epochs at `lr=1.25e-4` could slightly raise mid-SNR `16-QAM`/`64-QAM` accuracy, but is **not required** before Phase 3 since high-SNR accuracy is already `99.11%`.
- **Synthetic vs. real RF domain gap:** Model is trained on simulated RRC-filtered baseband waveforms with mild CFO and AWGN. It does not model multipath fading, IQ imbalance, or hardware ADC quantization yet.
- **No retraining needed for Phase 3:** Load `AMC_Project/models/checkpoints/best_amc_cnn.pt` (`weights_only=False` or extracting state dict cleanly) and reuse **per-example RMS normalization** (`frame / sqrt(mean(|frame|^2) + 1e-12)`).
- **12-hour plan tracking:** Hours 1–6 (dataset design, 60k generation, CNN implementation, training, evaluation, plots) are **complete**. Remaining budget covers Hours 7–12 (Phases 3–7).

---

# FUTURE PROJECT ROADMAP (NOT YET IMPLEMENTED)

- **Phase 3 — Signal Preprocessing and Inference Pipeline (Hour 7):**
  - Create reusable preprocessing (exact per-example RMS normalization matching `generate_dataset.py`) and inference module loading `best_amc_cnn.pt`.
  - Return predicted modulation class, probability distribution (softmax), and top confidence.
- **Phase 4 — ESP32 Data Transport Integration (Hour 8):**
  - Design minimal I/Q packet extension over the existing ESP32 #1 → UDP → ESP32 #2 → USB serial link (keep fixed hardware architecture; do NOT treat old `AMC1` deterministic test packets as modulated signals).
- **Phase 5 — Live Classification (Hours 9–10):**
  - Receive demonstration I/Q packets, reconstruct `[2, 1024]` signal windows, run `AMCCNN1D` inference, output predictions & confidence.
- **Phase 6 — Streamlit Dashboard (Hours 9–10):**
  - Localhost browser app (`streamlit 1.68.0` is already installed globally) displaying live packet monitor, I/Q waveforms & constellation plot, predicted modulation, confidence bars, classification history, and packet stats.
- **Phase 7 — End-to-End Testing & Final Demo (Hours 11–12):**
  - Full hardware → serial → CNN → Streamlit verification and presentation prep.

### Exact Next Steps for Phase 3 Agent
1. Read `AMC_Project/models/checkpoints/best_amc_cnn.pt` metadata keys (`class_names`, `sample_shape`, `dropout`, `model_state_dict`, `preprocessing`).
2. Create `AMC_Project/inference/predict.py` (or similar clean module) implementing `normalize_iq(iq)` + `AMCPredictor.predict(iq)` returning `{predicted_class, confidence, probabilities, latency_ms}`.
3. Verify `AMCPredictor` on sample frames from `dataset/data/X_test.npy` and freshly generated waveforms from `dataset/generate_dataset.py` (confirm predictions match `evaluate.py` outputs and latency is a few ms on CPU).
4. Document Phase 3 in `work.md` without modifying Phase 1 or Phase 2 history.

---

# PHASE 3 — LIVE INFERENCE, I/Q TRANSPORT PROTOCOL & STREAMLIT DASHBOARD

**Status:** **COMPLETED (Software Prototype)** (2026-12-22 ~17:14–17:18 IST)

> **Strict preservation respected:** Did **NOT** retrain, regenerate dataset, modify `models/cnn.py`, overwrite `best_amc_cnn.pt`, or modify any Phase 1 firmware or `serial_monitor.py`.

## 1. Environment Check During Phase 3
- Checkpoint confirmed: `AMC_Project/models/checkpoints/best_amc_cnn.pt` (`AMCCNN1D`, epoch `25`, `val_acc=82.10%`, `val_loss=0.3655`, `69,253` params, `class_names=['BPSK','QPSK','8PSK','16-QAM','64-QAM']`, `preprocessing='Per-example unit RMS power (no cross-split statistics)'`).
- Connected COM ports at test time: `COM3`, `COM4`, `COM6`, `COM8` (all Bluetooth virtual serial links). **`COM9` (`USB-SERIAL CH340`) was NOT connected during this session**, so live physical ESP32 execution could not be performed.

## 2. Files Created / Modified in Phase 3
- **Created:**
  - `AMC_Project/inference/predict.py` — `normalize_iq()` (`frame / sqrt(mean(I^2 + Q^2) + 1e-12)`), `PredictionResult`, `AMCPredictor` (CPU default, CUDA optional, warmup, single-load continuous inference), self-test CLI.
  - `AMC_Project/inference/demo_live.py` — runnable continuous CLI demo supporting `--mode simulated` (clearly labeled *NOT real RF capture*) and `--mode esp32 --port COM9` (uses `SerialIQReceiver`).
  - `AMC_Project/transport/iq_protocol.py` — compact `AMC2` quantized int8 chunked transport codec, `IQFrameReassembler` (out-of-order, duplicates, checksum validation, incomplete frame expiry timeout, exact `[2, 1024]` sample ordering), and `SerialIQReceiver` pyserial wrapper.
  - `AMC_Project/dashboard/app.py` — Streamlit live engineering dashboard (`Simulated Baseband` & `ESP32 Serial (AMC2)` modes, source status, predicted class, confidence %, 5-class probability bar chart, latency ms, processed count, live constellation plot, recent history table, start/stop/step/reset controls).
- **Modified:**
  - `AMC_Project/README.md` (added Phase 3 section, directory entries, CLI commands, and `AMC2` protocol overview).
  - `work.md` (updated status table, preserved Phases 1 & 2 verbatim, appended this Phase 3 log).
- **Untouched:** All Phase 1 firmware/verifier files and all Phase 2 dataset/model/training/checkpoint/results files.

## 3. Protocol Decision — `AMC2` (Separate From Phase 1 `AMC1`)
- **Reason:** A full `[2, 1024]` float32 frame is `8,192` bytes, which exceeds typical single-datagram Wi-Fi/UDP payload sizes and would take >`1.4 s` as hex at `115200` baud. Phase 1 `AMC1` carries only a 32-byte deterministic test payload and must remain unbroken.
- **Format:** `AMC2,<frame_id>,<chunk_idx>,<total_chunks>,<scale_e6>,<payload_hex>,<checksum>`
- **Quantization:** Per-frame signed `int8` (`[-127, 127]`, `2,048` raw bytes total → 4× smaller than float32).
- **Chunking:** `16` chunks × `128` bytes (`64` I int8 + `64` Q int8 = `256` hex chars; measured line length = **`282` bytes**, full frame ≈ `4.51 KB` ASCII ≈ **`0.39 s/frame`** over `115200` baud serial).
- **Compatibility:** Distinct `AMC2` prefix allows `IQFrameReassembler` to recognize and ignore `AMC1` packets and `#` diagnostics cleanly without modifying Phase 1 firmware.
- **Hardware impact (important):** Existing ESP32 firmware is still Phase 1 (`AMC1` only). Transporting live `AMC2` frames over the physical ESP32 boards requires a separate companion `AMC2` firmware sketch (not yet written/flashed — requires approval before modifying/reflashing boards).

## 4. Actual Validation Results (Software Only — No `COM9` Hardware Attached)
1. **`python inference\predict.py` (CPU, Epoch 25 checkpoint):**
   - Tested with arbitrary `3.7×` gain scaling to verify RMS normalization invariance.
   - `BPSK` (+16 dB): `BPSK` (`100.0%`, `12.75 ms` first call) [OK]
   - `QPSK` (+16 dB): `QPSK` (`100.0%`, `2.77 ms`) [OK]
   - `8PSK` (+14 dB): `8PSK` (`100.0%`, `2.36 ms`) [OK]
   - `16-QAM` (+16 dB): `16-QAM` (`99.4%`, `2.34 ms`) [OK]
   - `64-QAM` (+18 dB): `64-QAM` (`99.4%`, `2.70 ms`) [OK]
   - Continuous 30-frame summary: **`5/5` high-SNR checks OK | mean CPU latency = `2.88 ms` | max = `12.75 ms`**.
2. **`python inference\demo_live.py --frames 5 --interval 0.1 --snr 12 --seed 77`:**
   - Ran continuously without reloading model: **`5/5` (`100.0%`), mean latency = `2.89 ms`**.
3. **`transport/iq_protocol.py` roundtrip + fault-injection verification:**
   - Encoded 5 high-SNR test frames (1 per class) into `16` `AMC2` chunks each (`282 B`/line), injected `#` diagnostics, `AMC1` packet, corrupt checksum chunk, duplicate chunk, and shuffled chunk arrival order, then reconstructed and passed directly into `AMCPredictor`.
   - Measured int8 quantization SQNR: `BPSK 45.1 dB`, `QPSK 45.8 dB`, `8PSK 45.7 dB`, `16-QAM 44.8 dB`, `64-QAM 43.9 dB` (**mean `45.1 dB`**).
   - **Predictions and confidences matched original float32 frames identically (`5/5`, 0% confidence drift)**.
   - Incomplete frame (10/16 chunks) expired cleanly after timeout (`frames_timed_out=1`, `frames_inflight=0`).
   - Stats: `chunks_received=95`, `chunks_invalid=5`, `chunks_duplicate=5`, `frames_completed=5`, `amc1_lines_seen=5`, `diagnostics_ignored=5`.
4. **Phase 1 regression check:** `python/serial_monitor.py` `PacketVerifier` passed (`5/5` valid, `0` missing/invalid).
5. **Streamlit dashboard (`AppTest` headless smoke test on `dashboard/app.py`):**
   - Initial render OK (`Ready (Simulated)`, `Processed Frames: 0`).
   - Click 1 (`Classify 1 Frame`): OK (`64-QAM`, `99.0%`, `6.45 ms`, `Processed Frames: 1`, history dataframe rendered).
   - Click 2 (`Classify 1 Frame`): OK (`8PSK`, `100.0%`, `Processed Frames: 2`).
   - Switched radio to `ESP32 Serial (AMC2)`: rendered cleanly with zero exceptions.
   - Replaced deprecated `use_container_width=True` with `width="stretch"` for Streamlit `1.68.0`.

## 5. Known Limitations & Exact Next Steps
- **Not yet tested on physical `COM9` ESP32 #2:** No USB-UART board was attached during Phase 3 validation.
- **No `AMC2` firmware yet:** Flashing a separate companion `AMC2` TX/RX sketch pair (in e.g. `AMC_Project/firmware_iq/` so Phase 1 `firmware/` stays untouched) is the next step once approved by the user.
- **Wi-Fi transport ≠ direct RF capture:** `AMC2` transports quantized digital I/Q frames over Wi-Fi UDP for end-to-end demonstration; clearly labeled in both CLI and Streamlit UI.
- **Commands to launch prototype:**
  ```powershell
  cd "e:\New folder\DL COMM\AMC_Project"
  python inference\predict.py
  python inference\demo_live.py --frames 10 --interval 0.35 --snr 12
  streamlit run dashboard\app.py
  ```
- **Next agent step (Phase 4 / Hardware Integration):**
  1. Confirm with user before creating/flashing separate `firmware_iq/` `AMC2` ESP32 sketches (keep Phase 1 `firmware/` untouched).
  2. When `COM9` (CH340) is plugged in, verify live `AMC2` frame streaming (`ESP32 #1 → UDP → ESP32 #2 → COM9 → SerialIQReceiver → AMCPredictor → Streamlit dashboard`).
  3. Record actual hardware end-to-end latency, frame completion rate, and classification accuracy in `work.md`.

---

# PHASE 4 — DEPENDENCY REPAIR & COMPANION `AMC2` ESP32 FIRMWARE

**Status:** **SOFTWARE & FIRMWARE READY (PHYSICAL HARDWARE TEST PENDING)** (2026-12-22 ~19:47–19:53 IST)

> **Strict preservation respected:** Did **NOT** retrain, regenerate dataset, modify `models/cnn.py`, overwrite `best_amc_cnn.pt`, modify Phase 1 `AMC1` firmware (`firmware/`), alter `transport/iq_protocol.py`, or install packages globally.

## 1. Dependency Audit & `.venv` Repair
- **AST import audit across all 9 `.py` files** identified 6 direct third-party imports: `matplotlib`, `numpy`, `serial` (`pyserial`), `sklearn` (`scikit-learn`), `streamlit`, `torch` (`scipy` and `pandas` are transitive dependencies).
- **Root cause of `demo_live.py` failure in `.venv`:** `demo_live.py` imports `generate_example` from `dataset/generate_dataset.py`, which imports `matplotlib` at module top level; `.venv` initially lacked `matplotlib`, `scikit-learn`, and `streamlit`.
- **Action taken:**
  - Created consolidated `AMC_Project/requirements.txt` (with CPU vs. CUDA PyTorch index-URL guidance) and updated `requirements-phase2.txt` to `-r requirements.txt` (leaving `python/requirements.txt` untouched for Phase 1 standalone serial use).
  - Installed missing packages **only into `AMC_Project/.venv`** (preserving existing `torch 2.16.0+cpu` and `numpy 2.5.5`): `matplotlib 3.11.2`, `scikit-learn 1.10.0`, `streamlit 1.69.0` (plus transitive `scipy 1.18.1`, `pandas 3.1.2`).
- **Verified inside `AMC_Project/.venv`:**
  - All imports clean: `torch 2.16.0+cpu | numpy 2.5.5 | scipy 1.18.1 | matplotlib 3.11.2 | sklearn 1.10.0 | streamlit 1.69.0 | pyserial 3.5 | pandas 3.1.2`.
  - `demo_live.py --frames 5 --interval 0.05 --snr 14 --seed 99`: **`5/5` (`100.0%`), mean latency `3.10 ms`**.
  - `dashboard/app.py` `AppTest`: initial render, `Classify 1 Frame` (`64-QAM 99.0%`), and `ESP32 Serial (AMC2)` mode switch all passed with zero exceptions/warnings.

## 2. Companion `AMC2` Firmware (`AMC_Project/firmware_iq/`)
Created separate from untouched Phase 1 `firmware/` (matching-folder layout ready for Arduino IDE):
- `AMC_Project/firmware_iq/transmitter/amc_iq_transmitter/amc_iq_transmitter.ino`
  - Generates fresh randomized `[2, 1024]` baseband waveforms natively on ESP32 #1 using hardware TRNG (`esp_random()`), exact unit-power constellations, 65-tap symmetric RRC FIR filter (`sps=8, beta=0.35, span=8`) via zero-overhead polyphase convolution, random phase, mild CFO (`±0.0003` cyc/samp), clean RMS norm, and Box-Muller complex AWGN.
  - Cycles across `BPSK`, `QPSK`, `8PSK`, `16-QAM`, `64-QAM` (SNR schedule `16, 14, 12, 18, 10` dB). Logs ground-truth label **only** on TX USB serial (`# TX Frame ...`), NOT inside UDP packets (blind classification at laptop).
  - Quantizes to signed `int8` matching `transport/iq_protocol.py` (`scale_e6`, `64 I + 64 Q` bytes, modulo-65536 checksum), sends 16 UDP chunks to `192.168.4.2:4210` at **`35 ms`/chunk** (`> 24.6 ms` wire minimum at `115200` baud!) with `450 ms` inter-frame gap (`~1.01 s`/frame).
- `AMC_Project/firmware_iq/receiver/amc_iq_receiver/amc_iq_receiver.ino`
  - Expands TX buffer via `Serial.setTxBufferSize(1024)` (avoids stalls on `282`-byte `AMC2` lines).
  - Connects to `AMC_TRANSMITTER` (`192.168.4.2` static), listens on UDP `4210`, validates `AMC2` 7-field structure + dynamic hex length without mutating payloads, forwards verbatim at `115200` baud, prefixes all diagnostics with `#`, handles disconnects cleanly.

## 3. Verification Results (Compilation & Software Only)
- **ESP32 Compilation (`arduino-cli`, `esp32:esp32:esp32`, core `3.3.1`):**
  - `amc_iq_transmitter.ino`: **exit `0`** — Flash `975,113 bytes (74%)`, RAM `62,080 bytes (18%)` (`265,600 bytes` free).
  - `amc_iq_receiver.ino`: **exit `0`** — Flash `960,033 bytes (73%)`, RAM `50,424 bytes (15%)` (`277,256 bytes` free).
- **C++ Polyphase RRC + `AMC2` + CNN Equivalence Check:**
  - Exact polyphase loop error vs. `np.convolve(..., mode='valid')`: `≤ 1.57e-16` across all 5 classes.
  - End-to-end `quantize → 16-chunk AMC2 encode → reassemble → AMCPredictor`: **`5/5` correct** (`BPSK 100.0%`, `QPSK 100.0%`, `8PSK 100.0%`, `16-QAM 95.9%`, `64-QAM 99.6%`).
- **Physical Hardware Status:** Only Bluetooth virtual COM ports (`COM3`, `COM4`, `COM6`, `COM8`) were present during this session; **no ESP32 USB-UART boards were connected**, so physical flashing and live wireless `AMC2` streaming remain pending.

## 4. Next Steps (Physical Hardware Demo)
1. Flash `amc_iq_transmitter.ino` to ESP32 #1 and `amc_iq_receiver.ino` to ESP32 #2 (`ESP32 Dev Module`, `115200` baud); close Arduino Serial Monitor.
2. Power ESP32 #1 from the power bank; connect ESP32 #2 to laptop USB (`COM9`, CH340).
3. Run `.\.venv\Scripts\streamlit.exe run dashboard\app.py` → choose **ESP32 Serial (AMC2)** → select `COM9` → **Connect ESP32** (or CLI `.\.venv\Scripts\python.exe inference\demo_live.py --mode esp32 --port COM9`).
4. Verify live cycling predictions across all 5 modulations, check transport counters (`chunks_invalid`, `frames_timed_out`), and log actual hardware results here.




