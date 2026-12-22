#!/usr/bin/env python3
"""
AMC Phase 3 — Compact Quantized I/Q Frame Transport Protocol (AMC2)

Purpose:
  Defines a minimal, reliable chunked transport protocol for sending a
  complete [2, 1024] complex baseband I/Q frame over the existing ESP32
  Wi-Fi UDP -> USB serial (115200 baud) link WITHOUT modifying Phase 1's
  verified AMC1 packet-verification firmware or protocol.

  NOTE: This transports digital I/Q samples over Wi-Fi/UDP. It does NOT
  perform direct RF ADC capture from the ESP32 radio.

Wire / Serial Line Format (ASCII, '\n'-terminated):
  AMC2,<frame_id>,<chunk_idx>,<total_chunks>,<scale_e6>,<payload_hex>,<checksum>

  - AMC2         : Protocol identifier (distinct from Phase 1 AMC1).
  - frame_id     : Non-negative integer identifying the frame.
  - chunk_idx    : 0-based chunk index (0 .. total_chunks - 1).
  - total_chunks : Total chunks in this frame (default: 16).
  - scale_e6     : Quantization scale * 1e6 as positive integer
                   (dequantize: float_val = int8_val * (scale_e6 / 1e6)).
  - payload_hex  : Uppercase/lowercase hex encoding of raw int8 chunk bytes.
                   For total_chunks=16 and 1024 samples:
                   64 I int8 bytes followed by 64 Q int8 bytes = 128 bytes
                   = 256 hex chars per chunk (~285 bytes/line).
                   Full frame = 16 chunks = 2,048 raw bytes (~4.6 KB ASCII,
                   ~0.40 s over 115200 baud serial).
  - checksum     : sum(raw_bytes) % 65536 (same convention as AMC1).

Diagnostic lines beginning with '#' are ignored, preserving Phase 1 behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import serial
except ImportError:
    serial = None  # type: ignore[assignment]

PROTOCOL_TAG = "AMC2"
NUM_CHANNELS = 2
SAMPLE_LENGTH = 1024
DEFAULT_TOTAL_CHUNKS = 16  # 1024 / 16 = 64 complex samples (128 int8 bytes) per chunk
_DIGITS_RE = re.compile(r"^[0-9]+$")
_HEX_RE = re.compile(r"^[0-9A-Fa-f]+$")


def quantize_iq_int8(frame: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Quantize a [2, 1024] float I/Q frame to signed int8 [-127, 127].
    Returns (q_int8, scale_e6) where scale_e6 = round(scale * 1e6).
    """
    arr = np.asarray(frame, dtype=np.float32)
    if arr.shape != (NUM_CHANNELS, SAMPLE_LENGTH):
        raise ValueError(f"Expected shape (2, 1024), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("I/Q frame contains NaN or Inf values.")

    max_abs = float(np.max(np.abs(arr)))
    scale = max(max_abs / 127.0, 1e-6)
    scale_e6 = max(1, int(round(scale * 1_000_000.0)))
    actual_scale = scale_e6 / 1_000_000.0
    quantized = np.clip(np.rint(arr / actual_scale), -127, 127).astype(np.int8)
    return quantized, scale_e6


def dequantize_iq_int8(q_arr: np.ndarray, scale_e6: int) -> np.ndarray:
    """Reconstruct float32 [2, 1024] array from signed int8 samples and scale_e6."""
    scale = np.float32(scale_e6 / 1_000_000.0)
    return q_arr.astype(np.float32) * scale


def compute_checksum(raw_bytes: bytes) -> int:
    """Sum of raw unsigned payload bytes modulo 65536 (matches AMC1)."""
    return sum(raw_bytes) % 65536


def encode_iq_frame(
    frame_id: int,
    iq_frame: np.ndarray,
    total_chunks: int = DEFAULT_TOTAL_CHUNKS,
) -> List[str]:
    """
    Encode one [2, 1024] float I/Q frame into `total_chunks` AMC2 ASCII packets.
    Each chunk stores `samples_per_chunk` I int8 bytes followed by Q int8 bytes.
    """
    if SAMPLE_LENGTH % total_chunks != 0:
        raise ValueError(
            f"total_chunks ({total_chunks}) must evenly divide {SAMPLE_LENGTH}."
        )
    q_arr, scale_e6 = quantize_iq_int8(iq_frame)
    spc = SAMPLE_LENGTH // total_chunks
    packets: List[str] = []

    for chunk_idx in range(total_chunks):
        s0 = chunk_idx * spc
        s1 = s0 + spc
        i_bytes = q_arr[0, s0:s1].tobytes()
        q_bytes = q_arr[1, s0:s1].tobytes()
        raw = i_bytes + q_bytes
        chk = compute_checksum(raw)
        packets.append(
            f"{PROTOCOL_TAG},{frame_id},{chunk_idx},{total_chunks},"
            f"{scale_e6},{raw.hex().upper()},{chk}"
        )
    return packets


@dataclass
class ParsedChunk:
    frame_id: int
    chunk_idx: int
    total_chunks: int
    scale_e6: int
    raw_bytes: bytes


def parse_amc2_chunk(line: str) -> Tuple[Optional[ParsedChunk], Optional[str]]:
    """Parse and validate one AMC2 packet line. Returns (chunk, error_reason)."""
    parts = line.strip().split(",")
    if len(parts) != 7:
        return None, f"expected 7 fields, got {len(parts)}"

    tag, fid_s, cidx_s, tot_s, scale_s, hex_s, chk_s = parts
    if tag != PROTOCOL_TAG:
        return None, f"invalid tag '{tag}'"
    if not all(_DIGITS_RE.match(x) for x in (fid_s, cidx_s, tot_s, scale_s, chk_s)):
        return None, "non-numeric header or checksum field"

    frame_id = int(fid_s)
    chunk_idx = int(cidx_s)
    total_chunks = int(tot_s)
    scale_e6 = int(scale_s)
    rx_chk = int(chk_s)

    if total_chunks <= 0 or SAMPLE_LENGTH % total_chunks != 0:
        return None, f"invalid total_chunks={total_chunks}"
    if chunk_idx >= total_chunks:
        return None, f"chunk_idx {chunk_idx} >= total_chunks {total_chunks}"
    if scale_e6 <= 0:
        return None, f"invalid scale_e6={scale_e6}"
    if rx_chk > 65535:
        return None, f"checksum out of range ({rx_chk})"

    expected_bytes = 2 * (SAMPLE_LENGTH // total_chunks)
    if len(hex_s) != expected_bytes * 2 or not _HEX_RE.match(hex_s):
        return None, f"payload_hex len={len(hex_s)}, expected {expected_bytes * 2}"

    raw = bytes.fromhex(hex_s)
    calc_chk = compute_checksum(raw)
    if rx_chk != calc_chk:
        return None, f"checksum mismatch (got {rx_chk}, expected {calc_chk})"

    return ParsedChunk(frame_id, chunk_idx, total_chunks, scale_e6, raw), None


@dataclass
class _InFlightFrame:
    total_chunks: int
    scale_e6: int
    created_at: float
    chunks: Dict[int, bytes] = field(default_factory=dict)


class IQFrameReassembler:
    """
    Reassembles chunked AMC2 packets into ordered [2, 1024] float32 I/Q frames.

    Handles:
      - Out-of-order chunk arrival
      - Duplicate chunks (ignored without corrupting frame)
      - Invalid/corrupted chunks (rejected via checksum & structure validation)
      - Incomplete frames & expiry timeouts
      - Preserves exact sample ordering across chunks
    """

    def __init__(self, frame_timeout_s: float = 3.0) -> None:
        self.frame_timeout_s = frame_timeout_s
        self._inflight: Dict[int, _InFlightFrame] = {}

        self.chunks_received = 0
        self.chunks_invalid = 0
        self.chunks_duplicate = 0
        self.diagnostic_lines_ignored = 0
        self.amc1_lines_seen = 0
        self.frames_completed = 0
        self.frames_timed_out = 0
        self.last_error: Optional[str] = None

    def expire_stale(self, now: Optional[float] = None) -> int:
        """Drop incomplete frames older than frame_timeout_s."""
        ts = time.monotonic() if now is None else now
        expired = [
            fid
            for fid, buf in self._inflight.items()
            if (ts - buf.created_at) >= self.frame_timeout_s
        ]
        for fid in expired:
            del self._inflight[fid]
            self.frames_timed_out += 1
        return len(expired)

    def feed_line(
        self, raw_line: str, now: Optional[float] = None
    ) -> Optional[Tuple[int, np.ndarray]]:
        """
        Feed one serial line into the reassembler.
        Returns (frame_id, iq_frame[2, 1024]) when a complete frame is ready.
        """
        ts = time.monotonic() if now is None else now
        self.expire_stale(now=ts)

        line = raw_line.strip()
        if not line:
            return None
        if line.startswith("#"):
            self.diagnostic_lines_ignored += 1
            return None
        if line.startswith("AMC1,"):
            # Phase 1 test packet seen on serial; do not treat as I/Q data.
            self.amc1_lines_seen += 1
            return None

        chunk, err = parse_amc2_chunk(line)
        if chunk is None:
            self.chunks_invalid += 1
            self.last_error = err
            return None

        self.chunks_received += 1
        buf = self._inflight.get(chunk.frame_id)
        if buf is None:
            buf = _InFlightFrame(
                total_chunks=chunk.total_chunks,
                scale_e6=chunk.scale_e6,
                created_at=ts,
            )
            self._inflight[chunk.frame_id] = buf
        elif buf.total_chunks != chunk.total_chunks or buf.scale_e6 != chunk.scale_e6:
            # Inconsistent metadata inside same frame_id; reject chunk.
            self.chunks_invalid += 1
            self.last_error = f"metadata mismatch for frame_id={chunk.frame_id}"
            return None

        if chunk.chunk_idx in buf.chunks:
            self.chunks_duplicate += 1
            return None

        buf.chunks[chunk.chunk_idx] = chunk.raw_bytes

        if len(buf.chunks) < buf.total_chunks:
            return None

        # All chunks present: reconstruct exact [2, 1024] sample ordering.
        spc = SAMPLE_LENGTH // buf.total_chunks
        q_out = np.empty((NUM_CHANNELS, SAMPLE_LENGTH), dtype=np.int8)
        for cidx in range(buf.total_chunks):
            raw = buf.chunks[cidx]
            s0 = cidx * spc
            s1 = s0 + spc
            q_out[0, s0:s1] = np.frombuffer(raw, dtype=np.int8, count=spc, offset=0)
            q_out[1, s0:s1] = np.frombuffer(raw, dtype=np.int8, count=spc, offset=spc)

        iq_frame = dequantize_iq_int8(q_out, buf.scale_e6)
        del self._inflight[chunk.frame_id]
        self.frames_completed += 1
        return chunk.frame_id, iq_frame

    def stats(self) -> Dict[str, object]:
        return {
            "chunks_received": self.chunks_received,
            "chunks_invalid": self.chunks_invalid,
            "chunks_duplicate": self.chunks_duplicate,
            "frames_completed": self.frames_completed,
            "frames_timed_out": self.frames_timed_out,
            "frames_inflight": len(self._inflight),
            "amc1_lines_seen": self.amc1_lines_seen,
            "diagnostics_ignored": self.diagnostic_lines_ignored,
            "last_error": self.last_error,
        }


class SerialIQReceiver:
    """Thin pyserial wrapper around IQFrameReassembler for ESP32 #2 USB serial."""

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        frame_timeout_s: float = 3.0,
        serial_timeout_s: float = 0.2,
    ) -> None:
        if serial is None:
            raise ImportError("pyserial is not installed.")
        self.port = port
        self.baud = baud
        self.serial_timeout_s = serial_timeout_s
        self.reassembler = IQFrameReassembler(frame_timeout_s=frame_timeout_s)
        self._ser = None

    def open(self) -> None:
        if self._ser is None or not self._ser.is_open:
            self._ser = serial.Serial(
                port=self.port, baudrate=self.baud, timeout=self.serial_timeout_s
            )
            self._ser.reset_input_buffer()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def __enter__(self) -> "SerialIQReceiver":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read_frame(self, poll_timeout_s: float = 0.5) -> Optional[Tuple[int, np.ndarray]]:
        """Poll serial up to poll_timeout_s and return the next complete frame, if any."""
        if self._ser is None or not self._ser.is_open:
            raise RuntimeError("Serial port is not open.")
        deadline = time.monotonic() + poll_timeout_s
        while time.monotonic() < deadline:
            raw = self._ser.readline()
            if not raw:
                self.reassembler.expire_stale()
                continue
            line = raw.decode("ascii", errors="replace").strip()
            result = self.reassembler.feed_line(line)
            if result is not None:
                return result
        self.reassembler.expire_stale()
        return None

    def stats(self) -> Dict[str, object]:
        return self.reassembler.stats()
