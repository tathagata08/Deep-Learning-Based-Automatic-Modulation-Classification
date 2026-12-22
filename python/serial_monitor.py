#!/usr/bin/env python3
"""
AMC Phase 1 — Serial Packet Receiver & Verifier

Reads AMC1 ASCII packets forwarded over USB serial by ESP32 #2 (Receiver),
ignores diagnostic lines beginning with '#', independently verifies packet
structure, sequence numbers, checksum, and deterministic payload contents,
and prints a complete reception and packet-loss report.

Packet Format:
    AMC1,<sequence_number>,<payload_hex>,<checksum>
    - payload[i] = (sequence_number + i) & 0xFF   for i = 0..31
    - payload_hex: exactly 64 hexadecimal characters (32 bytes)
    - checksum: sum(payload[0..31]) % 65536
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import re
import sys
import time
from typing import Iterable, List, Optional, Set, Tuple

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None  # type: ignore[assignment]
    list_ports = None  # type: ignore[assignment]

PROTOCOL_TAG = "AMC1"
PAYLOAD_SIZE = 32
PAYLOAD_HEX_LEN = PAYLOAD_SIZE * 2
DEFAULT_EXPECTED_PACKETS = 1000
DEFAULT_BAUD_RATE = 115200
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_IDLE_TIMEOUT_S = 10.0

_DIGITS_RE = re.compile(r"^[0-9]+$")
_HEX64_RE = re.compile(rf"^[0-9A-Fa-f]{{{PAYLOAD_HEX_LEN}}}$")


# ---------------------------------------------------------------------------
# Protocol Helpers (must match firmware exactly)
# ---------------------------------------------------------------------------

def expected_payload(seq: int) -> bytes:
    """Return the deterministic 32-byte payload for sequence number `seq`."""
    return bytes(((seq + i) & 0xFF) for i in range(PAYLOAD_SIZE))


def compute_checksum(payload: bytes) -> int:
    """Return sum of all payload bytes modulo 65536."""
    return sum(payload) % 65536


def build_packet(seq: int, payload: Optional[bytes] = None, checksum: Optional[int] = None) -> str:
    """Format an AMC1 ASCII packet string (matching transmitter firmware)."""
    data = expected_payload(seq) if payload is None else payload
    chk = compute_checksum(data) if checksum is None else checksum
    return f"{PROTOCOL_TAG},{seq},{data.hex().upper()},{chk}"


# ---------------------------------------------------------------------------
# Verification Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ParseResult:
    """Outcome of parsing and validating one raw non-diagnostic serial line."""

    raw_line: str
    is_valid: bool
    seq: Optional[int] = None
    payload: Optional[bytes] = None
    received_checksum: Optional[int] = None
    expected_checksum: Optional[int] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    """Summary metrics computed at the end of a Phase 1 test run."""

    expected_packets: int
    total_received: int
    valid_packets: int
    invalid_packets: int
    missing_packets: int
    duplicate_packets: int
    out_of_order_packets: int
    packet_loss_pct: float
    unrecovered_loss_pct: float
    elapsed_seconds: Optional[float]
    effective_rate_pps: Optional[float]
    diagnostic_lines_ignored: int
    structure_errors: int
    seq_range_errors: int
    checksum_errors: int
    payload_errors: int
    missing_seqs: List[int]
    invalid_seqs: List[int]
    duplicate_seqs: List[int]
    out_of_order_seqs: List[int]
    stop_reason: str


def parse_and_validate_packet(line: str, expected_count: int = DEFAULT_EXPECTED_PACKETS) -> ParseResult:
    """Parse one AMC1 record and verify structure, sequence, checksum, and payload."""
    parts = line.split(",")
    if len(parts) != 4:
        return ParseResult(
            raw_line=line,
            is_valid=False,
            errors=[f"structure: expected 4 comma-separated fields, got {len(parts)}"],
        )

    tag, seq_str, payload_hex, checksum_str = parts

    if tag != PROTOCOL_TAG:
        return ParseResult(
            raw_line=line,
            is_valid=False,
            errors=[f"structure: invalid protocol tag '{tag}' (expected '{PROTOCOL_TAG}')"],
        )

    if not _DIGITS_RE.match(seq_str):
        return ParseResult(
            raw_line=line,
            is_valid=False,
            errors=[f"structure: invalid sequence number '{seq_str}'"],
        )

    if not _HEX64_RE.match(payload_hex):
        return ParseResult(
            raw_line=line,
            is_valid=False,
            errors=[
                f"structure: payload_hex must be exactly {PAYLOAD_HEX_LEN} hex characters "
                f"(got len={len(payload_hex)})"
            ],
        )

    if not _DIGITS_RE.match(checksum_str):
        return ParseResult(
            raw_line=line,
            is_valid=False,
            errors=[f"structure: invalid checksum '{checksum_str}'"],
        )

    seq = int(seq_str)
    received_checksum = int(checksum_str)
    if received_checksum > 65535:
        return ParseResult(
            raw_line=line,
            is_valid=False,
            seq=seq,
            errors=[f"structure: checksum out of range ({received_checksum} > 65535)"],
        )

    payload = bytes.fromhex(payload_hex)
    exp_checksum = compute_checksum(payload)
    errors: List[str] = []

    if seq < 0 or seq >= expected_count:
        errors.append(f"seq_range: {seq} outside 0..{expected_count - 1}")
    else:
        exp_payload = expected_payload(seq)
        if payload != exp_payload:
            errors.append("payload: mismatch against deterministic rule")

    if received_checksum != exp_checksum:
        errors.append(f"checksum: got {received_checksum}, expected {exp_checksum}")

    return ParseResult(
        raw_line=line,
        is_valid=(len(errors) == 0),
        seq=seq,
        payload=payload,
        received_checksum=received_checksum,
        expected_checksum=exp_checksum,
        errors=errors,
    )


class PacketVerifier:
    """Tracks AMC1 packet reception, ordering, duplicates, errors, and loss."""

    def __init__(self, expected_count: int = DEFAULT_EXPECTED_PACKETS) -> None:
        if expected_count <= 0:
            raise ValueError("expected_count must be positive")
        self.expected_count = expected_count

        self.total_received = 0
        self.diagnostic_lines_ignored = 0

        self.seen_seqs: Set[int] = set()
        self.seen_valid_seqs: Set[int] = set()
        self.seen_invalid_seqs: Set[int] = set()

        self.invalid_packets = 0
        self.duplicate_packets = 0
        self.out_of_order_packets = 0

        self.structure_errors = 0
        self.seq_range_errors = 0
        self.checksum_errors = 0
        self.payload_errors = 0

        self.duplicate_seqs: List[int] = []
        self.out_of_order_seqs: List[int] = []
        self.invalid_details: List[Tuple[Optional[int], str]] = []

        self.highest_seq_seen: Optional[int] = None
        self.first_packet_time: Optional[float] = None
        self.last_packet_time: Optional[float] = None

    @property
    def accounted_count(self) -> int:
        """Number of unique sequence numbers in 0..N-1 accounted for (valid or invalid)."""
        return len(self.seen_seqs)

    @property
    def is_complete(self) -> bool:
        """True once every sequence number 0..N-1 has been accounted for."""
        return self.accounted_count >= self.expected_count

    def process_line(self, raw_line: str, timestamp: Optional[float] = None) -> Optional[ParseResult]:
        """
        Process one serial line.
        Returns None for blank lines and diagnostic lines starting with '#'.
        Otherwise returns a ParseResult describing the packet validation.
        """
        line = raw_line.strip()
        if not line:
            return None
        if line.startswith("#"):
            self.diagnostic_lines_ignored += 1
            return None

        now = time.monotonic() if timestamp is None else timestamp
        if self.first_packet_time is None:
            self.first_packet_time = now
        self.last_packet_time = now

        self.total_received += 1
        result = parse_and_validate_packet(line, self.expected_count)

        # Record failure categories once per failing packet.
        if not result.is_valid:
            self.invalid_packets += 1
            for err in result.errors:
                if err.startswith("structure:"):
                    self.structure_errors += 1
                elif err.startswith("seq_range:"):
                    self.seq_range_errors += 1
                elif err.startswith("checksum:"):
                    self.checksum_errors += 1
                elif err.startswith("payload:"):
                    self.payload_errors += 1
            self.invalid_details.append((result.seq, "; ".join(result.errors)))

        seq = result.seq
        if seq is not None and 0 <= seq < self.expected_count and not any(
            e.startswith("structure:") for e in result.errors
        ):
            if seq in self.seen_seqs:
                self.duplicate_packets += 1
                self.duplicate_seqs.append(seq)
            else:
                self.seen_seqs.add(seq)
                if self.highest_seq_seen is not None and seq < self.highest_seq_seen:
                    self.out_of_order_packets += 1
                    self.out_of_order_seqs.append(seq)
                else:
                    self.highest_seq_seen = seq

            if result.is_valid:
                self.seen_valid_seqs.add(seq)
                self.seen_invalid_seqs.discard(seq)
            elif seq not in self.seen_valid_seqs:
                self.seen_invalid_seqs.add(seq)

        return result

    def build_report(self, stop_reason: str = "complete") -> VerificationReport:
        """Compute final summary statistics across all observed packets."""
        missing_seqs = [
            seq for seq in range(self.expected_count) if seq not in self.seen_seqs
        ]
        invalid_seqs = sorted(self.seen_invalid_seqs)

        valid_count = len(self.seen_valid_seqs)
        missing_count = len(missing_seqs)
        packet_loss_pct = (missing_count / self.expected_count) * 100.0
        unrecovered_loss_pct = ((self.expected_count - valid_count) / self.expected_count) * 100.0

        elapsed: Optional[float] = None
        rate_pps: Optional[float] = None
        if self.first_packet_time is not None and self.last_packet_time is not None:
            span = self.last_packet_time - self.first_packet_time
            if span > 0.0:
                elapsed = span
                rate_pps = valid_count / span
            elif self.total_received > 0:
                elapsed = 0.0

        return VerificationReport(
            expected_packets=self.expected_count,
            total_received=self.total_received,
            valid_packets=valid_count,
            invalid_packets=self.invalid_packets,
            missing_packets=missing_count,
            duplicate_packets=self.duplicate_packets,
            out_of_order_packets=self.out_of_order_packets,
            packet_loss_pct=packet_loss_pct,
            unrecovered_loss_pct=unrecovered_loss_pct,
            elapsed_seconds=elapsed,
            effective_rate_pps=rate_pps,
            diagnostic_lines_ignored=self.diagnostic_lines_ignored,
            structure_errors=self.structure_errors,
            seq_range_errors=self.seq_range_errors,
            checksum_errors=self.checksum_errors,
            payload_errors=self.payload_errors,
            missing_seqs=missing_seqs,
            invalid_seqs=invalid_seqs,
            duplicate_seqs=list(self.duplicate_seqs),
            out_of_order_seqs=list(self.out_of_order_seqs),
            stop_reason=stop_reason,
        )


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def format_seq_ranges(seqs: Iterable[int], max_items: int = 12) -> str:
    """Format a sequence list into compact ranges (e.g., '0-3, 15, 42-44')."""
    ordered = sorted(set(seqs))
    if not ordered:
        return "none"

    ranges: List[str] = []
    start = prev = ordered[0]
    for s in ordered[1:]:
        if s == prev + 1:
            prev = s
        else:
            ranges.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = s
    ranges.append(str(start) if start == prev else f"{start}-{prev}")

    if len(ranges) > max_items:
        shown = ", ".join(ranges[:max_items])
        return f"{shown} ... (+{len(ranges) - max_items} more ranges)"
    return ", ".join(ranges)


def format_report(report: VerificationReport) -> str:
    """Render a clean human-readable final Phase 1 test report."""
    elapsed_str = f"{report.elapsed_seconds:.3f} s" if report.elapsed_seconds is not None else "N/A"
    rate_str = (
        f"{report.effective_rate_pps:.2f} valid pkt/s"
        if report.effective_rate_pps is not None
        else "N/A"
    )

    lines = [
        "",
        "============================================================",
        "  AMC PHASE 1 — FINAL SERIAL VERIFICATION REPORT",
        "============================================================",
        f"  Stop Reason            : {report.stop_reason}",
        f"  Expected Packets       : {report.expected_packets}",
        f"  Packets Received       : {report.total_received}",
        f"  Valid Packets (unique) : {report.valid_packets}",
        f"  Invalid Packets        : {report.invalid_packets}",
        f"  Missing Packets        : {report.missing_packets}",
        f"  Duplicate Packets      : {report.duplicate_packets}",
        f"  Out-of-Order Packets   : {report.out_of_order_packets}",
        f"  Diagnostic Lines Ignored: {report.diagnostic_lines_ignored}",
        "------------------------------------------------------------",
        f"  Packet Loss (missing)  : {report.packet_loss_pct:.2f}%",
        f"  Unrecovered (miss+inv) : {report.unrecovered_loss_pct:.2f}%",
        f"  Reception Window       : {elapsed_str}",
        f"  Effective RX Rate      : {rate_str}",
        "------------------------------------------------------------",
        f"  Error Breakdown        : structure={report.structure_errors}, "
        f"seq_range={report.seq_range_errors}, "
        f"checksum={report.checksum_errors}, "
        f"payload={report.payload_errors}",
        f"  Missing Sequences      : {format_seq_ranges(report.missing_seqs)}",
        f"  Invalid Sequences      : {format_seq_ranges(report.invalid_seqs)}",
        f"  Duplicate Sequences    : {format_seq_ranges(report.duplicate_seqs)}",
        f"  Out-of-Order Sequences : {format_seq_ranges(report.out_of_order_seqs)}",
        "============================================================",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Serial Port Runtime
# ---------------------------------------------------------------------------

def print_available_ports() -> int:
    """List detected serial COM ports and exit."""
    if list_ports is None:
        print("ERROR: pyserial is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    ports = list(list_ports.comports())
    if not ports:
        print("No serial COM ports detected.")
        return 0

    print("Detected serial ports:")
    for info in ports:
        desc = info.description or "Unknown device"
        print(f"  {info.device:<10} {desc}")
    return 0


def run_serial_monitor(args: argparse.Namespace) -> int:
    """Open the requested COM port, verify packets, and print the final report."""
    if serial is None:
        print("ERROR: pyserial is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    verifier = PacketVerifier(expected_count=args.expected)
    start_time = time.monotonic()
    last_packet_time: Optional[float] = None
    stop_reason = "completed"

    print(f"Opening {args.port} at {args.baud} baud...")
    print(f"Expecting {args.expected} AMC1 packets (timeout={args.timeout:.1f}s, idle_timeout={args.idle_timeout:.1f}s)")
    print("Press Ctrl+C to stop early and display the report.\n")

    try:
        with serial.Serial(port=args.port, baudrate=args.baud, timeout=0.2) as ser:
            ser.reset_input_buffer()
            print("Listening for packets from ESP32 #2 Receiver...")

            while True:
                now = time.monotonic()
                if args.timeout > 0 and (now - start_time) >= args.timeout:
                    stop_reason = f"overall timeout ({args.timeout:.1f}s)"
                    break

                if (
                    args.idle_timeout > 0
                    and last_packet_time is not None
                    and (now - last_packet_time) >= args.idle_timeout
                ):
                    stop_reason = f"idle timeout ({args.idle_timeout:.1f}s with no new packets)"
                    break

                raw_bytes = ser.readline()
                if not raw_bytes:
                    continue

                line = raw_bytes.decode("ascii", errors="replace").strip()
                if not line:
                    continue

                if line.startswith("#"):
                    verifier.diagnostic_lines_ignored += 1
                    if args.show_diagnostics:
                        print(f"[ESP32] {line}")
                    continue

                rx_time = time.monotonic()
                result = verifier.process_line(line, timestamp=rx_time)
                last_packet_time = rx_time

                if result is None:
                    continue

                if args.show_packets:
                    status = "OK" if result.is_valid else f"INVALID ({'; '.join(result.errors)})"
                    seq_label = str(result.seq) if result.seq is not None else "?"
                    print(f"[RX] seq={seq_label:<4} {status}")
                elif not args.quiet:
                    if not result.is_valid:
                        print(f"[WARN] Invalid packet: {'; '.join(result.errors)} | raw='{line}'")
                    elif verifier.total_received % 100 == 0 or verifier.is_complete:
                        print(
                            f"[PROGRESS] received={verifier.total_received} "
                            f"valid={len(verifier.seen_valid_seqs)}/{args.expected} "
                            f"invalid={verifier.invalid_packets} "
                            f"dup={verifier.duplicate_packets}"
                        )

                if verifier.is_complete:
                    stop_reason = f"all {args.expected} sequence numbers accounted for"
                    break

    except serial.SerialException as exc:
        print(f"\nERROR: Could not open or read '{args.port}': {exc}", file=sys.stderr)
        print("Troubleshooting tips:", file=sys.stderr)
        print("  1. Verify the COM port with: python serial_monitor.py --list-ports", file=sys.stderr)
        print("  2. Close Arduino IDE Serial Monitor or any other app using the port.", file=sys.stderr)
        print("  3. Confirm you are using a USB data cable (not charge-only).", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        stop_reason = "stopped by user (Ctrl+C)"

    report = verifier.build_report(stop_reason=stop_reason)
    print(format_report(report))

    return 0 if (report.missing_packets == 0 and report.invalid_packets == 0) else 2


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AMC Phase 1 — ESP32 serial packet receiver and verifier."
    )
    parser.add_argument(
        "-p",
        "--port",
        help="Serial COM port for ESP32 #2 Receiver (e.g., COM3).",
    )
    parser.add_argument(
        "-b",
        "--baud",
        type=int,
        default=DEFAULT_BAUD_RATE,
        help=f"Serial baud rate (default: {DEFAULT_BAUD_RATE}).",
    )
    parser.add_argument(
        "-n",
        "--expected",
        type=int,
        default=DEFAULT_EXPECTED_PACKETS,
        help=f"Expected number of packets, seq 0..N-1 (default: {DEFAULT_EXPECTED_PACKETS}).",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Overall timeout in seconds (default: {DEFAULT_TIMEOUT_S}). Use 0 to disable.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT_S,
        help=(
            f"Stop after this many seconds with no new packets once reception starts "
            f"(default: {DEFAULT_IDLE_TIMEOUT_S}). Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List available serial COM ports and exit.",
    )
    parser.add_argument(
        "--show-diagnostics",
        action="store_true",
        help="Display '#'-prefixed diagnostic lines from ESP32 #2 (still excluded from stats).",
    )
    parser.add_argument(
        "--show-packets",
        action="store_true",
        help="Print validation status for every received packet.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live progress lines; print only the final report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.list_ports:
        return print_available_ports()
    if not args.port:
        print("ERROR: --port is required (or use --list-ports).", file=sys.stderr)
        return 1
    if args.expected <= 0:
        print("ERROR: --expected must be a positive integer.", file=sys.stderr)
        return 1
    if args.baud <= 0:
        print("ERROR: --baud must be a positive integer.", file=sys.stderr)
        return 1
    return run_serial_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
