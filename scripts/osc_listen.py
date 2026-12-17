"""Listen for OSC packets (default 127.0.0.1:9000) and print decoded summaries.

Useful for checking xdna1-mocap output without launching VRChat, or for seeing
what another app is sending to VRChat's input port.

Examples::

    python scripts/osc_listen.py --port 9000 --seconds 5
    python scripts/osc_listen.py --port 9000 --json
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))
sys.path.insert(0, str(_HERE.parents[1].parent / "vrc-osc-bridge" / "src"))

from vrc_osc import FACE_ADDRESS, decode_face_payload, decode_message  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Listen and decode VRChat OSC input packets")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--seconds", type=float, default=0.0, help="0 = until Ctrl+C")
    p.add_argument("--json", action="store_true", help="print only a JSON summary at exit")
    args = p.parse_args(argv)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    sock.settimeout(0.25)
    counts: dict[str, int] = {}
    face_payloads: list[bytes] = []
    last_face: dict[str, float] | None = None
    last_trackers: dict[str, list[float]] = {}
    t0 = time.perf_counter()
    try:
        while True:
            if args.seconds and (time.perf_counter() - t0) >= args.seconds:
                break
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                address, values = decode_message(data)
            except Exception as exc:  # noqa: BLE001
                if not args.json:
                    print(f"decode error from {addr}: {exc}")
                continue
            counts[address] = counts.get(address, 0) + 1
            if address == FACE_ADDRESS and values and isinstance(values[0], (bytes, bytearray)):
                blob = bytes(values[0])
                face_payloads.append(blob)
                if len(blob) == 102:
                    last_face = decode_face_payload(blob)
            elif address.endswith(("/position", "/rotation")) and values:
                last_trackers[address] = [round(float(v), 4) for v in values]
            if not args.json and (counts[address] <= 2 or address.startswith("/tracking/face")):
                if address == FACE_ADDRESS:
                    print(f"{address} blob={len(values[0])}B")
                else:
                    print(f"{address} {tuple(round(float(v), 3) for v in values)}")
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()

    summary = {
        "packets": sum(counts.values()),
        "addresses": counts,
        "face_blob_count": len(face_payloads),
        "face_blob_sizes": sorted({len(b) for b in face_payloads}),
        "last_face_nonzero": (
            {k: round(v, 3) for k, v in last_face.items() if v > 0.005} if last_face else {}
        ),
        "last_trackers": last_trackers,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())