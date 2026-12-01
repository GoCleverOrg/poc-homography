#!/usr/bin/env python3
"""Standalone camera capability discovery CLI.

Builds a :class:`mira_camera.Camera` from command-line arguments and prints
which SDK operations the camera driver supports, plus its health.

Usage::

    python -m ptz_discovery_and_control.hikvision.discover IP USERNAME PASSWORD
"""

from __future__ import annotations

import sys

from mira_camera import Camera


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("Usage: python -m ptz_discovery_and_control.hikvision.discover IP USER PASS")
        return 2

    ip, username, password = args
    camera = Camera(ip, "hikvision", ip, username, password)
    for capability in camera.capabilities():
        print(f"supported  {capability}")
    health = camera.health()
    print(f"health     ok={health['ok']} latency_ms={health.get('latency_ms')}")
    return 0 if health["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
