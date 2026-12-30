#!/usr/bin/env python3
"""Generate a reserved config from the hardware detected on this machine."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# Ensure the package is importable when run from the repo root.
_here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _here not in sys.path:
    sys.path.insert(0, _here)

from reserved.cli import parse_options, usage_error
from reserved.core import load_ledger
from reserved.sdk import torch_cuda_uuid


_USAGE = """Generate a reserved config from the hardware detected on this machine.

Usage:
    reserved-generate-config [--gpu-ram-fraction F] [--cpu-ram-fraction F]
    reserved-generate-config (-h | --help)

Options:
    -h --help             Show this help.
    --gpu-ram-fraction F  Fraction of each CUDA card's memory to commit to
                          reservations, in (0, 1] [default: 1.0].
    --cpu-ram-fraction F  Fraction of total system RAM to commit to CPU
                          reservations, in (0, 1] [default: 0.8].

Detects NVIDIA GPUs through torch's device properties: each card's GPU UUID,
total memory, and streaming multiprocessor count. Device names are
cuda:GPU-<uuid>, ram is the card's memory in MiB, and sms is its
multiprocessor count. Run it with no CUDA_VISIBLE_DEVICES so every card is
listed. PyTorch must be importable (with CUDA support to detect NVIDIA GPUs).
Also adds one cpu device with the OS-reported logical CPU count as
threads and the configured fraction of total system RAM as ram,
rounded down to whole MiB. The default leaves 20% outside the CPU reservation
budget for the OS and other applications. Metal devices are not detected yet;
add them to the generated file by hand, using cores for their GPU core count.

    reserved-generate-config > ~/.config/reserved/reserved.json
"""

MIB = 1024 * 1024


def devices_from_torch(torch_module: Any, ram_fraction: float = 1.0) -> list[dict]:
    """Return one device record per CUDA device *torch_module* reports.

    ``ram_fraction`` scales each card's memory budget and must be in (0, 1].
    """
    if not 0 < ram_fraction <= 1:
        raise ValueError(f"ram_fraction must be in (0, 1], got {ram_fraction}")
    devices = []
    for index in range(torch_module.cuda.device_count()):
        properties = torch_module.cuda.get_device_properties(index)
        devices.append({
            "name": f"cuda:{torch_cuda_uuid(properties)}",
            "type": "cuda",
            "ram": int(properties.total_memory // MIB * ram_fraction),
            "sms": properties.multi_processor_count,
        })
    return devices


def device_from_system(ram_fraction: float = 0.8) -> dict:
    """Return a CPU record using hardware threads and a fraction of total RAM."""
    if not 0 < ram_fraction <= 1:
        raise ValueError(f"cpu_ram_fraction must be in (0, 1], got {ram_fraction}")
    thread_count = os.cpu_count()
    if thread_count is None or thread_count <= 0:
        raise ValueError("cannot detect the system's logical CPU count")
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot detect total system RAM: {exc}") from exc
    if pages <= 0 or page_size <= 0:
        raise ValueError("cannot detect total system RAM: invalid page count or size")
    return {
        "name": "cpu",
        "type": "cpu",
        "ram": int(pages * page_size * ram_fraction / MIB),
        "threads": thread_count,
    }


def render_config(
    torch_module: Any, ram_fraction: float = 1.0, *, cpu_ram_fraction: float = 0.8,
) -> str:
    """Return validated config JSON for the visible CUDA cards and host CPU."""
    devices = devices_from_torch(torch_module, ram_fraction)
    devices.append(device_from_system(cpu_ram_fraction))
    config = {"devices": devices}
    load_ledger(config)  # raises ValueError if a name or field would be rejected
    return json.dumps(config, indent=2) + "\n"


def _parse_ram_fraction(value: str, option: str) -> float:
    try:
        fraction = float(value)
    except ValueError:
        usage_error(f"{option} must be a number, got {value!r}")
    if not 0 < fraction <= 1:
        usage_error(f"{option} must be in (0, 1], got {value!r}")
    return fraction


def main(argv: list[str] | None = None) -> None:
    args = parse_options(_USAGE, argv)
    gpu_ram_fraction = _parse_ram_fraction(args["--gpu-ram-fraction"], "--gpu-ram-fraction")
    cpu_ram_fraction = _parse_ram_fraction(args["--cpu-ram-fraction"], "--cpu-ram-fraction")

    try:
        import torch  # type: ignore[import]
    except ImportError as exc:
        print(f"error: PyTorch with CUDA support is required to read the cards: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        sys.stdout.write(render_config(torch, gpu_ram_fraction, cpu_ram_fraction=cpu_ram_fraction))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
