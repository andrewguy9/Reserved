#!/usr/bin/env python3
"""Acquire a reservation and exec a command under it."""

from __future__ import annotations

import os
import sys
from typing import Literal

# Ensure the package is importable when run from the repo root.
_here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _here not in sys.path:
    sys.path.insert(0, _here)

from reserved.cli import parse_options, usage_error
from reserved.core import ReserveRequest
from reserved.paths import SOCKET_PATH_HELP
from reserved.sdk.client import (
    DeviceConstraint,
    _get_socket_override,
    _granted_allocation,
    _lease_environment,
    _query_status,
    _send_reserve,
)
from reserved.sdk.errors import DaemonNotRunningError
from reserved.sdk.solvers import ConsolidateSolver, SpreadSolver


_USAGE = f"""Acquire a reservation and exec a command under it.

Usage:
    reserve [options] LABEL [DEVICE...]
    reserve (-h | --help)

Append -- CMD [ARGS...] after the options, label, and devices.

Options:
    -h --help        Show this help.
    --solver SOLVER  Select consolidate or spread [default: consolidate].
    --socket PATH    {SOCKET_PATH_HELP}

DEVICE format: comma-separated key=value pairs. Each DEVICE is a constraint
the solver resolves to one allocation; name= pins a specific device.
    type=TYPE        Device type (cuda, metal, cpu)
    ram=MB|*         RAM in MB, or full configured RAM (alias for ram_mb)
    compute=N|*      Compute units, or full configured budget (alias for compute_units)
    name=NAME        Pin to a physical device.
                     CUDA names are cuda:GPU-<uuid> as printed by nvidia-smi -L.
    Other fields are retained but cannot be satisfied by the built-in solvers.

Each DEVICE must resolve to positive RAM or compute; omitted resource fields are zero.

Examples:
    reserve train type=cuda,ram=8192 -- python train.py
    reserve train 'type=cuda,ram=*,compute=*' -- python train.py
    reserve infer name=cuda:GPU-0a1b2c3d-4e5f-6789-abcd-ef0123456782,ram=8192 -- python infer.py
    reserve dist name=cuda:GPU-...80,ram=1024 name=cuda:GPU-...81,ram=1024 -- python dist.py
"""


def _parse_resource_amount(value: str, field: str) -> int | Literal["*"]:
    if value == "*":
        return "*"
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{field} must be a non-negative integer or '*'") from None


def parse_device_spec(spec: str) -> DeviceConstraint:
    """Parse a DEVICE string like 'type=cuda,ram=8192' into a DeviceConstraint."""
    fields: dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"error: invalid device field {part!r} (expected key=value)")
        key, _, value = part.partition("=")
        fields[key.strip()] = value.strip()

    try:
        return DeviceConstraint(
            type=fields.get("type"),
            name=fields.get("name"),
            ram_mb=_parse_resource_amount(fields.get("ram", fields.get("ram_mb", "0")), "ram_mb"),
            compute_units=_parse_resource_amount(
                fields.get("compute", fields.get("compute_units", "0")), "compute_units",
            ),
            extra_fields={
                key: value for key, value in fields.items()
                if key not in {"type", "name", "ram", "ram_mb", "compute", "compute_units"}
            },
        )
    except ValueError as exc:
        usage_error(str(exc))


def build_reserve_request(
    label: str,
    constraints: list[DeviceConstraint],
    solver: ConsolidateSolver | SpreadSolver,
    devices: list[dict],
) -> ReserveRequest:
    """Resolve the CLI's constraints against *devices* from a status reply."""
    return solver.solve([(label, constraints)], devices)


def build_exec_env(
    base_env: dict[str, str],
    granted_allocations: list[dict],
    reservation_id: str,
    lease_fd: int | None,
) -> dict[str, str]:
    """Pass granted allocations and CUDA visibility to the child process."""
    allocations = [_granted_allocation(a) for a in granted_allocations]
    return _lease_environment(base_env, allocations, reservation_id, lease_fd)


def main(argv: list[str] | None = None) -> None:
    # Parse only reserve's arguments so the worker gets its exact argument vector.
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        sep = argv.index("--")
        reserve_args = argv[:sep]
        cmd_args = argv[sep + 1 :]
    else:
        reserve_args = argv
        cmd_args = []

    args = parse_options(_USAGE, reserve_args)
    if not cmd_args:
        usage_error("no command specified after '--'")
    solver_name = args["--solver"]
    if solver_name not in {"consolidate", "spread"}:
        usage_error("--solver must be consolidate or spread")

    socket_path = _get_socket_override(args["--socket"])
    solver = SpreadSolver() if solver_name == "spread" else ConsolidateSolver()

    constraints = [parse_device_spec(text) for text in args["DEVICE"]]
    label = args["LABEL"]

    try:
        status = _query_status(socket_path)
    except DaemonNotRunningError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    try:
        req = build_reserve_request(label, constraints, solver, status["devices"])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Submit request to daemon.
    try:
        resp, fds = _send_reserve(socket_path, req, num_reservations=1)
    except DaemonNotRunningError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    if not resp.get("ok"):
        print(f"error: reservation failed — {resp.get('error', 'unknown error')}", file=sys.stderr)
        # Close any stray fds.
        import os as _os
        for fd in fds:
            try:
                _os.close(fd)
            except OSError:
                pass
        sys.exit(1)

    granted = resp["reservations"][0]
    reservation_id = granted["reservation_id"]
    granted_allocations = granted["allocations"]

    # We have exactly one lease fd.
    lease_fd = fds[0] if fds else None

    env = build_exec_env(os.environ, granted_allocations, reservation_id, lease_fd)
    if lease_fd is not None:
        # Clear FD_CLOEXEC so CMD inherits the lease fd across exec.
        os.set_inheritable(lease_fd, True)

    # Replace this process with CMD.
    try:
        os.execvpe(cmd_args[0], cmd_args, env)
    except FileNotFoundError:
        print(f"error: command not found: {cmd_args[0]!r}", file=sys.stderr)
        if lease_fd is not None:
            os.close(lease_fd)
        sys.exit(127)


if __name__ == "__main__":
    main()
