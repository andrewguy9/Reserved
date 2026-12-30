"""
protocol.py — Wire serialization for the reserved daemon protocol.

Handles only explicit requests and responses. The SDK's DeviceConstraint never
appears here: by the time a request reaches the wire every device is a
DeviceAllocation. Device names on the wire identify physical devices.

Wire format: single-line JSON terminated by '\\n' over a Unix domain socket.
"""

from __future__ import annotations

import json
from typing import Any

from .core import (
    DeviceAllocation,
    GrantFailure,
    GrantSuccess,
    ReservationRequest,
    ReserveRequest,
    StatusResult,
)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def encode(obj: Any) -> bytes:
    """Serialize a dict to a single-line JSON bytes object terminated by '\\n'."""
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


def decode(line: bytes | str) -> Any:
    """Deserialize one JSON line (may or may not include trailing newline)."""
    if isinstance(line, bytes):
        line = line.decode()
    return json.loads(line.strip())


# ---------------------------------------------------------------------------
# Request deserialization (daemon-side: parse incoming wire messages)
# ---------------------------------------------------------------------------

def parse_request(line: bytes | str) -> dict:
    """Parse a raw wire line into a dict. Raises ValueError on bad JSON."""
    try:
        obj = decode(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("request must be a JSON object")
    return obj


def _allocation_from_wire(obj: dict) -> DeviceAllocation:
    if not isinstance(obj, dict):
        raise ValueError("allocation must be an object")
    return DeviceAllocation(obj["name"], **{k: v for k, v in obj.items() if k != "name"})


def _allocation_to_wire(allocation: DeviceAllocation) -> dict:
    return {"name": allocation.name, **allocation.resources}


def wire_to_reserve_request(obj: dict) -> ReserveRequest:
    """Convert a parsed wire dict to a ReserveRequest."""
    raw_reservations = obj.get("reservations", [])
    if not isinstance(raw_reservations, list):
        raise ValueError("reservations must be an array")
    reservations = []
    for r in raw_reservations:
        if not isinstance(r, dict) or not isinstance(r.get("label"), str):
            raise ValueError("each reservation requires a string label")
        if not isinstance(r.get("allocations", []), list):
            raise ValueError("allocations must be an array")
        reservations.append(ReservationRequest(
            label=r["label"],
            allocations=tuple(_allocation_from_wire(a) for a in r.get("allocations", [])),
        ))
    return ReserveRequest(reservations=tuple(reservations))


# ---------------------------------------------------------------------------
# Request serialization (SDK-side: build wire messages to send)
# ---------------------------------------------------------------------------

def reserve_request_to_wire(request: ReserveRequest) -> bytes:
    """Serialize a ReserveRequest to wire bytes."""
    obj = {
        "op": "reserve",
        "reservations": [
            {
                "label": r.label,
                "allocations": [_allocation_to_wire(a) for a in r.allocations],
            }
            for r in request.reservations
        ],
    }
    return encode(obj)


def status_request_to_wire() -> bytes:
    """Serialize a status request to wire bytes."""
    return encode({"op": "status"})


# ---------------------------------------------------------------------------
# Response serialization (daemon-side: build wire responses)
# ---------------------------------------------------------------------------

def grant_success_to_wire(result: GrantSuccess) -> bytes:
    """Serialize a successful grant result to wire bytes."""
    obj = {
        "ok": True,
        "reservations": [
            {
                "reservation_id": gr.reservation_id,
                "label": gr.label,
                "allocations": [_allocation_to_wire(a) for a in gr.allocations],
            }
            for gr in result.reservations
        ],
    }
    return encode(obj)


def grant_failure_to_wire(result: GrantFailure) -> bytes:
    """Serialize a failed grant result to wire bytes."""
    return encode({"ok": False, "error": result.error})


def status_result_to_wire(result: StatusResult) -> bytes:
    """Serialize a StatusResult to wire bytes."""
    obj = {
        "devices": [
            {
                "name": d.device.name,
                "metadata": dict(d.device.metadata),
                "capacity": dict(d.device.capacity),
                "available": dict(d.available),
            }
            for d in result.devices
        ],
        "reservations": [
            {
                "id": r.id,
                "label": r.label,
                "created_at": r.created_at,
                "allocations": [_allocation_to_wire(a) for a in r.allocations],
            }
            for r in result.reservations
        ],
    }
    return encode(obj)


# ---------------------------------------------------------------------------
# Response deserialization (SDK-side: parse wire responses)
# ---------------------------------------------------------------------------

def parse_response(line: bytes | str) -> dict:
    """Parse a raw wire response line into a dict."""
    try:
        obj = decode(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON response: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("response must be a JSON object")
    return obj
