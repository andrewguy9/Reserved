"""
core.py — Pure functional core for the reserved daemon.

All business logic lives here as pure functions operating on immutable frozen
dataclasses. No IO, no sockets, no global state. Every function takes a Ledger
and returns a new Ledger plus a result object.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


# ---------------------------------------------------------------------------
# Ledger types
# ---------------------------------------------------------------------------

def _name(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("names must be non-empty strings")
    return value


def resource_map(values: Mapping[str, int]) -> Mapping[str, int]:
    """Validate counters and take an immutable snapshot of caller-owned values."""
    if not isinstance(values, Mapping):
        raise ValueError("resources must be a mapping")
    for key, value in values.items():
        _name(key)
        if key == "name" or type(value) is not int or value < 0:
            raise ValueError(f"resource {key!r} must be a non-negative integer")
    return MappingProxyType(dict(values))


def metadata_map(values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping):
        raise ValueError("metadata must be a mapping")
    for key, value in values.items():
        _name(key)
        if key == "name" or not isinstance(value, str):
            raise ValueError(f"metadata {key!r} must be a string")
    return MappingProxyType(dict(values))


def split_attributes(values: Mapping[str, str | int]) -> tuple[Mapping[str, str], Mapping[str, int]]:
    """Partition flat attributes: strings are facts, integers are counters."""
    if not isinstance(values, Mapping):
        raise ValueError("attributes must be a mapping")
    metadata = {k: v for k, v in values.items() if isinstance(v, str)}
    resources = {k: v for k, v in values.items() if not isinstance(v, str)}
    return metadata_map(metadata), resource_map(resources)


def validate_resource_claim(resources: Mapping[str, int]) -> None:
    """Require valid counters and at least one positive claim per allocation."""
    resource_map(resources)
    if not any(amount > 0 for amount in resources.values()):
        raise ValueError("device allocation must claim positive resources")


@dataclass(frozen=True)
class Device:
    name: str
    metadata: Mapping[str, str]
    capacity: Mapping[str, int]

    def __post_init__(self) -> None:
        _name(self.name)
        object.__setattr__(self, "metadata", metadata_map(self.metadata))
        object.__setattr__(self, "capacity", resource_map(self.capacity))
        if self.metadata.keys() & self.capacity.keys():
            raise ValueError("metadata and resource keys must be disjoint")


@dataclass(frozen=True)
class DeviceAvailability:
    device: Device
    available: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "available", resource_map(self.available))


@dataclass(frozen=True, init=False)
class DeviceAllocation:
    """One explicit device and its claims; the grant echoes this record."""
    name: str
    resources: Mapping[str, int]

    def __init__(self, name: str, **resources: int) -> None:
        object.__setattr__(self, "name", _name(name))
        object.__setattr__(self, "resources", resource_map(resources))


@dataclass(frozen=True)
class ReservationRequest:
    """One reservation in a reserve request."""
    label: str
    allocations: tuple[DeviceAllocation, ...]


@dataclass(frozen=True)
class ReserveRequest:
    """A full reserve request — one or more reservations, granted atomically."""
    reservations: tuple[ReservationRequest, ...]


@dataclass(frozen=True)
class GrantedReservation:
    reservation_id: str
    label: str
    allocations: tuple[DeviceAllocation, ...]
    created_at: float


@dataclass(frozen=True)
class ActiveReservation:
    """Tracks a live reservation in the ledger: the allocations it holds."""
    reservation_id: str
    label: str
    allocations: tuple[DeviceAllocation, ...]
    created_at: float


@dataclass(frozen=True)
class Ledger:
    availability: tuple[DeviceAvailability, ...]
    reservations: tuple[ActiveReservation, ...]


# ---------------------------------------------------------------------------
# Grant / release results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GrantSuccess:
    ok: bool = True
    reservations: tuple[GrantedReservation, ...] = ()


@dataclass(frozen=True)
class GrantFailure:
    ok: bool = False
    error: str = "insufficient resources"


GrantResult = GrantSuccess | GrantFailure


@dataclass(frozen=True)
class ReservationStatus:
    id: str
    label: str
    created_at: float
    allocations: tuple[DeviceAllocation, ...]


@dataclass(frozen=True)
class StatusResult:
    devices: tuple[DeviceAvailability, ...]
    reservations: tuple[ReservationStatus, ...]


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_ledger(config: dict) -> Ledger:
    """Build an initial Ledger from a config dict (parsed from reserved.json)."""
    if not isinstance(config, dict) or not isinstance(config.get("devices", []), list):
        raise ValueError("config must contain a devices array")
    devices = []
    names = set()
    for record in config.get("devices", []):
        if not isinstance(record, dict):
            raise ValueError("each device must be an object")
        name = _name(record.get("name"))
        if name in names:
            raise ValueError(f"duplicate device name: {name!r}")
        names.add(name)
        metadata, capacity = split_attributes({k: v for k, v in record.items() if k != "name"})
        device = Device(name, metadata, capacity)
        devices.append(DeviceAvailability(device, capacity))
    return Ledger(availability=tuple(devices), reservations=())


def _availability_index(ledger: Ledger) -> dict[str, int]:
    """Return a name→index map for the availability tuple."""
    return {da.device.name: i for i, da in enumerate(ledger.availability)}


def grant(ledger: Ledger, request: ReserveRequest) -> tuple[Ledger, GrantResult]:
    """
    Attempt to grant all reservations in *request* atomically.

    Returns (new_ledger, GrantSuccess) if all allocations can be satisfied, or
    (original_ledger, GrantFailure) if any allocation cannot be satisfied.
    """
    idx = _availability_index(ledger)
    avail = list(ledger.availability)  # mutable working copy

    # Collect all allocations across all reservations for atomic checking.
    # We'll simulate the subtraction in avail[] and roll back on failure.

    def _fail(reason: str) -> tuple[Ledger, GrantResult]:
        return ledger, GrantFailure(error=reason)

    # Pass 1: check and tentatively subtract.
    for res_req in request.reservations:
        for allocation in res_req.allocations:
            if allocation.name not in idx:
                return _fail(f"unknown device: {allocation.name!r}")
            try:
                validate_resource_claim(allocation.resources)
            except ValueError as exc:
                return _fail(f"invalid allocation on {allocation.name!r} "
                             f"for reservation {res_req.label!r}: {exc}")
            i = idx[allocation.name]
            da = avail[i]
            available = dict(da.available)
            for key, amount in allocation.resources.items():
                if key not in available:
                    return _fail(f"unknown resource {key!r} on {allocation.name!r}")
                if available[key] < amount:
                    return _fail(
                        f"insufficient {key} on {allocation.name!r}: "
                        f"need {amount}, have {available[key]}"
                    )
                available[key] -= amount
            avail[i] = DeviceAvailability(da.device, available)

    # Pass 2: build granted reservations.
    now = time.time()
    granted_reservations: list[GrantedReservation] = []
    active_reservations: list[ActiveReservation] = list(ledger.reservations)

    for res_req in request.reservations:
        reservation_id = secrets.token_hex(3)  # 6 hex chars

        # The grant and the ledger both hold the allocations exactly as requested.
        granted_reservations.append(GrantedReservation(
            reservation_id=reservation_id,
            label=res_req.label,
            allocations=res_req.allocations,
            created_at=now,
        ))
        active_reservations.append(ActiveReservation(
            reservation_id=reservation_id,
            label=res_req.label,
            allocations=res_req.allocations,
            created_at=now,
        ))

    new_ledger = Ledger(
        availability=tuple(avail),
        reservations=tuple(active_reservations),
    )
    return new_ledger, GrantSuccess(reservations=tuple(granted_reservations))


def release(ledger: Ledger, reservation_id: str) -> Ledger:
    """
    Release a reservation by ID, returning capacity to the ledger.

    If the reservation_id is not found the ledger is returned unchanged.
    """
    # Find the reservation.
    target: ActiveReservation | None = None
    remaining: list[ActiveReservation] = []
    for ar in ledger.reservations:
        if ar.reservation_id == reservation_id:
            target = ar
        else:
            remaining.append(ar)

    if target is None:
        return ledger

    idx = _availability_index(ledger)
    avail = list(ledger.availability)

    for claimed in target.allocations:
        if claimed.name not in idx:
            continue
        i = idx[claimed.name]
        da = avail[i]
        available = dict(da.available)
        for key, amount in claimed.resources.items():
            available[key] += amount
        avail[i] = DeviceAvailability(da.device, available)

    return Ledger(
        availability=tuple(avail),
        reservations=tuple(remaining),
    )


def status(ledger: Ledger) -> StatusResult:
    """Return a snapshot of device availability and active reservations."""
    reservations = tuple(
        ReservationStatus(
            id=ar.reservation_id,
            label=ar.label,
            created_at=ar.created_at,
            allocations=ar.allocations,
        )
        for ar in ledger.reservations
    )
    return StatusResult(devices=ledger.availability, reservations=reservations)
