"""Client-side placement by device counts, with resource values used only for fit.

Consolidate minimizes distinct devices across existing and incoming reservations.
Spread keeps incoming reservations compact, then minimizes sharing with existing
and incoming reservations. Existing placements remain fixed. Equal scores follow
constraint and device declaration order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .client import DeviceConstraint, ReservationSpec

from ..core import DeviceAllocation, ReservationRequest, ReserveRequest, validate_resource_claim


DeviceStatusDict = dict  # name, metadata, capacity, available


def _resolve_allocation(device: DeviceStatusDict, constraint: "DeviceConstraint") -> DeviceAllocation | None:
    if constraint.name is not None and device["name"] != constraint.name:
        return None
    if any(device["metadata"].get(key) != value for key, value in constraint.metadata.items()):
        return None
    if any(key not in device["capacity"] for key in constraint.resources):
        return None
    resources = {key: device["capacity"][key] if amount == "*" else amount
                 for key, amount in constraint.resources.items()}
    try:
        validate_resource_claim(resources)
    except ValueError:
        return None
    if any(device["available"][key] < amount for key, amount in resources.items()):
        return None
    return DeviceAllocation(device["name"], **resources)


def _consolidate_score(users: list[int], _unstarted: int) -> tuple[int, ...]:
    return (sum(count > 0 for count in users),)


def _spread_score(users: list[int], unstarted: int) -> tuple[int, ...]:
    # Each unstarted nonempty reservation must touch at least one device.
    # Partial scores are lower bounds on the corresponding complete scores.
    return (sum(users) + unstarted, sum(count * (count - 1) // 2 for count in users))


def _device_users(devices: list[DeviceStatusDict], active: list[dict]) -> list[int]:
    """Count each existing reservation once on each device it touches."""
    index = {device["name"]: i for i, device in enumerate(devices)}
    if len(index) != len(devices):
        raise ValueError("status snapshot contains duplicate device names")
    users = [0] * len(devices)
    for reservation in active:
        if not isinstance(reservation, dict) or not isinstance(reservation.get("allocations"), list):
            raise ValueError("status snapshot requires reservation allocation arrays")
        footprint = set()
        for allocation in reservation["allocations"]:
            if not isinstance(allocation, dict) or not isinstance(allocation.get("name"), str):
                raise ValueError("status snapshot requires allocation device names")
            footprint.add(allocation["name"])
        for name in footprint:
            if name not in index:
                raise ValueError(f"status snapshot contains unknown device {name!r}")
            users[index[name]] += 1
    return users


def _place(
    reservations: list["ReservationSpec"],
    snapshot: dict,
    score: Callable[[list[int], int], tuple[int, ...]],
) -> ReserveRequest:
    """Find the best complete placement without changing the snapshot.

    Resource counters are simulated independently. Device user counts measure
    how many existing and incoming reservations touch each device, regardless
    of allocation count. Availability already accounts for existing claims.
    Branch-and-bound rejects partial placements that cannot improve the best
    score. Identical remaining search states are visited once. Search can still
    grow exponentially for large requests; there is no silent search cutoff.
    """
    if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("devices"), list)
            or not isinstance(snapshot.get("reservations"), list)):
        raise ValueError("status snapshot requires devices and reservations arrays")
    devices = snapshot["devices"]
    users = _device_users(devices, snapshot["reservations"])
    variables = [(i, constraint) for i, (_, constraints) in enumerate(reservations)
                 for constraint in constraints]
    candidates: list[dict[int, DeviceAllocation]] = []
    for reservation, constraint in variables:
        if all(amount != "*" for amount in constraint.resources.values()):
            try:
                validate_resource_claim(constraint.resources)
            except ValueError as exc:
                raise ValueError(f"invalid constraint for reservation {reservations[reservation][0]!r}: {exc}") from exc
        eligible = {}
        for i, device in enumerate(devices):
            allocation = _resolve_allocation(device, constraint)
            if allocation is not None:
                eligible[i] = allocation
        if not eligible:
            raise ValueError(f"no device satisfies constraint {constraint!r} "
                             f"for reservation {reservations[reservation][0]!r}")
        candidates.append(eligible)

    available = [dict(device["available"]) for device in devices]
    footprints: list[set[int]] = [set() for _ in reservations]
    path: list[int] = []
    best: list[int] | None = None
    best_score: tuple[int, ...] | None = None
    seen: set[tuple] = set()

    def search(position: int, unstarted: int) -> None:
        nonlocal best, best_score
        lower_bound = score(users, unstarted)
        if best_score is not None and lower_bound >= best_score:
            return
        if position == len(variables):
            best, best_score = list(path), lower_bound
            return

        reservation, constraint = variables[position]
        footprint = footprints[reservation]
        # Past reservation identities no longer affect future choices. Counts,
        # current footprint, and remaining counters determine this search state.
        state = (position, tuple(tuple(d.values()) for d in available),
                 tuple(users), frozenset(footprint))
        if state in seen:
            return
        seen.add(state)

        for device, allocation in candidates[position].items():
            remaining = available[device]
            if any(remaining[key] < amount for key, amount in allocation.resources.items()):
                continue
            first_device = not footprint
            new_device = device not in footprint
            if new_device:
                footprint.add(device)
                users[device] += 1
            for key, amount in allocation.resources.items():
                remaining[key] -= amount
            path.append(device)
            search(position + 1, unstarted - int(first_device))
            path.pop()
            for key, amount in allocation.resources.items():
                remaining[key] += amount
            if new_device:
                footprint.remove(device)
                users[device] -= 1

    search(0, sum(bool(constraints) for _, constraints in reservations))
    if best is None:
        raise ValueError("no device assignment satisfies all reservations")

    chosen = iter(candidates[position][device] for position, device in enumerate(best))
    return ReserveRequest(tuple(
        ReservationRequest(label, tuple(
            next(chosen) for _ in constraints
        ))
        for label, constraints in reservations
    ))


class ConsolidateSolver:
    """Minimize devices used by existing plus incoming reservations."""

    def solve(
        self, reservations: list["ReservationSpec"], snapshot: dict,
    ) -> ReserveRequest:
        return _place(reservations, snapshot, _consolidate_score)


class SpreadSolver:
    """Minimize reservation footprints, then pairs of reservations sharing devices.

    Repeated allocations on one device count once per reservation. Sharing and
    splitting remain allowed when needed for a feasible placement. This policy
    includes existing reservations from the full machine status snapshot.
    """

    def solve(
        self, reservations: list["ReservationSpec"], snapshot: dict,
    ) -> ReserveRequest:
        return _place(reservations, snapshot, _spread_score)
