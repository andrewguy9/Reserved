"""Placement policy counts device identities; resource values only establish fit."""

from copy import deepcopy
from itertools import product

import pytest

from reserved import core, protocol
from reserved.core import DeviceAllocation, ReservationRequest, ReserveRequest
from reserved.sdk.client import DeviceConstraint
from reserved.sdk.solvers import ConsolidateSolver, SpreadSolver


def device(name, slots, **metadata):
    return {"name": name, "metadata": metadata,
            "capacity": {"slots": slots}, "available": {"slots": slots}}


def names(request):
    return [[allocation.name for allocation in reservation.allocations]
            for reservation in request.reservations]


SOLVERS = [ConsolidateSolver(), SpreadSolver()]


def snapshot(devices, active=()):
    return {"devices": devices, "reservations": list(active)}


def active(*device_names):
    return {"id": "existing", "label": "same-label", "created_at": 0,
            "allocations": [{"name": name} for name in device_names]}


@pytest.mark.parametrize("solver, expected", [
    (ConsolidateSolver(), "a"), (SpreadSolver(), "b"),
])
def test_sequential_jobs_use_existing_machine_reservations(solver, expected):
    ledger = core.load_ledger({"devices": [
        {"name": "a", "type": "worker", "slots": 100},
        {"name": "b", "type": "worker", "slots": 100},
    ]})
    empty = protocol.decode(protocol.status_result_to_wire(core.status(ledger)))
    first = solver.solve([("job-a", [DeviceConstraint(type="worker", slots=10)])], empty)
    assert names(first) == [["a"]]
    held, grant = core.grant(ledger, first)
    assert grant.ok
    status = protocol.decode(protocol.status_result_to_wire(core.status(held)))
    original = deepcopy(status)

    second = solver.solve([("job-b", [DeviceConstraint(type="worker", slots=20)])], status)

    assert names(second) == [[expected]]
    assert status == original
    assert status["devices"][0]["available"] == {"slots": 90}


def test_consolidate_prefers_an_occupied_device_after_an_idle_device():
    status = snapshot([device("idle", 100), device("occupied", 100)], [active("occupied")])

    result = ConsolidateSolver().solve([("new", [DeviceConstraint(slots=20)])], status)

    assert names(result) == [["occupied"]]


def test_spread_counts_reservations_instead_of_claims_or_resource_amounts():
    devices = [device("more-jobs", 100), device("fewer-jobs", 100)]
    devices[0]["available"]["slots"] = 80
    devices[1]["available"]["slots"] = 10
    status = snapshot(devices, [
        active("more-jobs"), active("more-jobs"),
        active("fewer-jobs", "fewer-jobs", "fewer-jobs"), active(),
    ])

    result = SpreadSolver().solve([("new", [DeviceConstraint(slots=10)])], status)

    # Three allocations of one old reservation count once. Duplicate labels
    # do not combine distinct old reservations. Zero-resource leases count too.
    assert names(result) == [["fewer-jobs"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_existing_claims_are_not_subtracted_twice(solver):
    devices = [device("only", 100)]
    devices[0]["available"]["slots"] = 20
    existing = active("only")
    existing["allocations"][0]["slots"] = 80

    result = solver.solve([("new", [DeviceConstraint(slots=20)])], snapshot(devices, [existing]))

    assert names(result) == [["only"]]


def test_spread_avoids_all_devices_touched_by_an_existing_reservation():
    status = snapshot([device("a", 10), device("b", 10), device("idle", 10)],
                      [active("a", "b", "a")])
    result = SpreadSolver().solve([
        ("new", [DeviceConstraint(slots=1), DeviceConstraint(slots=1)]),
    ], status)
    assert names(result) == [["idle", "idle"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_full_snapshot_is_required_instead_of_assuming_no_active_reservations(solver):
    with pytest.raises(ValueError, match="snapshot"):
        solver.solve([("new", [DeviceConstraint(slots=1)])], {"devices": [device("a", 10)]})


@pytest.mark.parametrize("solver", SOLVERS)
def test_active_reservation_with_unknown_device_is_a_snapshot_error(solver):
    with pytest.raises(ValueError, match="unknown device"):
        solver.solve([("new", [DeviceConstraint(slots=1)])],
                     snapshot([device("a", 10)], [active("missing")]))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("existing", [None, {}, {"allocations": None},
                                      {"allocations": [None]}, {"allocations": [{"name": 1}]}])
def test_invalid_active_reservation_context_is_rejected(solver, existing):
    with pytest.raises(ValueError, match="snapshot"):
        solver.solve([("new", [DeviceConstraint(slots=1)])],
                     snapshot([device("a", 10)], [existing]))


@pytest.mark.parametrize("solver", SOLVERS)
def test_duplicate_snapshot_device_names_are_rejected(solver):
    with pytest.raises(ValueError, match="duplicate device"):
        solver.solve([("new", [DeviceConstraint(slots=1)])],
                     snapshot([device("a", 10), device("a", 10)]))


def test_consolidate_minimizes_the_request_device_set():
    request = ConsolidateSolver().solve([
        ("pipeline", [DeviceConstraint(slots=4), DeviceConstraint(slots=6)]),
    ], snapshot([device("small", 4), device("large", 10)]))

    assert names(request) == [["large", "large"]]


def test_consolidate_packs_across_reservation_boundaries():
    request = ConsolidateSolver().solve([
        ("first", [DeviceConstraint(slots=2)]),
        ("second", [DeviceConstraint(slots=2)]),
    ], snapshot([device("a", 10), device("b", 10)]))

    assert names(request) == [["a"], ["a"]]


@pytest.mark.parametrize("capacities", [(100, 10), (10, 100)])
def test_spread_keeps_whole_reservations_separate(capacities):
    request = SpreadSolver().solve([
        ("first", [DeviceConstraint(slots=1), DeviceConstraint(slots=1)]),
        ("second", [DeviceConstraint(slots=1), DeviceConstraint(slots=1)]),
    ], snapshot([device("a", capacities[0]), device("b", capacities[1])]))

    assert names(request) == [["a", "a"], ["b", "b"]]


def test_spread_keeps_a_single_reservation_together():
    request = SpreadSolver().solve([
        ("pipeline", [DeviceConstraint(slots=1), DeviceConstraint(slots=1)]),
    ], snapshot([device("a", 10), device("b", 10)]))

    assert names(request) == [["a", "a"]]


def test_spread_prefers_whole_reservations_before_avoiding_sharing():
    request = SpreadSolver().solve([
        ("pipeline", [DeviceConstraint(slots=4), DeviceConstraint(slots=4)]),
        ("pinned", [DeviceConstraint(name="a", slots=1)]),
    ], snapshot([device("a", 10), device("b", 4), device("c", 4)]))

    # Splitting the pipeline across b/c avoids sharing, but keeping it whole
    # on a takes priority. Separation is a preference, not a requirement.
    assert names(request) == [["a", "a"], ["a"]]


def test_spread_allows_sharing_when_only_one_device_fits():
    request = SpreadSolver().solve([
        ("first", [DeviceConstraint(slots=1)]),
        ("second", [DeviceConstraint(slots=1)]),
    ], snapshot([device("only", 2)]))

    assert names(request) == [["only"], ["only"]]


def test_spread_minimizes_pairwise_sharing_when_devices_must_be_shared():
    request = SpreadSolver().solve([
        (label, [DeviceConstraint(slots=1)]) for label in ("first", "second", "third", "fourth")
    ], snapshot([device("a", 100), device("b", 10)]))

    # Two reservations per device give two sharing pairs; three on a and
    # one on b give three. Device order resolves otherwise equal placements.
    assert names(request) == [["a"], ["a"], ["b"], ["b"]]


def test_spread_distinguishes_reservations_with_equal_labels():
    request = SpreadSolver().solve([
        ("same", [DeviceConstraint(slots=1)]),
        ("same", [DeviceConstraint(slots=1)]),
    ], snapshot([device("a", 10), device("b", 10)]))

    assert names(request) == [["a"], ["b"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_reconsiders_earlier_choices_for_a_later_pin(solver):
    request = solver.solve([
        ("flexible", [DeviceConstraint(slots=4)]),
        ("pinned", [DeviceConstraint(name="a", slots=4)]),
    ], snapshot([device("a", 4), device("b", 8)]))

    assert names(request) == [["b"], ["a"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_splits_a_reservation_when_capacity_requires_it(solver):
    request = solver.solve([
        ("pipeline", [DeviceConstraint(slots=2), DeviceConstraint(slots=2)]),
    ], snapshot([device("a", 2), device("b", 2)]))

    assert names(request) == [["a", "b"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_preserves_order_labels_claims_and_inputs(solver):
    devices = [device("a", 10, type="accelerator", model="fast"),
               device("b", 10, type="accelerator", model="small")]
    original = deepcopy(devices)
    constraints = [DeviceConstraint(type="accelerator", model="small", slots=2),
                   DeviceConstraint(name="a", slots=3)]
    request = solver.solve([("pipeline", constraints), ("marker", [])], snapshot(devices))

    assert request == ReserveRequest((
        ReservationRequest("pipeline", (DeviceAllocation("b", slots=2), DeviceAllocation("a", slots=3))),
        ReservationRequest("marker", ()),
    ))
    assert devices == original
    assert constraints[0].metadata == {"type": "accelerator", "model": "small"}
    assert constraints[0].resources == {"slots": 2}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("constraint", [
    DeviceConstraint(name="missing", slots=1), DeviceConstraint(type="missing", slots=1),
    DeviceConstraint(name="a", model="other", slots=1), DeviceConstraint(slots=11),
    DeviceConstraint(unknown=0, slots=1),
])
def test_no_eligible_device_is_rejected(solver, constraint):
    with pytest.raises(ValueError, match="no device"):
        solver.solve([("job", [constraint])], snapshot([device("a", 10)]))


@pytest.mark.parametrize("solver", SOLVERS)
def test_capacity_accumulates_across_allocations_and_reservations(solver):
    devices = [device("a", 3)]
    original = deepcopy(devices)
    with pytest.raises(ValueError, match="no device"):
        solver.solve([
            ("first", [DeviceConstraint(slots=1), DeviceConstraint(slots=1)]),
            ("second", [DeviceConstraint(slots=2)]),
        ], snapshot(devices))
    assert devices == original


@pytest.mark.parametrize("solver", SOLVERS)
def test_all_counters_must_fit_independently(solver):
    devices = [{"name": "a", "metadata": {}, "capacity": {"slots": 10, "tokens": 1},
                "available": {"slots": 10, "tokens": 1}},
               {"name": "b", "metadata": {}, "capacity": {"slots": 10, "tokens": 2},
                "available": {"slots": 10, "tokens": 2}}]
    request = solver.solve([
        ("pipeline", [DeviceConstraint(slots=1, tokens=1), DeviceConstraint(slots=1, tokens=1)]),
    ], snapshot(devices))
    assert names(request) == [["b", "b"]]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("constraint", [DeviceConstraint(), DeviceConstraint(slots=0),
                                       DeviceConstraint(name="a"), DeviceConstraint(type="worker")])
def test_each_constraint_requires_a_positive_resource_claim(solver, constraint):
    with pytest.raises(ValueError, match="must claim positive"):
        solver.solve([
            ("first", [DeviceConstraint(slots=1)]),
            ("invalid", [constraint]),
        ], snapshot([device("a", 2, type="worker")]))


@pytest.mark.parametrize("solver", SOLVERS)
def test_marker_reservations_and_empty_requests_need_no_devices(solver):
    assert solver.solve([], snapshot([])).reservations == ()
    assert solver.solve([("first", []), ("second", [])], snapshot([])).reservations == (
        ReservationRequest("first", ()), ReservationRequest("second", ()),
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_ties_follow_config_order(solver):
    request = solver.solve([("job", [DeviceConstraint(slots=1)])],
                           snapshot([device("z", 10), device("a", 100)]))
    assert names(request) == [["z"]]


@pytest.mark.parametrize("solver", SOLVERS)
def test_resource_renaming_and_unit_scaling_preserve_placement(solver):
    request = solver.solve([
        ("first", [DeviceConstraint(slots=4), DeviceConstraint(slots=6)]),
    ], snapshot([device("a", 4), device("b", 10)]))
    renamed = [{"name": "a", "metadata": {}, "capacity": {"custom": 400}, "available": {"custom": 400}},
               {"name": "b", "metadata": {}, "capacity": {"custom": 1000}, "available": {"custom": 1000}}]
    scaled = solver.solve([
        ("first", [DeviceConstraint(custom=400), DeviceConstraint(custom=600)]),
    ], snapshot(renamed))
    assert names(request) == names(scaled) == [["b", "b"]]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("budgets", [(2, 2), (3, 1), (1, 1)])
@pytest.mark.parametrize("existing", [(), ((0,),), ((0, 0, 1), (1,))])
@pytest.mark.parametrize("groups", [((1,), (1,), (1,)), ((1, 1), (1,)),
                                    ((2,), (1, 1)), ((0, 0), (1,)), ((), (1, 1))])
def test_policy_matches_exhaustive_small_placements(solver, budgets, existing, groups):
    """Independent enumeration checks feasibility, optimality, and tie order."""
    claims = [amount for group in groups for amount in group]
    feasible = []
    for assignment in product(range(len(budgets)), repeat=len(claims)):
        if any(amount <= 0 for amount in claims) or any(sum(amount for amount, target in zip(claims, assignment) if target == d) > budget
               for d, budget in enumerate(budgets)):
            continue
        footprints = [set(targets) for targets in existing]
        offset = 0
        for group in groups:
            footprints.append(set(assignment[offset:offset + len(group)]))
            offset += len(group)
        if isinstance(solver, ConsolidateSolver):
            score = (len(set().union(*footprints)),)
        else:
            sharing = sum(len(a & b) for i, a in enumerate(footprints) for b in footprints[i + 1:])
            score = (sum(map(len, footprints)), sharing)
        feasible.append((score, assignment))

    specs = [(str(i), [DeviceConstraint(slots=amount) for amount in group]) for i, group in enumerate(groups)]
    devices = [device(str(i), budget) for i, budget in enumerate(budgets)]
    status = snapshot(devices, [active(*(str(target) for target in targets)) for targets in existing])
    if not feasible:
        with pytest.raises(ValueError, match="no device|must claim positive"):
            solver.solve(specs, status)
    else:
        expected = min(feasible)[1]
        result = solver.solve(specs, status)
        assert tuple(int(a.name) for r in result.reservations for a in r.allocations) == expected
