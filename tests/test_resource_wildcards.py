"""Full configured capacity and positive claims work for any resource name."""

from copy import deepcopy

import pytest

from reserved import core, protocol
from reserved.bin.reserve import parse_device_spec
from reserved.sdk import DeviceConstraint
from reserved.sdk.solvers import ConsolidateSolver, SpreadSolver


SOLVERS = [ConsolidateSolver(), SpreadSolver()]


def snapshot(*records):
    ledger = core.load_ledger({"devices": list(records)})
    return protocol.decode(protocol.status_result_to_wire(core.status(ledger)))


def test_wildcards_are_resource_queries_and_do_not_special_case_keys():
    for key in ("slots", "ram", "ram_mb", "compute", "compute_units", "type"):
        constraint = DeviceConstraint(**{key: "*"})
        assert constraint.metadata == {}
        assert constraint.resources == {key: "*"}
        assert parse_device_spec(f"{key}=*") == constraint
        assert parse_device_spec(f'{key}="*"') == constraint
        with pytest.raises(TypeError):
            constraint.resources[key] = 1
    assert DeviceConstraint(name="*").name == "*"  # Names are always literal.


@pytest.mark.parametrize("solver", SOLVERS)
def test_wildcards_expand_per_device_to_numeric_claims_without_mutating_inputs(solver):
    status = snapshot({"name": "small", "group": "a", "slots": 2, "tokens": 3},
                      {"name": "large", "group": "b", "slots": 4, "tokens": 0})
    original = deepcopy(status)
    request = solver.solve([
        ("first", [DeviceConstraint(group="a", slots="*", tokens=1)]),
        ("second", [DeviceConstraint(name="large", slots="*", tokens="*")]),
    ], status)
    assert request.reservations == (
        core.ReservationRequest("first", (core.DeviceAllocation("small", slots=2, tokens=1),)),
        core.ReservationRequest("second", (core.DeviceAllocation("large", slots=4, tokens=0),)),
    )
    assert status == original
    wire = protocol.decode(protocol.reserve_request_to_wire(request))
    assert wire["reservations"][1]["allocations"] == [{"name": "large", "slots": 4, "tokens": 0}]


@pytest.mark.parametrize("solver", SOLVERS)
def test_wildcard_uses_total_capacity_instead_of_remaining_capacity(solver):
    ledger = core.load_ledger({"devices": [{"name": "a", "slots": 4}]})
    held, grant = core.grant(ledger, core.ReserveRequest((
        core.ReservationRequest("old", (core.DeviceAllocation("a", slots=1),)),
    )))
    assert grant.ok
    status = protocol.decode(protocol.status_result_to_wire(core.status(held)))
    with pytest.raises(ValueError, match="no device"):
        solver.solve([("full", [DeviceConstraint(slots="*")])], status)
    assert solver.solve([("remaining", [DeviceConstraint(slots=3)])], status)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("claims", [("*", "*"), (1, "*"), ("*", 1)])
@pytest.mark.parametrize("separate", [False, True])
def test_wildcards_accumulate_across_the_whole_request(solver, claims, separate):
    constraints = [DeviceConstraint(slots=value) for value in claims]
    specs = [(str(i), [constraint]) for i, constraint in enumerate(constraints)] if separate else [("job", constraints)]
    with pytest.raises(ValueError, match="no device"):
        solver.solve(specs, snapshot({"name": "a", "slots": 4}))
    result = solver.solve(specs, snapshot({"name": "a", "slots": 4}, {"name": "b", "slots": 4}))
    assert [allocation.name for r in result.reservations for allocation in r.allocations] == ["a", "b"]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("attributes", [{"missing": "*"}, {"model": "*"},
                                       {"slots": "*", "missing": 0}, {"slots": "*", "model": "other"}])
def test_wildcard_does_not_drop_unknown_or_unsatisfied_attributes(solver, attributes):
    with pytest.raises(ValueError, match="no device"):
        solver.solve([("job", [DeviceConstraint(**attributes)])],
                     snapshot({"name": "a", "slots": 2, "model": "example"}))


@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_wildcard_candidates_are_skipped_unless_another_counter_is_positive(solver):
    status = snapshot({"name": "zero", "slots": 0}, {"name": "positive", "slots": 2})
    result = solver.solve([("job", [DeviceConstraint(slots="*")])], status)
    assert result.reservations[0].allocations == (core.DeviceAllocation("positive", slots=2),)
    with pytest.raises(ValueError, match="no device"):
        solver.solve([("job", [DeviceConstraint(name="zero", slots="*")])], status)

    result = solver.solve([("job", [DeviceConstraint(slots="*", tokens=1)])],
                          snapshot({"name": "zero", "slots": 0, "tokens": 1}))
    assert result.reservations[0].allocations == (core.DeviceAllocation("zero", slots=0, tokens=1),)


@pytest.mark.parametrize("claims", [{}, {"slots": 0}, {"slots": 0, "tokens": 0}])
@pytest.mark.parametrize("separate", [False, True])
def test_daemon_rolls_back_earlier_positive_claims_when_a_later_claim_is_zero(claims, separate):
    ledger = core.load_ledger({"devices": [{"name": "a", "slots": 2, "tokens": 2}]})
    valid = core.DeviceAllocation("a", slots=1)
    invalid = core.DeviceAllocation("a", **claims)
    if separate:
        reservations = (core.ReservationRequest("first", (valid,)),
                        core.ReservationRequest("second", (invalid,)))
    else:
        reservations = (core.ReservationRequest("both", (valid, invalid)),)
    after, result = core.grant(ledger, core.ReserveRequest(reservations))
    assert not result.ok
    assert "must claim positive" in result.error
    assert after is ledger


def test_wildcards_are_rejected_on_the_explicit_daemon_protocol():
    with pytest.raises(ValueError, match="slots"):
        protocol.wire_to_reserve_request({"reservations": [{"label": "bad", "allocations": [
            {"name": "a", "slots": "*"},
        ]}]})
