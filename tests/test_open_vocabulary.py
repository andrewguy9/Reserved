"""Custom keys exercise the same accounting, placement, and lease paths as RAM."""

import copy
import json

import pytest

from reserved import core, daemon_state, protocol
from reserved.bin.reserve import parse_device_spec
from reserved.bin.reserve_status import _format_human
from reserved.sdk import DeviceConstraint
from reserved.sdk.solvers import ConsolidateSolver, SpreadSolver


CONFIG = {"devices": [
    {"name": "api", "type": "service", "model": "example", "concurrency": 3, "tokens": 10},
]}


def request(*claims):
    return core.ReserveRequest(tuple(
        core.ReservationRequest(f"job-{i}", (core.DeviceAllocation("api", **claim),))
        for i, claim in enumerate(claims)
    ))


def test_flat_config_preserves_all_attributes_and_owns_immutable_snapshots():
    config = copy.deepcopy(CONFIG)
    ledger = core.load_ledger(config)
    config["devices"][0]["concurrency"] = 100
    config["devices"][0]["model"] = "changed"
    device = ledger.availability[0].device
    assert device.metadata == {"type": "service", "model": "example"}
    assert device.capacity == {"concurrency": 3, "tokens": 10}
    with pytest.raises(TypeError):
        device.capacity["concurrency"] = 100
    with pytest.raises(TypeError):
        device.metadata["model"] = "changed"


@pytest.mark.parametrize("record, metadata, capacity", [
    ({"name": "only-name"}, {}, {}),
    ({"name": "slots", "slots": 2}, {}, {"slots": 2}),
    ({"name": "tagged", "model": "example"}, {"model": "example"}, {}),
    ({"name": "counter", "type": 3}, {}, {"type": 3}),
    ({"name": "cuda:0", "type": "cuda", "slots": 1}, {"type": "cuda"}, {"slots": 1}),
])
def test_name_is_the_only_required_attribute_and_has_opaque_identity(record, metadata, capacity):
    ledger = core.load_ledger({"devices": [record]})
    device = ledger.availability[0].device
    assert device.name == record["name"]
    assert device.metadata == metadata
    assert device.capacity == capacity
    claims = {key: min(1, amount) for key, amount in capacity.items()}
    request = core.ReserveRequest((core.ReservationRequest("job", (
        core.DeviceAllocation(record["name"], **claims),
    )),))
    held, grant = core.grant(ledger, request)
    if any(claims.values()):
        assert grant.ok
        assert core.release(held, grant.reservations[0].reservation_id) == ledger
    else:
        assert not grant.ok
        assert "must claim positive" in grant.error
        assert held is ledger


def test_type_uses_the_same_value_rules_as_other_attributes_in_sdk_and_cli():
    assert DeviceConstraint(type=3).resources == {"type": 3}
    assert parse_device_spec("type=3").resources == {"type": 3}
    assert DeviceConstraint(type="").metadata == {"type": ""}
    assert parse_device_spec('type=""').metadata == {"type": ""}


def test_constraints_use_generic_keyword_attributes_instead_of_positional_type():
    with pytest.raises(TypeError):
        DeviceConstraint(*["cuda"])


@pytest.mark.parametrize("value", [-1, True, 1.5, None, [], {}, float("inf"), float("nan")])
def test_config_rejects_invalid_attribute_values(value):
    with pytest.raises(ValueError, match="concurrency"):
        core.load_ledger({"devices": [{"name": "api", "type": "service", "concurrency": value}]})


@pytest.mark.parametrize("value", [-1, True, 1.5, None, "5", [], {}])
def test_claims_are_validated_for_direct_construction_and_on_the_wire(value):
    with pytest.raises(ValueError, match="concurrency"):
        core.DeviceAllocation("api", concurrency=value)
    with pytest.raises(ValueError, match="concurrency"):
        protocol.wire_to_reserve_request({"reservations": [{"label": "invalid", "allocations": [
            {"name": "api", "concurrency": value},
        ]}]})


@pytest.mark.parametrize("record", [
    {}, {"name": "", "type": "service"}, {"name": None}, {"name": 1},
    {"name": "api", "type": "service", "": 1},
])
def test_invalid_device_records_are_rejected(record):
    with pytest.raises(ValueError):
        core.load_ledger({"devices": [record]})


def test_duplicate_identity_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        core.load_ledger({"devices": CONFIG["devices"] * 2})


def test_attribute_keys_cannot_collide_with_status_structure():
    ledger = core.load_ledger({"devices": [{
        "name": "api", "type": "service", "metadata": "example", "available": 2, "capacity": 3,
    }]})
    held, result = core.grant(ledger, request({"available": 1, "capacity": 2}))
    assert result.ok
    device = protocol.decode(protocol.status_result_to_wire(core.status(held)))["devices"][0]
    assert device["metadata"] == {"type": "service", "metadata": "example"}
    assert device["capacity"] == {"available": 2, "capacity": 3}
    assert device["available"] == {"available": 1, "capacity": 1}


@pytest.mark.parametrize("value", [-1, True, 1.5, None, [], {}])
def test_sdk_rejects_invalid_counter_values(value):
    with pytest.raises(ValueError, match="concurrency"):
        DeviceConstraint(concurrency=value)


def test_atomic_accounting_and_independent_release_for_custom_keys():
    ledger = core.load_ledger(CONFIG)
    held, result = core.grant(ledger, request({"concurrency": 1, "tokens": 4}, {"concurrency": 2}))
    assert result.ok
    assert held.availability[0].available == {"concurrency": 0, "tokens": 6}
    assert ledger.availability[0].available == {"concurrency": 3, "tokens": 10}

    unchanged, failure = core.grant(held, request({"concurrency": 1}))
    assert not failure.ok and "concurrency" in failure.error
    assert unchanged is held
    released = core.release(held, result.reservations[0].reservation_id)
    assert released.availability[0].available == {"concurrency": 1, "tokens": 10}
    assert len(released.reservations) == 1
    assert core.release(released, result.reservations[0].reservation_id) is released
    restored = core.release(released, result.reservations[1].reservation_id)
    assert restored == ledger


@pytest.mark.parametrize("last_claim", [{"concurrency": 3}, {"missing": 0}, {"model": 1}])
def test_late_failure_rolls_back_all_reservations(last_claim):
    ledger = core.load_ledger(CONFIG)
    unchanged, failure = core.grant(ledger, request({"concurrency": 1}, last_claim))
    assert not failure.ok
    assert unchanged is ledger
    assert unchanged.reservations == ()


def test_omitted_claims_and_explicit_zero_remain_distinct():
    empty = protocol._allocation_from_wire({"name": "api"})
    zero = protocol._allocation_from_wire({"name": "api", "concurrency": 0})
    assert empty.resources == {}
    assert zero.resources == {"concurrency": 0}
    assert protocol._allocation_to_wire(empty) == {"name": "api"}
    assert protocol._allocation_to_wire(zero) == {"name": "api", "concurrency": 0}


def test_custom_request_grant_and_status_survive_serialization():
    ledger = core.load_ledger(CONFIG)
    req = request({"concurrency": 2})
    assert protocol.wire_to_reserve_request(protocol.decode(protocol.reserve_request_to_wire(req))) == req
    held, result = core.grant(ledger, req)
    assert protocol.decode(protocol.grant_success_to_wire(result))["reservations"][0]["allocations"] == [
        {"name": "api", "concurrency": 2},
    ]
    status = protocol.decode(protocol.status_result_to_wire(core.status(held)))
    assert status["devices"] == [{
        "name": "api", "metadata": {"type": "service", "model": "example"},
        "capacity": {"concurrency": 3, "tokens": 10}, "available": {"concurrency": 1, "tokens": 10},
    }]
    assert "concurrency=1/3" in _format_human(status)
    assert "model=example" in _format_human(status)


@pytest.mark.parametrize("solver", [ConsolidateSolver(), SpreadSolver()])
def test_solver_matches_metadata_and_simulates_custom_claims_without_mutating_status(solver):
    status = protocol.decode(protocol.status_result_to_wire(core.status(core.load_ledger(CONFIG))))
    original = copy.deepcopy(status)
    constraint = DeviceConstraint(type="service", model="example", concurrency=2)
    solved = solver.solve([("first", [constraint])], status)
    assert solved.reservations[0].allocations == (core.DeviceAllocation("api", concurrency=2),)
    assert status == original
    for invalid in [DeviceConstraint(model="other", concurrency=1),
                    DeviceConstraint(missing=0, concurrency=1)]:
        with pytest.raises(ValueError, match="no device"):
            solver.solve([("no-match", [invalid])], status)
    with pytest.raises(ValueError, match="no device"):
        solver.solve([("first", [constraint]), ("second", [constraint])], status)
    assert status == original


@pytest.mark.parametrize("solver", [ConsolidateSolver(), SpreadSolver()])
def test_device_count_ties_do_not_rank_resource_amounts(solver):
    devices = [
        {"name": "busy", "metadata": {}, "capacity": {"concurrency": 3}, "available": {"concurrency": 1}},
        {"name": "free", "metadata": {}, "capacity": {"concurrency": 3}, "available": {"concurrency": 3}},
    ]
    status = {"devices": devices, "reservations": []}
    solved = solver.solve([("job", [DeviceConstraint(concurrency=1)])], status)
    assert solved.reservations[0].allocations[0].name == "busy"


@pytest.mark.parametrize("text", ["ram=-1", "concurrency=-1", "concurrency=true", "concurrency=2.5", "concurrency=null", "concurrency=1,concurrency=2", "model=a,model=b"])
def test_cli_rejects_invalid_values_and_duplicate_fields(text):
    with pytest.raises(SystemExit):
        parse_device_spec(text)


def test_cli_accepts_open_metadata_and_resources():
    assert parse_device_spec("type=service,model=example,concurrency=2") == DeviceConstraint(
        type="service", model="example", concurrency=2,
    )
    assert parse_device_spec('revision="123"').metadata == {"revision": "123"}


@pytest.mark.parametrize("claim", [{}, {"concurrency": 0}, {"concurrency": -1}, {"missing": 1}])
def test_daemon_state_rejects_bad_claim_without_creating_a_lease(claim):
    state = daemon_state.initial_state(core.load_ledger(CONFIG))
    state, _ = daemon_state.step(state, daemon_state.Accepted("connection"))
    wire = protocol.encode({"op": "reserve", "reservations": [{"label": "bad", "allocations": [
        {"name": "api", "concurrency": 1},
        {"name": "api", **claim},
    ]}]})
    after, effects = daemon_state.step(state, daemon_state.TransportReceived("connection", wire))
    assert after.ledger is state.ledger
    assert after.leases == {}
    assert not any(isinstance(effect, daemon_state.CreateLease) for effect in effects)
    response = next(effect.data for effect in effects if isinstance(effect, daemon_state.SendBytes))
    assert not json.loads(response)["ok"]
