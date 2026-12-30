"""
Invariant-focused tests for the reserve CLI helpers.
"""

import json

import pytest

from reserved.bin.reserve import build_exec_env, build_reserve_request, main, parse_device_spec
from reserved.core import DeviceAllocation, ReservationRequest, ReserveRequest
from reserved.sdk.client import DeviceConstraint
from reserved.sdk.solvers import ConsolidateSolver, SpreadSolver


def test_parse_device_spec_preserves_resource_names_without_aliases():
    constraint = parse_device_spec("type=cuda,ram=1,ram_mb=2,compute=3,compute_units=4")

    assert constraint.metadata == {"type": "cuda"}
    assert constraint.resources == {"ram": 1, "ram_mb": 2, "compute": 3, "compute_units": 4}


@pytest.mark.parametrize("key", ["ram", "ram_mb", "compute", "compute_units", "custom"])
def test_parse_device_spec_treats_every_attribute_name_the_same(key):
    constraint = parse_device_spec(f"{key}=large")

    assert constraint.metadata == {key: "large"}
    assert constraint.resources == {}


def test_parse_device_spec_name_pins_the_device():
    spec = parse_device_spec("name=cuda:GPU-00000000-0000-0000-0000-000000000002,type=cuda,ram_mb=4096,compute_units=50")

    assert spec == DeviceConstraint(
        type="cuda", name="cuda:GPU-00000000-0000-0000-0000-000000000002", ram_mb=4096, compute_units=50,
    )


def test_parse_device_spec_rejects_fields_without_key_value_shape():
    with pytest.raises(SystemExit):
        parse_device_spec("type=cuda,ram")


@pytest.mark.parametrize("argv, message", [
    (["job", "--"], "no command specified"),
    (["job", "--solver=invalid", "--", "true"], "--solver must be"),
])
def test_main_rejects_invalid_invocations(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


STATUS_DEVICES = [
    {
        'name': 'cuda:GPU-00000000-0000-0000-0000-000000000001',
        'metadata': {'type': 'cuda'},
        'capacity': {'ram_mb': 8192, 'compute_units': 100},
        'available': {'ram_mb': 8192, 'compute_units': 100},
    },
    {
        'name': 'cpu',
        'metadata': {'type': 'cpu'},
        'capacity': {'ram_mb': 4096, 'compute_units': 0},
        'available': {'ram_mb': 4096, 'compute_units': 0},
    },
]


STATUS = {"devices": STATUS_DEVICES, "reservations": []}

def test_build_reserve_request_resolves_named_constraints_in_order():
    constraints = [
        DeviceConstraint(name="cuda:GPU-00000000-0000-0000-0000-000000000001", ram_mb=4096, compute_units=25),
        DeviceConstraint(name="cpu", ram_mb=1024),
    ]

    req = build_reserve_request("job", constraints, ConsolidateSolver(), STATUS)

    assert req.reservations == (
        ReservationRequest(label="job", allocations=(
            DeviceAllocation(name="cuda:GPU-00000000-0000-0000-0000-000000000001", ram_mb=4096, compute_units=25),
            DeviceAllocation(name="cpu", ram_mb=1024),
        )),
    )


def test_build_reserve_request_without_constraints_is_valid_marker_reservation():
    req = build_reserve_request("marker", [], ConsolidateSolver(), STATUS)

    assert req.reservations == (
        ReservationRequest(label="marker", allocations=()),
    )


def test_build_reserve_request_delegates_constraints_to_solver():
    class RecordingSolver:
        def __init__(self):
            self.calls = []

        def solve(self, specs, status):
            self.calls.append((specs, status))
            return ReserveRequest(reservations=(
                ReservationRequest(label=specs[0][0], allocations=(
                    DeviceAllocation(name=status["devices"][0]["name"], ram_mb=specs[0][1][0].resources["ram_mb"]),
                )),
            ))

    solver = RecordingSolver()
    devices = [{"name": "cuda:GPU-00000000-0000-0000-0000-000000000000"}]
    status = {"devices": devices, "reservations": [{"id": "held", "allocations": [{"name": devices[0]["name"]}]}]}
    specs = [DeviceConstraint(type="cuda", ram_mb=2048)]

    req = build_reserve_request("job", specs, solver, status)

    assert solver.calls == [([("job", specs)], status)]
    assert req.reservations[0].allocations[0] == DeviceAllocation(name="cuda:GPU-00000000-0000-0000-0000-000000000000", ram_mb=2048)


@pytest.mark.parametrize("solver, expected", [(ConsolidateSolver(), "occupied"), (SpreadSolver(), "idle")])
def test_build_reserve_request_uses_machine_reservation_context(solver, expected):
    status = {
        "devices": [
            {"name": "idle", "metadata": {}, "capacity": {"slots": 100}, "available": {"slots": 100}},
            {"name": "occupied", "metadata": {}, "capacity": {"slots": 100}, "available": {"slots": 90}},
        ],
        "reservations": [{"id": "job-a", "allocations": [{"name": "occupied", "slots": 10}]}],
    }
    result = build_reserve_request("job-b", [DeviceConstraint(slots=20)], solver, status)
    assert result.reservations[0].allocations == (DeviceAllocation(expected, slots=20),)


def test_build_exec_env_sets_reservation_metadata_without_mutating_base_env():
    base = {"KEEP": "yes"}
    granted_allocations = [
        {"name": "cpu:batch,worker", "ram_mb": 1024, "compute_units": 0},
        {"name": "cuda:GPU-00000000-0000-0000-0000-000000000002", "ram_mb": 4096, "compute_units": 0},
        {"name": "cuda:GPU-00000000-0000-0000-0000-000000000002", "ram_mb": 2048, "compute_units": 0},
        {"name": "metal:0", "ram_mb": 512, "compute_units": 0},
        {"name": "cuda:GPU-00000000-0000-0000-0000-000000000003", "ram_mb": 4096, "compute_units": 0},
    ]

    env = build_exec_env(base, granted_allocations, "abc123", 9)

    assert base == {"KEEP": "yes"}
    assert env["KEEP"] == "yes"
    assert env["RESERVED_ID"] == "abc123"
    assert env["RESERVED_FD"] == "9"
    assert env["RESERVED_DEVICE"] == "cuda:GPU-00000000-0000-0000-0000-000000000002"
    assert env["RESERVED_DEVICES"] == "cpu:batch,worker,cuda:GPU-00000000-0000-0000-0000-000000000002,cuda:GPU-00000000-0000-0000-0000-000000000002,metal:0,cuda:GPU-00000000-0000-0000-0000-000000000003"
    assert env["CUDA_VISIBLE_DEVICES"] == (
        "GPU-00000000-0000-0000-0000-000000000002,GPU-00000000-0000-0000-0000-000000000003"
    )
    assert json.loads(env["RESERVED_GRANTED_ALLOCATIONS"]) == granted_allocations


def test_build_exec_env_without_cuda_allocations_does_not_add_cuda_visible_devices():
    env = build_exec_env(
        {"RESERVED_FD": "9"},
        [{"name": "metal:0", "ram_mb": 512, "compute_units": 0}],
        "rid",
        None,
    )

    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "RESERVED_FD" not in env
    assert env["RESERVED_DEVICE"] == "metal:0"
