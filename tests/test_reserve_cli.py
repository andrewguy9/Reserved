"""
Invariant-focused tests for the reserve CLI helpers.
"""

import json

import pytest

from reserved.bin.reserve import build_exec_env, build_reserve_request, main, parse_device_spec
from reserved.core import DeviceAllocation, ReservationRequest, ReserveRequest
from reserved.sdk.client import DeviceConstraint
from reserved.sdk.solvers import ConsolidateSolver


def test_parse_device_spec_ram_and_compute_aliases_are_equivalent():
    short = parse_device_spec("type=cuda,ram=8192,compute=25")
    long = parse_device_spec("type=cuda,ram_mb=8192,compute_units=25")

    assert isinstance(short, DeviceConstraint)
    assert isinstance(long, DeviceConstraint)
    assert short == long


def test_parse_device_spec_name_pins_the_device():
    spec = parse_device_spec("name=cuda:GPU-00000000-0000-0000-0000-000000000002,type=cuda,ram=4096,compute=50")

    assert spec == DeviceConstraint(
        "cuda", name="cuda:GPU-00000000-0000-0000-0000-000000000002", ram_mb=4096, compute_units=50,
    )


@pytest.mark.parametrize("spec, expected", [
    ("ram=*,compute=*", DeviceConstraint(name="cpu", ram_mb="*", compute_units="*")),
    ("ram_mb=*,compute_units=*", DeviceConstraint(name="cpu", ram_mb="*", compute_units="*")),
    ("ram=*,compute=12", DeviceConstraint(name="cpu", ram_mb="*", compute_units=12)),
    ("ram_mb=1234,compute=*", DeviceConstraint(name="cpu", ram_mb=1234, compute_units="*")),
])
def test_parse_device_spec_accepts_wildcards_with_both_aliases(spec, expected):
    assert parse_device_spec(f"name=cpu,{spec}") == expected


@pytest.mark.parametrize("field", ["ram", "ram_mb", "compute", "compute_units"])
@pytest.mark.parametrize("value", ["**", "100%", "all", "-1", "1.5"])
def test_invalid_resource_amount_is_a_usage_error(field, value, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["job", f"name=cpu,{field}={value}", "--", "true"])

    assert exc.value.code == 2
    assert "non-negative integer or '*'" in capsys.readouterr().err


def test_parse_device_spec_rejects_fields_without_key_value_shape():
    with pytest.raises(SystemExit):
        parse_device_spec("type=cuda,ram")


def test_parse_device_spec_preserves_unknown_fields():
    constraint = parse_device_spec("type=cpu,ram=512,rma=256,other=,zero=0")

    assert constraint == DeviceConstraint(
        "cpu", ram_mb=512, extra_fields={"rma": "256", "other": "", "zero": "0"},
    )


@pytest.mark.parametrize("resources", ["ram=*,compute=*", "ram_mb=*,compute_units=*"])
def test_parse_device_spec_preserves_unknown_fields_alongside_wildcards(resources):
    constraint = parse_device_spec(f"type=cpu,{resources},rma=*")

    assert constraint == DeviceConstraint(
        "cpu", ram_mb="*", compute_units="*", extra_fields={"rma": "*"},
    )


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
    {"name": "cuda:GPU-00000000-0000-0000-0000-000000000001", "type": "cuda",
     "ram_mb": 8192, "available_ram_mb": 8192, "compute_units": 100, "available_compute_units": 100},
    {"name": "cpu", "type": "cpu",
     "ram_mb": 4096, "available_ram_mb": 4096, "compute_units": 0, "available_compute_units": 0},
]


def test_cli_wildcards_build_an_explicit_request():
    req = build_reserve_request(
        "job", [parse_device_spec("type=cuda,ram_mb=*,compute=*")],
        ConsolidateSolver(), STATUS_DEVICES,
    )

    assert req.reservations == (
        ReservationRequest(label="job", allocations=(
            DeviceAllocation(STATUS_DEVICES[0]["name"], 8192, 100),
        )),
    )


def test_build_reserve_request_resolves_named_constraints_in_order():
    constraints = [
        DeviceConstraint(name="cuda:GPU-00000000-0000-0000-0000-000000000001", ram_mb=4096, compute_units=25),
        DeviceConstraint(name="cpu", ram_mb=1024),
    ]

    req = build_reserve_request("job", constraints, ConsolidateSolver(), STATUS_DEVICES)

    assert req.reservations == (
        ReservationRequest(label="job", allocations=(
            DeviceAllocation(name="cuda:GPU-00000000-0000-0000-0000-000000000001", ram_mb=4096, compute_units=25),
            DeviceAllocation(name="cpu", ram_mb=1024, compute_units=0),
        )),
    )


def test_build_reserve_request_without_constraints_is_valid_marker_reservation():
    req = build_reserve_request("marker", [], ConsolidateSolver(), STATUS_DEVICES)

    assert req.reservations == (
        ReservationRequest(label="marker", allocations=()),
    )


@pytest.mark.parametrize("spec", ["type=cuda", "name=cpu", "type=cuda,ram=0,compute=0"])
def test_main_reports_empty_device_claim_without_launching(spec, monkeypatch, capsys):
    monkeypatch.setattr("reserved.bin.reserve._query_status", lambda _: {"devices": STATUS_DEVICES})
    with pytest.raises(SystemExit) as error:
        main(["job", spec, "--", "unused-worker"])
    assert error.value.code == 1
    stderr = capsys.readouterr().err
    assert "must claim positive ram_mb or compute_units" in stderr
    assert "job" in stderr
    assert "Traceback" not in stderr


def test_build_reserve_request_delegates_constraints_to_solver():
    class RecordingSolver:
        def __init__(self):
            self.calls = []

        def solve(self, specs, devices):
            self.calls.append((specs, devices))
            return ReserveRequest(reservations=(
                ReservationRequest(label=specs[0][0], allocations=(
                    DeviceAllocation(name=devices[0]["name"], ram_mb=specs[0][1][0].ram_mb),
                )),
            ))

    solver = RecordingSolver()
    devices = [{"name": "cuda:GPU-00000000-0000-0000-0000-000000000000"}]
    specs = [DeviceConstraint("cuda", ram_mb=2048)]

    req = build_reserve_request("job", specs, solver, devices)

    assert solver.calls == [([("job", specs)], devices)]
    assert req.reservations[0].allocations[0] == DeviceAllocation(name="cuda:GPU-00000000-0000-0000-0000-000000000000", ram_mb=2048)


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
