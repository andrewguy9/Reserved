"""Exercise the SDK handoff with Unix sockets and the real reserve launcher."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from reserved import sdk
from reserved.core import DeviceAllocation, ReservationRequest, ReserveRequest
from reserved.sdk import client
from tests.cuda_support import cuda_name, fake_torch

CUDA2 = cuda_name(2)
CUDA5 = cuda_name(5)
UUID2 = CUDA2.partition(":")[2]
UUID5 = CUDA5.partition(":")[2]


@pytest.fixture
def handoff(monkeypatch):
    monkeypatch.setattr(client, "_inherited_lease_adopted", False)
    monkeypatch.delenv("RESERVED_FD", raising=False)
    monkeypatch.setenv("RESERVED_GRANTED_ALLOCATIONS", "[]")
    monkeypatch.setenv("RESERVED_ID", "inherited-id")

    def publish(fd):
        monkeypatch.setenv("RESERVED_FD", str(fd))

    return publish


def test_missing_and_malformed_descriptors(handoff):
    with pytest.raises(sdk.ReservationError, match="RESERVED_FD is missing"):
        sdk.adopt_inherited_lease()

    for malformed in ("", "not-a-descriptor", "-1", "1_2", "3" * 30):
        handoff(malformed)
        with pytest.raises(sdk.ReservationError, match="RESERVED_FD"):
            sdk.adopt_inherited_lease()


def test_rejects_closed_or_unrelated_descriptors(handoff):
    fd = os.open(os.devnull, os.O_RDONLY)
    os.close(fd)
    handoff(fd)
    with pytest.raises(sdk.ReservationError, match="open socket"):
        sdk.adopt_inherited_lease()

    with open(os.devnull, "rb") as unrelated:
        handoff(unrelated.fileno())
        with pytest.raises(sdk.ReservationError, match="open socket"):
            sdk.adopt_inherited_lease()
        assert unrelated.read() == b""

    for socket_type in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
        with socket.socket(socket.AF_UNIX, socket_type) as unrelated:
            handoff(unrelated.fileno())
            with pytest.raises(sdk.ReservationError, match="RESERVED_FD"):
                sdk.adopt_inherited_lease()
            assert unrelated.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) == socket_type


@pytest.mark.parametrize("disconnect_before_adoption", [False, True])
def test_adopted_lease_reports_daemon_disconnect(handoff, disconnect_before_adoption):
    worker, daemon = socket.socketpair()
    with worker, daemon:
        fd = worker.detach()
        handoff(fd)
        if disconnect_before_adoption:
            daemon.close()
        try:
            reservation = sdk.adopt_inherited_lease()
        except BaseException:
            os.close(fd)
            raise
        with reservation:
            assert reservation.devices == []  # The handoff explicitly grants zero allocations.
            if not disconnect_before_adoption:
                reservation.check()
                daemon.close()
            with pytest.raises(sdk.ReservationExpiredError, match="inherited-id"):
                reservation.check()


def test_missing_grant_metadata_leaves_inherited_descriptor_unclaimed(handoff, monkeypatch):
    worker, daemon = socket.socketpair()
    with worker, daemon:
        fd = worker.fileno()
        worker.set_inheritable(True)
        handoff(fd)
        monkeypatch.delenv("RESERVED_GRANTED_ALLOCATIONS")

        with pytest.raises(sdk.ReservationError, match="RESERVED_GRANTED_ALLOCATIONS is missing"):
            adopted = sdk.adopt_inherited_lease()
            worker.detach()
            adopted.release()

        assert os.environ["RESERVED_FD"] == str(fd)
        assert worker.get_inheritable()


def test_invalid_grant_metadata_leaves_inherited_descriptor_unclaimed(handoff, monkeypatch):
    worker, daemon = socket.socketpair()
    with worker, daemon:
        fd = worker.fileno()
        handoff(fd)
        for malformed in (
            "", "null", "[{}]",
            '[{"device_name":"cuda:2"}]',
            '[{"name":2,"ram_mb":0,"compute_units":0}]',
            '[{"name":"cpu"}]',
            '[{"name":"cpu","ram_mb":"1024","compute_units":0}]',
            '[{"name":"cpu","ram_mb":1024,"compute_units":true}]',
            '[{"name":"cuda:2","ram_mb":0,"compute_units":0}]',
            '[{"name":"cuda:gpu","ram_mb":0,"compute_units":0}]',
        ):
            monkeypatch.setenv("RESERVED_GRANTED_ALLOCATIONS", malformed)
            with pytest.raises(sdk.ReservationError, match="RESERVED_GRANTED_ALLOCATIONS"):
                sdk.adopt_inherited_lease()
            assert os.environ["RESERVED_FD"] == str(fd)
            os.fstat(fd)


def test_concurrent_adoption_has_one_owner(handoff):
    worker, daemon = socket.socketpair()
    with worker, daemon:
        handoff(worker.detach())
        ready = Barrier(2, timeout=5)

        def adopt():
            ready.wait()
            return sdk.adopt_inherited_lease()

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(adopt) for _ in range(2)]
            reservations = []
            errors = []
            for attempt in attempts:
                try:
                    reservations.append(attempt.result(timeout=5))
                except sdk.InheritedLeaseAlreadyAdoptedError as exc:
                    errors.append(exc)

        try:
            assert len(reservations) == len(errors) == 1
            reservations[0].check()
        finally:
            for reservation in reservations:
                reservation.release()
        daemon.settimeout(1)
        assert daemon.recv(1) == b""


@pytest.fixture
def daemon_env():
    # Keep the Unix socket path short enough for macOS and Linux.
    with tempfile.TemporaryDirectory(prefix="reserved-test-", dir="/tmp") as directory:
        socket_path = str(Path(directory) / "daemon.sock")
        config = Path(directory) / "devices.json"
        config.write_text(json.dumps({"devices": [
            {"name": "cpu", "type": "cpu", "ram_mb": 1024, "compute_units": 8},
            {"name": CUDA2, "type": "cuda", "ram_mb": 1024},
            {"name": CUDA5, "type": "cuda", "ram_mb": 1024},
        ]}))
        env = {**os.environ, "RESERVED_SOCKET": socket_path}
        env.pop("LISTEN_FDS", None)
        with subprocess.Popen(
            [sys.executable, "-m", "reserved.daemon", "--config", str(config)],
            env=env, stderr=subprocess.PIPE, text=True,
        ) as daemon:
            try:
                deadline = time.monotonic() + 5
                while True:
                    try:
                        client._query_status(socket_path)
                        break
                    except sdk.DaemonNotRunningError:
                        if daemon.poll() is not None:
                            pytest.fail(daemon.communicate()[1])
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
                yield env
            finally:
                daemon.terminate()
                daemon.communicate(timeout=5)


def test_sdk_wildcards_claim_and_return_full_configured_capacity(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    initial_devices = client._query_status(socket_path)["devices"]
    with sdk.Reservation(
        "whole", sdk.DeviceConstraint(name="cpu", ram_mb="*", compute_units="*"),
        socket_path=socket_path,
    ) as lease:
        assert lease.devices == [sdk.DeviceAllocation("cpu", 1024, 8)]
        status = client._query_status(socket_path)
        cpu = next(d for d in status["devices"] if d["name"] == "cpu")
        assert (cpu["available_ram_mb"], cpu["available_compute_units"]) == (0, 0)
        lease.check()

    _wait_for_no_reservations(socket_path)
    assert client._query_status(socket_path)["devices"] == initial_devices


def test_launcher_passes_resolved_wildcard_amounts_to_worker(daemon_env):
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "whole", "name=cpu,ram=*,compute=*",
         "--", sys.executable, "-c",
         "import os; print(os.environ['RESERVED_GRANTED_ALLOCATIONS'])"],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"name": "cpu", "ram_mb": 1024, "compute_units": 8}]
    socket_path = daemon_env["RESERVED_SOCKET"]
    _wait_for_no_reservations(socket_path)
    cpu = next(d for d in client._query_status(socket_path)["devices"] if d["name"] == "cpu")
    assert (cpu["available_ram_mb"], cpu["available_compute_units"]) == (1024, 8)


def test_sdk_full_ram_claim_allows_a_zero_compute_wildcard(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    initial_devices = client._query_status(socket_path)["devices"]
    with sdk.Reservation(
        "whole", sdk.DeviceConstraint(name=CUDA2, ram_mb="*", compute_units="*"),
        socket_path=socket_path,
    ) as lease:
        assert lease.devices == [sdk.DeviceAllocation(CUDA2, 1024, 0)]
        device = next(d for d in client._query_status(socket_path)["devices"] if d["name"] == CUDA2)
        assert (device["available_ram_mb"], device["available_compute_units"]) == (0, 0)
        lease.check()
    _wait_for_no_reservations(socket_path)
    assert client._query_status(socket_path)["devices"] == initial_devices


def test_sdk_zero_wildcard_rejects_the_whole_request(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    before = client._query_status(socket_path)
    valid = sdk.Reservation("valid", sdk.DeviceConstraint(name="cpu", ram_mb=1))
    empty = sdk.Reservation("empty", sdk.DeviceConstraint(name=CUDA2, compute_units="*"))
    try:
        with pytest.raises(sdk.ReservationError, match="no device satisfies"):
            sdk.Request(valid, empty, socket_path=socket_path).acquire()
        assert valid.reservation_id is None
        assert empty.reservation_id is None
        assert client._query_status(socket_path) == before
    finally:
        valid.release()
        empty.release()


def test_launcher_rejects_a_zero_wildcard_without_running_the_worker(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    before = client._query_status(socket_path)
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "empty", f"name={CUDA2},compute=*",
         "--", sys.executable, "-c", "print('worker ran')"],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1
    assert "no device satisfies" in result.stderr
    assert result.stdout == ""
    assert client._query_status(socket_path) == before


@pytest.mark.parametrize("resource", ["ram_mb", "compute_units"])
def test_daemon_rechecks_full_capacity_claim_after_a_stale_snapshot(
    daemon_env, monkeypatch, resource,
):
    socket_path = daemon_env["RESERVED_SOCKET"]
    snapshot = client._query_status(socket_path)
    with sdk.Reservation(
        "other", sdk.DeviceConstraint(name="cpu", **{resource: 1}), socket_path=socket_path,
    ):
        before = client._query_status(socket_path)
        with monkeypatch.context() as patch:
            patch.setattr(client, "_query_status", lambda path: snapshot)
            with pytest.raises(sdk.ReservationError, match="insufficient"):
                with sdk.Reservation(
                    "whole", sdk.DeviceConstraint(name="cpu", ram_mb="*", compute_units="*"),
                    socket_path=socket_path,
                ):
                    pytest.fail("the daemon granted a full claim against occupied capacity")

        assert client._query_status(socket_path) == before
    _wait_for_no_reservations(socket_path)


@pytest.mark.parametrize("mode", ["normal", "exception"])
def test_adopts_and_releases_real_launcher_lease(daemon_env, mode):
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "worker", "name=cpu,ram=1024",
         "--", sys.executable, "-m", "tests.test_inherited_lease", mode],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_daemon_rejects_empty_device_claim_without_sending_fds(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    before = client._query_status(socket_path)
    request = ReserveRequest((
        ReservationRequest("valid", (DeviceAllocation("cpu", ram_mb=1),)),
        ReservationRequest("empty", (DeviceAllocation(CUDA2),)),
    ))
    response, fds = client._send_reserve(socket_path, request, num_reservations=2)
    try:
        assert fds == []
        assert response["ok"] is False
        assert "must claim positive" in response["error"]
        assert client._query_status(socket_path) == before
    finally:
        for fd in fds:
            os.close(fd)


@pytest.mark.parametrize("acquisition", ["single", "request"])
def test_sdk_reports_empty_device_claim_as_reservation_error(daemon_env, acquisition):
    socket_path = daemon_env["RESERVED_SOCKET"]
    before = client._query_status(socket_path)
    empty = sdk.Reservation("empty", sdk.DeviceConstraint(name=CUDA2), socket_path=socket_path)
    valid = sdk.Reservation("valid", sdk.DeviceConstraint(name="cpu", ram_mb=1))
    try:
        with pytest.raises(sdk.ReservationError, match="must claim positive"):
            if acquisition == "single":
                with empty:
                    pass
            else:
                sdk.Request(valid, empty, socket_path=socket_path).acquire()
        assert empty.reservation_id is None
        assert valid.reservation_id is None
        assert client._query_status(socket_path) == before
    finally:
        empty.release()
        valid.release()


def test_launcher_passes_worker_options_and_separator_through(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    worker_args = ["--help", "--socket=worker.sock", "--", "", "two words"]
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "worker", "type=cuda,ram=768",
         "type=cuda,ram=768", "--solver=spread", "--socket", socket_path,
         "--", sys.executable, "-c", "import json, sys; print(json.dumps(sys.argv[1:]))",
         *worker_args],
        env={**daemon_env, "RESERVED_SOCKET": f"{socket_path}.unused"},
        check=True, capture_output=True, text=True, timeout=10,
    )
    assert json.loads(result.stdout) == worker_args


@pytest.mark.parametrize("solver", ["consolidate", "spread"])
@pytest.mark.parametrize("unknown", ["rma=512", "rma=0", "rma="])
@pytest.mark.parametrize("device_spec", ["type=cpu,ram=128", "type=cpu,ram=*,compute=*"])
def test_launcher_rejects_unknown_constraints_without_claiming_capacity(
    daemon_env, solver, unknown, device_spec,
):
    socket_path = daemon_env["RESERVED_SOCKET"]
    before = client._query_status(socket_path)

    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "typo", f"name={CUDA2},ram=256",
         f"{device_spec},{unknown}", f"--solver={solver}", "--", sys.executable,
         "-c", "print('worker started')"],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )

    assert result.returncode == 1
    assert "no device satisfies constraint" in result.stderr
    assert "rma" in result.stderr
    assert result.stdout == ""
    assert client._query_status(socket_path) == before


def test_sdk_keeps_physical_grant_order_with_reordered_cuda_visibility(daemon_env, monkeypatch):
    # torch sees physical 5 first, then 2: the SDK resolves by UUID, not by position.
    monkeypatch.setitem(sys.modules, "torch", fake_torch(CUDA5, CUDA2))
    with sdk.Reservation(
        "direct", sdk.DeviceConstraint(name=CUDA2, ram_mb=1), sdk.DeviceConstraint(name=CUDA5, ram_mb=1),
        sdk.DeviceConstraint(name=CUDA2, ram_mb=1), socket_path=daemon_env["RESERVED_SOCKET"],
    ) as lease:
        assert lease.devices == [
            sdk.DeviceAllocation(CUDA2, 1, 0), sdk.DeviceAllocation(CUDA5, 1, 0),
            sdk.DeviceAllocation(CUDA2, 1, 0),
        ]
        assert lease.torch_devices() == ["cuda:1", "cuda:0", "cuda:1"]


def test_launcher_hands_physical_cuda_2_to_worker_as_logical_cuda_0(daemon_env):
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "worker", f"name={CUDA2},ram=1",
         "--", sys.executable, "-m", "tests.test_inherited_lease", "single-cuda"],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def _run_single_cuda_worker():
    # Under the launcher's mask torch sees only the granted card.
    sys.modules["torch"] = fake_torch(CUDA2)

    assert os.environ["RESERVED_DEVICE"] == CUDA2
    assert os.environ["RESERVED_DEVICES"] == CUDA2
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID2
    with sdk.adopt_inherited_lease() as lease:
        assert lease.devices == [sdk.DeviceAllocation(CUDA2, 1, 0)]
        assert lease.torch_devices() == ["cuda:0"]


def test_launcher_keeps_repeated_allocations_in_physical_grant_order(daemon_env):
    result = subprocess.run(
        [sys.executable, "-m", "reserved.bin.reserve", "worker", f"name={CUDA5},ram=1",
         f"name={CUDA2},ram=1", f"name={CUDA5},ram=1", "--", sys.executable, "-m",
         "tests.test_inherited_lease", "repeated-cuda"],
        env=daemon_env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def _run_repeated_cuda_worker():
    # The mask lists each granted card once, in first-grant order.
    sys.modules["torch"] = fake_torch(CUDA5, CUDA2)
    assert os.environ["RESERVED_DEVICE"] == CUDA5
    assert os.environ["RESERVED_DEVICES"] == f"{CUDA5},{CUDA2},{CUDA5}"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == f"{UUID5},{UUID2}"
    with sdk.adopt_inherited_lease() as lease:
        assert lease.devices == [
            sdk.DeviceAllocation(CUDA5, 1, 0), sdk.DeviceAllocation(CUDA2, 1, 0),
            sdk.DeviceAllocation(CUDA5, 1, 0),
        ]
        assert lease.torch_devices() == ["cuda:0", "cuda:1", "cuda:0"]


def _run_launched_worker(mode):
    fd = int(os.environ["RESERVED_FD"])
    reservation_id = os.environ["RESERVED_ID"]
    socket_path = os.environ["RESERVED_SOCKET"]
    assert os.get_inheritable(fd)

    class WorkerError(Exception):
        pass

    reservation = sdk.adopt_inherited_lease()
    assert isinstance(reservation, sdk.Reservation)
    assert reservation.reservation_id == reservation_id
    assert reservation.devices == [sdk.DeviceAllocation("cpu", ram_mb=1024, compute_units=0)]
    assert "RESERVED_FD" not in os.environ
    assert not os.get_inheritable(fd)

    with tempfile.TemporaryFile() as unrelated:
        unrelated.write(b"still open")
        unrelated.seek(0)
        try:
            with reservation as entered:
                assert entered is reservation
                entered.check()
                with pytest.raises(sdk.InheritedLeaseAlreadyAdoptedError):
                    sdk.adopt_inherited_lease()
                with pytest.raises(sdk.ReservationError, match="cannot be acquired again"):
                    sdk.Request(entered).acquire()
                active = client._query_status(socket_path)["reservations"]
                assert [entry["id"] for entry in active] == [reservation_id]
                if mode == "exception":
                    raise WorkerError
        except WorkerError:
            assert mode == "exception"
        else:
            assert mode == "normal"

        # Install an unrelated file at the original fd after the context closes it.
        with pytest.raises(OSError):
            os.fstat(fd)
        os.dup2(unrelated.fileno(), fd, inheritable=True)
        try:
            os.environ["RESERVED_FD"] = str(fd)
            with pytest.raises(sdk.InheritedLeaseAlreadyAdoptedError):
                sdk.adopt_inherited_lease()
            reservation.release()
            assert os.get_inheritable(fd)
            assert os.read(fd, 10) == b"still open"
        finally:
            os.close(fd)

    with pytest.raises(sdk.ReservationExpiredError, match="released"):
        with reservation:
            pytest.fail("released lease was entered again")

    deadline = time.monotonic() + 5
    while client._query_status(socket_path)["reservations"]:
        assert time.monotonic() < deadline, "daemon did not reclaim the worker's lease"
        time.sleep(0.01)
    with sdk.Reservation("ordinary", sdk.DeviceConstraint(name="cpu", ram_mb=1024)) as ordinary:
        ordinary.check()


def _wait_for_no_reservations(socket_path):
    deadline = time.monotonic() + 5
    while client._query_status(socket_path)["reservations"]:
        assert time.monotonic() < deadline, "daemon did not reclaim the lease"
        time.sleep(0.01)


def _active_ids(socket_path):
    return [entry["id"] for entry in client._query_status(socket_path)["reservations"]]


def _start_sdk_child(reservation, unrelated_fd, env):
    child = reservation.popen(
        [sys.executable, "-m", "tests.test_inherited_lease", "sdk-child", str(unrelated_fd)],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if child.stdout.readline() != "adopted\n":
        pytest.fail(child.communicate(timeout=10)[1])
    return child


def _finish_sdk_child(child):
    _, stderr = child.communicate(input="exit\n", timeout=10)
    assert child.returncode == 0, stderr


@pytest.mark.parametrize("parent_releases_first", [True, False])
def test_sdk_popen_child_holds_a_lease_copy(daemon_env, parent_releases_first):
    socket_path = daemon_env["RESERVED_SOCKET"]
    unrelated, _peer = socket.socketpair()
    with unrelated, _peer:
        lease = sdk.Reservation(
            "parent", sdk.DeviceConstraint(name="cpu", ram_mb=1024), socket_path=socket_path,
        )
        with lease:
            child = _start_sdk_child(lease, unrelated.fileno(), daemon_env)
            with child:
                if parent_releases_first:
                    lease.release()
                    # The child's copy keeps the reservation alive.
                    assert _active_ids(socket_path) == [lease.reservation_id]
                    _finish_sdk_child(child)
                    _wait_for_no_reservations(socket_path)
                else:
                    _finish_sdk_child(child)
                    # The parent's copy keeps the reservation alive after the worker exits.
                    assert _active_ids(socket_path) == [lease.reservation_id]
                    lease.check()
            # The parent still owns its descriptor in both orders.
            assert unrelated.fileno() >= 0
        _wait_for_no_reservations(socket_path)


def test_sdk_popen_failure_leaves_the_lease_held(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    with sdk.Reservation(
        "parent", sdk.DeviceConstraint(name="cpu", ram_mb=1024), socket_path=socket_path,
    ) as lease:
        with pytest.raises(FileNotFoundError):
            lease.popen(["/nonexistent/reserved-worker"])
        lease.check()
        assert _active_ids(socket_path) == [lease.reservation_id]
        os.fstat(lease.lease_fd)
    _wait_for_no_reservations(socket_path)


def test_request_launches_each_reservation_with_only_its_own_lease(daemon_env):
    socket_path = daemon_env["RESERVED_SOCKET"]
    first = sdk.Reservation("first", sdk.DeviceConstraint(name=CUDA2, ram_mb=512))
    second = sdk.Reservation("second", sdk.DeviceConstraint(name=CUDA5, ram_mb=512))
    sdk.Request(first, second, socket_path=socket_path).acquire()
    try:
        reports = {}
        for lease, other in ((first, second), (second, first)):
            result = lease.popen(
                [sys.executable, "-m", "tests.test_inherited_lease", "sdk-child-env",
                 str(other.lease_fd)],
                env={**daemon_env, "MARK": lease.label},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            stdout, stderr = result.communicate(timeout=10)
            assert result.returncode == 0, stderr
            reports[lease.label] = json.loads(stdout)

        assert reports["first"] == {
            "id": first.reservation_id, "fd": first.lease_fd, "stream": True,
            "cuda": UUID2, "devices": CUDA2, "mark": "first", "other_open": False,
        }
        assert reports["second"] == {
            "id": second.reservation_id, "fd": second.lease_fd, "stream": True,
            "cuda": UUID5, "devices": CUDA5, "mark": "second", "other_open": False,
        }
        assert sorted(_active_ids(socket_path)) == sorted(
            [first.reservation_id, second.reservation_id],
        )
    finally:
        first.release()
        second.release()
    _wait_for_no_reservations(socket_path)


@pytest.fixture(scope="module")
def worker_environment(tmp_path_factory):
    """A real virtual environment with this repository installed through a .pth file."""
    env_dir = tmp_path_factory.mktemp("worker-env")
    venv.create(env_dir, with_pip=False, symlinks=True)
    site_packages = env_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    (site_packages / "reserved-under-test.pth").write_text(str(Path(__file__).resolve().parent.parent) + "\n")
    return str(env_dir)


def test_popen_python_runs_the_module_from_its_own_environment(daemon_env, worker_environment, tmp_path):
    socket_path = daemon_env["RESERVED_SOCKET"]
    shadow_dir = tmp_path / "launch-dir"
    shadow_dir.mkdir()
    (shadow_dir / "shadowed_module.py").write_text("SHADOW = True\n")
    base = {**daemon_env, "PYTHONPATH": "/nowhere", "PYTHONHOME": "/nowhere-home", "MARK": "orchestrator"}

    with sdk.Reservation(
        "parent", sdk.DeviceConstraint(name="cpu", ram_mb=1024), socket_path=socket_path,
    ) as lease:
        child = lease.popen_python(
            worker_environment, "tests.python_env_worker", "two words",
            env=base, cwd=str(shadow_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        stdout, stderr = child.communicate(timeout=20)
        assert child.returncode == 0, stderr
        report = json.loads(stdout)

        assert os.path.realpath(report["prefix"]) == os.path.realpath(worker_environment)
        assert report["reserved_file"].startswith(str(Path(__file__).resolve().parent.parent))
        assert report["safe_path"] is True
        assert report["path0"] not in ("", str(shadow_dir))
        assert report["shadow_imported"] is False
        assert report["virtual_env"] == worker_environment
        assert report["path_head"] == f"{worker_environment}/bin"
        assert report["pythonpath"] is None
        assert report["pythonhome"] is None
        assert report["mark"] == "orchestrator"
        assert report["argv"] == ["two words"]
        assert report["id"] == lease.reservation_id
        assert report["active"] == [lease.reservation_id]

        # Control: the same interpreter without -P imports the launch directory's module.
        control = lease.popen(
            [f"{worker_environment}/bin/python", "-m", "tests.python_env_worker"],
            env={**daemon_env, "MARK": "control"}, cwd=str(shadow_dir),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        stdout, stderr = control.communicate(timeout=20)
        assert control.returncode == 0, stderr
        assert json.loads(stdout)["shadow_imported"] is True
    _wait_for_no_reservations(socket_path)


def test_popen_python_rejects_a_missing_interpreter_and_keeps_the_lease(daemon_env, tmp_path):
    socket_path = daemon_env["RESERVED_SOCKET"]
    with sdk.Reservation(
        "parent", sdk.DeviceConstraint(name="cpu", ram_mb=1024), socket_path=socket_path,
    ) as lease:
        with pytest.raises(FileNotFoundError, match="bin/python"):
            lease.popen_python(tmp_path / "not-an-env", "model_worker")
        lease.check()
        assert _active_ids(socket_path) == [lease.reservation_id]
    _wait_for_no_reservations(socket_path)


def _run_sdk_child(unrelated_fd_text):
    fd = int(os.environ["RESERVED_FD"])
    assert os.get_inheritable(fd)  # pass_fds clears close-on-exec in the child.
    with pytest.raises(OSError):
        os.fstat(int(unrelated_fd_text))  # only the lease descriptor was passed
    assert os.environ["RESERVED_DEVICE"] == "cpu"
    assert os.environ["RESERVED_DEVICES"] == "cpu"
    assert json.loads(os.environ["RESERVED_GRANTED_ALLOCATIONS"]) == [
        {"name": "cpu", "ram_mb": 1024, "compute_units": 0},
    ]
    with sdk.adopt_inherited_lease() as lease:
        assert lease.reservation_id == os.environ["RESERVED_ID"]
        assert lease.devices == [sdk.DeviceAllocation("cpu", ram_mb=1024)]
        lease.check()
        assert _active_ids(os.environ["RESERVED_SOCKET"]) == [lease.reservation_id]
        print("adopted", flush=True)
        assert sys.stdin.readline() == "exit\n"
        lease.check()


def _print_sdk_child_env(other_fd_text):
    fd = int(os.environ["RESERVED_FD"])
    try:
        os.fstat(int(other_fd_text))
        other_open = True
    except OSError:
        other_open = False
    with socket.socket(fileno=fd) as lease_sock:
        print(json.dumps({
            "id": os.environ["RESERVED_ID"],
            "fd": fd,
            "stream": lease_sock.type == socket.SOCK_STREAM,
            "cuda": os.environ["CUDA_VISIBLE_DEVICES"],
            "devices": os.environ["RESERVED_DEVICES"],
            "mark": os.environ["MARK"],
            "other_open": other_open,
        }))


if __name__ == "__main__":
    if sys.argv[1] == "single-cuda":
        _run_single_cuda_worker()
    elif sys.argv[1] == "repeated-cuda":
        _run_repeated_cuda_worker()
    elif sys.argv[1] == "sdk-child":
        _run_sdk_child(sys.argv[2])
    elif sys.argv[1] == "sdk-child-env":
        _print_sdk_child_env(sys.argv[2])
    else:
        _run_launched_worker(sys.argv[1])
