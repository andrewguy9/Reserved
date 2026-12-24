"""The config generator combines CUDA properties and system capacity."""

import json
import sys

import pytest

from reserved.bin import generate_config
from tests.cuda_support import cuda_name, fake_torch

CARD0 = "cuda:GPU-d0a59d46-9b93-1c68-c829-ef47cc823ecd"
CARD1 = "cuda:GPU-8999ca79-2402-c426-afbf-0d64aee6aa2c"
CPU = {"name": "cpu", "type": "cpu", "ram_mb": 52428, "compute_units": 12}


@pytest.fixture(autouse=True)
def system_capacity(monkeypatch):
    monkeypatch.setattr(generate_config.os, "cpu_count", lambda: 12)
    values = {"SC_PHYS_PAGES": 16 * 1024 * 1024, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(generate_config.os, "sysconf", values.__getitem__)


def test_devices_carry_uuid_memory_and_multiprocessor_count():
    torch = fake_torch(CARD0, CARD1, total_memory_mib=49140, multi_processor_count=84)
    assert generate_config.devices_from_torch(torch) == [
        {"name": CARD0, "type": "cuda", "ram_mb": 49140, "compute_units": 84},
        {"name": CARD1, "type": "cuda", "ram_mb": 49140, "compute_units": 84},
    ]


def test_memory_is_reported_in_whole_mib():
    torch = fake_torch(CARD0)
    properties = torch.cuda.get_device_properties(0)
    properties.total_memory = 2 * generate_config.MIB + 1  # a stray byte must not round up
    torch.cuda.get_device_properties = lambda index: properties
    assert generate_config.devices_from_torch(torch)[0]["ram_mb"] == 2


def test_ram_fraction_scales_each_budget_down():
    devices = generate_config.devices_from_torch(fake_torch(CARD0, CARD1), ram_fraction=0.5)
    assert [d["ram_mb"] for d in devices] == [24570, 24570]
    assert [d["compute_units"] for d in devices] == [84, 84]  # compute is not scaled


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5, float("nan"), float("inf")])
def test_ram_fraction_outside_unit_interval_is_rejected(fraction):
    with pytest.raises(ValueError, match="ram_fraction"):
        generate_config.devices_from_torch(fake_torch(CARD0), ram_fraction=fraction)


@pytest.mark.parametrize("fraction, expected_ram_mb", [(0.8, 52428), (0.5, 32768), (1.0, 65536)])
def test_cpu_budget_uses_logical_cores_and_fraction_of_total_ram(fraction, expected_ram_mb):
    assert generate_config.device_from_system(fraction) == {**CPU, "ram_mb": expected_ram_mb}


@pytest.mark.parametrize("total_bytes, fraction, expected_ram_mb", [
    (3 * generate_config.MIB + 1, 0.5, 1),
    (15 * generate_config.MIB // 4, 0.8, 3),
])
def test_cpu_memory_is_scaled_before_rounding_down(monkeypatch, total_bytes, fraction, expected_ram_mb):
    values = {"SC_PHYS_PAGES": 1, "SC_PAGE_SIZE": total_bytes}
    monkeypatch.setattr(generate_config.os, "sysconf", values.__getitem__)
    assert generate_config.device_from_system(fraction)["ram_mb"] == expected_ram_mb


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5, float("nan"), float("inf")])
def test_invalid_cpu_ram_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="cpu_ram_fraction"):
        generate_config.render_config(fake_torch(), cpu_ram_fraction=fraction)


@pytest.mark.parametrize("count", [None, 0])
def test_unknown_cpu_count_is_rejected(monkeypatch, count):
    monkeypatch.setattr(generate_config.os, "cpu_count", lambda: count)
    with pytest.raises(ValueError, match="logical CPU count"):
        generate_config.render_config(fake_torch())


@pytest.mark.parametrize("pages, page_size", [(-1, 4096), (0, 4096), (1024, -1), (1024, 0)])
def test_invalid_system_memory_is_rejected(monkeypatch, pages, page_size):
    values = {"SC_PHYS_PAGES": pages, "SC_PAGE_SIZE": page_size}
    monkeypatch.setattr(generate_config.os, "sysconf", values.__getitem__)
    with pytest.raises(ValueError, match="total system RAM"):
        generate_config.render_config(fake_torch())


@pytest.mark.parametrize("error", [ValueError("unknown sysconf name"), OSError("unavailable")])
def test_unavailable_system_memory_is_rejected(monkeypatch, error):
    def unavailable(name):
        raise error

    monkeypatch.setattr(generate_config.os, "sysconf", unavailable)
    with pytest.raises(ValueError, match="cannot detect total system RAM"):
        generate_config.render_config(fake_torch())


def test_rendered_config_is_valid_json_the_daemon_accepts():
    text = generate_config.render_config(fake_torch(CARD0, CARD1))
    config = json.loads(text)
    assert [d["name"] for d in config["devices"]] == [CARD0, CARD1, "cpu"]
    assert config["devices"][-1] == CPU
    assert text.endswith("}\n")


def test_no_visible_cards_still_renders_the_cpu():
    assert json.loads(generate_config.render_config(fake_torch())) == {"devices": [CPU]}


def test_torch_without_device_uuids_is_rejected():
    with pytest.raises(Exception, match="does not report CUDA device UUIDs"):
        generate_config.render_config(fake_torch(cuda_name(0), with_uuid=False))


def test_main_writes_the_config_for_the_cards_torch_sees(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(CARD0, CARD1))

    generate_config.main(["--gpu-ram-fraction", "0.5"])

    out = capsys.readouterr().out
    assert json.loads(out)["devices"] == [
        {"name": CARD0, "type": "cuda", "ram_mb": 24570, "compute_units": 84},
        {"name": CARD1, "type": "cuda", "ram_mb": 24570, "compute_units": 84},
        CPU,
    ]


def test_main_cpu_fraction_is_independent_of_gpu_fraction(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(CARD0))
    generate_config.main(["--cpu-ram-fraction", "0.5"])
    assert json.loads(capsys.readouterr().out)["devices"] == [
        {"name": CARD0, "type": "cuda", "ram_mb": 49140, "compute_units": 84},
        {**CPU, "ram_mb": 32768},
    ]


def test_main_accepts_both_cpu_and_gpu_ram_fractions(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(CARD0))
    generate_config.main(["--cpu-ram-fraction", "0.75", "--gpu-ram-fraction", "0.5"])
    assert json.loads(capsys.readouterr().out)["devices"] == [
        {"name": CARD0, "type": "cuda", "ram_mb": 24570, "compute_units": 84},
        {**CPU, "ram_mb": 49152},
    ]


@pytest.mark.parametrize("option", ["--gpu-ram-fraction", "--cpu-ram-fraction"])
@pytest.mark.parametrize("value", ["half", "0", "-0.1", "1.5", "nan", "inf"])
def test_main_rejects_invalid_ram_fractions_before_importing_torch(monkeypatch, capsys, option, value):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit) as exc:
        generate_config.main([option, value])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert option in captured.err
    assert captured.out == ""


def test_main_reports_detection_failure_without_emitting_partial_json(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(CARD0))
    monkeypatch.setattr(generate_config.os, "cpu_count", lambda: None)
    with pytest.raises(SystemExit) as exc:
        generate_config.main([])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "logical CPU count" in captured.err
    assert captured.out == ""
