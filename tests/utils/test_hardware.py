import json

from thesis.utils.hardware import hardware_info, write_hardware_info


def test_hardware_info_has_core_fields():
    info = hardware_info()
    for key in (
        "cpu_model",
        "cpu_count_logical",
        "memory_total_gb",
        "git_commit",
        "load_at_start",
        "load_at_write",
        "in_container",
    ):
        assert key in info
    assert info["cpu_count_logical"] >= 1
    assert set(info["load_at_write"]) == {
        "time_utc",
        "loadavg_1_5_15",
        "mem_available_gb",
    }


def test_write_hardware_info(tmp_path):
    path = write_hardware_info(tmp_path)
    assert path.name == "hardware.json"
    assert json.loads(path.read_text())["python"]
