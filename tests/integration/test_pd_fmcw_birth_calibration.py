"""完整 PD/FMCW 仿真链的新生门限标定图和报告验收。"""

import runpy
from pathlib import Path


def test_pd_fmcw_calibration_uses_full_simulation_and_separate_reports(tmp_path):
    """两个体制必须分别标定，报告保留固定 CUT、独立分母和完整性摘要。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/56_pd_fmcw_birth_calibration.py")
    )
    report = module["run_experiment"](
        tmp_path / "pd-fmcw",
        calibration_trials=64,
        validation_trials=64,
        target_false_birth_rate=0.1,
        seed=20261028,
    )
    assert report["schema_version"] == 1
    assert set(report["modes"]) == {"pd", "fmcw"}
    assert report["protocol"]["independent_unit"] == "one no-target acquisition/CPI"
    for mode in ("pd", "fmcw"):
        mode_report = report["modes"][mode]
        assert mode_report["format"] == "radarforge-birth-ratio-calibration-v1"
        assert mode_report["validation"]["trials"] == 64
        assert mode_report["sha256"]
        assert (tmp_path / f"pd-fmcw/{mode}-birth-calibration.json").is_file()
    assert (tmp_path / "pd-fmcw/pd-fmcw-birth-calibration.png").stat().st_size > 10_000


def test_pd_fmcw_calibration_supports_300mhz_wideband_profile(tmp_path):
    """宽带配置明确保留 300 MHz、四通道和固定 300 m CUT 语义。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/56_pd_fmcw_birth_calibration.py")
    )
    report = module["run_experiment"](
        tmp_path / "wideband",
        calibration_trials=32,
        validation_trials=32,
        target_false_birth_rate=0.1,
        seed=20261029,
        wideband=True,
    )
    assert report["protocol"]["profile"] == "300 MHz wideband"
    assert report["protocol"]["bandwidth_hz"] == 300e6
    assert "nearest 300 m" in report["protocol"]["cut"]
    assert report["protocol"]["array_shape"] == "(4,64,2347) PD / (4,64,1024) FMCW"
