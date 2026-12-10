"""新生质量门标定示例的报告、图形和 MHT 配置接入验收。"""

import json
import runpy
from pathlib import Path

import numpy as np


def test_birth_threshold_calibration_keeps_calibration_and_validation_separate(tmp_path):
    """示例必须输出独立分母、置信区间和可直接使用的 birth_ratio_db。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/55_birth_threshold_calibration.py")
    )
    report = module["run_experiment"](
        tmp_path / "birth-threshold",
        calibration_trials=512,
        validation_trials=512,
        training_cells=8,
        target_false_birth_rate=0.05,
        seed=20261027,
    )
    assert report["schema_version"] == 1
    assert report["calibration"]["threshold_db"] == report["mht_config"]["birth_ratio_db"]
    assert report["calibration"]["calibration"]["n_trials"] == 512
    assert report["validation"]["trials"] == 512
    assert len(report["validation"]["interval"]) == 2
    assert report["validation"]["upper_bound"] >= report["validation"]["rate"]
    assert (tmp_path / "birth-threshold/birth-threshold-calibration.png").stat().st_size > 10_000


def test_tracking_config_loads_hashed_birth_calibration_report(tmp_path):
    """CLI/工作台共用的 build_run 必须按报告摘要装配 MHT 门限。"""
    module = runpy.run_path(
        str(Path(__file__).parents[2] / "examples/55_birth_threshold_calibration.py")
    )
    report = module["run_experiment"](
        tmp_path / "calibration",
        calibration_trials=256,
        validation_trials=256,
        training_cells=8,
        target_false_birth_rate=0.1,
        seed=20261028,
    )
    report_path = tmp_path / "calibration.json"
    report_path.write_text(json.dumps(report["calibration"], ensure_ascii=False), encoding="utf-8")
    from radarforge.config import build_run, load_config

    config = load_config(Path(__file__).parents[2] / "examples/configs/pd.toml")
    config["tracking"] = {
        "kind": "multi_hypothesis",
        "confirmation_hits": 1,
        "birth_ratio_calibration": {
            "path": str(report_path),
            "sha256": report["calibration"]["sha256"],
        },
    }
    run = build_run(config, base_dir=tmp_path)
    assert run.tracker.birth_ratio_db == report["calibration"]["threshold_db"]


def test_cli_writes_complete_birth_calibration_report(tmp_path, capsys):
    """命令行使用两份 NPY 数组，输出可直接用于 tracking 配置的完整报告。"""
    from radarforge.cli import main

    calibration = tmp_path / "calibration.npy"
    validation = tmp_path / "validation.npy"
    output = tmp_path / "report.json"
    np.save(calibration, np.linspace(-5.0, 12.0, 256))
    np.save(validation, np.linspace(-5.0, 11.0, 256))
    assert (
        main(
            [
                "calibrate-birth",
                str(calibration),
                "--validation",
                str(validation),
                "--target-false-birth-rate",
                "0.1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert printed["output"] == str(output.resolve())
    assert report["validation"]["trials"] == 256
    assert report["sha256"] == printed["report"]["sha256"]
