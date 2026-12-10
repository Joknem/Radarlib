"""结构化分量背景的完整前端、二维几何、只读诊断与回放。"""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radarforge import (
    ComponentBackground,
    RadarRun,
    RecordedSource,
    SpatialCellResolver,
    calibrate_component_threshold,
    forward_backward_covariance,
    save_recording,
)
from radarforge.config import build_run


def check_diagnostics(result):
    """报告中的实际权重必须与几何投影一致，保留原始训练矩阵。"""
    checked = 0
    for spectrum in result.angle_spectra:
        if spectrum is None:
            continue
        meta = spectrum.spatial_metadata.get("association", {}).get("background_metadata", {})
        if meta.get("status") != "available":
            continue
        before = meta["unstructured_reference"]
        after = meta["reference"]
        raw = np.asarray(before["matrix_real"]) + 1j * np.asarray(before["matrix_imag"])
        actual = np.asarray(after["matrix_real"]) + 1j * np.asarray(after["matrix_imag"])
        symmetry = meta["covariance_structure"]
        np.testing.assert_allclose(
            actual, forward_backward_covariance(raw, symmetry["exchange_indices"])
        )
        assert symmetry["independent_samples_added"] == 0
        assert not symmetry["sample_symmetry_proves_model"]
        assert after["metadata"]["sample_columns"] == before["metadata"]["sample_columns"]
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_complete_frontend_structure_changes_only_spatial_fit_and_replays(mode, tmp_path):
    example = runpy.run_path(Path(__file__).parents[2] / "examples/35_component_calibration.py")
    cfg, base, source = example["acquire"](f"{mode}-two", 0, "structured-component-regression")
    bg = replace(base.steps["association"].background, forward_backward=True, doppler_half_width=1)
    processor = base.with_step("association", SpatialCellResolver(background=bg))
    direct = processor.process(source.input_block)
    np.testing.assert_array_equal(direct.rdm.data, source.rdm.data)
    np.testing.assert_array_equal(direct.cfar.detections, source.cfar.detections)
    check_diagnostics(direct)
    save_recording(tmp_path / "input", [source.input_block])
    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "input", block_pulses=3), processor, cpi_pulses=32
        ).iter_results()
    )[0]
    assert replay.detections == direct.detections
    cfg["plugins"]["association"] = {
        "kind": "spatial_components",
        **processor.steps["association"].describe()["parameters"],
    }
    cfg["source"] = {"kind": "recorded", "path": str(tmp_path / "input"), "block_pulses": 5}
    assert list(build_run(cfg).iter_results())[0].detections == direct.detections


def test_two_dimensional_unordered_geometry_and_invalid_pair_preflight():
    helper = runpy.run_path(Path(__file__).with_name("test_direction_pipeline.py"))
    cfg = helper["configuration"]()
    order = np.random.default_rng(32).permutation(16)
    cfg["geometry"]["rx_positions_m"] = np.asarray(cfg["geometry"]["rx_positions_m"])[
        order
    ].tolist()
    cfg["plugins"]["association"]["background"] = {
        "range_indices": list(range(128, 180)),
        "shrinkage": 0.05,
        "forward_backward": True,
    }
    run = build_run(cfg)
    result = list(run.iter_results())[0]
    assert any(d.azimuth_deg is not None and d.elevation_deg is not None for d in result.detections)
    check_diagnostics(result)
    broken = list(result.input_block.channels)
    broken[0] = replace(
        broken[0], position_m=tuple(np.asarray(broken[0].position_m) + [0, 0.001, 0])
    )
    with pytest.raises(ValueError, match="中心对称"):
        run.processor.preflight(replace(result.input_block, channels=tuple(broken)))


def test_default_description_keeps_old_identity_and_geometry_is_explicit():
    bg = ComponentBackground(tuple(range(10)))
    assert "forward_backward" not in bg.describe()["parameters"]
    assert (
        "forward_backward"
        not in SpatialCellResolver(background=bg).describe()["parameters"]["background"]
    )
    with pytest.raises(ValueError, match="布尔"):
        ComponentBackground(tuple(range(10)), forward_backward=1)


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_experiment_exports_same_observation_calibrated_branches(mode, tmp_path):
    """实验首份观测必须非空且可由导出配置重开；人工分数仅检查接口。"""
    example = runpy.run_path(Path(__file__).parents[2] / "examples/36_structured_background.py")
    _, processors, source = example["acquire"](f"{mode}-single", 0, "structure-contract-only")
    certificates = {}
    for label, processor in processors.items():
        certificates[label] = calibrate_component_threshold(
            processor,
            source.input_block,
            {"contract_fixture": [20.0] * 100},
            scope={"contract_fixture": {"purpose": "人工分数只验证接口"}},
            provenance={"test": True},
        )
        (tmp_path / f"{mode}-{label}-calibration.json").write_text(json.dumps(certificates[label]))
    cases = []
    installed_check = runpy.run_path(
        Path(__file__).parents[2] / "examples/26_minimal_install_check.py"
    )["check_calibrated_replays"]
    for suffix in ("slow", "asymmetric"):
        case = f"{mode}-{suffix}"
        folder = tmp_path / "observations" / case
        record = example["trial"](case, 0, certificates, folder)
        cases.append({"case": case, "records": [record]})
        for label in example["LABELS"]:
            cfg = json.loads((folder / f"{label}.json").read_text())
            result = list(build_run(cfg).iter_results())[0]
            assert result.detections
            assert any(s is not None for s in result.angle_spectra)
            assert record["results"][label]["associations"]
        checks = installed_check(
            {
                f"{mode}-{label}": json.loads((folder / f"{label}.json").read_text())
                for label in example["LABELS"]
            }
        )
        assert len(checks) == 3 and all(c["calibration_sha256"] for c in checks)
        if mode == "fmcw":
            diagnostics = example["matrix_diagnostics"]({"cases": cases})
            assert len(diagnostics) == len(cases)
            for item in diagnostics:
                assert len(item["matrices"]) == 4
                assert item["diagnostics"][2]["structure"]["independent_samples_added"] == 0
                if item["case"].endswith("asymmetric"):
                    # 通道 0/1 的接收相关为 0.92 exp(-j0.23)，IF 共轭后符号反转。
                    assert item["matrices"][0][0, 1] == pytest.approx(0.92 * np.exp(0.23j))


def test_experiment_failure_keeps_unknown_denominator_and_paired_status():
    """全部失败不能变成零虚警或零误差；局部失败不算已知无事件。"""
    example = runpy.run_path(Path(__file__).parents[2] / "examples/36_structured_background.py")
    failures = [{"error": "fixture"}] * 3
    summary, paired = example["summarize"](failures, True)
    for label in example["LABELS"]:
        assert summary[label]["extra_assigned"]["rate"] is None
        assert summary[label]["validation_upper"]["upper_bound"] == 1
        assert summary[label]["failed_trials"] == 3
    assert all(p["paired_trials"] == 0 for p in paired.values())
    assert all(p["discordant_exact_pvalue"] is None for p in paired.values())
    good = {
        "results": {
            label: dict(
                complete_correct=True,
                extra_assigned=False,
                missed=False,
                background_unavailable=False,
                parent_records_truncated=False,
            )
            for label in example["LABELS"]
        }
    }
    summary, paired = example["summarize"]([good, *failures], True)
    assert summary["original"]["attempted_trials"] == 4
    assert summary["original"]["validation_upper"]["events"] == 3
    assert paired["symmetric-original"]["paired_trials"] == 1


def test_miss_diagnosis_distinguishes_threshold_loss_from_frontend_loss(tmp_path):
    """对同一真实观测人为提高门限，诊断必须定位为门限后丢失而非 CFAR。"""
    example = runpy.run_path(Path(__file__).parents[2] / "examples/36_structured_background.py")
    stream = "structured-background-validation-v1"
    cfg, processors, source = example["acquire"]("fmcw-slow", 0, stream)
    results = {}
    for label, processor in processors.items():
        before = processor.process(source.input_block)
        assert not example["BASE"]["BASE"]["score"](before, cfg["targets"])["missed"]
        stage = replace(processor.steps["association"], min_component_ratio_db=300)
        after = processor.with_step("association", stage).process(source.input_block)
        results[label] = example["BASE"]["BASE"]["score"](after, cfg["targets"])
        assert results[label]["missed"]
    report = {
        "seed_streams": {"validation": stream},
        "cases": [
            {
                "case": "fmcw-slow",
                "records": [{"seed": cfg["simulation"]["noise_seed"], "results": results}],
            }
        ],
    }
    diagnosis = example["diagnose_misses"](tmp_path, report)["fmcw-slow"]
    for label in example["LABELS"]:
        assert diagnosis["counts_per_missed_target"][label] == {
            "matched_at_zero_removed_after_threshold": 2
        }
