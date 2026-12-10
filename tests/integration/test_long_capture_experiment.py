"""长采集生成器的高带宽能力、流式摘要、预算与中途状态恢复。"""

import json
import runpy
import threading
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


@pytest.fixture(scope="module")
def experiment():
    return runpy.run_path(Path(__file__).parents[2] / "examples/44_long_capture.py")


@pytest.mark.parametrize("profile", ["long-pd", "long-fmcw", "wide-pd", "wide-fmcw"])
def test_capture_paths_preserve_all_products_and_prefetched_pulses(experiment, tmp_path, profile):
    """小规模跑真实同一链；宽带也保留 300 MHz/四通道/64 脉冲 CPI。"""
    reports = {}
    for branch, block in (
        ("baseline", 29),
        ("reblocked", 17),
        ("replay", 31),
        ("prefix", 127),
        ("resumed", 13),
    ):
        spec = tmp_path / f"{branch}.json"
        spec.write_text(
            json.dumps(
                dict(profile=profile, cpis=8, branch=branch, block_pulses=block, budget_mib=2048)
            )
        )
        experiment["worker"](spec)
        r = json.loads(spec.with_suffix(".report.json").read_text())
        reports[branch] = r
        assert r["status"] == "completed"
        assert min(r["cost_parts_s"].values()) >= 0
        assert sum(r["cost_parts_s"].values()) == pytest.approx(r["wall_s"])
        assert r["checked_cpis"] == (4 if branch in {"prefix", "resumed"} else 8)
        assert r["resource_plan"]["estimated_peak_working_bytes"] <= 2048 * 1024**2
        assert (
            r["next_result_s"]["max"] >= r["next_result_s"]["p95"] >= r["next_result_s"]["p50"] > 0
        )
        if branch != "baseline":
            assert r["products_equal"]
    assert not (tmp_path / "capture/INCOMPLETE").exists()
    saved = reports["prefix"]["checkpoint"]
    assert saved["pending_pulses"] > 0 and saved["pending_array_bytes"] > 0
    assert (
        saved["read_pulses"]
        == 4 * reports["baseline"]["parameters"]["cpi_pulses"] + saved["pending_pulses"]
    )
    assert reports["resumed"]["metrics"]["restored_cpis"] == 4
    assert reports["resumed"]["metrics"]["warmup_cpis"] == 0
    assert reports["resumed"]["last_pulse_s"] == reports["baseline"]["last_pulse_s"]
    # 用原逐区域实现重放真实宽带数据，验证优化后不仅峰索引，整条链产品也不变。
    from radarforge import PlanarTracker, RadarRun, RecordedSource

    old_peaks = runpy.run_path(Path(__file__).parents[1] / "theory/test_grouped_peak_scaling.py")[
        "reference"
    ]
    fingerprint = runpy.run_path(Path(__file__).parents[2] / "examples/42_record_scale.py")[
        "fingerprint"
    ]
    radar, _, cpi, _ = experiment["models"](profile, 8)
    legacy_run = RadarRun(
        RecordedSource(tmp_path / "capture", block_pulses=17),
        experiment["processor_for"](radar, profile),
        cpi_pulses=cpi,
        stop_cpi=2,
        tracker=PlanarTracker(confirmation_hits=2),
        memory_budget_bytes=2048 * 1024**2,
    )
    expected = (tmp_path / "baseline-products.jsonl").read_text().splitlines()
    with patch("radarforge.advanced.detection_peaks", old_peaks):
        for i, result in enumerate(legacy_run.iter_results()):
            assert fingerprint(result) == json.loads(expected[i])["sha256"]
    assert legacy_run.status == "completed"
    file = tmp_path / "baseline-products.jsonl"
    lines = file.read_text().splitlines()
    lines[4] = json.dumps({"cpi": 4, "sha256": "0" * 64})
    file.write_text("\n".join(lines) + "\n")
    before = {t.ident for t in threading.enumerate()}
    with pytest.raises(AssertionError, match="CPI 4"):
        experiment["worker"](tmp_path / "resumed.json")
    assert json.loads((tmp_path / "resumed.report.json").read_text())["status"] == "failed"
    assert {t.ident for t in threading.enumerate()} == before


def test_duration_and_bandwidth_are_distinct_axes(experiment):
    """分钟级参数没有偷换为 300 MHz 实时吞吐；两个维度分别给出物理值。"""
    radar, _, cpi, pri = experiment["models"]("long-pd", 2048)
    assert 2048 * cpi * pri == pytest.approx(65.536)
    assert radar.bandwidth_hz == 4e6
    radar, _, cpi, pri = experiment["models"]("wide-pd", 128)
    assert radar.bandwidth_hz == 300e6 and radar.fs_adc_hz == 600e6
    assert 128 * cpi * pri == pytest.approx(0.16384)
    assert radar.n_fast_samples == 4096 and cpi == 64


@pytest.mark.parametrize("profile", ["long-pd", "long-fmcw"])
def test_minute_end_raw_phase_matches_independent_decimal_model(experiment, profile):
    """分钟末的 IQ 对照十进制公式，独立排除分块一致但绝对运动被重置的情况。"""
    radar, scene, _, _ = experiment["models"](profile, 2048)
    first = 2048 * 32 - 2
    observed = radar.acquire(scene, pulse_start=first, pulse_count=2).rx_baseband
    samples = [32, 33, 34]  # 4～4.25 μs，晚时刻的延迟回波仍在脉冲开启区。
    expected = np.empty((2, len(samples)), complex)
    with localcontext() as context:
        context.prec = 50
        bandwidth = Decimal(4_000_000)
        duration = Decimal("0.000004" if profile.endswith("-pd") else "0.000016")
        f0 = -bandwidth / 2 if profile.endswith("-pd") else Decimal(0)
        for row, pulse in enumerate(range(first, first + 2)):
            for column, sample in enumerate(samples):
                fast = Decimal(sample) / Decimal(8_000_000)
                time = Decimal(pulse) / Decimal(1000) + fast
                distance = Decimal(300) + time  # 接收时刻距离近似，速度为 1 m/s。
                delay = 2 * distance / Decimal(299_792_458)
                local = fast - delay
                assert 0 < local < duration
                cycles = f0 * local + bandwidth / duration * local**2 / 2
                cycles -= Decimal(10_000_000_000) * delay
                expected[row, column] = np.exp(2j * np.pi * float(cycles))
    steering = np.exp(1j * np.pi * np.arange(4) * np.sin(np.deg2rad(20)))
    expected = steering[:, None, None] * expected[None]
    # 绝对时间相减的舍入随 ulp(t) 增长，按带宽换算保守相位误差界。
    tolerance = 8 * np.pi * 4e6 * np.spacing(65.536)
    np.testing.assert_allclose(observed[:, :, samples], expected, rtol=0, atol=tolerance)
