"""统计验收协议：真实前端、同源分支、独立标定及不依赖真值的评分。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import PointTarget
from radarforge.evaluation import indexed_seed
from radarforge.validation import (
    ValidationCase,
    acceptance_cases,
    assess_angles,
    calibrate_cfar_scales,
    case_processors,
    cfar_processors,
    generate_trial,
    run_case,
    run_frontend_cfar_case,
    run_weak_target_control,
)


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_full_frontend_preserves_phase_sign_and_blind_angle_estimates(mode):
    """两体制使用同后端，完整含噪前端的 +20° 不因 FMCW 共轭变为负角。"""
    case = ValidationCase(
        "strong", mode=mode, targets=(PointTarget(1200, 8, azimuth_deg=20),), snr_db=25
    )
    block, truth = generate_trial(case, 419)
    assert block.data.shape[:2] == (10, 64)
    assert not block.data.flags.writeable
    assert block.phase_convention == ("receive" if mode == "pd" else "conjugated")
    assert np.sign(truth["range_doppler"][0][1]) == (-1 if mode == "pd" else 1)
    for name, processor in case_processors(case).items():
        result = processor.process(block)
        assessed = assess_angles(result, truth, max_peaks=1)
        assert assessed["metrics"]["all_resolved"], (name, assessed)
        assert result.detections[0].azimuth_deg is None  # 全脉冲候选不能自动绑定速度。
        changed = {**truth, "angles_deg": [-40]}
        other = assess_angles(result, changed, max_peaks=1)
        assert other["details"]["angles_deg"] == assessed["details"]["angles_deg"]
        assert not other["metrics"]["all_resolved"]


def test_named_streams_and_paired_processors_share_exact_observation():
    """更换检测器不改变噪声或复数 RDM，重复场景种子保持相同观测。"""
    case = ValidationCase(
        "detection", family="detection", channels=1, targets=(PointTarget(1200, 8),), snr_db=15
    )
    first, _ = generate_trial(case, 18)
    again, _ = generate_trial(case, 18)
    np.testing.assert_array_equal(first.data, again.data)
    outputs = [p.process(first) for p in case_processors(case).values()]
    np.testing.assert_array_equal(outputs[0].rdm.data, outputs[1].rdm.data)
    report = run_case(case, trials=2, seed=18)
    assert all(s["failed_trials"] == 0 for s in report["summary"].values())
    assert all(s["probabilities"]["all_detected"]["rate"] == 1 for s in report["summary"].values())
    assert report["paired"]["OS - CA"]["all_detected"]["n_pairs"] == 2


def test_h0_calibration_uses_holdout_trials_and_reports_actual_denominators():
    """一次采集一个 CUT；相关全图的单元数不能进入 Wilson 分母。"""
    case = ValidationCase(
        "h0",
        family="false_alarm",
        channels=1,
        pulses=16,
        snapshots=16,
        receiver_taps=(0.25, 0.5, 0.25),
    )
    report = run_case(case, trials=4, calibration_trials=63, seed=29)
    assert report["calibration"]["n_trials"] == 63
    validation = {r["seed"] for r in report["records"]}
    calibration = {indexed_seed(29, "h0", i, "calibration") for i in range(63)}
    assert not validation & calibration
    for summary in report["summary"].values():
        assert summary["failed_trials"] == 0
        assert summary["probabilities"]["cut_false_alarm"]["trials"] == 4
        assert summary["conditional_metrics"]["map_false_alarm_fraction"]["n_trials"] == 4
    entry = report["records"][0]["branches"]["CA-calibrated"]
    assert "explicit_scale" in entry["details"]["threshold_model"]
    assert report["probability_failure"] == "missing"


def test_removing_weak_target_keeps_same_noise_and_probe_is_not_called_pfa():
    """同噪声反事实对照能区分弱目标门命中与强目标旁瓣，无需重标定 SNR。"""
    case = next(c for c in acceptance_cases() if c.case_id == "pd-near-weak")
    delta = []
    for seed in (19, 41):
        full, _ = generate_trial(case, seed)
        control, _ = generate_trial(replace(case, targets=case.targets[:1]), seed)
        delta.append(full.data - control.data)
    np.testing.assert_allclose(delta[0], delta[1], atol=1e-13, rtol=1e-12)
    primary = run_case(case, trials=2)
    control = run_weak_target_control(case, primary)
    assert [r["seed"] for r in primary["records"]] == [r["seed"] for r in control["records"]]
    assert "not H0 Pfa" in control["interpretation"]
    assert all(c["n_pairs"] == 2 for c in control["contrasts"].values())


def test_mismatch_is_unknown_to_algorithms_and_grating_never_counts_as_unambiguous():
    """失配真值只留在评估；名义校准与模糊阵列不会伪装成可靠角度。"""
    cases = {c.case_id: c for c in acceptance_cases()}
    block, truth = generate_trial(cases["pd-mismatch"], 36)
    assert truth["residual_gains"] is not None
    assert not all(c.calibrated for c in block.channels)
    processors = case_processors(cases["pd-mismatch"])
    assert all(p.steps["calibration"].corrections == (1.0,) * 10 for p in processors.values())
    report = run_case(cases["pd-grating"], trials=1)
    assert set(report["unsupported"]) == {"Root-SS", "ESPRIT-SS"}
    for summary in report["summary"].values():
        assert summary["failed_trials"] == 0
        assert summary["probabilities"]["all_resolved"]["rate"] == 0


def test_spatial_noise_has_declared_correlation_and_matrix_covers_required_conditions():
    """从完整空场接收估计相关系数；时间/通道相关性不能混为一谈。"""
    case = ValidationCase("correlation", family="false_alarm", channels=6, noise_correlation=0.7)
    # 距离滤波引入快时间相关，跨脉冲独立样本仍足够验证通道结构。
    block, _ = generate_trial(case, 123)
    samples = block.data[:, :, block.validity.all(axis=(0, 1))].reshape(6, -1)
    covariance = samples @ samples.conj().T / samples.shape[1]
    measured = covariance / np.sqrt(
        covariance.diagonal().real[:, None] * covariance.diagonal().real[None, :]
    )
    expected = 0.7 ** abs(np.arange(6)[:, None] - np.arange(6))
    np.testing.assert_allclose(measured, expected, atol=0.1)
    assert block.calibration["noise_channel_model"] == "specified_correlation_or_gain"
    cases = acceptance_cases()
    assert all(ValidationCase.from_config(c.describe()) == c for c in cases)
    assert len({c.case_id for c in cases}) == len(cases)
    assert {c.mode for c in cases} == {"pd", "fmcw"}
    assert any(c.snapshots < c.channels for c in cases)
    with pytest.raises(ValueError):
        replace(case, family="angle")


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_frontend_cfar_matrix_consumes_real_pd_fmcw_range_profiles(mode):
    """三种 CFAR 共享真实 PD/FMCW 距离像，H0/H1 分母和形状单独保留。"""
    common = dict(mode=mode, channels=1, pulses=16, snapshots=16, receiver_taps=(1.0,))
    h0 = ValidationCase(f"{mode}-matrix-h0", family="false_alarm", **common)
    h1 = ValidationCase(
        f"{mode}-matrix-h1",
        family="detection",
        targets=(PointTarget(1200, 8),),
        snr_db=15,
        **common,
    )
    calibration = calibrate_cfar_scales(h0, trials=16, target_pfa=0.2, seed=41)
    assert calibration["methods"]["Trimmed"]["stream"] == "cfar_calibration"
    processors = cfar_processors(
        h0,
        {name: value["threshold_scale"] for name, value in calibration["methods"].items()},
    )
    assert set(processors) == {"CA", "OS", "Trimmed"}
    report = run_frontend_cfar_case(
        h0,
        h1,
        calibration_trials=16,
        validation_trials=2,
        target_pfa=0.2,
        seed=41,
    )
    assert report["first"]["h0_range_profile_shape"] == list(generate_trial(h0, 5)[0].data.shape)
    assert set(report["summary"]) == {"CA", "OS", "Trimmed"}
    for summary in report["summary"].values():
        assert summary["h0_cut_false_alarm"]["trials"] == 2
        assert summary["h0_map_false_alarm_fraction"]["n_trials"] == 2
        assert summary["h1_all_detected"]["trials"] == 2


def test_frontend_cfar_sum_channels_and_recorded_replay_are_equal(tmp_path):
    """多通道功率积累使用同一处理器，并通过标准记录回放逐算法相等。"""
    common = dict(mode="pd", channels=4, pulses=16, snapshots=16, receiver_taps=(1.0,))
    h0 = ValidationCase("pd-sum-replay-h0", family="false_alarm", **common)
    h1 = ValidationCase(
        "pd-sum-replay-h1",
        family="detection",
        targets=(PointTarget(1200, 8),),
        snr_db=10,
        **common,
    )
    report = run_frontend_cfar_case(
        h0,
        h1,
        calibration_trials=16,
        validation_trials=2,
        target_pfa=0.2,
        seed=47,
        sum_channels=True,
        record_root=tmp_path / "recorded",
    )
    assert report["sum_channels"] is True
    assert set(report["replay"]["methods"]) == {"CA", "OS", "Trimmed"}
    assert all(
        report["replay"]["methods"][name]["h0_equal"] for name in report["replay"]["methods"]
    )
    assert all(
        report["replay"]["methods"][name]["h1_equal"] for name in report["replay"]["methods"]
    )
