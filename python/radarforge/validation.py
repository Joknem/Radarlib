"""完整前端的统计验收场景；算法只消费观测，真值只进入独立评估。

这里固定的是一组可复现的适用范围实验，不是算法的普遍性能保证。
每个 trial 是一次独立噪声采集；所有算法分支共享该次复数距离像。
"""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .advanced import CFARDetector, ChannelCalibration
from .arrays import UniformLinearArray
from .evaluation import (
    binomial_summary,
    calibrate_threshold,
    independent_mean_summary,
    indexed_seed,
    match_points,
    paired_trials,
    spectrum_peaks,
)
from .frontend import FrontendPipeline
from .frontend_stages import NoiseObservation, NoiseStage, ReceiverStage
from .models import PointTarget, Scene
from .noise import SNRNoise
from .pipeline import RadarProcessor
from .power import SPEED_OF_LIGHT_MPS
from .radar import FMCWRadar, PulsedLFMRadar
from .receiver import ReceiverChain
from .spatial import SampleCovariance, SnapshotSelector, SpatialAngleEstimator


@dataclass(frozen=True)
class ValidationCase:
    """固定试验条件；源数与匹配门限显式配置，不由真值动态选择。

    snr_db 是输入端固定参考功率 1 的 SNR，弱目标实际输入 SNR 更低。
    range_gate_m / angle_gate_deg 仅用于评估，不传给算法或选峰函数。
    """

    case_id: str
    family: str = "angle"
    mode: str = "pd"
    targets: tuple[PointTarget, ...] = ()
    snr_db: float = 0.0
    channels: int = 10
    pulses: int = 64
    snapshots: int = 64
    n_sources: int = 1
    spacing_wavelengths: float = 0.5
    noise_correlation: float = 0.0
    residual_gain_db: float = 0.0
    residual_phase_deg: float = 0.0
    receiver_taps: tuple[float, ...] = (1.0,)
    range_gate_m: float = 75.0
    angle_gate_deg: float = 2.0

    def __post_init__(self):
        """拒绝不属于本验收协议的参数，避免错误实验进入统计分母。"""
        if (
            not self.case_id
            or self.family not in {"detection", "angle", "false_alarm"}
            or self.mode not in {"pd", "fmcw"}
            or not 0 <= self.noise_correlation < 1
            or self.channels < (6 if self.family == "angle" else 1)
            or not 1 <= self.snapshots <= self.pulses
            or self.pulses < 16
            or not 1 <= self.n_sources < max(2, self.channels)
            or self.range_gate_m <= 0
            or self.angle_gate_deg <= 0
            or self.spacing_wavelengths <= 0
            or self.residual_gain_db < 0
            or self.residual_phase_deg < 0
            or (self.family == "false_alarm") != (len(self.targets) == 0)
        ):
            raise ValueError("统计场景参数或目标数量与任务不匹配")
        values = [
            self.snr_db,
            self.noise_correlation,
            self.spacing_wavelengths,
            self.residual_gain_db,
            self.residual_phase_deg,
            self.range_gate_m,
            self.angle_gate_deg,
            *self.receiver_taps,
        ]
        if not np.isfinite(values).all():
            raise ValueError("统计场景需要有限数值")

    def describe(self):
        """保存可重建的实验参数，复散射系数显式写成实部和虚部。"""
        value = asdict(self)
        value["targets"] = list(value["targets"])
        value["receiver_taps"] = list(value["receiver_taps"])
        for target in value["targets"]:
            z = target["complex_scattering"]
            target["complex_scattering"] = [z.real, z.imag]
        return value

    @classmethod
    def from_config(cls, value):
        """从报告中的普通 JSON 重建场景，不加载任意 Python 对象。"""
        parameters = dict(value)
        targets = []
        for saved in parameters.pop("targets", ()):
            target = dict(saved)
            target["complex_scattering"] = complex(*target["complex_scattering"])
            targets.append(PointTarget(**target))
        parameters["receiver_taps"] = tuple(parameters.get("receiver_taps", (1.0,)))
        return cls(**parameters, targets=tuple(targets))


@dataclass(frozen=True)
class SpatialNoiseStage(NoiseStage):
    """验收用 Toeplitz 通道噪声：C[i,j]=rho**abs(i-j)，时间样本仍独立。"""

    rho: float = 0.0

    def process(self, signal, state, context):
        """在线性接收之前相关化噪声，保持每通道边际功率不变。"""
        observed = super().process(signal, state, context)
        if self.rho == 0:
            return observed
        n = signal.data.shape[0]
        covariance = self.rho ** abs(np.arange(n)[:, None] - np.arange(n))
        part = observed.components
        noise = np.einsum("ij,jpn->ipn", np.linalg.cholesky(covariance), part.noise)
        block = observed.block.with_data(
            part.signal + noise,
            operation="validation_spatial_noise:1",
            statistics={**observed.block.statistics, "independent_channels": False},
            calibration={
                **observed.block.calibration,
                "noise_channel_model": "specified_correlation_or_gain",
            },
        )
        # 逐通道快时间协方差仍正确；不把它冒充跨通道联合协方差。
        return NoiseObservation(
            block, replace(part, noise=noise, received=block.data), observed.metadata
        )


def case_radar(case):
    """统一使用 10 GHz、2 MHz 带宽、8 MHz 复采样；体制使用实际前端。"""
    array = (
        None
        if case.channels == 1
        else UniformLinearArray(case.channels, SPEED_OF_LIGHT_MPS / 10e9 * case.spacing_wavelengths)
    )
    if case.mode == "pd":
        return PulsedLFMRadar(10e9, 2e6, 4e-6, 100e-6, case.pulses, 8e6, 128, rx_array=array)
    return FMCWRadar(10e9, 2e6, 16e-6, 100e-6, case.pulses, 8e6, rx_array=array)


def generate_trial(case, trial_seed):
    """经过发射、传播、噪声、混频、接收和距离处理，返回观测与独立真值。"""
    radar = case_radar(case)
    gains = None
    if case.residual_gain_db or case.residual_phase_deg:
        rng = np.random.default_rng(indexed_seed(trial_seed, case.case_id, 0, "mismatch"))
        gains = tuple(
            10 ** (rng.normal(0, case.residual_gain_db, case.channels) / 20)
            * np.exp(1j * np.deg2rad(rng.normal(0, case.residual_phase_deg, case.channels)))
        )
    frontend = (
        FrontendPipeline()
        .with_step("noise", SpatialNoiseStage(case.noise_correlation))
        .with_step(
            "receiver", ReceiverStage(ReceiverChain(taps=case.receiver_taps, channel_gains=gains))
        )
    )
    result = radar.acquire(
        Scene(case.targets),
        frontend=frontend,
        noise=SNRNoise(
            snr_db=case.snr_db, reference="fixed", reference_power=1, power_unit="normalized"
        ),
        noise_seed=trial_seed,
        retain_components=False,
    )
    block = result.range_profiles
    t = float(np.mean(block.pulse_times_s))
    expected = []
    for target in case.targets:
        velocity = target.radial_velocity_mps
        fd = 2 * 10e9 * velocity / SPEED_OF_LIGHT_MPS * (-1 if case.mode == "pd" else 1)
        # FMCW 正拍频中含 Doppler 项；不把已知耦合误差归到检测器头上。
        coupling = 10e9 * velocity / (2e6 / 16e-6) if case.mode == "fmcw" else 0
        expected.append([target.range_m + velocity * t + coupling, fd])
    reference = {
        "range_doppler": expected,
        "angles_deg": [target.azimuth_deg for target in case.targets],
        "range_gate_m": case.range_gate_m,
        "doppler_gate_hz": 1.25 / (case.pulses * 100e-6),
        "angle_gate_deg": case.angle_gate_deg,
        "residual_gains": None if gains is None else [[z.real, z.imag] for z in gains],
        "raw_shape": list(result.rx_baseband.shape),
        "range_shape": list(block.data.shape),
    }
    return block, reference


def case_processors(case, *, empirical_scale=None):
    """只用预先声明的实验配置构造算法，不读取单次试验真值。"""
    base = RadarProcessor.from_config(
        {
            "slow_window": "hann",
            "training_cells": (3, 6),
            "guard_cells": (2, 4),
            "group_detections": True,
            "max_detections": 1 if case.family == "angle" else 256,
            "scan_angles_deg": tuple(np.linspace(-75, 75, 601)),
        }
    )
    if case.family != "angle":
        pfa = 0.02 if case.family == "false_alarm" else 0.001
        processors = {
            method.upper(): base.with_step("detector", CFARDetector(method=method, pfa=pfa))
            for method in ("ca", "os")
        }
        if empirical_scale is not None:
            processors["CA-calibrated"] = base.with_step(
                "detector", CFARDetector(pfa=None, threshold_scale=empirical_scale)
            )
        return processors
    base = base.with_step(
        "snapshots", SnapshotSelector("range_pulses", pulse_indices=tuple(range(case.snapshots)))
    )
    if case.residual_gain_db or case.residual_phase_deg:
        # 故意使用名义单位校准，检验未知残差；算法绝不获取真实失配系数。
        base = base.with_step("calibration", ChannelCalibration((1.0,) * case.channels))
    processors = {}
    for name, method, smooth in (
        ("Bartlett", "bartlett", False),
        ("MVDR", "mvdr", False),
        ("MUSIC", "music", False),
        ("MUSIC-SS", "music", True),
        ("Root-SS", "root_music", True),
        ("ESPRIT-SS", "esprit", True),
    ):
        if case.spacing_wavelengths > 0.5 and method in {"root_music", "esprit"}:
            continue
        covariance = SampleCovariance(
            diagonal_loading=1e-3 if method == "mvdr" else 0,
            forward_backward=smooth,
            smoothing_elements=6 if smooth else None,
        )
        processors[name] = base.with_step("covariance", covariance).with_step(
            "angle", SpatialAngleEstimator(method, n_sources=case.n_sources)
        )
    return processors


def cfar_processors(case, threshold_scales, *, trim_fraction=0.25, sum_channels=False):
    """为完整 RangeProfileBlock 构造 CA/OS/Trimmed 的显式标定分支。

    ``threshold_scales`` 的键必须是 ``CA``、``OS`` 和 ``Trimmed``；三者都
    使用 ``pfa=None``，因此门限身份来自独立完整观测的标定，而不是把 CA
    的解析公式套到相关或裁剪均值背景上。该函数只适用于检测/虚警场景，
    不把测角流程误当成 CFAR 统计。
    """
    if case.family not in {"detection", "false_alarm"}:
        raise ValueError("cfar_processors 只接受 detection 或 false_alarm 场景")
    expected = {"CA", "OS", "Trimmed"}
    if set(threshold_scales) != expected:
        raise ValueError("threshold_scales 必须恰好包含 CA、OS 和 Trimmed")
    if not isinstance(sum_channels, bool):
        raise TypeError("sum_channels 必须为布尔值")
    base = case_processors(case)["CA"]
    processors = {}
    for name, method in (("CA", "ca"), ("OS", "os"), ("Trimmed", "trimmed")):
        processors[name] = base.with_step(
            "detector",
            CFARDetector(
                method=method,
                pfa=None,
                threshold_scale=float(threshold_scales[name]),
                trim_fraction=trim_fraction,
                sum_channels=sum_channels,
            ),
        )
    return processors


def calibrate_cfar_scales(
    case,
    *,
    trials=512,
    seed=20261027,
    target_pfa=0.02,
    trim_fraction=0.25,
    sum_channels=False,
):
    """从真实 PD/FMCW 距离像的独立 H0 采集标定三类 CFAR 门限倍率。

    每个 trial 都经过完整 ``generate_trial`` 前端，固定 CUT 的
    ``power/background`` 比才进入次序统计。返回值可以直接传给
    :func:`cfar_processors`；标定流不复用验证流。
    """
    if case.family != "false_alarm" or case.targets:
        raise ValueError("CFAR 门限标定必须使用无目标 false_alarm 场景")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 2:
        raise ValueError("trials 必须为至少 2 的整数")
    if not 0 < target_pfa < 1:
        raise ValueError("target_pfa 必须位于 (0,1)")
    processors = cfar_processors(
        case,
        {name: 1.0 for name in ("CA", "OS", "Trimmed")},
        trim_fraction=trim_fraction,
        sum_channels=sum_channels,
    )
    ratios = {name: [] for name in processors}
    first_shape = None
    for index in range(trials):
        trial_seed = indexed_seed(seed, case.case_id, index, "cfar_calibration")
        block, _ = generate_trial(case, trial_seed)
        if first_shape is None:
            first_shape = list(block.data.shape)
        for name, processor in processors.items():
            result = processor.process(block)
            cut = false_alarm_cell(result)
            ratio = result.detection_power[cut] / result.cfar.background_power[cut]
            if not np.isfinite(ratio) or ratio < 0:
                raise ValueError(f"{case.case_id}/{name} 产生非法 CUT/背景比")
            ratios[name].append(float(ratio))
    report = {
        name: {
            **calibrate_threshold(values, pfa=target_pfa),
            "stream": "cfar_calibration",
            "range_profile_shape": first_shape,
            "ratio_quantiles": {str(q): float(np.quantile(values, q)) for q in (0.5, 0.9, 0.98)},
        }
        for name, values in ratios.items()
    }
    return {
        "case": case.describe(),
        "seed": seed,
        "trials": trials,
        "target_pfa": target_pfa,
        "trim_fraction": trim_fraction,
        "sum_channels": sum_channels,
        "methods": report,
    }


def run_frontend_cfar_case(
    h0_case,
    h1_case,
    *,
    calibration_trials=512,
    validation_trials=512,
    seed=20261027,
    target_pfa=0.02,
    trim_fraction=0.25,
    sum_channels=False,
    record_root=None,
):
    """在真实 PD/FMCW 距离像上完成 H0/H1 的三分支成对验收。

    ``h0_case`` 必须是无目标场景；``h1_case`` 是同体制和采样配置的
    目标场景。H0 统计固定 CUT 与全图比例，H1 使用距离/Doppler 门内
    的完整目标匹配；两类结果保留不同分母，不能互相替代。
    """
    if h0_case.family != "false_alarm" or h1_case.family != "detection":
        raise ValueError("run_frontend_cfar_case 需要 H0 false_alarm 和 H1 detection")
    if (
        h0_case.mode != h1_case.mode
        or h0_case.channels != h1_case.channels
        or h0_case.pulses != h1_case.pulses
        or h0_case.receiver_taps != h1_case.receiver_taps
    ):
        raise ValueError("H0/H1 必须使用相同体制、通道数、脉冲数和接收滤波")
    calibration = calibrate_cfar_scales(
        h0_case,
        trials=calibration_trials,
        seed=seed,
        target_pfa=target_pfa,
        trim_fraction=trim_fraction,
        sum_channels=sum_channels,
    )
    scales = {name: value["threshold_scale"] for name, value in calibration["methods"].items()}
    processors = cfar_processors(
        h0_case, scales, trim_fraction=trim_fraction, sum_channels=sum_channels
    )
    h0_events = {name: [] for name in processors}
    h0_map = {name: [] for name in processors}
    h1_events = {name: [] for name in processors}
    h1_last_events = {name: [] for name in processors}
    first = {}
    replay = None
    if record_root is not None:
        from pathlib import Path

        record_root = Path(record_root)
        record_root.mkdir(parents=True, exist_ok=True)
    for index in range(validation_trials):
        h0_seed = indexed_seed(seed, h0_case.case_id, index, "cfar_validation_h0")
        h1_seed = indexed_seed(seed, h1_case.case_id, index, "cfar_validation_h1")
        h0_block, _ = generate_trial(h0_case, h0_seed)
        h1_block, h1_reference = generate_trial(h1_case, h1_seed)
        if index == 0:
            first = {
                "h0_range_profile_shape": list(h0_block.data.shape),
                "h1_range_profile_shape": list(h1_block.data.shape),
                "h1_reference": h1_reference,
            }
            if record_root is not None:
                from .io import save_recording

                save_recording(
                    record_root / "h0",
                    [h0_block],
                    block_pulses=int(h0_block.data.shape[1]),
                )
                save_recording(
                    record_root / "h1",
                    [h1_block],
                    block_pulses=int(h1_block.data.shape[1]),
                )
                replay = {"h0_path": str(record_root / "h0"), "h1_path": str(record_root / "h1")}
        for name, processor in processors.items():
            h0_result = processor.process(h0_block)
            h1_result = processor.process(h1_block)
            cut = false_alarm_cell(h0_result)
            valid = np.isfinite(h0_result.cfar.threshold_power)
            h0_events[name].append(bool(h0_result.cfar.detections[cut]))
            h0_map[name].append(float(h0_result.cfar.detections[valid].mean()))
            assessment = assess_detection(h1_result, h1_reference)
            h1_events[name].append(bool(assessment["metrics"]["all_detected"]))
            h1_last_events[name].append(bool(assessment["metrics"]["last_target_detected"]))
            if index == 0 and replay is not None:
                from .io import RecordedSource
                from .runtime import RadarRun

                replay_h0 = next(
                    RadarRun(
                        RecordedSource(replay["h0_path"]),
                        processor,
                        cpi_pulses=int(h0_block.data.shape[1]),
                    ).iter_results()
                )
                replay_h1 = next(
                    RadarRun(
                        RecordedSource(replay["h1_path"]),
                        processor,
                        cpi_pulses=int(h1_block.data.shape[1]),
                    ).iter_results()
                )
                np.testing.assert_array_equal(replay_h0.rdm.data, h0_result.rdm.data)
                np.testing.assert_array_equal(
                    replay_h0.cfar.threshold_power, h0_result.cfar.threshold_power
                )
                np.testing.assert_array_equal(replay_h1.rdm.data, h1_result.rdm.data)
                if (
                    replay_h0.detections != h0_result.detections
                    or replay_h1.detections != h1_result.detections
                ):
                    raise AssertionError(f"{name} 标准保存/回放点迹不一致")
                replay.setdefault("methods", {})[name] = {"h0_equal": True, "h1_equal": True}
    summary = {}
    for name in processors:
        summary[name] = {
            "h0_cut_false_alarm": binomial_summary(sum(h0_events[name]), validation_trials),
            "h0_map_false_alarm_fraction": independent_mean_summary(h0_map[name]),
            "h1_all_detected": binomial_summary(sum(h1_events[name]), validation_trials),
            "h1_last_target_detected": binomial_summary(
                sum(h1_last_events[name]), validation_trials
            ),
        }
    return {
        "schema_version": 1,
        "seed_algorithm": "radarforge-trial-seed-v1",
        "calibration": calibration,
        "validation_trials": validation_trials,
        "h0_stream": "cfar_validation_h0",
        "h1_stream": "cfar_validation_h1",
        "summary": summary,
        "first": first,
        "replay": replay,
        "sum_channels": sum_channels,
        "processors": {name: processor.describe() for name, processor in processors.items()},
    }


def assess_detection(result, reference):
    """固定距离/Doppler 门内全局一对一匹配；额外点不冒充纯背景虚警率。"""
    observed = [[d.range_m, d.doppler_hz] for d in result.detections]
    match = match_points(
        reference["range_doppler"],
        observed,
        [reference["range_gate_m"], reference["doppler_gate_hz"]],
    )
    n = len(reference["range_doppler"])
    return {
        "metrics": {
            "all_detected": not match["missed"],
            "last_target_detected": n - 1 not in match["missed"],
            "unassigned_points": len(match["unassigned"]),
            "range_rmse_m": None
            if not match["matches"]
            else float(np.sqrt(np.mean([m["error"][0] ** 2 for m in match["matches"]]))),
        },
        "details": {"matching": match, "observed": observed},
    }


def assess_angles(result, reference, *, max_peaks):
    """对全图最强检测处的盲选角峰评分；不在真值角附近搜索峰。

    range_pulses 的候选未关联速度，故只评同距离角度分辨，不宣称点迹关联。
    栅瓣场景单列歧义；即使恰好猜中真角，任务也不计为无歧义成功。
    """
    spectrum = result.angle_spectra[0] if result.angle_spectra else None
    peaks = [] if spectrum is None else spectrum_peaks(spectrum, max_peaks=max_peaks).tolist()
    expected_range = reference["range_doppler"][0][0]
    located = (
        bool(result.detections)
        and abs(result.detections[0].range_m - expected_range) <= reference["range_gate_m"]
    )
    match = match_points(
        np.array(reference["angles_deg"])[:, None],
        np.array(peaks)[:, None],
        [reference["angle_gate_deg"]],
    )
    ambiguous = any("栅瓣" in flag for flag in result.quality_flags)
    errors = [m["error"][0] for m in match["matches"]] if located else []
    return {
        "metrics": {
            "range_detected": located,
            "all_resolved": located
            and not match["missed"]
            and not match["unassigned"]
            and not ambiguous,
            "angle_rmse_deg": None if not errors else float(np.sqrt(np.mean(np.square(errors)))),
        },
        "details": {
            "angles_deg": peaks,
            "matching": match,
            "ambiguous": ambiguous,
            "quality_flags": list(result.quality_flags),
        },
    }


def false_alarm_cell(result):
    """固定零 Doppler、最接近 1200 m 的 CUT；选择与随机观测幅度无关。"""
    d = int(np.argmin(abs(result.rdm.doppler_axis_hz)))
    r = int(np.argmin(abs(result.rdm.range_axis_m - 1200)))
    if not np.isfinite(result.cfar.threshold_power[d, r]):
        raise ValueError("固定 CUT 不在完整有效训练区内")
    return d, r


def assess_false_alarm(result, reference):
    """一幅无目标图给一个 CUT 事件；全图虚警比例按独立试验汇总。"""
    cut = false_alarm_cell(result)
    valid = np.isfinite(result.cfar.threshold_power)
    return {
        "metrics": {
            "cut_false_alarm": bool(result.cfar.detections[cut]),
            "map_false_alarm_fraction": float(result.cfar.detections[valid].mean()),
        },
        "details": {
            "cut": list(cut),
            "valid_cells": int(valid.sum()),
            "threshold_model": result.cfar.background_model,
        },
    }


def run_case(case, *, trials, seed=20261026, calibration_trials=512, on_trial=None):
    """运行成对实验；H0 标定与验证使用不同具名随机流，不重用同一噪声。"""
    calibration = None
    if case.family == "false_alarm":
        base = case_processors(case)["CA"].with_step(
            "detector", CFARDetector(pfa=None, threshold_scale=1.0)
        )
        ratios = []
        for i in range(calibration_trials):
            block, _ = generate_trial(case, indexed_seed(seed, case.case_id, i, "calibration"))
            result = base.process(block)
            cut = false_alarm_cell(result)
            ratios.append(float(result.detection_power[cut] / result.cfar.background_power[cut]))
        calibration = {
            **calibrate_threshold(ratios, pfa=0.02),
            "ratios": ratios,
            "stream": "calibration",
            "cut_rule": "zero Doppler, nearest 1200 m",
        }
    processors = case_processors(
        case, empirical_scale=None if calibration is None else calibration["threshold_scale"]
    )
    if case.family == "angle":

        def assess(result, reference):
            return assess_angles(result, reference, max_peaks=case.n_sources)

        probability_keys, metric_keys = ("range_detected", "all_resolved"), ("angle_rmse_deg",)
    elif case.family == "detection":
        assess = assess_detection
        probability_keys = ("all_detected", "last_target_detected")
        metric_keys = ("unassigned_points", "range_rmse_m")
    else:
        assess = assess_false_alarm
        probability_keys, metric_keys = ("cut_false_alarm",), ("map_false_alarm_fraction",)
    report = paired_trials(
        lambda trial_seed: generate_trial(case, trial_seed),
        {name: processor.process for name, processor in processors.items()},
        assess,
        trials=trials,
        seed=seed,
        case_id=case.case_id,
        probability_keys=probability_keys,
        metric_keys=metric_keys,
        on_trial=on_trial,
        probability_failure="missing" if case.family == "false_alarm" else "zero",
    )
    report.update(
        case=case.describe(),
        processors={k: v.describe() for k, v in processors.items()},
        calibration=calibration,
        unsupported={"Root-SS": "间距超过半波长", "ESPRIT-SS": "间距超过半波长"}
        if case.spacing_wavelengths > 0.5
        else {},
        protocol={
            "version": 1,
            "fc_hz": 10e9,
            "bandwidth_hz": 2e6,
            "fs_hz": 8e6,
            "pri_s": 100e-6,
            "pd_width_s": 4e-6,
            "fmcw_duration_s": 16e-6,
            "snr_reference": "input fixed power=1 normalized; not post-DSP SNR",
            "independent_unit": "one full acquisition",
            "angle_selection": "strongest detection, blind full-spectrum peaks",
            "angle_velocity_association": False,
            "mismatch_calibration": "nominal unity; actual residual gains withheld",
        },
    )
    return report


def run_weak_target_control(case, primary, *, on_trial=None):
    """去掉第二目标、保留相同噪声，统计原弱目标门内的虚假候选。

    这是有强目标条件下的对照，不是纯背景 Pfa。只有原场景与对照都可处理的
    配对才进入差值统计；可揭示“命中弱目标门”其实来自强目标旁瓣的情况。
    """
    if case.family != "detection" or len(case.targets) != 2 or primary["case"] != case.describe():
        raise ValueError("弱目标对照要求匹配的双目标检测实验报告")
    seed = primary["seed"]
    _, full_reference = generate_trial(case, indexed_seed(seed, case.case_id, 0))
    control_case = replace(case, targets=case.targets[:1])

    def generate(trial_seed):
        block, reference = generate_trial(control_case, trial_seed)
        reference.update(probe=full_reference["range_doppler"][-1], probe_present=False)
        return block, reference

    def assess(result, reference):
        match = match_points(
            [reference["probe"]],
            [[d.range_m, d.doppler_hz] for d in result.detections],
            [reference["range_gate_m"], reference["doppler_gate_hz"]],
        )
        return {
            "metrics": {"probe_detection_without_weak": bool(match["matches"])},
            "details": {"probe": reference["probe"], "matching": match},
        }

    processors = case_processors(case)
    report = paired_trials(
        generate,
        {name: p.process for name, p in processors.items()},
        assess,
        trials=len(primary["records"]),
        seed=seed,
        case_id=case.case_id,
        probability_keys=("probe_detection_without_weak",),
        on_trial=on_trial,
    )
    contrasts = {}
    for name in processors:
        pairs = []
        for before, after in zip(primary["records"], report["records"], strict=True):
            if before["seed"] != after["seed"]:
                raise ValueError("原场景与去弱目标对照的噪声种子不一致")
            a, b = before["branches"][name], after["branches"][name]
            if a["status"] == b["status"] == "ok":
                pairs.append(
                    (
                        a["metrics"]["last_target_detected"],
                        b["metrics"]["probe_detection_without_weak"],
                    )
                )
        delta = np.array([a - b for a, b in pairs])
        contrasts[name] = {
            "n_pairs": len(pairs),
            "with_weak_only": int(np.sum(delta > 0)),
            "without_weak_only": int(np.sum(delta < 0)),
            "both": sum(a == b == 1 for a, b in pairs),
            "mean_difference": None if not len(delta) else float(delta.mean()),
        }
    report.update(
        control_case=control_case.describe(),
        primary_case_id=case.case_id,
        contrasts=contrasts,
        interpretation="strong-target conditional probe; not H0 Pfa",
    )
    return report


def acceptance_cases():
    """版本 1 场景矩阵：低 SNR、近邻强弱、相干、有限快拍、失配、相关与栅瓣。"""
    single = (PointTarget(1200, 8, azimuth_deg=20),)
    coherent = (
        PointTarget(1200, 8, azimuth_deg=-6),
        PointTarget(1200, 8, complex_scattering=1j, azimuth_deg=6),
    )
    cases = []
    for mode in ("pd", "fmcw"):
        for snr in (-35, -25, -15, -5):
            cases.append(
                ValidationCase(f"{mode}-detect-{snr}", "detection", mode, single, snr, channels=1)
            )
        cases.append(
            ValidationCase(
                f"{mode}-near-weak",
                "detection",
                mode,
                (PointTarget(1200, 8), PointTarget(1350, 8, complex_scattering=0.1)),
                5,
                channels=1,
            )
        )
        for taps, label in (((1.0,), "white"), ((0.25, 0.5, 0.25), "fir")):
            cases.append(
                ValidationCase(
                    f"{mode}-h0-{label}",
                    "false_alarm",
                    mode,
                    channels=1,
                    pulses=32,
                    snapshots=32,
                    receiver_taps=taps,
                )
            )
    for snr in (-25, -15, -5, 5):
        cases.append(ValidationCase(f"pd-angle-{snr}", targets=single, snr_db=snr))
    cases.extend(
        [
            ValidationCase("pd-coherent", targets=coherent, snr_db=5, n_sources=2),
            ValidationCase("fmcw-coherent", mode="fmcw", targets=coherent, snr_db=5, n_sources=2),
            ValidationCase(
                "pd-two-velocities",
                targets=(coherent[0], replace(coherent[1], radial_velocity_mps=-12)),
                snr_db=5,
                n_sources=2,
            ),
            ValidationCase(
                "pd-four-snapshots", targets=coherent, snr_db=5, snapshots=4, n_sources=2
            ),
            ValidationCase(
                "pd-weak-angle",
                targets=(
                    replace(coherent[0], azimuth_deg=-15),
                    replace(coherent[1], azimuth_deg=15, complex_scattering=0.1j),
                ),
                snr_db=5,
                n_sources=2,
            ),
            ValidationCase(
                "pd-mismatch", targets=single, snr_db=5, residual_gain_db=3, residual_phase_deg=20
            ),
            ValidationCase(
                "pd-spatial-noise", targets=coherent, snr_db=-10, n_sources=2, noise_correlation=0.7
            ),
            ValidationCase(
                "pd-grating",
                targets=(PointTarget(1200, 8, azimuth_deg=30),),
                snr_db=5,
                spacing_wavelengths=1.0,
            ),
        ]
    )
    return tuple(cases)
