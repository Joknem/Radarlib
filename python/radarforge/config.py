"""TOML/JSON 配置装配，命令行与浏览器共用，不在展示层实现雷达算法。"""

from __future__ import annotations

import copy
import importlib
import json
import tomllib
from pathlib import Path

import numpy as np

from .arrays import UniformLinearArray
from .io import (
    NumpyRangeProfileSource,
    RecordedSource,
    SimulationSource,
    StreamingSimulationSource,
)
from .models import PointTarget, Scene
from .noise import SNRNoise, ThermalNoise
from .pipeline import RadarProcessor
from .power import RadarEquation
from .radar import FMCWRadar, PulsedLFMRadar
from .runtime import RadarRun

CONFIG_VERSION = 1
_OBJECT_SECTIONS = {
    "source",
    "radar",
    "array",
    "noise",
    "link_budget",
    "simulation",
    "processor",
    "run",
    "plugins",
    "tracking",
    "geometry",
    "frontend",
    "threshold_calibration",
}

DEFAULT_CONFIG = {
    "config_version": CONFIG_VERSION,
    "source": {"kind": "simulation", "block_pulses": 11},
    "radar": {
        "mode": "pd",
        "fc_hz": 10e9,
        "bandwidth_hz": 2e6,
        "pulse_width_s": 8e-6,
        "pri_s": 100e-6,
        "n_pulses": 128,
        "fs_adc_hz": 8e6,
        "n_fast_samples": 160,
    },
    "array": {"n_elements": 8, "spacing_m": 299792458 / 10e9 / 2},
    "targets": [
        {"range_m": 300, "radial_velocity_mps": 8, "azimuth_deg": -25},
        {"range_m": 750, "radial_velocity_mps": -12, "azimuth_deg": 30},
    ],
    "noise": {
        "model": "snr",
        "snr_db": 5,
        "reference": "fixed",
        "reference_power": 1,
        "power_unit": "normalized",
    },
    "simulation": {"noise_seed": 2026, "retain_components": False},
    "processor": {"slow_window": "hann", "max_detections": 32, "group_detections": True},
    "run": {"cpi_pulses": 32},
}


def load_config(path):
    """读取 TOML 或保存的 JSON 配置；不执行配置内的 Python 表达式。"""
    path = Path(path)
    if path.suffix.lower() == ".toml":
        return tomllib.loads(path.read_text(encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_config(config):
    """校验配置结构并复制为 v1；旧无版本配置按 v1 解释，不导入用户插件。

    配置版本只描述配置语法，与包版本、数据容器和执行检查点分别演进。
    物理参数范围仍由对应模型检查；本函数不读取观测或创建输出目录。
    """
    from .frontend import _CONTRACTS
    from .pipeline import BACKEND_STAGE_NAMES

    if not isinstance(config, dict) or not all(isinstance(k, str) for k in config):
        raise ValueError("配置顶层必须是字符串键对象")
    version = config.get("config_version", CONFIG_VERSION)
    if type(version) is not int or version != CONFIG_VERSION:
        raise ValueError(f"不支持 config_version={version!r}；当前支持整数 1 或旧无版本配置")
    unknown = set(config) - _OBJECT_SECTIONS - {"targets", "config_version"}
    if unknown:
        raise ValueError(f"未知配置字段：{sorted(unknown)}")
    for name in _OBJECT_SECTIONS & config.keys():
        if not isinstance(config[name], dict) or not all(isinstance(k, str) for k in config[name]):
            raise ValueError(f"{name} 必须是字符串键配置对象")
    targets = config.get("targets", [])
    if not isinstance(targets, (list, tuple)) or not all(isinstance(t, dict) for t in targets):
        raise ValueError("targets 必须是目标配置对象的数组")
    for group, positions in (("plugins", BACKEND_STAGE_NAMES), ("frontend", _CONTRACTS)):
        for name, reference in config.get(group, {}).items():
            if name not in positions:
                raise ValueError(f"未知步骤 {group}.{name}")
            if isinstance(reference, dict):
                if not isinstance(reference.get("kind"), str) or not reference["kind"]:
                    raise ValueError(f"{group}.{name}.kind 必须声明内置节点类型")
            elif (
                not isinstance(reference, str)
                or reference.count(":") != 1
                or not all(reference.split(":"))
            ):
                raise ValueError(f"{group}.{name} 必须是内置配置对象或 module:symbol")
    result = copy.deepcopy(config)
    result["config_version"] = CONFIG_VERSION
    return result


def resolve_config_paths(config, base_dir=None):
    """固定配置中的文件路径，移动配置快照或重启工作台不会改变路径含义。"""
    result = normalize_config(config)
    base = Path(base_dir or Path.cwd()).resolve()
    for group, names in (
        ("source", ("path", "record_boundary")),
        ("run", ("output", "checkpoint_path", "resume_from", "checkpoint_directory")),
        ("threshold_calibration", ("path",)),
    ):
        values = result.get(group, {})
        if not isinstance(values, dict):
            raise ValueError(f"{group} 必须是配置对象")
        for name in names:
            if name in values:
                path = Path(values[name]).expanduser()
                values[name] = str((path if path.is_absolute() else base / path).resolve())
    tracking_calibration = result.get("tracking", {}).get("birth_ratio_calibration")
    if tracking_calibration is not None:
        if not isinstance(tracking_calibration, dict):
            raise ValueError("tracking.birth_ratio_calibration 必须是 path/sha256 对象")
        if "path" in tracking_calibration:
            path = Path(tracking_calibration["path"]).expanduser()
            tracking_calibration["path"] = str(
                (path if path.is_absolute() else base / path).resolve()
            )
    captures = result.get("source", {}).get("record_frontend", {})
    if not isinstance(captures, dict):
        raise ValueError("record_frontend 必须是边界名称到保存目录的对象")
    for name, value in captures.items():
        path = Path(value).expanduser()
        captures[name] = str((path if path.is_absolute() else base / path).resolve())
    return result


def build_run(config, *, base_dir=None, output=None, on_event=None):
    """把显式配置装配为相同运行入口；路径相对配置目录解释。"""
    config = resolve_config_paths(config, base_dir)
    base_dir = Path(base_dir or Path.cwd()).resolve()
    processor_config = dict(config.get("processor", {}))
    if "tracking" in config:
        processor_config.setdefault("group_detections", True)
    processor = RadarProcessor.from_config(processor_config)
    for name, reference in config.get("plugins", {}).items():
        if isinstance(reference, dict):
            from .advanced import (
                MTI,
                CFARDetector,
                ChannelCalibration,
                CovarianceAngleEstimator,
                MeanRemoval,
                RangeMigrationCorrection,
            )

            registry = {
                "cfar": CFARDetector,
                "calibration": ChannelCalibration,
                "angle": CovarianceAngleEstimator,
                "mean_removal": MeanRemoval,
                "mti": MTI,
                "range_migration": RangeMigrationCorrection,
            }
            from .adaptive_detection import AdaptiveEnergyDetector
            from .association import AngleDopplerAssociator
            from .candidates import CandidateSelector
            from .directions import DirectionAngleEstimator, DirectionCellResolver
            from .history_motion import MotionAlignedHistorySelector
            from .mimo import NonuniformTDMSnapshotSelector, TDMDemultiplexer
            from .processing import NonuniformDoppler
            from .source_count import SourceCountEstimator
            from .spatial import SampleCovariance, SnapshotSelector, SpatialAngleEstimator
            from .spatial_components import SpatialCellResolver
            from .spatial_history import HistorySnapshotSelector
            from .spatial_noise import RangeNoiseReference

            registry["tdm_demultiplex"] = TDMDemultiplexer
            registry.update(
                nonuniform_doppler=NonuniformDoppler,
                nonuniform_tdm_snapshots=NonuniformTDMSnapshotSelector,
                snapshots=SnapshotSelector,
                candidates=CandidateSelector,
                adaptive_energy=AdaptiveEnergyDetector,
                history_snapshots=HistorySnapshotSelector,
                motion_history_snapshots=MotionAlignedHistorySelector,
                covariance=SampleCovariance,
                spatial_angle=SpatialAngleEstimator,
                source_count=SourceCountEstimator,
                range_noise_reference=RangeNoiseReference,
                angle_doppler_association=AngleDopplerAssociator,
                spatial_components=SpatialCellResolver,
                direction_angle=DirectionAngleEstimator,
                direction_components=DirectionCellResolver,
            )
            options = dict(reference)
            kind = options.pop("kind")
            if kind not in registry:
                raise ValueError(f"未知内置插件 {kind}")
            if kind == "cfar" and options.get("pfa") == "empirical":
                # TOML 没有 null 字面量；用明确的字符串表达“门限来自独立
                # 标定”，避免把经验门限误传成字符串或悄悄使用默认 Pfa。
                options["pfa"] = None
            if kind == "calibration":
                options["corrections"] = tuple(
                    complex(*v) if isinstance(v, list) else complex(v)
                    for v in options["corrections"]
                )
            plugin = registry[kind](**options)
        else:
            module, symbol = reference.split(":", 1)
            plugin = getattr(importlib.import_module(module), symbol)
            plugin = plugin() if isinstance(plugin, type) else plugin
        processor = processor.with_step(name, plugin)
    if "threshold_calibration" in config:
        from .calibration import apply_component_calibration

        specification = config["threshold_calibration"]
        if set(specification) != {"path", "sha256"}:
            raise ValueError("threshold_calibration 必须声明标定报告 path 和 sha256")
        report = json.loads(Path(specification["path"]).read_text(encoding="utf-8"))
        if report.get("sha256") != specification["sha256"]:
            raise ValueError("标定报告与配置固定的 sha256 不符")
        processor = apply_component_calibration(processor, report)
    source_config = dict(config.get("source", {"kind": "simulation"}))
    kind = source_config.pop("kind")
    if kind == "recorded":
        path = Path(source_config.pop("path"))
        source = RecordedSource(path if path.is_absolute() else base_dir / path, **source_config)
    elif kind == "numpy_range_profile":
        path = Path(source_config.pop("path"))
        source = NumpyRangeProfileSource(
            path if path.is_absolute() else base_dir / path,
            **source_config,
        )
    elif kind == "frontend_recorded":
        from .frontend_io import FrontendRecordedSource

        source = FrontendRecordedSource(
            frontend=build_frontend(config.get("frontend", {})), **source_config
        )
        source.frontend_preflight()
    elif kind == "simulation":
        radar_config = dict(config["radar"])
        mode = radar_config.pop("mode")
        if "array" in config:
            radar_config["rx_array"] = UniformLinearArray(**config["array"])
        if mode not in {"pd", "fmcw"}:
            raise ValueError("radar.mode 必须为 pd 或 fmcw")
        # 实数物理参数固定为 float，浏览器 JSON 的整数化不应改变采集元数据。
        for name in radar_config.keys() - {"rx_array", "n_pulses", "n_chirps", "n_fast_samples"}:
            if isinstance(radar_config[name], bool) or not np.isscalar(radar_config[name]):
                raise ValueError(f"radar.{name} 必须为实数物理参数")
            radar_config[name] = float(radar_config[name])
        radar = (PulsedLFMRadar if mode == "pd" else FMCWRadar)(**radar_config)
        for name, value in radar_config.items():
            if name != "rx_array" and (not np.isscalar(value) or not np.isfinite(value)):
                raise ValueError(f"radar.{name} 必须为有限标量")
        count = radar.n_pulses if mode == "pd" else radar.n_chirps
        period = radar.pri_s if mode == "pd" else radar.chirp_period_s
        duration = radar.pulse_width_s if mode == "pd" else radar.chirp_duration_s
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 2
            or min(radar.fc_hz, radar.bandwidth_hz, radar.fs_adc_hz, duration) <= 0
            or period < duration
        ):
            raise ValueError("雷达频率/时长必须正，周期不小于发射时长，脉冲数至少为 2")
        if mode == "pd" and (
            isinstance(radar.n_fast_samples, bool)
            or not isinstance(radar.n_fast_samples, int)
            or radar.n_fast_samples < 1
        ):
            raise ValueError("n_fast_samples 必须是正整数")
        targets = []
        for target in config.get("targets", []):
            target = dict(target)
            if isinstance(target.get("complex_scattering"), dict):
                parts = target["complex_scattering"]
                target["complex_scattering"] = complex(parts["real"], parts["imag"])
            targets.append(target if "geometry" in config else PointTarget(**target))
        options = dict(config.get("simulation", {}))
        if "frontend" in config:
            options["frontend"] = build_frontend(config["frontend"])
        noise = dict(config.get("noise", {"model": "none"}))
        model = noise.pop("model")
        if model == "snr":
            options["noise"] = SNRNoise(**noise)
        elif model == "thermal":
            options["noise"] = ThermalNoise(**noise)
        elif model != "none" or noise:
            raise ValueError("noise.model 必须为 none、snr 或 thermal")
        if "link_budget" in config:
            options["link_budget"] = RadarEquation(**config["link_budget"])
        if model == "thermal" and "link_budget" not in options:
            raise ValueError("热噪声需要 link_budget 的物理功率标定")
        if "record_boundary" in source_config:
            path = Path(source_config["record_boundary"])
            source_config["record_boundary"] = path if path.is_absolute() else base_dir / path
        if "geometry" in config:
            radar, scene = _geometric_configuration(radar, targets, config["geometry"])
        else:
            scene = Scene(targets)
        source_type = (
            StreamingSimulationSource if source_config.pop("streaming", False) else SimulationSource
        )
        source = source_type(radar, scene, **source_config, **options)
        source.frontend_preflight()
    else:
        raise ValueError(
            "source.kind 必须为 simulation、recorded、numpy_range_profile 或 frontend_recorded"
        )
    run_config = dict(config["run"])
    configured_output = run_config.pop("output", None)
    for name in ("checkpoint_path", "resume_from", "checkpoint_directory"):
        if name in run_config:
            path = Path(run_config[name])
            run_config[name] = path if path.is_absolute() else base_dir / path
    if output is None and configured_output is not None:
        path = Path(configured_output)
        output = path if path.is_absolute() else base_dir / path
    tracker = None
    if "tracking" in config:
        from .tracking import MultiHypothesisPlanarTracker, PlanarTracker

        tracking_config = dict(config["tracking"])
        birth_ratio_calibration = tracking_config.pop("birth_ratio_calibration", None)
        tracking_kind = tracking_config.pop("kind", "planar")
        if tracking_kind in {"planar", "gnn"}:
            tracker = PlanarTracker(**tracking_config)
        elif tracking_kind in {"multi_hypothesis", "mht"}:
            tracker = MultiHypothesisPlanarTracker(**tracking_config)
        else:
            raise ValueError("tracking.kind 必须为 planar、gnn 或 multi_hypothesis")
        if birth_ratio_calibration is not None:
            from .calibration import apply_birth_ratio_calibration

            if set(birth_ratio_calibration) != {"path", "sha256"}:
                raise ValueError("tracking.birth_ratio_calibration 必须声明报告 path 和 sha256")
            report_path = Path(birth_ratio_calibration["path"])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("sha256") != birth_ratio_calibration["sha256"]:
                raise ValueError("tracking 新生门限报告与配置固定的 sha256 不符")
            tracker = apply_birth_ratio_calibration(tracker, report)
    return RadarRun(
        source,
        processor,
        output=output,
        on_event=on_event,
        tracker=tracker,
        configuration=config,
        **run_config,
    )


def validate_config(config, *, base_dir=None):
    """无落盘地检查配置与来源清单，实际数据完整性在读取时逐块验证。"""
    run = build_run(config, base_dir=base_dir)
    description = run.source.describe()
    # NPY 脉压后 IQ 已经是未来实测数据的通用入口。验证阶段也读取同一份
    # 预览，而不是等到第一 CPI 才发现相位、载频或阵元坐标缺失；预览只扫描
    # 只读 memmap，不改变来源状态，也不把受限能力伪装成完整能力。
    source_preview = (
        run.source.inspect() if isinstance(run.source, NumpyRangeProfileSource) else None
    )
    preflight = run.processor.preflight(cpi_pulses=run.cpi_pulses)
    return {
        "valid": True,
        "config_version": run.configuration["config_version"],
        "source": description,
        "source_preview": source_preview,
        "cpi_pulses": run.cpi_pulses,
        "processor": "RadarProcessor",
        "preflight": preflight,
        "resource_plan": run.resource_preflight(),
        "replay": run.replay_preflight(),
        "frontend_preflight": run.source.frontend_preflight()
        if callable(getattr(run.source, "frontend_preflight", None))
        else None,
        "notes": ["按保存边界执行剩余节点；距离像不重复脉压", "设备格式与现场标定待真实数据验证"],
    }


def build_frontend(specification):
    """配置装配前端内置节点或项目外 module:symbol；回放不重新执行前端。"""
    from .correlated_noise import CorrelatedNoiseStage
    from .frontend import (
        ContinuousReceiverStage,
        FrontendPipeline,
        MatchedFilterStage,
        MixingStage,
        NoiseStage,
        PropagationStage,
        RangeFFTStage,
        ReceiverStage,
        WaveformStage,
    )
    from .receiver import ReceiverChain

    registry = {
        "waveform": WaveformStage,
        "propagation": PropagationStage,
        "noise": NoiseStage,
        "correlated_noise": CorrelatedNoiseStage,
        "mixing": MixingStage,
        "matched_filter": MatchedFilterStage,
        "range_fft": RangeFFTStage,
    }
    pipeline = FrontendPipeline()
    for name, reference in specification.items():
        if isinstance(reference, dict):
            options = dict(reference)
            kind = options.pop("kind")
            for key in ("samples", "channel_gains", "taps", "slow_taps"):
                if key in options:
                    options[key] = tuple(
                        complex(*v) if isinstance(v, list) else complex(v) for v in options[key]
                    )
            if "channel_correlation" in options:
                options["channel_correlation"] = tuple(
                    tuple(complex(*v) if isinstance(v, list) else complex(v) for v in row)
                    for row in options["channel_correlation"]
                )
            if kind in {"receiver", "continuous_receiver"}:
                cls = ContinuousReceiverStage if kind == "continuous_receiver" else ReceiverStage
                plugin = cls(ReceiverChain(**options))
            elif kind in registry:
                plugin = registry[kind](**options)
            else:
                raise ValueError(f"未知前端插件 {kind}")
        else:
            module, symbol = reference.split(":", 1)
            plugin = getattr(importlib.import_module(module), symbol)
            plugin = plugin() if isinstance(plugin, type) else plugin
        pipeline = pipeline.with_step(name, plugin)
    return pipeline


def _geometric_configuration(radar, targets, specification):
    """将显式三维配置转换成相同 SimulationSource 可调用的完整前端。"""
    from .geometric_radar import GeometricRadar
    from .geometry import (
        ArrayGeometry,
        GeometricScene,
        LinearTrajectory,
        PointScatterer,
        RigidMotion,
        RigidScatterer,
    )
    from .receiver import ReceiverChain

    options = dict(specification)
    wave_motions = {}
    if "sea" in options or "wave_bodies" in options:
        from .sea_state import JonswapSea, VesselRAO, WaveDrivenMotion

        if "sea" not in options or not options.get("wave_bodies"):
            raise ValueError("海况运动配置需要 geometry.sea 和具名的 geometry.wave_bodies")
        sea = JonswapSea(**options.pop("sea"))
        for name, body in options.pop("wave_bodies").items():
            body = dict(body)
            rao = dict(body.pop("rao"))
            if "preset" in rao:
                response = VesselRAO.from_preset(**rao)
            else:
                rao["response"] = [
                    [complex(*v) if isinstance(v, list) else complex(v) for v in row]
                    for row in rao["response"]
                ]
                response = VesselRAO(**rao)
            wave_motions[name] = WaveDrivenMotion(sea, response, **body)

    platform_options = dict(options.pop("platform", {}))
    trajectory = LinearTrajectory(**platform_options.pop("trajectory", {"position_m": [0, 0, 0]}))
    platform = RigidMotion(trajectory, **platform_options)
    positions = options.pop(
        "rx_positions_m", radar.rx_array.positions_m if radar.rx_array is not None else [[0, 0, 0]]
    )
    array = ArrayGeometry(np.asarray(positions), **options.pop("pattern", {}))
    receiver_options = dict(options.pop("receiver", {}))
    for field in ("taps", "channel_gains"):
        if field in receiver_options:
            receiver_options[field] = tuple(
                complex(*v) if isinstance(v, list) else complex(v) for v in receiver_options[field]
            )
    if "noise_correlation" in options:
        options["noise_correlation"] = tuple(
            tuple(complex(*v) if isinstance(v, list) else complex(v) for v in row)
            for row in options["noise_correlation"]
        )
    if "cycle_tx_indices" in options:
        options["cycle_tx_indices"] = tuple(int(value) for value in options["cycle_tx_indices"])
    if "event_tx_indices" in options:
        options["event_tx_indices"] = tuple(int(value) for value in options["event_tx_indices"])
    if "event_times_s" in options:
        options["event_times_s"] = tuple(float(value) for value in options["event_times_s"])
    frontend = GeometricRadar(
        radar, array, platform=platform, receiver=ReceiverChain(**receiver_options), **options
    )
    scatterers = []
    for target in targets:
        target = dict(target)
        if "wave_body" in target:
            name = target.pop("wave_body")
            if name not in wave_motions:
                raise ValueError(f"目标引用了未知的海况运动体 {name!r}")
            scatterers.append(RigidScatterer(wave_motions[name], **target))
            continue
        trajectory = LinearTrajectory(**target.pop("trajectory"))
        if "body" in target:
            motion = RigidMotion(trajectory, **target.pop("body"))
            scatterers.append(RigidScatterer(motion, **target))
        else:
            scatterers.append(PointScatterer(trajectory, **target))
    return frontend, GeometricScene(tuple(scatterers))
