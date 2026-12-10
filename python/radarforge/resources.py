"""全链工作数据预算：来源、CPI、DSP、空间处理、保存和插件状态的保守规划。

预算约束已声明的工作集，不是操作系统 RSS 硬限制。解释器、共享库、显示请求
及调用者自行保留的结果另计；报告同时保留估算版本与各项来源，便于实测校核。
"""

import math

import numpy as np


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须是至少 {minimum} 的整数")
    return value


def frontend_record_requirements(source):
    """内置续算节点的保守界；原始保存块驻留费用独立于交付粒度。"""
    from .continuous_receiver import ContinuousReceiverStage
    from .frontend import _resume_steps
    from .frontend_io import _manifest
    from .frontend_stages import MatchedFilterStage, MixingStage, RangeFFTStage, ReceiverStage
    from .frontend_stream import iter_frontend_records

    manifest = _manifest(source.path)
    records = iter_frontend_records(source.path, reference_decoders=source.reference_decoders)
    try:
        capture, _ = next(records)
    finally:
        records.close()
    stages = _resume_steps(capture, source.frontend)
    known = {MixingStage, ReceiverStage, ContinuousReceiverStage, MatchedFilterStage, RangeFFTStage}
    if any(type(stage) not in known for stage in stages.values()):
        raise ValueError("自定义前端续算需在来源提供 resource_requirements 契约")
    m, p, n = capture.block.data.shape
    p = manifest.get("max_pulses", p)
    fs = capture.block.fs_hz
    receiver = stages.get("receiver")
    if receiver is not None:
        fs /= receiver.chain.decimation
    # 不裁掉接收窗口与启动区，以输出尺寸上界规划，避免运行插件来猜形状。
    r = n + math.ceil(capture.transmission.duration_s * fs) - 1
    if capture.transmission.mode == "fmcw":
        r = (n + 1) // 2
    stored = manifest.get("max_record_bytes")
    if stored is None:
        stored = sum(path.stat().st_size for path in source.path.iterdir() if path.is_file())
    return dict(
        channels=m,
        range_bins=r,
        chunk_pulses=source.block_pulses or p,
        resident_bytes=stored * 16 + m * p * 16 * (64 * n + 32 * r),
        fixed_bytes=(n + r) * 16 * 8,
        per_pulse_bytes=m * r * 17 * 3 + 1024,
        adjustable=True,
        adapter="frontend_recorded",
        dtype_bytes=16,
    )


def source_requirements(source, cpi_pulses):
    """计算已知来源的尺寸与工作区；外部来源须显式提供同名资源契约。"""
    from .continuous_receiver import ContinuousReceiverStage
    from .frontend import FrontendPipeline
    from .frontend_data import _base, _mode
    from .frontend_stages import ReceiverStage, WaveformStage
    from .io import MemorySource, RecordedSource, SimulationSource, StreamingSimulationSource

    provider = getattr(source, "resource_requirements", None)
    if callable(provider):
        return dict(provider({"cpi_pulses": cpi_pulses}))

    if type(source) is MemorySource:
        if not source.blocks:
            raise ValueError("资源规划需要至少一个距离像块")
        m, _, r = np.max([b.data.shape for b in source.blocks], axis=0).tolist()
        resident = sum(
            b.data.nbytes + b.validity.nbytes + b.pulse_times_s.nbytes + b.range_axis_m.nbytes
            for b in source.blocks
        )
        return dict(
            channels=m,
            range_bins=r,
            chunk_pulses=source.block_pulses or max(b.data.shape[1] for b in source.blocks),
            resident_bytes=resident,
            fixed_bytes=0,
            per_pulse_bytes=m * r * 17 * 3,
            adjustable=True,
            adapter="memory",
            dtype_bytes=max(b.data.itemsize for b in source.blocks),
        )
    if type(source) is RecordedSource:
        source.describe()
        manifest = source._manifest
        if manifest["schema_version"] == 2:
            layout = manifest["layout"]
            m, p, r = layout["max_shape"]
            itemsize = layout["max_itemsize"]
            metadata_bytes = layout["max_metadata_bytes"] * 16
            # 定长定位表通过内存映射访问；保守计入其全部页，不冒充零内存。
            if "pulse_index" in manifest:
                metadata_bytes += manifest["block_count"] * 24 + 256
        else:
            # 旧格式清单已在内存，遍历 NPY 头，不提前复制整次采集。
            m = p = r = itemsize = metadata_bytes = 0
            for entry in manifest["blocks"]:
                data = np.load(
                    source._file(entry["arrays"]["data"]), mmap_mode="r", allow_pickle=False
                )
                m, p, r = (max(a, b) for a, b in zip((m, p, r), data.shape, strict=True))
                itemsize = max(itemsize, data.itemsize)
            metadata_bytes = (source.path / "manifest.json").stat().st_size * 16
        if min(m, p, r) < 1:
            raise ValueError("资源规划需要非空记录")
        return dict(
            channels=m,
            range_bins=r,
            chunk_pulses=source.block_pulses or p,
            resident_bytes=metadata_bytes,
            fixed_bytes=r * 8,
            per_pulse_bytes=m * r * 17 * 3,
            adjustable=True,
            adapter="recorded",
            dtype_bytes=itemsize,
        )
    if type(source) in {SimulationSource, StreamingSimulationSource}:
        source.frontend_preflight()
        base, mode = _base(source.radar), _mode(source.radar)
        front = source.options.get("frontend", FrontendPipeline())
        steps = front.resolved_steps(
            source.radar, **{k: v for k, v in source.options.items() if k != "frontend"}
        )
        known = {
            "radarforge.frontend_stages",
            "radarforge.continuous_receiver",
            "radarforge.correlated_noise",
        }
        if any(type(stage).__module__ not in known for stage in steps.values()):
            raise ValueError("自定义前端的资源形状未知；请在来源提供 resource_requirements 契约")
        wave, receiver = steps["waveform"], steps["receiver"]
        if not isinstance(wave, WaveformStage) or not isinstance(
            receiver, (ReceiverStage, ContinuousReceiverStage)
        ):
            raise ValueError("资源规划需要明确的波形采样和接收形状")
        fs = base.fs_adc_hz
        count = base.n_fast_samples if mode == "pd" else math.ceil(base.chirp_duration_s * fs)
        total = base.n_pulses if mode == "pd" else base.n_chirps
        duration = base.pulse_width_s if mode == "pd" else base.chirp_duration_s
        period = base.pri_s if mode == "pd" else base.chirp_period_s
        n = round(period * fs) if wave.sample_full_period else count
        m = 1 if source.radar.rx_array is None else len(source.radar.rx_array.positions_m)
        chain = receiver.chain
        d, length = chain.decimation, len(chain.taps)
        start = (
            round(base.fast_time_start_s * fs) if mode == "pd" and wave.sample_full_period else 0
        )
        first = (start + d - 1) // d * d
        after = (start + count - 1 - first) // d + 1
        template = math.ceil(duration * fs / d)
        startup = max(0, (length - 1 - first + d - 1) // d)
        r = after + template - 1 if mode == "pd" else (after - startup + 1) // 2
        if r < 1:
            raise ValueError("接收启动区后没有可用于资源规划的距离像")
        # 同时涵盖几何路径、实际 IQ、独立评估临时量与距离处理卷积工作区。
        per_pulse = m * 16 * (64 * n + 32 * r)
        fixed = m * length * 16 * 12 + (n + template) * 16 * 8
        colored = steps["noise"]
        if type(colored).__module__ == "radarforge.correlated_noise":
            history = len(colored.slow_taps) - 1
            fixed += m * history * n * 16 * 8
            if colored.joint_statistics:
                # 联合查询有独立的 64 MiB 工作区上限，短历史因子另按支持长度预留。
                fixed += 64 * 1024**2 + m * m * (length - 1) * (history * n + length) * 32
        if source.options.get("backend", "reference") != "reference":
            # EchoEngine.scene_echo 默认另持有 64 MiB 主机路径工作区。
            # GPU 显存仍需单独报告，不能用这项主机预算代替。
            fixed += 64 * 1024**2
        if type(source) is StreamingSimulationSource:
            chunk, adjustable, resident = min(total, source.capacity), True, 0
        else:
            chunk, adjustable = source.block_pulses or total, False
            resident = total * per_pulse
        return dict(
            channels=m,
            range_bins=r,
            chunk_pulses=chunk,
            resident_bytes=resident,
            fixed_bytes=fixed,
            per_pulse_bytes=per_pulse if adjustable else m * r * 17 * 3,
            adjustable=adjustable,
            adapter="streaming" if adjustable else "finite",
            dtype_bytes=16,
        )
    raise ValueError("此来源尚未提供 resource_requirements；不能宣称其符合工作数据预算")


def plan_resources(
    source, processor, cpi_pulses, budget_bytes, *, tracker=None, apply=False, checkpoint=False
):
    """在分配前规划整条链；只调整传输粒度，不改变 CPI、FFT 或模型参数。"""
    budget = _integer(budget_bytes, "memory_budget_bytes", 1)
    from .frontend_io import FrontendRecordedSource, _manifest
    from .io import RecordedSource

    if type(source) is FrontendRecordedSource:
        manifest = _manifest(source.path)
        stored = manifest.get("max_record_bytes")
        if stored is None:
            stored = sum(path.stat().st_size for path in source.path.iterdir() if path.is_file())
        if stored * 16 > budget:
            raise ValueError("一个前端保存块的读入工作区超过预算；需在采集时使用更小保存块")
    if (
        type(source) is RecordedSource
        and (source.path / "manifest.json").stat().st_size * 16 > budget
    ):
        raise ValueError("旧式内嵌记录清单超出工作数据预算；请转存为分块索引格式")
    info = source_requirements(source, cpi_pulses)
    for name in ("channels", "range_bins", "chunk_pulses", "dtype_bytes"):
        _integer(info[name], name, 1)
    for name in ("resident_bytes", "fixed_bytes", "per_pulse_bytes"):
        _integer(info[name], name)
    m, p, r = info["channels"], cpi_pulses, info["range_bins"]
    config = processor.config
    a, k = len(config.scan_angles_deg), config.max_detections
    from .directions import DirectionAngleEstimator

    angle_stage = processor.execution_steps()["angle"]
    if isinstance(angle_stage, DirectionAngleEstimator):
        a = len(angle_stage.azimuth_scan_deg) * len(angle_stage.elevation_scan_deg)
    volume = m * p * r
    terms = {
        "source_resident": info["resident_bytes"],
        "source_state": info["fixed_bytes"],
        "cpi_assembly": 4 * volume * 17,
        "dsp_and_products": 18 * volume * 16,
        "detection": p * r * 128,
        "spatial": 16 * (8 * m * m + 6 * m * p + 6 * m * a) + k * a * 64,
        "serialization": 2 * volume * 17,
        "metadata_and_io_reserve": 16 * 1024**2,
        "plugin_declarations": 0,
        "tracking": 0,
    }
    from .advanced import CFARDetector

    detector = processor.execution_steps().get("detector")
    if detector is None or isinstance(detector, CFARDetector):
        tv, tr = config.training_cells
        gv, gr = config.guard_cells
        hv, hr = tv + gv, tr + gr
        if getattr(detector, "training_axis", "both") == "range":
            tv = hv = gv = 0
        # 通常的平面临时量已计入 detection；补计一维全卷积伸出的边缘及窗口核。
        terms["cfar_window_extension"] = (
            8 * max(max(tv - 1, 0) * r, p * max(tr - 1, 0))
            + 8 * (2 * hv + 2 * hr + tv + tr + 2)
            + (2 * hv + 1) * (2 * hr + 1)
        )
    builtin = {
        "radarforge.advanced:ChannelCalibration",
        "radarforge.advanced:MeanRemoval",
        "radarforge.advanced:MTI",
        "radarforge.advanced:RangeMigrationCorrection",
        "radarforge.advanced:CFARDetector",
        "radarforge.candidates:CandidateSelector",
        "radarforge.adaptive_detection:AdaptiveEnergyDetector",
        "radarforge.spatial:SnapshotSelector",
        "radarforge.spatial:SampleCovariance",
        "radarforge.spatial:SpatialAngleEstimator",
        "radarforge.association:AngleDopplerAssociator",
        "radarforge.spatial_components:SpatialCellResolver",
        "radarforge.directions:DirectionAngleEstimator",
        "radarforge.directions:DirectionCellResolver",
        "radarforge.source_count:SourceCountEstimator",
        "radarforge.spatial_noise:RangeNoiseReference",
        "radarforge.spatial_history:HistorySnapshotSelector",
        "radarforge.history_motion:MotionAlignedHistorySelector",
    }
    declarations = {}
    checkpoint_state = 0
    for name, stage in processor.execution_steps().items():
        identity = f"{type(stage).__module__}:{type(stage).__qualname__}"
        if identity in builtin:
            if name == "candidates":
                terms["detection"] += 64 * p * r + 128 * k
                if stage.group_metric == "received_power":
                    # 逐通道的复数选择、float64 实虚部、模方与累加平面。
                    terms["detection"] += 96 * p * r + 8 * r
            if identity.endswith(":AdaptiveEnergyDetector"):
                n = len(stage.range_indices)
                # 当前参考集的样本、协方差/特征分解与功率产品；不缓存整个距离轴矩阵。
                terms["detection"] += 16 * (m * p * r + 3 * p * m * n + 6 * p * m * m)
                terms["detection"] += 48 * p * r
            if identity.endswith((":SpatialCellResolver", ":DirectionCellResolver")):
                # 每个父单元最多 M-1 个分量；保存格式逐点记录角度谱与空间诊断。
                terms["spatial"] += k * max(m - 2, 0) * (a * 64 + m * m * 256 + p * m * 64 + 4096)
                if stage.background is not None:
                    background = stage.background
                    n, columns = (
                        len(background.range_indices),
                        min(p, 2 * background.doppler_half_width + 1),
                    )
                    # 独立 RDM 参考、Cholesky 与逐点矩阵诊断；不借用测角参考预算。
                    terms["spatial"] += 16 * (8 * m * m + 4 * m * columns + 8 * n * m * m)
                    terms["spatial"] += k * max(m - 1, 1) * (512 * m * m + 256 * n + 128 * columns)
            if identity.endswith((":HistorySnapshotSelector", ":MotionAlignedHistorySelector")):
                n, h = len(stage.range_indices), stage.history_cpis
                # 观测、读取副本、协方差和 JSON 检查点临时列表一起预留。
                terms["spatial"] += 256 * m * p * n * h + 128 * k * p * h
                checkpoint_state += 64 * m * p * n * h
                if identity.endswith(":MotionAlignedHistorySelector"):
                    # 逐帧插值只展开一个 M×P×2L 支撑；结果逐检测保留诊断。
                    terms["spatial"] += 128 * m * p * stage.interpolation_half_width
                    terms["spatial"] += 128 * k * p * h
                    if stage.consistency is not None:
                        # 一致性窗口额外计算每个历史帧的 M×M 空间矩阵，
                        # 并保留逐帧形状、相位和功率诊断；不把它当作检测统计量。
                        terms["spatial"] += 32 * h * m * m + 256 * k * h
            if name in {"association", "source_count"}:
                terms["spatial"] += 16 * m * m * 8 + k * m * 128
            if name == "noise_reference":
                terms["spatial"] += (
                    16 * m * m * 8 + 32 * m * p + k * (m * m * 256 + r * 128 + p * 64)
                )
                if stage.screening is not None:
                    # 逐格矩阵、归一化形状及 medoid 临时量；诊断随点迹保留。
                    n = len(stage.range_indices)
                    terms["spatial"] += 16 * n * m * m * 8 + k * n * 512
            if name == "detector" and getattr(stage, "method", None) == "os":
                hv, hr = (
                    t + g for t, g in zip(config.training_cells, config.guard_cells, strict=True)
                )
                training = (2 * hv + 1) * (2 * hr + 1) - (2 * config.guard_cells[0] + 1) * (
                    2 * config.guard_cells[1] + 1
                )
                terms["detection"] += 16 * r * training
            if identity.endswith(":MTI"):
                terms["dsp_and_products"] += m * r * stage.order * 17
                checkpoint_state += m * r * stage.order * 64
            continue
        provider = getattr(stage, "resource_requirements", None)
        if provider is None:
            provider = getattr(getattr(stage, "fn", None), "resource_requirements", None)
        if not callable(provider):
            raise ValueError(f"步骤 {name} 缺少 resource_requirements，无法验证工作数据预算")
        declaration = dict(
            provider(
                {
                    "channels": m,
                    "cpi_pulses": p,
                    "range_bins": r,
                    "scan_angles": a,
                    "max_detections": k,
                }
            )
        )
        for field in ("working_bytes", "persistent_bytes"):
            terms["plugin_declarations"] += _integer(declaration[field], f"{name}.{field}")
        if declaration.get("preserves_shape") is not True:
            raise ValueError(f"步骤 {name} 需声明 preserves_shape 或提供专门的尺寸规划器")
        declarations[name] = declaration
    if tracker is not None:
        # 普通跟踪器只有一条状态路径；MHT 还必须为每条候选路径保留航迹状态。
        hypothesis_count = getattr(tracker, "max_hypotheses", 1)
        tracks = (tracker.max_misses + 1) * k * hypothesis_count
        terms["tracking"] = tracks * 2048 + tracks * k * 32
    if checkpoint:
        # 数组复制、base64、JSON 和摘要的瞬时副本也占内存；不能只预算稳态 IQ。
        terms["checkpoint_serialization"] = 4 * 1024**2 + 8 * (
            checkpoint_state
            + sum(
                terms[name]
                for name in (
                    "source_state",
                    "cpi_assembly",
                    "plugin_declarations",
                    "tracking",
                )
            )
        )
    fixed = sum(terms.values())
    unit = max(1, info["per_pulse_bytes"])
    capacity = (budget - fixed) // unit
    if capacity < 1:
        raise ValueError(
            f"工作数据预算不足：固定 CPI/状态约 {fixed:,} bytes，"
            f"至少还需一个传输脉冲 {unit:,} bytes；"
            "请增加预算或显式调整物理/处理配置"
        )
    requested = info["chunk_pulses"]
    if not info["adjustable"] and requested > capacity:
        raise ValueError("有限采集超过工作数据预算；请显式选择 streaming 或增加预算")
    chunk = min(requested, capacity, cpi_pulses) if info["adjustable"] else requested
    terms["source_working"] = chunk * unit
    plan = {
        "version": "working-set-v1",
        "budget_bytes": budget,
        "estimated_peak_working_bytes": sum(terms.values()),
        "terms_bytes": terms,
        "channels": m,
        "range_bins": r,
        "cpi_pulses": p,
        "spatial_snapshot_columns": p
        * getattr(processor.execution_steps()["snapshots"], "history_cpis", 1),
        "scan_angles": a,
        "source_chunk_pulses": chunk,
        "plugin_declarations": declarations,
        "scope": "工作数据保守估算；非操作系统 RSS 硬上限；调用者保留结果与界面请求另计",
    }
    if apply:
        if info["adapter"] == "streaming":
            source.capacity = chunk
        elif info["adjustable"]:
            source.block_pulses = chunk
    return plan


def check_block_resources(block, plan):
    """来源实际交付后检查声明尺寸，拒绝未纳入预算的通道/距离扩张。"""
    if plan is not None and (
        block.data.shape[0] > plan["channels"]
        or block.data.shape[2] > plan["range_bins"]
        or block.data.shape[1] > plan["source_chunk_pulses"]
    ):
        raise ValueError("来源实际数据超出资源计划声明；不能继续按原预算组装 CPI")


def check_stage_resources(name, value, result, plan):
    """核对插件已返回的尺寸；这是契约检查，不是插件内部分配的内存沙箱。"""
    if plan is None:
        return
    m, p = plan["channels"], plan["cpi_pulses"]
    invalid = False
    if name in {"calibration", "clutter", "motion"}:
        # 内置 MTI 可丢弃首次启动样本；它只缩小工作集。
        invalid = any(a > b for a, b in zip(result.data.shape, value.data.shape, strict=True))
        if name in plan["plugin_declarations"]:
            invalid |= result.data.shape != value.data.shape
    elif name == "snapshots":
        invalid = result.data.shape[0] > m or result.data.shape[1] > plan.get(
            "spatial_snapshot_columns", p
        )
    elif name in {"covariance", "noise_reference"}:
        invalid = result.matrix.shape[0] > m
    elif name == "angle":
        invalid = result.power.size > plan["scan_angles"]
    elif name == "association":
        invalid = len(result.candidate_angles_deg) > m
    elif name == "source_count":
        invalid = len(result.eigenvalues) > m
    if invalid:
        raise ValueError(f"步骤 {name} 实际输出超出资源计划的尺寸契约")
