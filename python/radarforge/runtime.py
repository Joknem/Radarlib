"""来源无关的运行会话：CPI 组装、独立状态、边界控制与结果落盘。"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .data import RangeProfileBlock, plain
from .io import EndOfStream, RecordedSource, _json_write, block_metadata, save_recording
from .pipeline import RadarProcessor
from .result_index import ResultPaths


@dataclass(frozen=True, slots=True)
class RunResult:
    """运行摘要与结果位置，不把所有 CPI 数组长期保存在内存。"""

    status: str
    cpi_count: int
    dropped_tail_pulses: int
    elapsed_s: float
    result_paths: ResultPaths
    schema_version: int = 2
    resource_plan: dict | None = None
    metrics: dict = field(default_factory=dict)


def _identity(block):
    meta = block_metadata(block)
    meta.pop("provenance")
    return json.dumps(meta, sort_keys=True, ensure_ascii=False), block.data.dtype.str


def _joined_provenance(blocks):
    """合并覆盖整个 CPI 的来源证据，不能只用首块摘要代表后面的观测。"""
    provenance = dict(blocks[0].provenance)
    for key in ("frontend_records", "frontend_pulse_records"):
        if key not in provenance:
            continue
        common = set(provenance[key]).intersection(
            *(set(b.provenance.get(key, {})) for b in blocks[1:])
        )
        provenance[key] = {
            name: [h for b in blocks for h in b.provenance[key][name]]
            if key == "frontend_pulse_records"
            else blocks[0].provenance[key][name]
            for name in common
            if key == "frontend_pulse_records"
            or all(b.provenance[key][name] == blocks[0].provenance[key][name] for b in blocks)
        }
    return provenance


class CPIAssembler:
    """按实际脉冲组装 CPI，并显式持有尚未消费的输入余量。

    来源可能一次交付多个 CPI。检查点因此保存「已读取位置」与余量，
    而不是把最后处理的 CPI 位置误当成下一次采集位置。
    """

    def __init__(self, source, n_pulses, events=None, resource_plan=None):
        self.source, self.n_pulses = source, n_pulses
        self.events, self.resource_plan = events, resource_plan
        self.pending, self.count, self.read_pulses = [], 0, 0
        self.identity = self.ranges = self.previous_time = None
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise StopIteration
        while self.count < self.n_pulses:
            block = self.source.read()
            if isinstance(block, EndOfStream):
                if self.count and self.events is not None:
                    self.events({"type": "tail_dropped", "pulses": self.count})
                self.close()
                raise StopIteration
            if not isinstance(block, RangeProfileBlock):
                raise TypeError("Source.read 必须返回 RangeProfileBlock 或 EndOfStream")
            from .resources import check_block_resources

            check_block_resources(block, self.resource_plan)
            current = _identity(block)
            if self.identity is not None and (
                current != self.identity or not np.array_equal(self.ranges, block.range_axis_m)
            ):
                raise ValueError("采集元数据或距离网格在运行中改变；请开始新的相干会话")
            if self.previous_time is not None and block.pulse_times_s[0] <= self.previous_time:
                raise ValueError("跨块脉冲时间必须严格递增，不能重复或倒退")
            self.previous_time = float(block.pulse_times_s[-1])
            self.identity, self.ranges = current, block.range_axis_m
            self.pending.append(block)
            self.count += block.data.shape[1]
            self.read_pulses += block.data.shape[1]
        selected, remaining = [], self.n_pulses
        while remaining:
            head = self.pending.pop(0)
            size = min(remaining, head.data.shape[1])
            selected.append(head.slice_pulses(0, size))
            if size < head.data.shape[1]:
                self.pending.insert(0, head.slice_pulses(size, head.data.shape[1]))
            remaining -= size
        self.count -= self.n_pulses
        return replace(
            selected[0],
            data=np.concatenate([b.data for b in selected], axis=1),
            validity=np.concatenate([b.validity for b in selected], axis=1),
            pulse_times_s=np.concatenate([b.pulse_times_s for b in selected]),
            provenance=_joined_provenance(selected),
        )

    def snapshot(self):
        """保存实际余量和连续性校验状态，数据不依赖来源的原块大小。"""
        from .checkpoint import pack_block

        if self.closed:
            raise RuntimeError("CPI 组装器已经关闭")
        return {
            "pending": [pack_block(b) for b in self.pending],
            "read_pulses": self.read_pulses,
            "identity": self.identity,
            "ranges": self.ranges,
            "previous_time": self.previous_time,
        }

    def restore(self, saved, completed_cpis):
        """验证计数、坐标和时间后装入余量，恢复期间不读取来源。"""
        from .checkpoint import unpack_block

        pending = [unpack_block(b) for b in saved["pending"]]
        count = sum(b.data.shape[1] for b in pending)
        read = saved["read_pulses"]
        if type(read) is not int or read != completed_cpis * self.n_pulses + count:
            raise ValueError("CPI 检查点的已读取位置、余量与完成数量不一致")
        previous = None
        for block in pending:
            if _identity(block) != saved["identity"] or not np.array_equal(
                block.range_axis_m, saved["ranges"]
            ):
                raise ValueError("CPI 检查点余量的元数据或距离轴不一致")
            if previous is not None and block.pulse_times_s[0] <= previous:
                raise ValueError("CPI 检查点余量的时间不连续")
            previous = float(block.pulse_times_s[-1])
        if previous is not None and previous != saved["previous_time"]:
            raise ValueError("CPI 检查点余量与最后输入时间不一致")
        if self.resource_plan is not None:
            amount = sum(
                b.data.nbytes + b.validity.nbytes + b.pulse_times_s.nbytes + b.range_axis_m.nbytes
                for b in pending
            )
            reserve = self.resource_plan["terms_bytes"]["cpi_assembly"]
            if amount > reserve:
                raise ValueError(
                    "检查点 CPI 余量超过当前组装工作区预算；请提高预算或减小首次采集块"
                )
        self.pending, self.count, self.read_pulses = pending, count, read
        self.identity, self.ranges = saved["identity"], saved["ranges"]
        self.previous_time = saved["previous_time"]

    def close(self):
        """只释放组装余量；来源生命周期由运行器管理。"""
        self.pending.clear()
        self.closed = True


def assemble_cpis(source, n_pulses, events=None, resource_plan=None):
    """按脉冲数拼 CPI；保持既有迭代入口并支持显式状态恢复。"""
    return CPIAssembler(source, n_pulses, events, resource_plan)


def _angle_record(spectrum):
    """保存一维/二维角度协议，二维候选始终成对且有明确的轴顺序。"""
    from .results import AngleMapResult

    if spectrum is None:
        return None
    record = {
        "power": spectrum.power.tolist(),
        "n_snapshots": spectrum.n_snapshots,
        "phase_convention": spectrum.phase_convention,
        "method": spectrum.method,
        "statistic": spectrum.statistic,
        "snapshot_scope": spectrum.snapshot_scope,
        "spatial_metadata": spectrum.spatial_metadata,
    }
    if isinstance(spectrum, AngleMapResult):
        record.update(
            dimensions=2,
            axis_order=["elevation", "azimuth"],
            azimuth_scan_deg=spectrum.azimuth_scan_deg.tolist(),
            elevation_scan_deg=spectrum.elevation_scan_deg.tolist(),
            estimated_directions_deg=spectrum.estimated_directions_deg.tolist(),
        )
    else:
        record.update(
            scan_angles_deg=spectrum.scan_angles_deg.tolist(),
            estimated_angles_deg=None
            if spectrum.estimated_angles_deg is None
            else np.asarray(spectrum.estimated_angles_deg).tolist(),
        )
    return record


def save_processing_result(path, result):
    """保存一个 CPI 的观测检查点、数值产品和可读检测记录。"""
    from .results import AngleMapResult

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    save_recording(path / "input", [result.input_block or result.range_profiles])
    save_recording(path / "processed_input", [result.range_profiles])
    arrays = {
        "rdm": result.rdm.data,
        "range_axis_m": result.rdm.range_axis_m,
        "doppler_axis_hz": result.rdm.doppler_axis_hz,
        "detection_power": result.detection_power,
        "detections": result.cfar.detections,
        "threshold_power": result.cfar.threshold_power,
    }
    if result.rdm.velocity_axis_mps is not None:
        arrays["velocity_axis_mps"] = result.rdm.velocity_axis_mps
    if result.cfar.background_power is not None:
        arrays["background_power"] = result.cfar.background_power
    for name, array in arrays.items():
        with (path / f"{name}.npy").open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
    _json_write(
        path / "result.json",
        {
            "schema_version": 2
            if any(isinstance(a, AngleMapResult) for a in result.angle_spectra)
            else 1,
            "detections": [asdict(d) for d in result.detections],
            "quality_flags": list(result.quality_flags),
            "tracks": [asdict(track) for track in result.tracks],
            "history": list(result.history),
            "doppler_implementation": plain(result.doppler_implementation),
            "background_model": result.cfar.background_model,
            "detector_metadata": None
            if result.cfar.metadata is None
            else plain(result.cfar.metadata),
            "candidate_selection": None
            if result.candidate_selection is None
            else result.candidate_selection.describe(),
            "detection_channels": list(result.detection_channels),
            "arrays": list(arrays),
            "angle_spectra": [_angle_record(a) for a in result.angle_spectra],
        },
    )
    return str(path.resolve())


def load_result_input(path, *, processed=False):
    """载入保存的 CPI 观测，可用新的处理器继续或比较算法。"""
    source = RecordedSource(Path(path) / ("processed_input" if processed else "input"))
    source.open()
    try:
        return source.read()
    finally:
        source.close()


class RadarRun:
    """一个来源、一套处理配置和独占状态的运行会话。

    pause/stop 在 CPI 边界生效；step 允许暂停状态执行一个 CPI。
    队列控制与算法分离，浏览器刷新频率不改变处理结果。
    """

    def __init__(
        self,
        source,
        processor=None,
        *,
        cpi_pulses: int,
        output=None,
        on_event=None,
        start_paused=False,
        tracker=None,
        checkpoint_path=None,
        resume_from=None,
        configuration=None,
        memory_budget_bytes=None,
        start_cpi=0,
        stop_cpi=None,
        checkpoint_directory=None,
        checkpoint_interval_cpis=16,
    ):
        """CPI 脉冲数必须显式提供，输出目录不可覆盖已有实验。"""
        if isinstance(cpi_pulses, bool) or not isinstance(cpi_pulses, int) or cpi_pulses < 2:
            raise ValueError("cpi_pulses 必须是至少为 2 的整数")
        if type(start_cpi) is not int or start_cpi < 0:
            raise ValueError("start_cpi 必须为非负整数")
        if stop_cpi is not None and (type(stop_cpi) is not int or stop_cpi <= start_cpi):
            raise ValueError("stop_cpi 必须大于 start_cpi，区间为左闭右开")
        if type(checkpoint_interval_cpis) is not int or checkpoint_interval_cpis < 1:
            raise ValueError("checkpoint_interval_cpis 必须为正整数")
        self.start_cpi, self.stop_cpi = start_cpi, stop_cpi
        self.checkpoint_directory = (
            None if checkpoint_directory is None else Path(checkpoint_directory)
        )
        self.checkpoint_interval_cpis = checkpoint_interval_cpis
        self.replay_cache = None
        self.source, self.processor = source, processor or RadarProcessor()
        self.cpi_pulses, self.output, self.on_event = (
            cpi_pulses,
            None if output is None else Path(output),
            on_event,
        )
        self.tracker = None if tracker is None else tracker.fresh()
        self.configuration = configuration
        self.memory_budget_bytes = memory_budget_bytes
        self.resource_plan = None
        self.metrics = {
            name: 0.0
            for name in (
                "source_open_s",
                "read_s",
                "hash_s",
                "processing_s",
                "save_s",
                "checkpoint_s",
                "checkpoint_snapshot_s",
                "checkpoint_hash_s",
                "checkpoint_write_s",
                "restore_load_s",
                "restore_hash_s",
                "restore_decode_s",
                "restore_plugins_s",
                "restore_prefix_s",
                "restore_direct_s",
            )
        }
        self.metrics.update(input_bytes_total=0, max_cpi_input_bytes=0)
        self.metrics.update(warmup_cpis=0, restored_cpis=0, emitted_cpis=0, replay_cache_hit=False)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.resume_from = None if resume_from is None else Path(resume_from)
        self.status = "created"
        self.cpi_count = self.dropped_tail_pulses = 0
        self._saved_start, self._saved_count = 0, 0
        self._condition = threading.Condition()
        self._paused, self._stopped, self._steps = start_paused, False, 0

    def resource_preflight(self, *, apply=False):
        """按声明工作集检查预算；传输块可缩小，CPI 与物理参数保持配置值。"""
        if self.memory_budget_bytes is None:
            return None
        from .resources import plan_resources

        return plan_resources(
            self.source,
            self.processor,
            self.cpi_pulses,
            self.memory_budget_bytes,
            tracker=self.tracker,
            apply=apply,
            checkpoint=self.checkpoint_path is not None
            or self.resume_from is not None
            or self.checkpoint_directory is not None,
        )

    def replay_preflight(self):
        """定位范围在原采集的固定 CPI 网格上解释；缓存仅对显式观测身份启用。"""
        info = self.source.describe()
        total = info.get("pulses")
        if self.start_cpi and total is not None and self.start_cpi >= total // self.cpi_pulses:
            raise ValueError("start_cpi 没有对应的完整 CPI")
        if (
            self.stop_cpi is not None
            and total is not None
            and self.stop_cpi > total // self.cpi_pulses
        ):
            raise ValueError("stop_cpi 超过来源的完整 CPI 数量")
        if self.checkpoint_directory is not None:
            from .replay import ReplayCheckpointCache

            self.replay_cache = ReplayCheckpointCache(
                self.checkpoint_directory,
                self.source,
                self.processor,
                self.cpi_pulses,
                self.tracker,
            )
        return {
            "start_cpi": self.start_cpi,
            "stop_cpi": self.stop_cpi,
            "state_policy": "restore_then_warmup",
            "cache_namespace": None if self.replay_cache is None else str(self.replay_cache.path),
        }

    def _event(self, event):
        if event["type"] == "tail_dropped":
            self.dropped_tail_pulses += event["pulses"]
        if self.on_event is not None:
            self.on_event(event)

    def pause(self):
        """请求在下一个 CPI 边界暂停。"""
        with self._condition:
            self._paused = True

    def resume(self):
        """继续相同会话，保留插件状态。"""
        with self._condition:
            self._paused = False
            self._condition.notify_all()

    def step(self):
        """执行一个 CPI 后保持暂停。"""
        with self._condition:
            self._paused = True
            self._steps += 1
            self._condition.notify_all()

    def stop(self):
        """请求安全停止，并唤醒等待中的运行线程。"""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()

    def _boundary(self):
        with self._condition:
            while self._paused and not self._steps and not self._stopped:
                self.status = "paused"
                self._condition.wait()
            if self._stopped:
                return False
            self._steps = max(0, self._steps - 1)
            self.status = "running"
            return True

    def iter_results(self):
        """逐 CPI 返回并按配置落盘；关闭迭代器也会释放来源和插件。"""
        if self.status != "created":
            raise RuntimeError("RadarRun 为一次性会话；重新运行请创建新实例")
        self.status = "starting"
        session, iterator = None, None
        created_output = False
        started = time.perf_counter()
        prefix = hashlib.sha256()
        restored = None
        chain = hashlib.sha256(b"radarforge-cpi-chain-v1").hexdigest()
        direct = False
        try:
            mark = time.perf_counter()
            replay_description = self.replay_preflight()
            resume_path = self.resume_from
            if resume_path is None and self.replay_cache is not None:
                resume_path = self.replay_cache.nearest(self.start_cpi)
                self.metrics["replay_cache_hit"] = resume_path is not None
            self.resource_plan = self.resource_preflight(apply=True)
            self.metrics["planning_s"] = time.perf_counter() - mark
            if self.output is not None:
                self.output.mkdir(parents=True, exist_ok=False)
                created_output = True
                _json_write(
                    self.output / "run.json",
                    {
                        "status": "starting",
                        "source": self.source.describe(),
                        "tracking": None if self.tracker is None else self.tracker.parameters(),
                        "processor": asdict(self.processor.config),
                        "cpi_pulses": self.cpi_pulses,
                        "plugins": {k: v.describe() for k, v in self.processor.steps.items()},
                        "resource_plan": self.resource_plan,
                        "replay": replay_description,
                    },
                )
                if self.configuration is not None:
                    _json_write(self.output / "config_snapshot.json", self.configuration)
            session = self.processor.session(resource_plan=self.resource_plan)
            if (
                self.checkpoint_path is not None
                or resume_path is not None
                or self.replay_cache is not None
            ):
                session.snapshot()  # 开始前验证插件恢复能力。
                info = self.source.describe()
                direct = info.get("direct_checkpoint", False)
                if direct and not all(
                    callable(getattr(self.source, name, None)) for name in ("snapshot", "restore")
                ):
                    raise ValueError("来源声明直接恢复但缺少 snapshot/restore")
                if not direct and not info.get("restartable", False):
                    raise ValueError("来源不能确定性重开；有状态前端须声明 replay_safe 后才能恢复")
            if resume_path is not None:
                mark = time.perf_counter()
                # JSON/二进制解码有短时副本，先按文件大小保守拒绝超预算恢复。
                if (
                    self.resource_plan is not None
                    and resume_path.stat().st_size * 8
                    > self.resource_plan["terms_bytes"]["checkpoint_serialization"]
                ):
                    raise ValueError("检查点解码工作区超过当前内存预算")
                restored = json.loads(resume_path.read_text(encoding="utf-8"))
                self.metrics["restore_load_s"] = time.perf_counter() - mark
                if (
                    type(restored["schema_version"]) is not int
                    or restored["schema_version"] not in {1, 2}
                    or type(restored["cpi_pulses"]) is not int
                    or restored["cpi_pulses"] != self.cpi_pulses
                    or type(restored["completed_cpis"]) is not int
                    or restored["completed_cpis"] < 1
                ):
                    raise ValueError("检查点 schema 或 CPI 长度不匹配")
                if self.start_cpi and restored["completed_cpis"] > self.start_cpi:
                    raise ValueError("检查点位于请求起点之后，不能反向恢复到更早 CPI")
                if self.stop_cpi is not None and restored["completed_cpis"] >= self.stop_cpi:
                    raise ValueError("检查点已越过请求回放区间")
                self.metrics["restored_cpis"] = restored["completed_cpis"]
                if restored["schema_version"] == 2:
                    from .checkpoint import decode_state
                    from .frontend_stream import _hash_value

                    expected = restored.pop("checkpoint_sha256")
                    mark = time.perf_counter()
                    if _hash_value(restored) != expected:
                        raise ValueError("检查点整体摘要不一致")
                    self.metrics["restore_hash_s"] = time.perf_counter() - mark
                    from .recovery import check_recovery_ready

                    check_recovery_ready(restored)
                    if not direct:
                        raise ValueError("该来源不支持检查点要求的直接恢复")
                    mark = time.perf_counter()
                    restored["acquisition"] = decode_state(restored["acquisition"])
                    self.metrics["restore_decode_s"] = time.perf_counter() - mark
                    chain = restored["input_chain_sha256"]
                    if (
                        not isinstance(chain, str)
                        or len(chain) != 64
                        or any(c not in "0123456789abcdef" for c in chain)
                    ):
                        raise ValueError("检查点观测链摘要无效")
                mark = time.perf_counter()
                session.restore(restored["processor"])
                if (restored["tracker"] is None) != (self.tracker is None):
                    raise ValueError("检查点跟踪设置不匹配")
                if self.tracker is not None:
                    if restored["tracker"]["parameters"] != self.tracker.parameters():
                        raise ValueError("检查点跟踪参数不匹配")
                    self.tracker = self.tracker.restore(restored["tracker"])
                self.metrics["restore_plugins_s"] = time.perf_counter() - mark
            mark = time.perf_counter()
            context = None if self.resource_plan is None else {"resource_plan": self.resource_plan}
            iterator = assemble_cpis(self.source, self.cpi_pulses, self._event, self.resource_plan)
            if restored is not None and restored["schema_version"] == 2:
                saved = restored["acquisition"]
                iterator.restore(saved["assembler"], restored["completed_cpis"])
                if saved["source"]["next_pulse"] != iterator.read_pulses:
                    raise ValueError("采集位置与 CPI 已读取位置不一致")
                self.source.restore(saved["source"], context)
                self.cpi_count = restored["completed_cpis"]
                self.metrics["restore_direct_s"] = time.perf_counter() - mark
                del saved
                restored = None
            else:
                if context is None:
                    self.source.open()
                else:
                    self.source.open(context)
                self.metrics["source_open_s"] = time.perf_counter() - mark
                if restored is not None:
                    mark = time.perf_counter()
                    for _ in range(restored["completed_cpis"]):
                        try:
                            previous = next(iterator)
                        except StopIteration as exc:
                            raise ValueError("恢复来源短于检查点") from exc
                        self._hash_block(prefix, previous)
                        chain = self._chain_block(chain, previous)
                        del previous
                    if prefix.hexdigest() != restored["input_prefix_sha256"]:
                        raise ValueError("恢复来源观测值或元数据与检查点不一致")
                    self.cpi_count = restored["completed_cpis"]
                    self.metrics["restore_prefix_s"] = time.perf_counter() - mark
            while self._boundary():
                if self.stop_cpi is not None and self.cpi_count >= self.stop_cpi:
                    self.status = "completed"
                    break
                self.status = "warming_up" if self.cpi_count < self.start_cpi else "running"
                mark = time.perf_counter()
                try:
                    block = next(iterator)
                except StopIteration:
                    if self.start_cpi and self.cpi_count <= self.start_cpi:
                        raise ValueError("来源结束前未到达请求的完整 CPI") from None
                    if self.stop_cpi is not None and self.cpi_count < self.stop_cpi:
                        raise ValueError("来源结束前未到达 stop_cpi，请求区间不完整") from None
                    self.metrics["read_s"] += time.perf_counter() - mark
                    self.status = "completed"
                    break
                self.metrics["read_s"] += time.perf_counter() - mark
                amount = (
                    block.data.nbytes
                    + block.validity.nbytes
                    + block.range_axis_m.nbytes
                    + block.pulse_times_s.nbytes
                )
                self.metrics["input_bytes_total"] += amount
                self.metrics["max_cpi_input_bytes"] = max(
                    self.metrics["max_cpi_input_bytes"], amount
                )
                mark = time.perf_counter()
                if direct:
                    chain = self._chain_block(chain, block)
                else:
                    self._hash_block(prefix, block)
                self.metrics["hash_s"] += time.perf_counter() - mark
                mark = time.perf_counter()
                result = self.processor.process(block, session=session)
                if self.tracker is not None:
                    result = replace(
                        result,
                        tracks=self.tracker.update(
                            result.detections, float(block.pulse_times_s[-1])
                        ),
                    )
                # 结果先完成可选跟踪，再更新因果插件状态；因此插件只能影响
                # 下一 CPI，当前 CPI 的检测和测角不会读到未来信息。
                self.processor.after_result(session, result)
                self.metrics["processing_s"] += time.perf_counter() - mark
                mark = time.perf_counter()
                warming = self.cpi_count < self.start_cpi
                if self.output is not None and not warming:
                    save_processing_result(self.output / f"cpi_{self.cpi_count:06d}", result)
                    if self._saved_count == 0:
                        self._saved_start = self.cpi_count
                    self._saved_count += 1
                self.metrics["save_s"] += time.perf_counter() - mark
                self.cpi_count += 1
                mark = time.perf_counter()
                save_cache = (
                    self.replay_cache is not None
                    and self.cpi_count % self.checkpoint_interval_cpis == 0
                )
                if self.checkpoint_path is not None or save_cache:
                    checkpoint_mark = time.perf_counter()
                    saved = {
                        "schema_version": 2 if direct else 1,
                        "cpi_pulses": self.cpi_pulses,
                        "completed_cpis": self.cpi_count,
                        "processor": session.snapshot(),
                        "tracker": None if self.tracker is None else self.tracker.snapshot(),
                    }
                    if direct:
                        from .checkpoint import encode_state
                        from .frontend_stream import _hash_value

                        saved["input_chain_sha256"] = chain
                        saved["acquisition"] = encode_state(
                            {"source": self.source.snapshot(), "assembler": iterator.snapshot()}
                        )
                    self.metrics["checkpoint_snapshot_s"] += time.perf_counter() - checkpoint_mark
                    checkpoint_mark = time.perf_counter()
                    if direct:
                        saved["checkpoint_sha256"] = _hash_value(saved)
                    else:
                        saved["input_prefix_sha256"] = prefix.hexdigest()
                    self.metrics["checkpoint_hash_s"] += time.perf_counter() - checkpoint_mark
                    checkpoint_mark = time.perf_counter()
                    if self.checkpoint_path is not None:
                        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        _json_write(self.checkpoint_path, saved)
                    if save_cache:
                        self.replay_cache.save(saved)
                    self.metrics["checkpoint_write_s"] += time.perf_counter() - checkpoint_mark
                self.metrics["checkpoint_s"] += time.perf_counter() - mark
                self.metrics["warmup_cpis" if warming else "emitted_cpis"] += 1
                self._event(
                    {
                        "type": "warmup" if warming else "cpi",
                        "index": self.cpi_count - 1,
                        "detections": len(result.detections),
                        "metrics": dict(self.metrics),
                    }
                )
                if not warming:
                    yield result
                del result, block
            else:
                self.status = "stopped"
        except GeneratorExit:
            self.status = "stopped"
            raise
        except BaseException as exc:
            self.status = "failed"
            self._event({"type": "error", "message": str(exc)})
            raise
        finally:
            try:
                if iterator is not None:
                    iterator.close()
                self.source.close()
            except BaseException:
                self.status = "failed"
                raise
            finally:
                try:
                    if session is not None:
                        session.close()
                except BaseException:
                    self.status = "failed"
                    raise
                finally:
                    self.elapsed_s = time.perf_counter() - started
                    if created_output:
                        _json_write(self.output / "status.json", asdict(self.summary()))
                    self._event({"type": "status", "status": self.status})

    @staticmethod
    def _hash_block(digest, block):
        """绑定源观测与物理描述，恢复时改变传输块大小仍得到相同摘要。"""
        digest.update(repr(_identity(block)).encode())
        for array in (block.data, block.validity, block.range_axis_m, block.pulse_times_s):
            digest.update(memoryview(np.ascontiguousarray(array)))

    @staticmethod
    def _chain_block(previous, block):
        """以固定 CPI 为单位串接观测摘要；恢复只需已保存的链尾。"""
        digest = hashlib.sha256()
        RadarRun._hash_block(digest, block)
        return hashlib.sha256(bytes.fromhex(previous) + digest.digest()).hexdigest()

    def summary(self):
        """返回已完成数量与输出索引，不包含全量数组。"""
        return RunResult(
            self.status,
            self.cpi_count,
            self.dropped_tail_pulses,
            getattr(self, "elapsed_s", 0.0),
            self.result_paths,
            resource_plan=self.resource_plan,
            metrics=dict(self.metrics),
        )

    @property
    def result_paths(self):
        """提供兼容索引/迭代操作的轻量结果位置，不随 CPI 数量累计字符串。"""
        return ResultPaths(
            None if self.output is None else str(self.output.resolve()),
            self._saved_start,
            self._saved_count,
        )

    def run(self):
        """完成有限采集，返回轻量运行摘要。"""
        for _ in self.iter_results():
            del _
        return self.summary()
