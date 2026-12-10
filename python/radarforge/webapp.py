"""本地软件雷达界面服务；算法与状态全部由核心运行器承担。"""

import asyncio
import json
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, build_run, load_config, resolve_config_paths, validate_config
from .doa import bartlett_spectrum
from .io import _json_write, block_metadata
from .pipeline import _ula_from_block
from .runtime import load_result_input
from .workbench import RunCatalog, cpi_listing


def _finite_list(values):
    """显示数据中的无定义值使用 JSON null，不能输出非法 JSON NaN。"""
    array = np.asarray(values)
    return np.where(np.isfinite(array), array, None).tolist()


class Job:
    """工作线程只执行一个独立 RadarRun，产品逐 CPI 保存。"""

    def __init__(self, config, output):
        """保存配置快照，仿真同时保存可直接切换到回放的标准输入。"""
        self.config = resolve_config_paths(config)
        if self.config.get("source", {}).get(
            "kind", "simulation"
        ) == "simulation" and not self.config.get("run", {}).get("resume_from"):
            self.config.setdefault("source", {"kind": "simulation"}).setdefault(
                "record_boundary", str((output / "capture").resolve())
            )
        self.run = build_run(self.config, output=output)
        self.error = None
        self.thread = threading.Thread(target=self._work, daemon=True)

    def _work(self):
        try:
            self.run.run()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            if self.run.output.exists():
                _json_write(self.run.output / "error.json", {"message": self.error})

    def state(self):
        """只返回轻量状态，传输频率不会影响处理进度。"""
        return {
            "status": self.run.status,
            "cpi_count": self.run.cpi_count,
            **cpi_listing(self.run.output, asdict(self.run.result_paths)),
            "dropped_tail_pulses": self.run.dropped_tail_pulses,
            "error": self.error,
            "output": str(self.run.output.resolve()),
            "capture": self.config.get("source", {}).get("record_boundary")
            or (
                self.config["source"].get("path")
                if self.config.get("source", {}).get("kind") in {"recorded", "frontend_recorded"}
                else None
            ),
            "capture_kind": "frontend_recorded"
            if self.config.get("source", {}).get("kind") == "frontend_recorded"
            else "recorded",
            "cpi_pulses": self.run.cpi_pulses,
            "live": self.thread.is_alive(),
            "config_available": True,
            "resource_plan": self.run.resource_plan,
            "metrics": dict(self.run.metrics),
        }

    def product(self, index):
        """结果按索引从磁盘读取，不保留所有 CPI 的 Python 数组。"""
        if not (self.run.output / f"cpi_{index:06d}" / "result.json").is_file():
            raise ValueError("CPI 索引尚不可用")
        return self.run.output / f"cpi_{index:06d}"


def _result_metadata(path):
    """检查结果协议再解释数组和诊断；未知版本不能按当前字段猜测。"""
    metadata = json.loads((Path(path) / "result.json").read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("schema_version")) is not int
        or metadata["schema_version"] not in {1, 2}
    ):
        raise ValueError("不支持的结果 schema_version；当前支持整数 1、2")
    for spectrum in metadata.get("angle_spectra", []):
        if spectrum is None:
            continue
        dimension = spectrum.get("dimensions", 1)
        if type(dimension) is not int or dimension not in {1, 2}:
            raise ValueError("不支持的角度谱维度")
        if dimension == 2 and (
            metadata["schema_version"] != 2
            or spectrum.get("axis_order") != ["elevation", "azimuth"]
        ):
            raise ValueError("二维角度谱需要结果 schema 2 及显式俯仰、方位轴顺序")
    return metadata


def result_view(path):
    """只生成显示切片；原始复数值保留在结果文件和单元查询中。"""
    path = Path(path)
    metadata = _result_metadata(path)
    power = np.load(path / "detection_power.npy", mmap_mode="r")
    ranges = np.load(path / "range_axis_m.npy")
    frequencies = np.load(path / "doppler_axis_hz.npy")
    velocity = (
        np.load(path / "velocity_axis_mps.npy")
        if (path / "velocity_axis_mps.npy").exists()
        else None
    )
    di = np.arange(0, power.shape[0], max(1, int(np.ceil(power.shape[0] / 256))))
    input_block = load_result_input(path, processed=True)
    valid = np.all(input_block.validity, axis=1)
    selected_channels = metadata.get("detection_channels", [0])
    selected_valid = np.all(valid[selected_channels], axis=0)
    available = np.flatnonzero(selected_valid)
    if not available.size:
        available = np.arange(power.shape[1])
    ri = available[:: max(1, int(np.ceil(available.size / 768)))]
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(np.maximum(power[np.ix_(di, ri)], np.finfo(float).tiny))
        profile = 10 * np.log10(
            np.maximum(
                np.sum(np.mean(abs(input_block.data[selected_channels]) ** 2, axis=1), axis=0),
                np.finfo(float).tiny,
            )
        )
    db[:, ~selected_valid[ri]] = np.nan
    # 白化参考不可用时没有可解释的检测统计量；零占位不是极低接收功率。
    if (metadata.get("detector_metadata") or {}).get("statistic") == "adaptive_energy":
        thresholds = np.load(path / "threshold_power.npy", mmap_mode="r")
        db[~np.isfinite(thresholds[np.ix_(di, ri)])] = np.nan
    profile[~selected_valid] = np.nan
    return {
        "range_m": ranges[ri].tolist(),
        "slow_axis": (frequencies if velocity is None else velocity)[di].tolist(),
        "slow_unit": "Hz" if velocity is None else "m/s",
        "power_db": _finite_list(db),
        "doppler_indices": di.tolist(),
        "range_indices": ri.tolist(),
        "profile_db": _finite_list(profile[ri]),
        "detections": metadata["detections"],
        "tracks": metadata.get("tracks", []),
        "detection_channels": selected_channels,
        "backend": input_block.provenance.get("backend", "numpy-reference"),
        "quality_flags": metadata["quality_flags"],
        "doppler_implementation": metadata.get("doppler_implementation"),
        "candidate_selection": metadata.get("candidate_selection"),
        "detector_metadata": metadata.get("detector_metadata"),
        "phase_convention": input_block.phase_convention,
        "iq_unit": input_block.calibration["iq_unit"],
        "display_decimated": len(ri) < len(ranges) or len(di) < len(frequencies),
        "start_time_s": float(input_block.pulse_times_s[0]),
        "input_shape": list(input_block.data.shape),
        "rdm_shape": list(np.load(path / "rdm.npy", mmap_mode="r").shape),
        "valid_range_bins": int(selected_valid.sum()),
    }


def snapshot_view(path, d, r, config):
    """读取选中 RDM 单元的空间复数快拍；Bartlett 查询不依赖目标真值。"""
    saved = _result_metadata(path)
    block = load_result_input(path, processed=True)
    rdm = np.load(Path(path) / "rdm.npy", mmap_mode="r")
    if not 0 <= d < rdm.shape[1] or not 0 <= r < rdm.shape[2]:
        raise ValueError("距离或 Doppler 单元索引超界")
    sample = rdm[:, d, r]
    phase = np.unwrap(np.angle(sample))
    phase -= phase[0]
    result = {
        "channel": [c.channel_id for c in block.channels],
        "real": sample.real.tolist(),
        "imag": sample.imag.tolist(),
        "phase_rad": phase.tolist(),
        "angles_deg": [],
        "angle_power_db": [],
        "range_bin": r,
        "doppler_bin": d,
        "method": "Bartlett 单元检查",
        "angle_statistic": "功率 / dB",
        "snapshot_scope": "rdm_cell",
        "n_snapshots": 1,
        "saved_estimate": False,
        "estimated_angles_deg": [],
        "spatial_metadata": {},
        "statistic": "power",
        "dimensions": 1,
        "elevations_deg": [],
        "estimated_directions_deg": [],
        "channel_positions_m": [c.position_m for c in block.channels],
    }
    array = _ula_from_block(block)
    if (
        array is not None
        and block.acquisition.get("fc_hz") is not None
        and np.all(block.validity[:, :, r])
    ):
        angles = np.asarray(
            config.get("processor", {}).get("scan_angles_deg", np.linspace(-75, 75, 301))
        )
        spectrum = bartlett_spectrum(
            sample[:, None],
            array,
            block.acquisition["fc_hz"],
            angles,
            phase_convention=block.phase_convention,
        )
        result["angles_deg"] = angles.tolist()
        result["angle_power_db"] = _finite_list(
            10 * np.log10(np.maximum(spectrum.power, np.finfo(float).tiny))
        )
    direction_options = config.get("plugins", {}).get("angle", {})
    if (
        isinstance(direction_options, dict)
        and direction_options.get("kind") == "direction_angle"
        and block.channel_coherent
        and block.acquisition.get("fc_hz") is not None
    ):
        from .advanced import estimate_covariance
        from .directions import (
            DirectionAngleEstimator,
            angle_map_from_covariance,
            directional_array_from_channels,
        )
        from .spatial import _indices

        settings = DirectionAngleEstimator(
            **{k: v for k, v in direction_options.items() if k != "kind"}
        )
        selector = config.get("plugins", {}).get("snapshots", {})
        indices = selector.get("channel_indices") if isinstance(selector, dict) else None
        indices = _indices(indices, len(block.channels), "channel_indices")
        selected = tuple(block.channels[i] for i in indices)
        geometry = directional_array_from_channels(selected)
        synchronized = "channel_time_offsets_s" not in block.acquisition or block.acquisition.get(
            "tdm_motion_compensation", False
        )
        if geometry is not None and synchronized and block.validity[indices, :, r].all():
            # 非检测单元也可检查实际空间响应；此处只画单快拍 Bartlett，
            # 不冒充运行时的多快拍 MUSIC，不增加检测或关联结果。
            spectrum = angle_map_from_covariance(
                estimate_covariance(sample[indices, None]),
                geometry,
                block.acquisition["fc_hz"],
                settings.azimuth_scan_deg,
                settings.elevation_scan_deg,
                phase_convention=block.phase_convention,
                planar_side=settings.planar_side,
            )
            result.update(
                dimensions=2,
                angles_deg=spectrum.azimuth_scan_deg.tolist(),
                elevations_deg=spectrum.elevation_scan_deg.tolist(),
                angle_power_db=_finite_list(
                    10 * np.log10(np.maximum(spectrum.power, np.finfo(float).tiny))
                ),
                method="Bartlett 二维单元检查",
                spatial_metadata=spectrum.spatial_metadata,
            )
    result["cell_points"] = [
        point
        for point in saved["detections"]
        if point["range_bin"] == r and point["doppler_bin"] == d
    ]
    for detection, spectrum in zip(saved["detections"], saved["angle_spectra"], strict=True):
        if detection["range_bin"] == r and detection["doppler_bin"] == d and spectrum is not None:
            power = np.asarray(spectrum["power"])
            statistic = spectrum.get("statistic", "power")
            if statistic != "power" and power.size:
                power = power / max(float(power.max()), np.finfo(float).tiny)
            result.update(
                angles_deg=spectrum.get("azimuth_scan_deg", spectrum.get("scan_angles_deg", [])),
                elevations_deg=spectrum.get("elevation_scan_deg", []),
                dimensions=spectrum.get("dimensions", 1),
                angle_power_db=_finite_list(10 * np.log10(np.maximum(power, np.finfo(float).tiny))),
                method=spectrum.get("method", "bartlett"),
                angle_statistic={
                    "power": "功率 / dB",
                    "pseudospectrum": "伪谱相对峰值 / dB",
                    "angles": "角度候选 · 无谱幅度",
                }[statistic],
                statistic=statistic,
                snapshot_scope=spectrum.get("snapshot_scope") or "rdm_cell",
                n_snapshots=spectrum.get("n_snapshots", 1),
                spatial_metadata=spectrum.get("spatial_metadata", {}),
                estimated_angles_deg=spectrum.get("estimated_angles_deg"),
                estimated_directions_deg=spectrum.get("estimated_directions_deg", []),
                saved_estimate=True,
            )
            break
    return result


def compare_view(left, right, left_index, right_index, d=None, r=None):
    """比较同一原始观测的两个 CPI，保留快拍范围与功率/伪谱差异说明。"""
    a, b = left.product(left_index), right.product(right_index)
    input_a, input_b = load_result_input(a), load_result_input(b)
    meta_a, meta_b = block_metadata(input_a), block_metadata(input_b)
    for metadata in (meta_a, meta_b):
        metadata.pop("provenance", None)
    equal_range_input = not (
        meta_a != meta_b
        or input_a.data.dtype != input_b.data.dtype
        or not all(
            np.array_equal(getattr(input_a, name), getattr(input_b, name))
            for name in ("data", "range_axis_m", "pulse_times_s", "validity")
        )
    )
    input_boundary = "complex_range_profile"
    if not equal_range_input:
        # 保存时计算的观测摘要随距离像传递；不能仅凭路径相同认定输入相同。
        fa = input_a.provenance.get("frontend_records", {})
        fb = input_b.provenance.get("frontend_records", {})
        common = [
            name
            for name in ("noise", "mixing", "receiver")
            if name in fa and fa[name] == fb.get(name)
        ]
        pa = input_a.provenance.get("frontend_pulse_records", {})
        pb = input_b.provenance.get("frontend_pulse_records", {})
        common += [
            name
            for name in ("noise", "mixing", "receiver")
            if name in pa and pa[name] == pb.get(name)
        ]
        if (
            not common
            or not np.array_equal(input_a.pulse_times_s, input_b.pulse_times_s)
            or input_a.time_reference != input_b.time_reference
        ):
            raise ValueError("不能作为同输入算法对比：两个 CPI 的 IQ、坐标或采集语义不同")
        input_boundary = common[0]
    for name in ("range_axis_m", "doppler_axis_hz"):
        if not np.array_equal(np.load(a / f"{name}.npy"), np.load(b / f"{name}.npy")):
            raise ValueError("两次运行的距离/Doppler 网格不同，需先显式对齐后比较")
    za, zb = np.load(a / "rdm.npy", mmap_mode="r"), np.load(b / "rdm.npy", mmap_mode="r")
    if za.shape != zb.shape:
        raise ValueError("两次 RDM shape 不同，不能逐元素比较")
    va, vb = result_view(a), result_view(b)
    if d is None or r is None:
        if not va["detections"]:
            raise ValueError("左侧没有检测点，请在 RDM 中选择要比较的单元")
        point = va["detections"][0]
        d, r = point["doppler_bin"], point["range_bin"]
    sa, sb = snapshot_view(a, d, r, left.config or {}), snapshot_view(b, d, r, right.config or {})
    warnings = []
    if not equal_range_input:
        warnings.append(
            f"共同输入在前端 {input_boundary} 边界；距离处理不同，距离像允许不同。"
            "功率尺度以各自标定为准"
        )
    if (sa["snapshot_scope"], sa["n_snapshots"]) != (sb["snapshot_scope"], sb["n_snapshots"]):
        warnings.append("角度谱使用的快拍范围/数量不同；谱形变化同时包含输入选区的影响")
    ma, mb = sa["spatial_metadata"], sb["spatial_metadata"]
    if ma and mb and ma.get("snapshots") != mb.get("snapshots"):
        warnings.append("实际脉冲/通道/频率选区不同，请结合空间节点诊断解释角度差异")
    if any(s.get("statistic") == "angles" for s in (sa, sb)):
        warnings.append("Root-MUSIC/ESPRIT 只标示角度候选位置，标记高度不表示功率或 SNR")
    if not sa["saved_estimate"] or not sb["saved_estimate"]:
        warnings.append("有一侧未保存该单元的测角结果，显示的是 Bartlett 单元检查")
    if va["detection_channels"] != vb["detection_channels"]:
        warnings.append("两侧检测通道不同，功率曲线对应不同空间统计量")
    if not np.array_equal(
        load_result_input(a, processed=True).data, load_result_input(b, processed=True).data
    ):
        warnings.append("两侧预处理后的距离像不同，请结合校准/杂波/补偿配置解释差异")
    for s in (sa, sb):
        values = np.asarray(s["angle_power_db"], dtype=float)
        s["relative_angle_db"] = _finite_list(values - np.nanmax(values)) if values.size else []
    differences = []

    def visit(x, y, prefix=""):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(x.keys() | y.keys()):
                visit(x.get(key), y.get(key), f"{prefix}.{key}" if prefix else key)
        elif x != y:
            differences.append({"field": prefix, "left": x, "right": y})

    visit(left.config or {}, right.config or {})
    return {
        "same_input": True,
        "input_boundary": input_boundary,
        "range_input_equal": equal_range_input,
        "left_index": left_index,
        "right_index": right_index,
        "range_bin": r,
        "doppler_bin": d,
        "rdm_max_abs_difference": max(
            float(np.max(abs(x - y))) for x, y in zip(za, zb, strict=True)
        ),
        "detection_mask_equal": bool(
            np.array_equal(np.load(a / "detections.npy"), np.load(b / "detections.npy"))
        ),
        "threshold_equal": bool(
            np.array_equal(np.load(a / "threshold_power.npy"), np.load(b / "threshold_power.npy"))
        ),
        "warnings": warnings,
        "config_differences": differences,
        "left": {"view": va, "snapshot": sa},
        "right": {"view": vb, "snapshot": sb},
        "angle_scale": "各谱相对自身峰值 / dB（用于谱形比较，不是 SNR）",
    }


def create_app(output_root="artifacts/runs"):
    """创建 HTTP/WebSocket 应用时加载 UI 依赖；离线结果查询只需核心依赖。"""
    try:
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise ImportError("启动工作台需要 UI 依赖，请运行 uv sync --extra ui") from exc

    # WebSocket 注解在定义路由时使用真实类型，避免延迟字符串注解找不到局部导入。
    root = Path(output_root).resolve()
    jobs = {}
    catalog = RunCatalog(root)
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        yield
        for job in jobs.values():
            job.run.stop()
        for job in jobs.values():
            if job.thread.is_alive():
                await asyncio.to_thread(job.thread.join, 5)

    app = FastAPI(title="RadarForge 软件雷达", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "web"), name="static")

    def job_for(identity):
        if identity in jobs:
            return jobs[identity]
        try:
            return catalog.get(identity)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).parent / "web" / "index.html")

    @app.get("/assets/plotly.min.js")
    def plotly_asset():
        import plotly

        return FileResponse(
            Path(plotly.__file__).parent / "package_data" / "plotly.min.js",
            media_type="text/javascript",
        )

    @app.get("/api/config")
    def default_config():
        return DEFAULT_CONFIG

    @app.post("/api/config/load")
    def configuration_file(request: dict):
        try:
            path = Path(request["path"]).expanduser().resolve()
            if path.suffix.lower() not in {".json", ".toml"}:
                raise ValueError("配置文件必须为 JSON 或 TOML")
            return resolve_config_paths(load_config(path), path.parent)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/recovery")
    def recover(request: dict):
        """在工作线程创建只读原记录的恢复分支，返回可编辑的续算配置。"""
        from .recovery import recover_checkpoint

        directory = (
            Path(request.get("destination") or root / "recoveries" / uuid.uuid4().hex[:12])
            .expanduser()
            .resolve()
        )
        with lock:
            if any(j.thread.is_alive() for j in jobs.values()):
                raise HTTPException(409, "请先停止当前运行，再恢复采集")
            try:
                report = recover_checkpoint(
                    request["checkpoint"],
                    directory,
                    configuration=request["configuration"],
                    memory_budget_bytes=request.get("memory_budget_bytes", 64 * 1024**2),
                )
                return {"report": report, "configuration": load_config(report["configuration"])}
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise HTTPException(422, f"恢复目录 {directory}：{exc}") from exc

    @app.get("/api/runs")
    def history():
        items = {item["id"]: item for item in catalog.list()}
        for identity, job in jobs.items():
            items.setdefault(
                identity, {"id": identity, "source_kind": job.config["source"]["kind"]}
            )
            items[identity].update(job.state())
        return {
            "runs": sorted(
                items.values(), key=lambda item: item.get("created_at", ""), reverse=True
            )
        }

    @app.post("/api/runs/import")
    def import_run(request: dict):
        try:
            with lock:
                identity = catalog.register(request["path"])
            return {"id": identity, **catalog.get(identity).state()}
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/compare")
    def compare(request: dict):
        try:
            indices = {key: request.get(key) for key in ("left_index", "right_index", "d", "r")}
            for key, value in indices.items():
                if value is None and key in {"d", "r"}:
                    continue
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{key} 必须为非负整数")
            return compare_view(job_for(request["left"]), job_for(request["right"]), **indices)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/validate")
    def validate(config: dict):
        try:
            return validate_config(config)
        except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/runs")
    def start(config: dict):
        with lock:
            if any(j.thread.is_alive() for j in jobs.values()):
                raise HTTPException(409, "请先停止当前运行，再应用新配置")
            try:
                validate_config(config)
                identity = uuid.uuid4().hex[:12]
                job = Job(config, root / identity)
            except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
                raise HTTPException(422, str(exc)) from exc
            jobs[identity] = job
            job.thread.start()
        return {"id": identity}

    @app.get("/api/runs/{identity}")
    def state(identity: str):
        try:
            return job_for(identity).state()
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/runs/{identity}/config")
    def configuration(identity: str):
        config = job_for(identity).config
        if config is None:
            raise HTTPException(409, "旧运行未保存完整配置；仍可查看结果或从标准输入回放")
        return config

    @app.post("/api/runs/{identity}/control")
    def control(identity: str, command: dict):
        job = job_for(identity)
        action = command.get("action")
        if action not in {"pause", "resume", "step", "stop"}:
            raise HTTPException(422, "不支持的运行控制")
        if not isinstance(job, Job) or not job.thread.is_alive():
            raise HTTPException(409, "运行已结束；请启动新运行或查看已保存 CPI")
        getattr(job.run, action)()
        return job.state()

    @app.get("/api/runs/{identity}/results/{index}")
    def product(identity: str, index: int):
        try:
            return result_view(job_for(identity).product(index))
        except (ValueError, OSError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/runs/{identity}/results/{index}/snapshot")
    def snapshot(identity: str, index: int, d: int, r: int):
        job = job_for(identity)
        try:
            return snapshot_view(job.product(index), d, r, job.config or {})
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.websocket("/api/runs/{identity}/events")
    async def events(socket: WebSocket, identity: str):
        await socket.accept()
        try:
            job = job_for(identity)
        except HTTPException:
            await socket.close(code=1008)
            return
        try:
            previous = None
            while True:
                current = job.state()
                if current != previous:
                    await socket.send_json(current)
                    previous = current
                if not current["live"] or current["status"] in {"completed", "stopped", "failed"}:
                    break
                await asyncio.sleep(0.15)
        except WebSocketDisconnect:
            pass
        except (ValueError, TypeError, KeyError, OSError):
            # 不支持的历史元数据不能伪装成活跃运行；具体原因由 HTTP 状态接口返回。
            await socket.close(code=1008)

    return app
