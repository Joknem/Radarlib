"""独立进程测量标准记录规模、状态缓存成本和跨块定位的一致性。"""

import argparse
import hashlib
import json
import platform
import subprocess
import threading
import time
import uuid
from dataclasses import fields, is_dataclass
from pathlib import Path

CPI = 32
PRI = 32e-6


def write(path, value):
    """报告保留中文及有限数值；每次正式实验使用新的独立目录。"""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def canonical(value):
    """递归展开结果协议，保留数组，避免把全部复数样本展开成 JSON。"""
    from collections.abc import Mapping

    if is_dataclass(value):
        return {f.name: canonical(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    return value


def fingerprint(result):
    """校验观测、MTI、复数 RDM、阈值、点迹、角度历史及航迹，不只比较峰位。"""
    from radarforge.frontend_stream import _hash_value

    products = {
        name: canonical(getattr(result, name))
        for name in (
            "rdm",
            "detection_power",
            "cfar",
            "detections",
            "angle_spectra",
            "tracks",
            "candidate_selection",
            "quality_flags",
            "history",
        )
    }
    # 传输块描述不属于数值等价条件；比较统一后的实际观测及坐标、有效性。
    for name in ("input_block", "range_profiles"):
        block = getattr(result, name)
        products[name] = {
            key: getattr(block, key)
            for key in ("data", "validity", "pulse_times_s", "range_axis_m")
        }
    return _hash_value(products)


def generate(root, mode, cpis):
    """完整仿真只生成一次，后续所有分支读取同一份已提交的含噪距离像。"""
    from radarforge import (
        EndOfStream,
        FMCWRadar,
        PointTarget,
        PulsedLFMRadar,
        Scene,
        SNRNoise,
        StreamingSimulationSource,
        UniformLinearArray,
    )

    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    radar = (
        PulsedLFMRadar(10e9, 4e6, 4e-6, PRI, cpis * CPI, 8e6, 128, rx_array=array)
        if mode == "pd"
        else FMCWRadar(10e9, 4e6, 16e-6, PRI, cpis * CPI, 8e6, rx_array=array)
    )
    source = StreamingSimulationSource(
        radar,
        Scene([PointTarget(300, radial_velocity_mps=20, azimuth_deg=20)]),
        block_pulses=127,
        noise_seed=2026,
        retain_components=False,
        noise=SNRNoise(snr_db=20, reference="fixed", reference_power=1, power_unit="normalized"),
        record_boundary=root / "capture",
    )
    count, shape = 0, None
    source.open()
    try:
        while not isinstance(block := source.read(), EndOfStream):
            shape = list(block.data.shape)
            count += block.data.shape[1]
            del block
    finally:
        source.close()
    if count != cpis * CPI:
        raise AssertionError("采集脉冲数量与请求不符")
    files = list((root / "capture").iterdir())
    return {
        "pulses": count,
        "last_block_shape": shape,
        "record_bytes": sum(p.stat().st_size for p in files if p.is_file()),
        "index_bytes": sum(
            (root / "capture" / n).stat().st_size for n in ("blocks.jsonl", "pulse_index.npy")
        ),
        "file_count": len(files),
        "physical_duration_s": count * PRI,
        "parameters": {
            "fc_hz": 10e9,
            "bandwidth_hz": 4e6,
            "fs_hz": 8e6,
            "pri_s": PRI,
            "channels": 4,
            "cpi_pulses": CPI,
            "noise_seed": 2026,
            "fixed_reference_snr_db": 20,
        },
    }


def replay(root, cpis, branch, block_pulses, cache_interval):
    """按同一状态链比较全记录、重演和缓存定位；缓存创建成本单独保留。"""
    from radarforge import (
        MTI,
        AngleDopplerAssociator,
        HistorySnapshotSelector,
        PlanarTracker,
        RadarProcessor,
        RadarRun,
        RecordedSource,
        SpatialAngleEstimator,
    )

    source = RecordedSource(root / "capture", block_pulses=block_pulses)
    source.open()
    try:
        bins = source.read().data.shape[-1]
    finally:
        source.close()
    processor = (
        RadarProcessor.from_config({"max_detections": 4, "group_detections": True})
        .with_step("clutter", MTI(1))
        .with_step(
            "snapshots",
            HistorySnapshotSelector(
                mode="rdm_cell",
                range_indices=tuple(range(bins)),
                history_cpis=3,
                max_age_s=0.1,
            ),
        )
        .with_step("angle", SpatialAngleEstimator("bartlett"))
        .with_step("association", AngleDopplerAssociator())
    )
    interval = branch in {"uncached", "cached"}
    start, stop = (3 * cpis // 4, 3 * cpis // 4 + 2) if interval else (0, cpis)
    run = RadarRun(
        source,
        processor,
        cpi_pulses=CPI,
        tracker=PlanarTracker(confirmation_hits=2),
        start_cpi=start,
        stop_cpi=stop,
        checkpoint_directory=root / "cache" if branch in {"seed_cache", "cached"} else None,
        checkpoint_interval_cpis=cache_interval,
    )
    expected_path = root / "baseline-products.json"
    expected = None if branch == "baseline" else json.loads(expected_path.read_text())
    actual, verify_s, shape = {}, 0.0, None
    for index, result in enumerate(run.iter_results(), start=start):
        tick = time.perf_counter()
        digest = fingerprint(result)
        if expected is not None and digest != expected[str(index)]:
            raise AssertionError(f"{branch} 的 CPI {index} 与顺序基准不一致")
        actual[str(index)] = digest
        shape = list(result.rdm.data.shape)
        verify_s += time.perf_counter() - tick
        del result
    if len(actual) != stop - start or run.status != "completed":
        raise AssertionError("定位结果不完整")
    if branch == "baseline":
        write(expected_path, actual)
    if interval:
        restored = run.metrics["restored_cpis"]
        if restored + run.metrics["warmup_cpis"] != start:
            raise AssertionError("恢复及预热 CPI 数不覆盖请求前缀")
        if branch == "cached" and (not run.metrics["replay_cache_hit"] or restored < 1):
            raise AssertionError("缓存定位未实际恢复状态")
    return {
        "metrics": run.metrics,
        "processor": processor.describe(),
        "checked_cpis": len(actual),
        "requested": [start, stop],
        "rdm_shape": shape,
        "products_equal": expected is not None,
        "verification_s": verify_s,
        "cache_bytes": sum(p.stat().st_size for p in (root / "cache").rglob("*.json")),
    }


def worker(spec_path):
    """每项任务在新进程运行，采样 RSS；异常保留失败报告并使进程失败。"""
    import psutil

    from radarforge.calibration import _code_identity

    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    root = spec_path.parent
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak, stop = [baseline], threading.Event()

    def monitor():
        """10 ms 采样为进程观测，不代表内存硬限制或设备显存。"""
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    started = time.perf_counter()
    report = {"specification": spec, "code": _code_identity(), "status": "running"}
    try:
        if spec["branch"] == "generate":
            report.update(generate(root, spec["mode"], spec["cpis"]))
        else:
            report.update(
                replay(
                    root, spec["cpis"], spec["branch"], spec["block_pulses"], spec["cache_interval"]
                )
            )
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stop.set()
        watcher.join()
        peak[0] = max(peak[0], process.memory_info().rss)
        report.update(
            wall_s=time.perf_counter() - started,
            baseline_rss_bytes=baseline,
            sampled_peak_rss_bytes=peak[0],
            monitor_period_s=0.01,
            process_id=process.pid,
            python=platform.python_version(),
        )
        metrics = report.get("metrics", {})
        parts = {
            name: metrics.get(name, 0.0) for name in ("read_s", "processing_s", "checkpoint_s")
        }
        parts["source_restore_s"] = sum(
            metrics.get(name, 0.0) for name in ("restore_direct_s", "restore_prefix_s")
        )
        # checkpoint_* 是 checkpoint_s 的内部细分，不能重复相加；restore_* 是独立阶段。
        for name in ("restore_load_s", "restore_hash_s", "restore_decode_s", "restore_plugins_s"):
            parts[name] = metrics.get(name, 0.0)
        parts["hash_and_verification_s"] = metrics.get("hash_s", 0.0) + report.get(
            "verification_s", 0.0
        )
        # 运行器的来源恢复计时未覆盖 JSON 解码与插件状态恢复；不能把差额藏起来。
        parts["other_s"] = report["wall_s"] - sum(parts.values())
        report["cost_parts_s"] = parts
        write(spec_path.with_suffix(".report.json"), report)


def draw(root, reports, identity):
    """记录规模与成本共轴显示；缓存建立和前缀校验均计入可见报告。"""
    import matplotlib.pyplot as plt
    import numpy as np

    from radarforge.plotting import _setup_font

    _setup_font()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for row, mode in enumerate(("pd", "fmcw")):
        selected = [r for r in reports if r["specification"]["mode"] == mode]
        sizes = sorted({r["specification"]["cpis"] for r in selected})
        for branch, name in (("uncached", "从头重演"), ("cached", "状态缓存定位")):
            times, lows, highs, rss, restore = [], [], [], [], []
            for size in sizes:
                values = [
                    r
                    for r in selected
                    if r["specification"]["cpis"] == size and r["specification"]["branch"] == branch
                ]
                wall = [r["wall_s"] for r in values]
                times.append(np.median(wall))
                lows.append(min(wall))
                highs.append(max(wall))
                rss.append(max(r["sampled_peak_rss_bytes"] for r in values) / 2**20)
                restore.append(np.median([r["metrics"]["restore_direct_s"] for r in values]))
            axes[row, 0].plot(sizes, times, "o-", label=name)
            axes[row, 0].fill_between(sizes, lows, highs, alpha=0.15)
            axes[row, 1].plot(sizes, rss, "o-", label=name)
            if branch == "cached":
                axes[row, 0].plot(sizes, restore, "--", label="其中：来源恢复及前缀校验")
        for branch, name in (
            ("generate", "仿真并保存"),
            ("baseline", "全记录处理"),
            ("seed_cache", "全记录处理并建立缓存"),
        ):
            values = [
                next(
                    r
                    for r in selected
                    if r["specification"]["cpis"] == n and r["specification"]["branch"] == branch
                )["wall_s"]
                for n in sizes
            ]
            axes[row, 2].plot(sizes, values, "o-", label=name)
        for col, (ylabel, title) in enumerate(
            (
                ("墙钟耗时 / s", "定位到 75% 处并输出 2 CPI"),
                ("进程峰值 RSS / MiB", "独立进程；包含解释器与库"),
                ("墙钟耗时 / s", "一次性准备成本"),
            )
        ):
            axes[row, col].set(
                xlabel="记录 CPI 数",
                ylabel=ylabel,
                title=f"{mode.upper()} · {title}",
                ylim=(0, None),
            )
            axes[row, col].legend(fontsize=8)
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        f"标准记录规模与状态定位 · {identity['package_version']}\n"
        "4 通道 × 32 脉冲/CPI；MTI、3 CPI 空间历史和跟踪；"
        "阴影为重复运行极值，操作系统文件缓存未清理",
        fontsize=11,
    )
    fig.savefig(root / "record-scale.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    labels = ("顺序基准", "处理并建缓存", "从头重演区间", "缓存定位区间")
    branches = ("baseline", "seed_cache", "uncached", "cached")
    for ax, mode in zip(axes, ("pd", "fmcw"), strict=True):
        selected = [r for r in reports if r["specification"]["mode"] == mode]
        largest = max(r["specification"]["cpis"] for r in selected)
        selected = [r for r in selected if r["specification"]["cpis"] == largest]
        representatives = []
        for branch in branches:
            rows = sorted(
                [r for r in selected if r["specification"]["branch"] == branch],
                key=lambda r: r["wall_s"],
            )
            representatives.append(rows[len(rows) // 2])
        bottom = np.zeros(4)
        for key, name in (
            ("read_s", "读取与 CPI 组装"),
            ("processing_s", "DSP 与跟踪"),
            ("checkpoint_s", "写入状态缓存"),
            ("restore_load_s", "检查点读取／JSON 解析"),
            ("restore_hash_s", "检查点整体摘要校验"),
            ("restore_decode_s", "采集状态数组解码"),
            ("restore_plugins_s", "处理器／跟踪状态恢复"),
            ("source_restore_s", "来源恢复／前缀校验"),
            ("hash_and_verification_s", "观测与产品摘要核验"),
            ("other_s", "配置等未单列开销"),
        ):
            values = np.array([r["cost_parts_s"].get(key, 0.0) for r in representatives])
            ax.bar(labels, values, bottom=bottom, label=name)
            bottom += values
        ax.set(title=f"{mode.upper()} · {largest} CPI 记录", ylabel="墙钟耗时 / s")
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"成本分解 · {identity['package_version']}\n"
        "重复路径取耗时排序中间的一次实际运行；未单列开销不归入 GPU 或磁盘时间"
    )
    fig.savefig(root / "record-cost-parts.png", dpi=160)
    plt.close(fig)


def main():
    """参数化规模，归档脚本与工作环境；原始记录保留供复查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpis", nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-interval", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("artifacts/record-scale"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if (
        args.repeats < 1
        or args.cache_interval < 1
        or len(set(args.cpis)) != len(args.cpis)
        or any(n < 8 or args.cache_interval > 3 * n // 4 for n in args.cpis)
    ):
        parser.error("CPI 数必须不同且至少为 8；重复数为正；缓存间隔须覆盖首次定位前缀")
    from radarforge.calibration import _code_identity

    root = (args.output / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    script = Path(__file__).resolve()
    (root / script.name).write_bytes(script.read_bytes())
    report = {
        "status": "running",
        "code": _code_identity(),
        "platform": platform.platform(),
        "generator_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "cache_interval": args.cache_interval,
        "repeats": args.repeats,
        "runs": [],
        "limits": "本机文件缓存未清理；新进程不是冷磁盘；不验证现场实时吞吐或 GPU 显存",
    }
    write(root / "report.json", report)
    print(root, flush=True)
    try:
        for mode in ("pd", "fmcw"):
            for cpis in sorted(args.cpis):
                folder = root / f"{mode}-{cpis}"
                folder.mkdir()
                jobs = [(name, 127) for name in ("generate", "baseline", "seed_cache")]
                for i in range(args.repeats):
                    # 计时对照使用相同传输粒度；不同块大小的一致性由协议测试另验。
                    pair = [("uncached", 31), ("cached", 31)]
                    jobs.extend(pair if i % 2 == 0 else pair[::-1])
                for number, (branch, block) in enumerate(jobs):
                    specification = folder / f"{number:02d}-{branch}.json"
                    write(
                        specification,
                        {
                            "mode": mode,
                            "cpis": cpis,
                            "branch": branch,
                            "block_pulses": block,
                            "cache_interval": args.cache_interval,
                        },
                    )
                    with specification.with_suffix(".log").open("w") as log:
                        subprocess.run(
                            [
                                "uv",
                                "run",
                                "--no-sync",
                                "python",
                                str(script),
                                "--worker",
                                str(specification),
                            ],
                            cwd=script.parents[1],
                            stdout=log,
                            stderr=log,
                            check=True,
                        )
                    item = json.loads(specification.with_suffix(".report.json").read_text())
                    if item["code"] != report["code"]:
                        raise ValueError("实验期间实现或数值环境发生变化")
                    report["runs"].append(item)
                    write(root / "report.json", report)
                    print(f"{mode} {cpis} CPI {branch}: {item['wall_s']:.3f} s", flush=True)
        draw(root, report["runs"], report["code"])
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write(root / "report.json", report)


if __name__ == "__main__":
    main()
