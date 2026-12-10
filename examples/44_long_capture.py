"""分钟级观测及 300 MHz 数据规模：完整仿真、回放、停止恢复与逐 CPI 成本。"""

import argparse
import hashlib
import json
import platform
import runpy
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

MIB = 1024**2


def models(profile, cpis):
    """明确区分长物理时间与高数据率；参数为仿真基准，不声明真实设备配置。"""
    from radarforge import FMCWRadar, PointTarget, PulsedLFMRadar, Scene, UniformLinearArray

    if profile not in {"long-pd", "long-fmcw", "wide-pd", "wide-fmcw"}:
        raise ValueError("未知长采集基准")
    wide, pd = profile.startswith("wide"), profile.endswith("-pd")
    cpi, period = (64, 20e-6) if wide else (32, 1e-3)
    array = UniformLinearArray(4, 299792458 / 10e9 / 2)
    bandwidth = 300e6 if wide else 4e6
    if pd:
        radar = PulsedLFMRadar(
            10e9,
            bandwidth,
            0.5e-6 if wide else 4e-6,
            period,
            cpis * cpi,
            600e6 if wide else 8e6,
            4096 if wide else 128,
            rx_array=array,
        )
    else:
        radar = FMCWRadar(
            10e9,
            bandwidth,
            8e-6 if wide else 16e-6,
            period,
            cpis * cpi,
            256e6 if wide else 8e6,
            rx_array=array,
        )
    return radar, Scene([PointTarget(300, radial_velocity_mps=1, azimuth_deg=20)]), cpi, period


def processor_for(radar, profile):
    """固定用户历史 ROI；零目标单脉冲仅查询距离轴，不把目标真值送入算法。"""
    from radarforge import (
        MTI,
        AngleDopplerAssociator,
        HistorySnapshotSelector,
        RadarProcessor,
        Scene,
        SpatialAngleEstimator,
    )

    single = replace(radar, **({"n_pulses": 1} if profile.endswith("-pd") else {"n_chirps": 1}))
    ranges = single.acquire(Scene([]), retain_components=False).range_profiles.range_axis_m
    lower, upper = (285, 320) if profile.startswith("wide") else (250, 450)
    roi = tuple(np.flatnonzero((ranges >= lower) & (ranges <= upper)).tolist())
    return (
        RadarProcessor.from_config({"max_detections": 4, "group_detections": True})
        .with_step("clutter", MTI(1))
        .with_step(
            "snapshots",
            HistorySnapshotSelector(
                mode="rdm_cell",
                range_indices=roi,
                history_cpis=3,
                max_age_s=0.1,
            ),
        )
        .with_step("angle", SpatialAngleEstimator("bartlett"))
        .with_step("association", AngleDopplerAssociator())
    )


def checkpoint_size(path):
    """解析数组头和脉冲位置，区分预取观测、处理历史与整个 JSON 的体积。"""
    from radarforge.checkpoint import decode_state

    saved = json.loads(Path(path).read_text())
    acquisition = decode_state(saved["acquisition"])
    pending = acquisition["assembler"]["pending"]
    history = saved["processor"]["states"]["snapshots"]
    return {
        "file_bytes": Path(path).stat().st_size,
        "completed_cpis": saved["completed_cpis"],
        "read_pulses": acquisition["assembler"]["read_pulses"],
        "pending_pulses": sum(b["data"].shape[1] for b in pending),
        "pending_array_bytes": sum(
            b[k].nbytes
            for b in pending
            for k in ("data", "validity", "range_axis_m", "pulse_times_s")
        ),
        "history_array_bytes": sum(
            decode_state(f[k]).nbytes
            for f in history["frames"]
            for k in ("data", "validity", "column_indices", "column_values")
        ),
    }


def execute(root, spec, process, peak):
    """常量数量的 CPI 对象；基准摘要逐行读写，断续状态使用正常运行器接口。"""
    from radarforge import (
        PlanarTracker,
        RadarRun,
        RecordedSource,
        SNRNoise,
        StreamingSimulationSource,
    )

    helpers = runpy.run_path(Path(__file__).with_name("42_record_scale.py"))
    profile, cpis, branch = (spec[k] for k in ("profile", "cpis", "branch"))
    radar, scene, cpi, period = models(profile, cpis)
    processor = processor_for(radar, profile)
    simulated = branch in {"baseline", "reblocked"}
    source = (
        StreamingSimulationSource(
            radar,
            scene,
            block_pulses=spec["block_pulses"],
            memory_budget_bytes=512 * MIB,
            noise_seed=2026,
            retain_components=False,
            noise=SNRNoise(
                snr_db=20, reference="fixed", reference_power=1, power_unit="normalized"
            ),
            record_boundary=root / "capture" if branch == "baseline" else None,
        )
        if simulated
        else RecordedSource(root / "capture", block_pulses=spec["block_pulses"])
    )
    if branch not in {"baseline", "reblocked", "replay", "prefix", "resumed"}:
        raise ValueError("未知采集执行分支")
    start, stop = (
        (cpis // 2 if branch == "resumed" else 0),
        (cpis // 2 if branch == "prefix" else cpis),
    )
    run = RadarRun(
        source,
        processor,
        cpi_pulses=cpi,
        tracker=PlanarTracker(confirmation_hits=2),
        memory_budget_bytes=spec["budget_mib"] * MIB,
        start_cpi=start,
        stop_cpi=stop if branch == "prefix" else None,
        checkpoint_directory=root / "cache" if branch in {"prefix", "resumed"} else None,
        checkpoint_interval_cpis=cpis // 2 if branch == "prefix" else cpis + 1,
    )
    reference = root / "baseline-products.jsonl"
    count = payload = 0
    verification_s, latency = 0.0, []
    last_time, shape = None, None
    begin = time.perf_counter()
    with (
        reference.open("w" if branch == "baseline" else "r") as baseline,
        (root / f"{branch}-cpis.jsonl").open("w") as diagnostics,
    ):
        if branch != "baseline":
            for _ in range(start):
                if not baseline.readline():
                    raise AssertionError("基准短于请求恢复位置")
        iterator = run.iter_results()
        try:
            for index in range(start, stop):
                tick = time.perf_counter()
                result = next(iterator)
                compute_s = time.perf_counter() - tick
                tick = time.perf_counter()
                block = result.input_block
                expected_times = np.arange(index * cpi, (index + 1) * cpi) * period
                np.testing.assert_array_equal(block.pulse_times_s, expected_times)
                digest = helpers["fingerprint"](result)
                if branch == "baseline":
                    baseline.write(json.dumps({"cpi": index, "sha256": digest}) + "\n")
                else:
                    expected = json.loads(baseline.readline())
                    if expected != {"cpi": index, "sha256": digest}:
                        raise AssertionError(f"{branch} CPI {index} 的完整产品与基准不一致")
                verification_s += time.perf_counter() - tick
                amount = sum(
                    getattr(block, k).nbytes
                    for k in ("data", "validity", "range_axis_m", "pulse_times_s")
                )
                payload += amount
                last_time, shape = float(block.pulse_times_s[-1]), list(result.rdm.data.shape)
                # 全局最大 RDM 单元只作诊断，不用目标真值选择检测或测角位置。
                d, r = np.unravel_index(
                    np.argmax(abs(result.rdm.data[0]) ** 2), result.rdm.data.shape[1:]
                )
                rss = process.memory_info().rss
                peak[0] = max(peak[0], rss)
                diagnostics.write(
                    json.dumps(
                        {
                            "cpi": index,
                            "last_pulse_s": last_time,
                            "elapsed_s": time.perf_counter() - begin,
                            "next_result_s": compute_s,
                            "rss_bytes": rss,
                            "peak_range_m": float(result.rdm.range_axis_m[r]),
                            "peak_velocity_mps": float(result.rdm.velocity_axis_mps[d]),
                            "detections": len(result.detections),
                            "metrics": run.metrics,
                        }
                    )
                    + "\n"
                )
                latency.append(compute_s)
                count += 1
                del result, block
            # 到 EOF 才提交仿真记录；不能只消费最后一个 CPI 后提前关闭生成器。
            try:
                next(iterator)
            except StopIteration:
                pass
            else:
                raise AssertionError("运行器输出超出请求区间")
        finally:
            iterator.close()
    if count != stop - start or run.status != "completed":
        raise AssertionError("采集或处理未完整结束")
    if branch == "resumed" and (
        not run.metrics["replay_cache_hit"]
        or run.metrics["restored_cpis"] != start
        or run.metrics["warmup_cpis"] != 0
    ):
        raise AssertionError("恢复未实际命中停止位置的状态")
    checkpoint = None
    if branch in {"prefix", "resumed"}:
        checkpoint = checkpoint_size(next((root / "cache").rglob(f"cpi_{cpis // 2:012d}.json")))
    duration = count * cpi * period
    return {
        "metrics": run.metrics,
        "resource_plan": run.resource_plan,
        "source": source.describe(),
        "processor": processor.describe(),
        "checked_cpis": count,
        "requested": [start, stop],
        "products_equal": branch != "baseline",
        "physical_duration_s": duration,
        "last_pulse_s": last_time,
        "rdm_shape": shape,
        "range_payload_bytes": payload,
        "range_payload_mib_per_physical_s": payload / MIB / duration,
        "verification_s": verification_s,
        "checkpoint": checkpoint,
        "next_result_s": {
            "p50": float(np.median(latency)),
            "p95": float(np.quantile(latency, 0.95)),
            "max": max(latency),
        },
        "record_bytes": sum(p.stat().st_size for p in (root / "capture").iterdir() if p.is_file()),
        "parameters": {
            "radar": asdict(radar),
            "cpi_pulses": cpi,
            "period_s": period,
            "channels": 4,
            "velocity_mps": 1,
            "initial_range_m": 300,
            "fixed_reference_snr_db": 20,
        },
    }


def worker(path):
    """失败也保存报告；RSS 10 ms 采样，监测线程与来源均在异常后释放。"""
    import psutil

    from radarforge.calibration import _code_identity

    path = Path(path)
    spec = json.loads(path.read_text())
    process, stop = psutil.Process(), threading.Event()
    baseline = process.memory_info().rss
    peak = [baseline]

    def monitor():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    report = dict(status="running", specification=spec, code=_code_identity())
    started = time.perf_counter()
    try:
        report.update(execute(path.parent, spec, process, peak), status="completed")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stop.set()
        thread.join()
        report.update(
            wall_s=time.perf_counter() - started,
            baseline_rss_bytes=baseline,
            sampled_peak_rss_bytes=peak[0],
            monitor_period_s=0.01,
            process_id=process.pid,
        )
        if report["status"] == "completed":
            report["range_payload_mib_per_wall_s"] = (
                report["range_payload_bytes"] / MIB / report["wall_s"]
            )
            report["wall_per_physical_second"] = report["wall_s"] / report["physical_duration_s"]
            metrics = report["metrics"]
            parts = {
                k: metrics.get(k, 0.0)
                for k in (
                    "planning_s",
                    "source_open_s",
                    "read_s",
                    "processing_s",
                    "save_s",
                    "hash_s",
                    "checkpoint_s",
                    "restore_load_s",
                    "restore_hash_s",
                    "restore_decode_s",
                    "restore_plugins_s",
                    "restore_direct_s",
                    "restore_prefix_s",
                )
            }
            parts["verification_s"] = report["verification_s"]
            parts["other_s"] = report["wall_s"] - sum(parts.values())
            report["cost_parts_s"] = parts
        path.with_suffix(".report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )


def draw(root, report):
    """物理时长、数据率、过程内存与运动分别展示，不外推现场实时吞吐。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    identity = report["code"]

    def save_figure(fig, name, *, title=None):
        """把生成版本与共同参数保留在图内，完整配置另存同目录 JSON。"""
        footer = (
            f"RadarForge {identity['package_version']} · "
            f"源码 {identity['python_sources_sha256'][:12]} · "
            "fc=10 GHz · 4 通道 · 固定参考功率 1，输入 SNR=20 dB"
        )
        if title is None:
            fig.supxlabel(footer, fontsize=8)
        else:
            # 费用图的底部空间留给共享图例，版本信息移到标题，避免二者叠在一起。
            fig.suptitle(f"{title}\n{footer}", fontsize=11)
        fig.savefig(root / name, dpi=160)
        plt.close(fig)

    profiles = ("long-pd", "long-fmcw", "wide-pd", "wide-fmcw")
    labels = ("长时 PD", "长时 FMCW", "300 MHz PD", "300 MHz FMCW")
    selected = []
    for profile in profiles:
        rows = [x for x in report["runs"] if x["specification"]["profile"] == profile]
        largest = max(x["specification"]["cpis"] for x in rows)
        selected.append(
            {x["specification"]["branch"]: x for x in rows if x["specification"]["cpis"] == largest}
        )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), constrained_layout=True)
    for ax, key, title, unit in zip(
        axes,
        ("physical_duration_s", "record_bytes", "range_payload_mib_per_physical_s"),
        ("实际观测时长", "完整标准记录体积", "距离像有效载荷率（含掩码与坐标）"),
        ("秒", "MiB", "MiB / 物理秒"),
        strict=True,
    ):
        values = [x["baseline"][key] / (MIB if key == "record_bytes" else 1) for x in selected]
        ax.bar(labels, values)
        ax.set(yscale="log", title=title, ylabel=unit)
        ax.tick_params(axis="x", rotation=18)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.3g}", ha="center", va="bottom")
    fig.suptitle(
        "长物理时间与高数据率分别验收 · 4 通道 complex128 · 对数纵轴\n"
        "门控采样，非全 PRI ADC 数据率；不是设备参数声明"
    )
    save_figure(fig, "capture-scales.png")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, profile, label_text, cases in zip(
        axes.ravel(), profiles, labels, selected, strict=True
    ):
        for branch, name in (
            ("baseline", "完整仿真并保存"),
            ("replay", "文件回放"),
            ("resumed", "中途恢复"),
        ):
            case = cases[branch]
            n = case["specification"]["cpis"]
            rows = [
                json.loads(line)
                for line in (root / f"{profile}-{n}" / f"{branch}-cpis.jsonl")
                .read_text()
                .splitlines()
            ]
            ax.plot(
                [x["last_pulse_s"] for x in rows], [x["rss_bytes"] / MIB for x in rows], label=name
            )
        ax.set(title=label_text, xlabel="观测绝对时间 / s", ylabel="进程 RSS / MiB", ylim=(0, None))
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "逐 CPI 进程内存 · 每帧释放复数结果\n"
        "RSS 包含解释器、映射页及验收工具；不是工作区预算或 GPU 显存"
    )
    save_figure(fig, "capture-memory.png")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, profile, label_text, cases in zip(
        axes.ravel(), profiles, labels, selected, strict=True
    ):
        case = cases["baseline"]
        n = case["specification"]["cpis"]
        rows = [
            json.loads(line)
            for line in (root / f"{profile}-{n}" / "baseline-cpis.jsonl").read_text().splitlines()
        ]
        times = np.array([x["last_pulse_s"] for x in rows])
        ax.plot(times, 300 + times, "--", label="已知匀速目标：300 m + 1 m/s × t")
        ax.plot(
            times,
            [x["peak_range_m"] for x in rows],
            ".",
            markersize=2,
            label="全局 RDM 峰所在距离格",
        )
        ax.set(title=label_text, xlabel="观测绝对时间 / s", ylabel="距离 / m")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "运动与距离格诊断 · 理论线仅用于评估\n"
        "最大谱格不是检测概率或航迹；阶梯反映离散距离采样，异常峰保留"
    )
    save_figure(fig, "capture-motion.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    names = ("仿真保存", "重切块仿真", "文件回放", "停止前半段", "恢复后半段")
    branches = ("baseline", "reblocked", "replay", "prefix", "resumed")
    for ax, label_text, cases in zip(axes.ravel(), labels, selected, strict=True):
        bottom = np.zeros(5)
        for keys, label in (
            (("read_s",), "来源生成／读取与组装"),
            (("processing_s",), "DSP 与跟踪"),
            (("checkpoint_s",), "状态保存"),
            (
                (
                    "restore_load_s",
                    "restore_hash_s",
                    "restore_decode_s",
                    "restore_plugins_s",
                    "restore_direct_s",
                    "restore_prefix_s",
                ),
                "状态恢复及前缀校验",
            ),
            (("hash_s", "verification_s"), "观测／结果摘要核验"),
            (("planning_s", "source_open_s", "save_s", "other_s"), "配置及其他费用"),
        ):
            values = np.array([sum(cases[b]["cost_parts_s"][k] for k in keys) for b in branches])
            ax.bar(names, values, bottom=bottom, label=label)
            bottom += values
        ax.set(title=label_text, ylabel="墙钟耗时 / s")
        ax.tick_params(axis="x", rotation=12)
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="outside lower center", ncol=3, fontsize=9)
    save_figure(
        fig,
        "capture-costs.png",
        title=(
            "端到端费用 · 仿真保存包含实际记录写入；另两条半段合计才是一次完整回放\n"
            "数值核验费用单列，未省略；本图是单次测量，不是置信区间"
        ),
    )


def main():
    """保存一次完整观测，另外四个分支验证重切块、文件源与中途恢复。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-cpis", nargs="+", type=int, default=[256, 2048])
    parser.add_argument("--wide-cpis", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--output", type=Path, default=Path("artifacts/long-capture"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if any(n < 8 or n % 2 for n in args.long_cpis + args.wide_cpis):
        parser.error("各规模须为至少 8 CPI 的偶数")
    if len(set(args.long_cpis)) != len(args.long_cpis) or len(set(args.wide_cpis)) != len(
        args.wide_cpis
    ):
        parser.error("同一系列的 CPI 规模不能重复")
    from radarforge.calibration import _code_identity

    script = Path(__file__).resolve()
    root = (args.output / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    for name in (script.name, "42_record_scale.py"):
        shutil.copyfile(script.with_name(name), root / name)
    shutil.copytree(
        script.parents[1] / "python/radarforge",
        root / "source/radarforge",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    report = dict(
        status="running",
        code=_code_identity(),
        platform=platform.platform(),
        runs=[],
        generator_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        limits="离线门控采样；非全 PRI ADC 连续采样；文件缓存不清空；不证明实时硬件输入或 GPU 显存",
    )

    def save():
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    save()
    print(root, flush=True)
    try:
        for profile in ("long-pd", "long-fmcw", "wide-pd", "wide-fmcw"):
            for n in args.long_cpis if profile.startswith("long") else args.wide_cpis:
                folder = root / f"{profile}-{n}"
                folder.mkdir()
                for branch, block in (
                    ("baseline", 29 if profile.startswith("wide") else 127),
                    ("reblocked", 17 if profile.startswith("wide") else 31),
                    ("replay", 127),
                    ("prefix", 127),
                    ("resumed", 13),
                ):
                    spec = folder / f"{branch}.json"
                    spec.write_text(
                        json.dumps(
                            dict(
                                profile=profile,
                                cpis=n,
                                branch=branch,
                                block_pulses=block,
                                budget_mib=2048 if profile.startswith("wide") else 1024,
                            )
                        )
                    )
                    with spec.with_suffix(".log").open("w") as log:
                        subprocess.run(
                            [
                                "uv",
                                "run",
                                "--no-sync",
                                "python",
                                str(script),
                                "--worker",
                                str(spec),
                            ],
                            cwd=script.parents[1],
                            stdout=log,
                            stderr=log,
                            check=True,
                        )
                    item = json.loads(spec.with_suffix(".report.json").read_text())
                    if item["code"] != report["code"]:
                        raise ValueError("运行期间实现或数值环境变化")
                    report["runs"].append(item)
                    save()
                    print(f"{profile} {n} {branch}: {item['wall_s']:.2f}s", flush=True)
        draw(root, report)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
