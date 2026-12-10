"""同一宽带观测下，直接二维与分离矩形 CFAR 的精度及端到端费用。"""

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
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import convolve2d


def direct_cfar(
    data, training_cells=(4, 4), guard_cells=(1, 1), threshold_scale=5, *, validity=None
):
    """保留旧二维直接卷积的数值操作；只用于本实验的合法输入对照。"""
    from radarforge.results import CFARResult

    power = abs(data) ** 2
    valid = np.ones(power.shape, bool) if validity is None else validity
    hv, hr = np.asarray(training_cells) + guard_cells
    gv, gr = guard_cells
    kernel = np.ones((2 * hv + 1, 2 * hr + 1))
    kernel[hv - gv : hv + gv + 1, hr - gr : hr + gr + 1] = 0
    background = convolve2d(np.where(valid, power, 0), kernel, mode="same") / kernel.sum()
    complete = convolve2d(valid.astype(float), np.ones(kernel.shape), mode="same") == kernel.size
    threshold = np.full_like(power, np.inf)
    threshold[complete] = background[complete] * threshold_scale
    return CFARResult(complete & (power > threshold), threshold)


def verify_result(result, config, fingerprint):
    """门限容差单独检查；其余完整产品按精确摘要比较，不将误差字段直接忽略。"""
    valid = np.broadcast_to(
        np.all(result.range_profiles.validity[0], axis=0), result.rdm.data.shape[1:]
    )
    expected = direct_cfar(
        result.rdm.data[0],
        config.training_cells,
        config.guard_cells,
        config.threshold_scale,
        validity=valid,
    )
    np.testing.assert_array_equal(result.cfar.detections, expected.detections)
    np.testing.assert_array_equal(
        np.isfinite(result.cfar.threshold_power), np.isfinite(expected.threshold_power)
    )
    np.testing.assert_allclose(
        result.cfar.threshold_power, expected.threshold_power, rtol=3e-14, atol=0, equal_nan=False
    )
    mask = np.isfinite(expected.threshold_power)
    reference, observed = expected.threshold_power[mask], result.cfar.threshold_power[mask]
    relative = np.divide(
        abs(observed - reference), reference, out=np.zeros_like(reference), where=reference > 0
    )
    for item in result.detections:
        threshold = expected.threshold_power[item.doppler_bin, item.range_bin]
        np.testing.assert_allclose(item.threshold_power, threshold, rtol=3e-14, atol=0)
        ratio = (
            None
            if threshold <= 0 or item.power <= 0
            else float(10 * np.log10(item.power / (threshold / config.threshold_scale)))
        )
        if ratio is None:
            assert item.background_ratio_db is None
        else:
            np.testing.assert_allclose(item.background_ratio_db, ratio, rtol=0, atol=1e-12)
    # 已单独验证的门限与背景比设相同值，剩余观测、掩码、点迹、谱和状态逐比特对照。
    comparable = replace(
        result,
        cfar=replace(result.cfar, threshold_power=np.zeros_like(expected.threshold_power)),
        detections=tuple(
            replace(item, threshold_power=0.0, background_ratio_db=None)
            for item in result.detections
        ),
    )
    return fingerprint(comparable), float(np.max(relative, initial=0))


def execute(root, spec):
    """逐 CPI 验证；计算与独立二维基准核验分别计时，保存实际观测。"""
    from radarforge import (
        PlanarTracker,
        RadarRun,
        RecordedSource,
        SNRNoise,
        StreamingSimulationSource,
    )

    helpers = runpy.run_path(Path(__file__).with_name("44_long_capture.py"))
    fingerprint = runpy.run_path(Path(__file__).with_name("42_record_scale.py"))["fingerprint"]
    radar, scene, cpi, _ = helpers["models"](spec["profile"], spec["cpis"])
    processor = helpers["processor_for"](radar, spec["profile"])
    simulated = spec["mode"] == "simulation"
    source = (
        StreamingSimulationSource(
            radar,
            scene,
            block_pulses=29,
            memory_budget_bytes=512 * 1024**2,
            noise=SNRNoise(
                snr_db=20, reference="fixed", reference_power=1, power_unit="normalized"
            ),
            noise_seed=2026,
            retain_components=False,
            record_boundary=root / "capture",
        )
        if simulated
        else RecordedSource(spec["capture"], block_pulses=29)
    )
    run = RadarRun(
        source,
        processor,
        cpi_pulses=cpi,
        stop_cpi=None if simulated else spec["cpis"],
        tracker=PlanarTracker(confirmation_hits=2),
        memory_budget_bytes=2048 * 1024**2,
    )
    reference = Path(spec["reference"])
    count, error, validation_s = 0, 0.0, 0.0
    expected_times = []
    with reference.open("w" if spec["write_reference"] else "r") as baseline:
        context = (
            patch("radarforge.pipeline.ca_cfar_2d", direct_cfar)
            if spec["algorithm"] == "direct"
            else nullcontext()
        )
        with context:
            iterator = run.iter_results()
            try:
                for result in iterator:
                    tick = time.perf_counter()
                    value, relative = verify_result(result, processor.config, fingerprint)
                    error = max(error, relative)
                    row = {"cpi": count, "sha256": value}
                    if spec["write_reference"]:
                        baseline.write(json.dumps(row) + "\n")
                    elif json.loads(baseline.readline()) != row:
                        raise AssertionError(f"{spec['profile']} CPI {count} 的非舍入字段不同")
                    validation_s += time.perf_counter() - tick
                    expected_times.append(float(result.input_block.pulse_times_s[-1]))
                    count += 1
                    del result
            finally:
                iterator.close()
    if count != spec["cpis"] or run.status != "completed":
        raise AssertionError("任务没有输出完整请求区间")
    if simulated and (root / "capture/INCOMPLETE").exists():
        raise AssertionError("模拟记录未提交")
    return dict(
        checked_cpis=count,
        max_relative_threshold_error=error,
        verification_s=validation_s,
        metrics=run.metrics,
        resource_plan=run.resource_plan,
        first_frame_end_s=expected_times[0],
        last_frame_end_s=expected_times[-1],
        products_equal=True,
    )


def worker(path):
    """独立进程的计时与 RSS；失败报告和监测线程在异常时也妥善结束。"""
    import psutil

    from radarforge.calibration import _code_identity

    path = Path(path)
    spec = json.loads(path.read_text())
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    result = dict(
        status="running", specification=spec, code=_code_identity(), process_id=process.pid
    )
    tick = time.perf_counter()
    try:
        result.update(execute(path.parent, spec), status="completed")
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stop.set()
        thread.join()
        result["wall_s"] = time.perf_counter() - tick
        result["sampled_peak_rss_bytes"] = peak[0]
        if result["status"] == "completed":
            result["excluding_verification_s"] = result["wall_s"] - result["verification_s"]
            metrics = result["metrics"]
            parts = {
                k: metrics[k]
                for k in [
                    "planning_s",
                    "source_open_s",
                    "read_s",
                    "processing_s",
                    "save_s",
                    "hash_s",
                    "checkpoint_s",
                ]
            }
            parts["verification_s"] = result["verification_s"]
            parts["other_s"] = result["wall_s"] - sum(parts.values())
            if parts["other_s"] < 0:
                raise AssertionError("成本重复计时")
            result["cost_parts_s"] = parts
        path.with_suffix(".report.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )


def draw(root, report):
    """端到端和 DSP 分开展示；重复运行画实际范围，不称为统计置信区间。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, (mode, profile) in zip(
        axes.ravel(),
        [(m, p) for m in ["replay", "simulation"] for p in ["wide-pd", "wide-fmcw"]],
        strict=True,
    ):
        rows = [
            x
            for x in report["runs"]
            if x["specification"]["mode"] == mode and x["specification"]["profile"] == profile
        ]
        for i, algorithm in enumerate(["direct", "rectangles"]):
            subset = [x for x in rows if x["specification"]["algorithm"] == algorithm]
            value = np.array(
                [[x["excluding_verification_s"], x["metrics"]["processing_s"]] for x in subset]
            )
            middle = np.median(value, axis=0)
            ax.bar(
                np.arange(2) + (i - 0.5) * 0.32,
                middle,
                0.32,
                label="二维直接卷积" if i == 0 else "分离矩形",
                yerr=np.array([middle - value.min(axis=0), value.max(axis=0) - middle]),
                capsize=3,
            )
        n = rows[0]["specification"]["cpis"]
        ax.set(
            title=f"{profile} · {'文件回放' if mode == 'replay' else '完整仿真保存'} · {n} CPI",
            xticks=[0, 1],
            xticklabels=["总时间（扣独立核验）", "后端 DSP/跟踪（总时间子项）"],
            ylabel="秒",
        )
        ax.legend(fontsize=9)
    fig.suptitle(
        "300 MHz · 四通道 · 同观测、同处理配置\n"
        "柱为独立进程中位数，误差线为重复极值；核验费用另存报告"
    )
    fig.supxlabel(
        f"RadarForge {report['code']['package_version']} · "
        f"{report['code']['python_sources_sha256'][:12]} · 10 GHz / 20 μs PRI / 64 脉冲 CPI",
        fontsize=8,
    )
    fig.savefig(root / "cfar-end-to-end.png", dpi=160)
    plt.close(fig)
    from matplotlib.colors import ListedColormap

    from radarforge._cfar_windows import training_sum

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    regions = np.zeros((11, 11), int)
    regions[:4] = 1
    regions[7:] = 2
    regions[4:7, :4] = 3
    regions[4:7, 7:] = 4
    regions[5, 5] = 5
    axes[0].imshow(
        regions,
        origin="lower",
        extent=(-5.5, 5.5, -5.5, 5.5),
        cmap=ListedColormap(["#eeeeee", "#8ecae6", "#90be6d", "#ffd166", "#b8a1d9", "#ef476f"]),
        vmin=0,
        vmax=5,
    )
    for text, x, y in [
        ("训练带 1", 0, -3.5),
        ("训练带 2", 0, 3.5),
        ("带 3", -3.5, 0),
        ("带 4", 3.5, 0),
        ("CUT", 0, 0),
    ]:
        axes[0].text(x, y, text, ha="center", va="center", fontsize=10)
    axes[0].set(
        title="四个不重叠矩形：灰色保护区不参与求和",
        xlabel="距离单元偏移",
        ylabel="Doppler 单元偏移",
    )
    power = np.ones((31, 31))
    power[14:17, 14:17] = 1e20
    mask = np.ones((11, 11))
    mask[4:7, 4:7] = 0
    sums = [
        convolve2d(power, mask, mode="same")[15, 15],
        training_sum(power, (5, 5), (1, 1))[15, 15],
        (
            convolve2d(power, np.ones((11, 11)), mode="same")
            - convolve2d(power, np.ones((3, 3)), mode="same")
        )[15, 15],
    ]
    values = np.asarray(sums) / mask.sum()
    axes[1].bar(["二维直接卷积", "分离矩形", "外窗减保护窗"], values)
    axes[1].axhline(1, color="black", linestyle="--", label="理论背景功率 = 1")
    for i, value in enumerate(values):
        axes[1].text(i, value, f"{value:.6g}", ha="center", va="bottom")
    axes[1].set(title="保护区功率 1e20、训练区功率 1", ylabel="中心 CUT 的背景估计")
    axes[1].legend(loc="lower left")
    fig.suptitle(
        "CFAR 数值稳定性 · 112 个训练格，9 个保护/CUT 格\n"
        "零值来自大数相减的消减误差；不是无噪声环境"
    )
    fig.supxlabel(
        f"源码 {report['code']['python_sources_sha256'][:12]} · "
        "合成诊断功率，无量纲 · 与正式耗时测量分开",
        fontsize=8,
    )
    fig.savefig(root / "cfar-window-stability.png", dpi=160)
    plt.close(fig)


def main():
    """对同一已保存宽带观测顺序启动对照进程，交替执行顺序。"""
    from radarforge.calibration import _code_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path)
    parser.add_argument("--replay-cpis", type=int, default=128)
    parser.add_argument("--simulation-cpis", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/cfar-cost"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if (
        args.capture_root is None
        or min(args.replay_cpis, args.simulation_cpis, args.repeats) < 1
        or args.simulation_cpis > args.replay_cpis
    ):
        parser.error("需要示例 44 产物目录、正整数规模，且仿真长度不大于回放长度")
    source_report = json.loads((args.capture_root / "report.json").read_text())
    if source_report.get("status") != "completed":
        parser.error("输入实验报告尚未完整完成")
    captures = {}
    for profile in ["wide-pd", "wide-fmcw"]:
        rows = [
            x
            for x in source_report["runs"]
            if x["specification"]["profile"] == profile
            and x["specification"]["branch"] == "baseline"
            and x["specification"]["cpis"] >= args.replay_cpis
        ]
        if not rows:
            parser.error(f"缺少足够长度的 {profile} 记录")
        n = min(x["specification"]["cpis"] for x in rows)
        captures[profile] = (args.capture_root / f"{profile}-{n}" / "capture").resolve()
    root = (args.output / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    script = Path(__file__).resolve()
    for name in [script.name, "44_long_capture.py", "42_record_scale.py"]:
        shutil.copyfile(script.with_name(name), root / name)
    shutil.copytree(
        script.parents[1] / "python/radarforge",
        root / "source/radarforge",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    report = dict(
        status="running",
        code=_code_identity(),
        generator_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        platform=platform.platform(),
        runs=[],
        source_report_sha256=hashlib.sha256(
            (args.capture_root / "report.json").read_bytes()
        ).hexdigest(),
        notice="仅 CFAR 核切换，其他代码与预算使用当前版本；文件缓存不清空；未测冷磁盘或实时输入",
    )

    def save():
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    save()
    print(root, flush=True)
    try:
        for mode, n in [("replay", args.replay_cpis), ("simulation", args.simulation_cpis)]:
            for profile in ["wide-pd", "wide-fmcw"]:
                for repeat in range(args.repeats):
                    for algorithm in (
                        ["direct", "rectangles"] if repeat % 2 == 0 else ["rectangles", "direct"]
                    ):
                        folder = root / f"{profile}-{mode}-{repeat}-{algorithm}"
                        folder.mkdir()
                        path = folder / "task.json"
                        spec = dict(
                            profile=profile,
                            mode=mode,
                            algorithm=algorithm,
                            repeat=repeat,
                            cpis=n,
                            capture=str(captures[profile]),
                            reference=str(root / f"{profile}-products.jsonl"),
                            write_reference=mode == "replay"
                            and repeat == 0
                            and algorithm == "direct",
                        )
                        path.write_text(json.dumps(spec))
                        with (folder / "run.log").open("w") as log:
                            subprocess.run(
                                [
                                    "uv",
                                    "run",
                                    "--no-sync",
                                    "python",
                                    str(script),
                                    "--worker",
                                    str(path),
                                ],
                                cwd=script.parents[1],
                                stdout=log,
                                stderr=log,
                                check=True,
                            )
                        item = json.loads(path.with_suffix(".report.json").read_text())
                        assert item["code"] == report["code"]
                        report["runs"].append(item)
                        save()
                        print(
                            mode,
                            profile,
                            repeat,
                            algorithm,
                            round(item["excluding_verification_s"], 3),
                            flush=True,
                        )
        draw(root, report)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
