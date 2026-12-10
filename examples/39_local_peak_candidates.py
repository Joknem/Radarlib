"""局部峰候选的完整链对照：同观测、同预算、新独立标定与验证流。

所有分支使用背景比排序、功率聚合，唯一成对差别是 connected/local_maxima。
半径固定为 (1,1) 个格，不根据验证结果调参。四分支不能算四倍独立试验。
"""

import argparse
import hashlib
import json
import runpy
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np

from radarforge import CandidateSelector
from radarforge.calibration import _code_identity
from radarforge.config import build_run
from radarforge.plotting import _setup_font

ENGINE = runpy.run_path(Path(__file__).with_name("37_detection_candidates.py"))
LABELS = ("single_connected", "single_peaks", "adaptive_connected", "adaptive_peaks")
NAMES = ("单通道／连通域", "单通道／局部峰", "白化检测／连通域", "白化检测／局部峰")
CALIBRATION_STREAM = "local-peak-candidates-calibration-v1"
VALIDATION_STREAM = "local-peak-candidates-validation-v1"
COLORS = ("#7c8592", "#cf8a29", "#397ec0", "#00887c")


def acquire(case, index, stream):
    """完整仿真一次，候选节点只消费实际检测；不读取真值或增大父单元预算。"""
    cfg, original, source = ENGINE["acquire"](case, index, stream)
    processors = {}
    for name, detector in (("single", "baseline"), ("adaptive", "adaptive")):
        for suffix, grouping in (("connected", "connected"), ("peaks", "local_maxima")):
            processors[f"{name}_{suffix}"] = original[detector].with_step(
                "candidates", CandidateSelector("background_ratio", "power", grouping, (1, 1))
            )
    return cfg, processors, source


def draw(root, report):
    """同时展示完整正确、父候选漏失和额外输出；未知失败保留分母和上界。"""
    import matplotlib.pyplot as plt

    _setup_font()
    labels = tuple(report.get("labels", LABELS))
    branch_names = tuple(report.get("branch_names", NAMES))
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    names = (
        "单目标",
        "纯噪声",
        "相关单目标",
        "相关纯噪声",
        "训练区含目标",
        "相干双目标",
        "相关双目标",
        "低参考 SNR",
        "非对称背景",
    )
    metrics = ("parent_gate_missed", "complete_correct", "extra_assigned")
    titles = ("父候选门内漏失", "完整正确率", "额外赋角率与单侧上界")
    for row, mode in enumerate(("pd", "fmcw")):
        cases = [case for case in report["cases"] if case["mode"] == mode]
        for col, (metric, title) in enumerate(zip(metrics, titles, strict=True)):
            ax = axes[row, col]
            for j, (label, name, color) in enumerate(
                zip(labels, branch_names, COLORS, strict=True)
            ):
                values = [c["summary"][label][metric]["rate"] for c in cases]
                y = np.array([np.nan if v is None else 100 * v for v in values])
                x = np.arange(len(cases)) + (j - 1.5) * 0.15
                ax.plot(x, y, "o", color=color, label=name, markersize=4)
                if metric == "extra_assigned":
                    upper = [
                        100 * c["summary"][label]["validation_upper"]["upper_bound"] for c in cases
                    ]
                    ax.vlines(x, y, upper, color=color, alpha=0.45)
                    missing = ~np.isfinite(y)
                    ax.plot(x[missing], np.asarray(upper)[missing], "x", color=color)
            ax.set(
                title=f"{mode.upper()}｜{title}",
                xticks=np.arange(len(cases)),
                xticklabels=names[: len(cases)],
                ylabel="独立 CPI 比例 / %",
                ylim=(-3, 103),
            )
            ax.tick_params(axis="x", rotation=40)
            ax.grid(alpha=0.2)
            if metric == "extra_assigned":
                ax.axhline(5, color="#ad4050", linestyle="--", linewidth=1)
                # 放大稀有事件上界；若含全失败或高错误率，自动扩展而非裁掉异常。
                highest = max(
                    (
                        100 * c["summary"][label]["validation_upper"]["upper_bound"]
                        for c in cases
                        for label in labels
                    ),
                    default=0,
                )
                ax.set_ylim(-0.3, max(10, highest * 1.1))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        report.get("experiment_title", "局部峰与连通域")
        + "：同一观测、最多 4 个父单元、各自重新标定"
    )
    fig.text(
        0.5,
        0.015,
        "10 GHz / 2 MHz / 8 通道 / 32 脉冲；半径 (1,1) 格；固定功率参考 −20 dB，低参考 −35 dB\n"
        f"每场景标定 {report['calibration_trials']}、验证 {report['trials']}；"
        f"版本 {report['version']}；生成 {report['script_sha256'][:8]}；"
        f"绘制 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}；"
        "前五类上界 99%，其余 95%；同观测分支不增加样本量",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(root / f"{report.get('plot_prefix', 'local-peak')}-validation.png", dpi=160)
    plt.close(fig)


def draw_mechanism(root, report):
    """预先固定 PD 训练区含目标、FMCW 双目标的首份验证观测，标出筛选位置。"""
    import matplotlib.pyplot as plt

    _setup_font()
    labels = tuple(report.get("labels", LABELS))
    branch_names = tuple(report.get("branch_names", NAMES))
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for row, case in enumerate(("pd-single-contaminated", "fmcw-two")):
        folder = root / "observations" / case
        for col, (label, name) in enumerate(zip(labels, branch_names, strict=True)):
            cfg = json.loads((folder / f"{label}.json").read_text())
            out = list(build_run(cfg).iter_results())[0]
            ax = axes[row, col]
            ranges, velocity = out.rdm.range_axis_m, out.rdm.velocity_axis_mps
            ax.pcolormesh(
                ranges,
                velocity,
                out.cfar.detections,
                shading="nearest",
                cmap="Greys",
                vmin=0,
                vmax=1,
                alpha=0.3,
            )
            d, r = out.candidate_selection.indices.T
            ax.scatter(
                ranges[r],
                velocity[d],
                s=65,
                facecolors="none",
                edgecolors="#b14b5f",
                linewidths=1.5,
                label="保留父单元",
            )
            middle = np.mean(out.input_block.pulse_times_s)
            for i, target in enumerate(cfg["targets"]):
                ax.scatter(
                    target["range_m"] + target["radial_velocity_mps"] * middle,
                    target["radial_velocity_mps"],
                    marker="*",
                    s=65,
                    color="#148378",
                    label="真值（仅评估）" if i == 0 else None,
                )
            for point in out.detections:
                if point.azimuth_deg is not None:
                    ax.annotate(
                        f"{point.azimuth_deg:g}°",
                        (point.range_m, point.velocity_mps),
                        xytext=(3, 8 + 11 * (point.component_index or 0)),
                        textcoords="offset points",
                        fontsize=7,
                    )
            selection = out.candidate_selection
            ax.set(
                title=f"{case.split('-')[0].upper()}｜{name}\n"
                f"格 {selection.raw_cell_count} → 峰 {selection.candidate_count}"
                f" → 保留 {len(d)}",
                xlabel="距离 / m",
                ylabel="速度 / (m/s)",
            )
            ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("灰色：原始 CFAR 格；红圈：进入测角的候选；角度文字：通过末级门限的方向")
    fig.text(
        0.5,
        0.015,
        "每种检测器的原始掩码不随候选方法改变；首份观测预先固定，不能代表总体性能。\n"
        f"8 通道 / 32 脉冲 / 2 MHz；RadarForge {report['version']}；"
        f"生成脚本 {report['script_sha256'][:8]}",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(root / f"{report.get('plot_prefix', 'local-peak')}-mechanism.png", dpi=160)
    plt.close(fig)


def main(*, profile=None):
    """先冻结全部标定再读取验证流；后续实验显式传入分支、种子流和生成器配置。"""
    settings = dict(
        acquisition=acquire,
        labels=LABELS,
        branch_names=NAMES,
        calibration_stream=CALIBRATION_STREAM,
        validation_stream=VALIDATION_STREAM,
        script_path=Path(__file__),
        output=Path("artifacts/local-peak-candidates"),
        plot_prefix="local-peak",
        experiment_title="局部峰与连通域",
        parameters={
            "metric": "background_ratio",
            "group_metric": "power",
            "peak_radius": [1, 1],
            "max_detections": 4,
        },
    )
    if profile is not None:
        if set(profile) - set(settings):
            raise ValueError("未知实验配置字段")
        settings.update(profile)
    acquisition, labels = settings["acquisition"], settings["labels"]
    script_path = settings["script_path"]
    parser = argparse.ArgumentParser(description=settings["experiment_title"])
    parser.add_argument("--calibration-trials", type=int, default=256)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--output", type=Path, default=settings["output"])
    args = parser.parse_args()
    if args.calibration_trials < 128 or args.trials < 1:
        parser.error("五场景标定至少 128 次，验证至少 1 次")
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    sources = root / "generation-source"
    sources.mkdir()
    hashes = {}
    for name in dict.fromkeys(
        (
            "33_weighted_components.py",
            "37_detection_candidates.py",
            Path(__file__).name,
            script_path.name,
        )
    ):
        content = Path(__file__).with_name(name).read_bytes()
        (sources / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    report = dict(
        status="running",
        calibration_trials=args.calibration_trials,
        trials=args.trials,
        version=version("radarforge"),
        code_identity=_code_identity(),
        script_sha256=hashes[script_path.name],
        generation_sources=hashes,
        labels=list(labels),
        branch_names=list(settings["branch_names"]),
        parameters=settings["parameters"],
        plot_prefix=settings["plot_prefix"],
        experiment_title=settings["experiment_title"],
        seed_streams={
            "calibration": settings["calibration_stream"],
            "validation": settings["validation_stream"],
        },
        calibration={},
        cases=[],
    )
    write = ENGINE["write"]
    write(root / "report.json", report)
    print(root, flush=True)
    try:
        for mode in ("pd", "fmcw"):
            report["calibration"][mode] = ENGINE["calibrate"](
                mode,
                args.calibration_trials,
                root,
                acquisition=acquisition,
                labels=labels,
                stream=settings["calibration_stream"],
                script_path=script_path,
            )
            write(root / "report.json", report)
        for mode in ("pd", "fmcw"):
            for suffix in ENGINE["SCENARIOS"]:
                case = f"{mode}-{suffix}"
                records = []
                for index in range(args.trials):
                    try:
                        records.append(
                            ENGINE["trial"](
                                case,
                                index,
                                report["calibration"][mode],
                                root / "observations" / case if index == 0 else None,
                                acquisition=acquisition,
                                stream=settings["validation_stream"],
                            )
                        )
                    except Exception as exc:
                        records.append({"trial": index, "error": f"{type(exc).__name__}: {exc}"})
                in_scope = suffix in ENGINE["NULLS"]
                report["cases"].append(
                    dict(
                        mode=mode,
                        case=case,
                        in_scope=in_scope,
                        records=records,
                        summary=ENGINE["summarize"](records, in_scope, labels=labels),
                    )
                )
                write(root / "report.json", report)
                print(
                    f"validation {case}: {len(records)}; "
                    f"failures {sum('error' in r for r in records)}",
                    flush=True,
                )
        _code_identity.cache_clear()
        if _code_identity() != report["code_identity"]:
            raise RuntimeError("运行期间核心实现或依赖改变，不能将混合身份标为完成")
        draw(root, report)
        draw_mechanism(root, report)
        report["status"] = "completed"
        write(root / "report.json", report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write(root / "report.json", report)
        raise


if __name__ == "__main__":
    main()
