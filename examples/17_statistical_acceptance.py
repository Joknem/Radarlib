"""完整雷达链的成对统计验收；保留首次观测、失败样例、参数和置信区间。"""

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np

from radarforge.io import EndOfStream, RecordedSource, save_recording
from radarforge.plotting import _setup_font
from radarforge.validation import (
    acceptance_cases,
    case_processors,
    run_case,
    run_weak_target_control,
)


def write_json(path, value):
    """只写普通 JSON，拒绝 NaN，保证失败记录也可由其他工具读取。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def sample_saver(root, case):
    """最多保存初次观测和一个任务失败观测；真值与标准观测目录独立。"""
    saved = {}

    def capture(block, reference, record):
        if block is None:
            return
        criterion = "all_resolved" if case.family == "angle" else "all_detected"
        failure = case.family != "false_alarm" and any(
            b["status"] != "ok" or not b["metrics"][criterion] for b in record["branches"].values()
        )
        reason = "first" if record["trial"] == 0 else "failure" if failure else None
        if reason is None or reason in saved:
            return
        directory = root / case.case_id / f"trial-{record['trial']:04}"
        directory.mkdir(parents=True)
        save_recording(directory / "input", block)
        write_json(directory / "evaluation.json", {"reference": reference, "record": record})
        saved[reason] = str(directory.relative_to(root))
        if record["trial"] == 0 and failure:
            saved["failure"] = saved["first"]

    return capture, saved


def probability_curve(ax, reports, event, title):
    """Wilson 误差棒以独立采集为分母，不以距离或角度格数缩小区间。"""
    names = list(reports[0]["summary"])
    x = np.array([r["case"]["snr_db"] for r in reports])
    for i, name in enumerate(names):
        summaries = [r["summary"][name]["probabilities"][event] for r in reports]
        values = np.array([s["rate"] for s in summaries])
        bounds = np.array([s["interval"] for s in summaries]).T
        ax.errorbar(
            x + (i - (len(names) - 1) / 2) * 0.3,
            values,
            yerr=np.maximum([values - bounds[0], bounds[1] - values], 0),
            marker="o",
            capsize=2,
            label=name,
            linewidth=1,
        )
    ax.set(
        title=title,
        xlabel="输入固定参考 SNR / dB",
        ylabel="成功概率及 95% Wilson 区间",
        ylim=(-0.04, 1.04),
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)


def weak_target_control(root, case, primary):
    """保存去掉弱目标后的首个同噪声对照；避免把强目标旁瓣命中解释成检出。"""

    def capture(block, reference, record):
        if record["trial"] == 0 and block is not None:
            directory = root / case.case_id / "without-weak"
            directory.mkdir(parents=True)
            save_recording(directory / "input", block)
            write_json(directory / "evaluation.json", {"reference": reference, "record": record})

    report = run_weak_target_control(case, primary, on_trial=capture)
    write_json(root / f"{case.case_id}-control.json", report)
    primary["weak_target_control"] = {
        "path": f"{case.case_id}-control.json",
        "contrasts": report["contrasts"],
        "summary": report["summary"],
    }


def plot_reports(root, reports, metadata):
    """科学图分别呈现任务成功、实际虚警和同观测角度谱，保留统计量区别。"""
    _setup_font()
    by_id = {r["case_id"]: r for r in reports}

    def stamp(fig):
        fig.supxlabel(
            f"RadarForge {metadata['version']} · 协议 1 · 独立试验 N={metadata['trials']}"
            f"；H0 验证 N={metadata['false_alarm_trials']} · 参数/种子/区间见同目录 JSON",
            fontsize=9,
        )

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for mode, ax in zip(("pd", "fmcw"), axes[:2], strict=True):
        selected = [r for r in reports if r["case_id"].startswith(f"{mode}-detect-")]
        if selected:
            probability_curve(ax, selected, "all_detected", f"{mode.upper()}：单目标检测")
    selected = [r for r in reports if r["case_id"].startswith("pd-angle-")]
    if selected:
        probability_curve(axes[2], selected, "all_resolved", "PD：检测且角度误差 ≤2°")
    fig.suptitle(
        f"RadarForge {metadata['version']} · 独立试验 N={metadata['trials']} · "
        "同次观测供所有算法使用；输入 SNR 不是图上峰值 dB"
    )
    stamp(fig)
    fig.savefig(root / "snr-probability.png", dpi=150)
    plt.close(fig)

    selected = [r for r in reports if r["case"]["family"] == "false_alarm"]
    if selected:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for i, name in enumerate(("CA", "OS", "CA-calibrated")):
            x = np.arange(len(selected)) + (i - 1) * 0.2
            for ax, category, key, center in (
                (axes[0], "probabilities", "cut_false_alarm", "rate"),
                (axes[1], "conditional_metrics", "map_false_alarm_fraction", "mean"),
            ):
                summaries = [r["summary"][name][category][key] for r in selected]
                values = np.array([s[center] for s in summaries])
                bounds = np.array([s["interval"] or [s[center]] * 2 for s in summaries]).T
                ax.errorbar(
                    x,
                    values,
                    yerr=np.maximum([values - bounds[0], bounds[1] - values], 0),
                    fmt="o",
                    capsize=3,
                    label=name,
                )
        for ax, title in zip(
            axes,
            ("固定 CUT：逐独立 CPI 的虚警概率", "全有效图：每 CPI 虚警比例的均值"),
            strict=True,
        ):
            ax.axhline(0.02, color="black", linestyle="--", label="名义 Pfa=0.02")
            ax.set(
                xticks=np.arange(len(selected)),
                xticklabels=[r["case_id"].replace("-h0-", "\n") for r in selected],
                ylabel="虚警率（线性）",
                title=title,
                ylim=(0, None),
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        fig.suptitle(
            f"标定 N={metadata['calibration_trials']}，独立验证 N="
            f"{metadata['false_alarm_trials']}；固定单元标定不保证全图均匀虚警"
        )
        stamp(fig)
        fig.savefig(root / "false-alarm.png", dpi=150)
        plt.close(fig)

    weak_cases = [r for r in reports if "weak_target_control" in r]
    if weak_cases:
        fig, axes = plt.subplots(
            1,
            len(weak_cases),
            figsize=(7 * len(weak_cases), 5),
            squeeze=False,
            constrained_layout=True,
        )
        for ax, report in zip(axes.flat, weak_cases, strict=True):
            case = next(c for c in acceptance_cases() if c.case_id == report["case_id"])
            source = RecordedSource(root / report["samples"]["first"] / "input")
            source.open()
            try:
                block = source.read()
            finally:
                source.close()
            for name, processor in case_processors(case).items():
                result = processor.process(block)
                d, _ = np.unravel_index(
                    result.detection_power.argmax(), result.detection_power.shape
                )
                ref = result.detection_power.max()
                if name == "CA":
                    ax.plot(
                        result.rdm.range_axis_m,
                        10 * np.log10(np.maximum(result.detection_power[d] / ref, 1e-8)),
                        color="black",
                        label="同一观测功率",
                    )
                threshold = result.cfar.threshold_power[d] / ref
                ax.plot(
                    result.rdm.range_axis_m,
                    10
                    * np.log10(
                        np.maximum(np.where(np.isfinite(threshold), threshold, np.nan), 1e-8)
                    ),
                    label=f"{name} 门限",
                )
                for point in result.detections:
                    if point.doppler_bin == d:
                        ax.plot(point.range_m, 10 * np.log10(point.power / ref), "x")
            for target in case.targets:
                ax.axvline(target.range_m, color="gray", linestyle=":")
            ax.set(
                title=f"{case.mode.upper()} 强弱目标：同一次观测与凝聚后检测 ×",
                xlabel="距离 / m",
                ylabel="相对同一观测峰值 / dB",
                xlim=(950, 1600),
                ylim=(-45, 3),
            )
            ax.legend(fontsize=9)
        fig.suptitle("功率差 20 dB；去弱目标同噪声对照概率另存 control.json，门内命中可能含旁瓣")
        stamp(fig)
        fig.savefig(root / "weak-target-thresholds.png", dpi=150)
        plt.close(fig)

    selected = [
        r
        for r in reports
        if r["case"]["family"] == "angle" and not r["case_id"].startswith("pd-angle-")
    ]
    if selected:
        names = ["Bartlett", "MVDR", "MUSIC", "MUSIC-SS", "Root-SS", "ESPRIT-SS"]
        values = np.full((len(selected), len(names)), np.nan)
        fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
        for i, report in enumerate(selected):
            for j, name in enumerate(names):
                if name in report["summary"]:
                    values[i, j] = report["summary"][name]["probabilities"]["all_resolved"]["rate"]
        im = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i, report in enumerate(selected):
            for j, name in enumerate(names):
                value = values[i, j]
                failures = report["summary"].get(name, {}).get("failed_trials", 0)
                text = (
                    "不支持"
                    if np.isnan(value)
                    else f"{value:.0%}" + (f"\n异常 {failures}" if failures else "")
                )
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black" if value > 0.6 or np.isnan(value) else "white",
                )
        ax.set(
            xticks=range(len(names)),
            xticklabels=names,
            yticks=range(len(selected)),
            yticklabels=[r["case_id"] for r in selected],
            title="完整任务成功率：检测到距离＋全部角度一对一误差≤2°＋无栅瓣歧义",
        )
        fig.colorbar(im, ax=ax, label="成功试验数 / 全部试验数（异常计失败）")
        stamp(fig)
        fig.savefig(root / "angle-matrix.png", dpi=150)
        plt.close(fig)

    # 从保存的实际 IQ 重跑，图中竖线仅供评估对照，不参与选峰。
    cases = {c.case_id: c for c in acceptance_cases()}
    figure_cases = [
        name
        for name in ("pd-coherent", "pd-two-velocities", "pd-mismatch", "pd-grating")
        if name in by_id
    ]
    if not figure_cases:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for name, ax in zip(figure_cases, axes.flat, strict=False):
        report = by_id[name]
        directory = root / report["samples"]["first"]
        source = RecordedSource(directory / "input")
        source.open()
        try:
            block = source.read()
            if isinstance(block, EndOfStream):
                raise ValueError("保存样例缺少观测")
        finally:
            source.close()
        for label, processor in case_processors(cases[name]).items():
            try:
                result = processor.process(block)
            except ValueError:
                continue  # 失败原因已保存在逐试验报告，不用伪造谱替代。
            if not result.angle_spectra:
                continue
            spectrum = result.angle_spectra[0]
            if spectrum.statistic == "angles":
                ax.plot(
                    spectrum.estimated_angles_deg,
                    [-43] * len(spectrum.estimated_angles_deg),
                    "x",
                    label=label,
                )
            else:
                ax.plot(
                    spectrum.scan_angles_deg,
                    10 * np.log10(np.maximum(spectrum.power / spectrum.power.max(), 1e-8)),
                    label=label,
                    linewidth=1,
                )
        for target in cases[name].targets:
            ax.axvline(target.azimuth_deg, color="black", linestyle=":", alpha=0.6)
        ax.set(
            title=f"{name} · 首次观测",
            xlabel="方位角 / °",
            ylabel="各谱相对自身峰值 / dB（非 SNR）",
            ylim=(-45, 2),
        )
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle("同一保存观测：相干性、协方差、失配与栅瓣；Root/ESPRIT 只显示角度候选")
    stamp(fig)
    fig.savefig(root / "observed-spectra.png", dpi=150)
    plt.close(fig)


def main():
    """生成完整矩阵；每完成一个场景即保存，末尾才写 complete=true。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--false-alarm-trials", type=int, default=512)
    parser.add_argument("--calibration-trials", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    cases = [c for c in acceptance_cases() if not args.case or c.case_id in args.case]
    if not cases or set(args.case) - {c.case_id for c in cases}:
        parser.error("case 名称不在固定场景矩阵中")
    if min(args.trials, args.false_alarm_trials) < 1 or args.calibration_trials < 49:
        parser.error("试验数必须正整数，Pfa=0.02 的标定至少需要 49 次")
    root = Path("artifacts/statistical-acceptance") / uuid4().hex[:12]
    root.mkdir(parents=True)
    metadata = {
        **vars(args),
        "version": version("radarforge"),
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "complete": False,
        "cases": [c.case_id for c in cases],
        "reading": {
            "snr-probability": "低 SNR 成功率应下降；PD/FMCW 处理增益不同，不能仅按输入 SNR 排名。",
            "false-alarm": "名义虚警率与实际值可能不同；先查相关性、训练窗和噪声谱形。",
            "angle-matrix": "零成功不等于程序异常；看失败数、漏检、秩亏、失配与歧义。",
            "observed-spectra": "相干双源可能需要空间平滑；栅瓣源于几何歧义，换算法不能消除。",
        },
    }
    write_json(root / "manifest.json", metadata)
    print(root.resolve(), flush=True)
    reports, start = [], perf_counter()
    for case in cases:
        capture, saved = sample_saver(root, case)
        report = run_case(
            case,
            trials=args.false_alarm_trials if case.family == "false_alarm" else args.trials,
            seed=args.seed,
            calibration_trials=args.calibration_trials,
            on_trial=capture,
        )
        report["samples"] = saved
        if case.family == "detection" and len(case.targets) == 2:
            weak_target_control(root, case, report)
        write_json(root / f"{case.case_id}.json", report)
        reports.append(report)
        print(
            json.dumps(
                {
                    "case": case.case_id,
                    "summary": {
                        k: {
                            "failed": v["failed_trials"],
                            "rates": {p: q["rate"] for p, q in v["probabilities"].items()},
                        }
                        for k, v in report["summary"].items()
                    },
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    plot_reports(root, reports, metadata)
    metadata.update(complete=True, elapsed_s=perf_counter() - start)
    write_json(root / "manifest.json", metadata)
    print(f"完成：{root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
