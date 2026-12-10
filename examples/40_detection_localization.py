"""重演已标定数据中的高分错误：比较原始功率与自适应统计量的速度峰。

这是对既有失败的事后机制诊断，不是新的独立验证，不调整原报告或门限。
固定检查 FMCW 训练区含目标场景的 1400 m 目标，仅评估器读取该真值。
"""

import argparse
import hashlib
import json
import runpy
import uuid
from pathlib import Path

import numpy as np

from radarforge import CandidateSelector
from radarforge.calibration import _code_identity
from radarforge.plotting import _setup_font

ENGINE = runpy.run_path(Path(__file__).with_name("37_detection_candidates.py"))
CASE = "fmcw-single-contaminated"


def diagnose(certificate, *, limit=8):
    """按已保存分数确定样例，使用原种子重演，保留不同实现的身份说明。"""
    values = certificate["scores"][CASE]
    order = sorted(
        (i for i, value in enumerate(values) if value is not None), key=lambda i: (-values[i], i)
    )[:limit]
    rows = []
    for index in order:
        cfg, processors, source = ENGINE["acquire"](
            CASE, index, certificate["provenance"]["stream"]
        )
        if cfg["simulation"]["noise_seed"] != certificate["provenance"]["seeds"][CASE][index]:
            raise ValueError("重演种子不匹配，不能诊断该归档")
        declared = {**cfg, "simulation": {**cfg["simulation"]}}
        declared["simulation"].pop("noise_seed")
        if declared != certificate["scope"][CASE]["configuration"]:
            raise ValueError("当前场景生成器与归档场景不同，需使用匹配的生成源码")
        out = processors["adaptive"].process(source.input_block)
        alternatives = {
            metric: processors["adaptive"]
            .with_step("candidates", CandidateSelector("background_ratio", metric, "local_maxima"))
            .process(source.input_block)
            for metric in ("power", "received_power")
        }
        target = next(t for t in cfg["targets"] if t["range_m"] == 1400)
        truth_range = target["range_m"] + target["radial_velocity_mps"] * np.mean(
            source.input_block.pulse_times_s
        )
        r = int(np.argmin(abs(out.rdm.range_axis_m - truth_range)))
        power, beta = out.detection_power[:, r], out.cfar.background_power[:, r]
        ratio = np.divide(power, beta, out=np.zeros_like(power), where=beta > 0)
        curves = {
            "mean_channel_power": np.mean(abs(out.rdm.data[:, :, r]) ** 2, axis=0),
            "adaptive_power": power,
            "adaptive_ratio": ratio,
        }
        rows.append(
            dict(
                trial=index,
                seed=cfg["simulation"]["noise_seed"],
                archived_extra_score_db=values[index],
                distance_m=float(out.rdm.range_axis_m[r]),
                true_velocity_mps=target["radial_velocity_mps"],
                velocity_axis_mps=out.rdm.velocity_axis_mps.tolist(),
                curves={name: curve.tolist() for name, curve in curves.items()},
                peak_velocity_mps={
                    name: float(out.rdm.velocity_axis_mps[np.argmax(curve)])
                    for name, curve in curves.items()
                },
                candidate_comparison={
                    metric: {
                        name: assessment[name]
                        for name in (
                            "parent_gate_missed",
                            "complete_correct",
                            "extra_assigned",
                            "max_extra_ratio_db",
                            "selection",
                            "points",
                        )
                    }
                    for metric, alternative in alternatives.items()
                    for assessment in [ENGINE["score"](alternative, cfg["targets"])]
                },
            )
        )
    return dict(
        scope="旧标定集中最高的额外输出分数；事后诊断，不增加独立样本或改签门限",
        case=CASE,
        archived_code=certificate["code"],
        current_code=_code_identity(),
        rows=rows,
    )


def draw(root, report):
    """每条曲线各自归一化，只比较峰位和谱形，不能据纵轴判断 SNR 或绝对增益。"""
    import matplotlib.pyplot as plt

    _setup_font()
    rows = report["rows"]
    nrows = max(1, (len(rows) + 3) // 4)
    fig, axes = plt.subplots(nrows, 4, figsize=(18, 3.5 * nrows + 1), squeeze=False)
    names = dict(
        mean_channel_power="实际通道平均功率",
        adaptive_power="白化功率",
        adaptive_ratio="白化背景比",
    )
    for ax, row in zip(axes.flat, rows, strict=False):
        for name, values in row["curves"].items():
            curve = np.asarray(values)
            # 零或不可用位置留空，不跨无效位置造出一条谱线。
            valid = curve > 0
            db = np.full(curve.shape, np.nan)
            db[valid] = 10 * np.log10(curve[valid] / curve.max())
            (line,) = ax.plot(row["velocity_axis_mps"], db, label=names[name])
            peak = int(np.argmax(curve))
            ax.scatter(row["velocity_axis_mps"][peak], db[peak], s=25, color=line.get_color())
        ax.axvline(
            row["true_velocity_mps"], color="#a1435a", linestyle="--", label="真值（仅评估）"
        )
        ax.set(
            title=f"归档 #{row['trial']}｜距离格 {row['distance_m']:.1f} m\n"
            f"原始峰 {row['peak_velocity_mps']['mean_channel_power']:.2f} / "
            f"白化峰 {row['peak_velocity_mps']['adaptive_power']:.2f} m/s",
            xlabel="速度 / (m/s)",
            ylabel="各自峰值归一化 / dB",
            xlim=(-40, 60),
            ylim=(-45, 2),
        )
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(rows) :]:
        ax.set_visible(False)
    if rows:
        axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("检测统计量的峰不必位于接收功率峰：归档中分数最高的八个失败重演")
    fig.text(
        0.5,
        0.015,
        "FMCW / 10 GHz / 2 MHz / 8 通道 / 32 Chirp；每条曲线各自归一化，纵轴不是 SNR。\n"
        f"当前实现 {report['current_code']['python_sources_sha256'][:8]}；"
        f"归档实现 {report['archived_code']['python_sources_sha256'][:8]}；"
        "事后诊断，不作总体性能证据。",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(root / "detection-localization.png", dpi=160)
    plt.close(fig)


def main():
    """报告和采集脚本另存新目录，保持输入标定文件字节不变。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/detection-localization"))
    args = parser.parse_args()
    original = args.calibration.read_bytes()
    report = diagnose(json.loads(original))
    report.update(
        calibration_path=str(args.calibration.resolve()),
        calibration_sha256=hashlib.sha256(original).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    root = args.output / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    sources = root / "generation-source"
    sources.mkdir()
    for name in ("33_weighted_components.py", "37_detection_candidates.py", Path(__file__).name):
        (sources / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    ENGINE["write"](root / "report.json", report)
    draw(root, report)
    print(root)


if __name__ == "__main__":
    main()
