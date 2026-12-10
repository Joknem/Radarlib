"""对同一标准记录比较空间历史检查点 v1/v2 的成本，不改变雷达处理算法。"""

import argparse
import hashlib
import json
import platform
import runpy
import shutil
import subprocess
import uuid
from pathlib import Path
from unittest.mock import patch


def legacy_snapshot(self, state):
    """重演 rc5 的 v1 存储格式；只在独立实验进程替换 snapshot，不改恢复和处理。"""
    return {
        "version": 1,
        "signature": state["signature"],
        "next_id": state["next_id"],
        "frames": [
            {
                "frame_id": f.frame_id,
                "real": f.data.real.tolist(),
                "imag": f.data.imag.tolist(),
                "validity": f.validity.tolist(),
                "column_indices": f.column_indices.tolist(),
                "column_values": f.column_values.tolist(),
                "start_s": f.start_s,
                "end_s": f.end_s,
            }
            for f in state["frames"]
        ],
    }


def codec_worker(spec_path):
    """复用规模实验的完整产品摘要、RSS 监测和失败报告；不省略完整性校验。"""
    from radarforge import HistorySnapshotSelector

    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    worker = runpy.run_path(Path(__file__).with_name("42_record_scale.py"))["worker"]
    if spec["encoding"] == "legacy":
        with patch.object(HistorySnapshotSelector, "snapshot", legacy_snapshot):
            worker(spec_path)
    elif spec["encoding"] == "binary":
        worker(spec_path)
    else:
        raise ValueError("encoding 必须是 legacy 或 binary")


def draw(root, report):
    """展示总耗时、缓存体积及恢复费用；中位数不与各阶段独立中位数混加。"""
    import matplotlib.pyplot as plt
    import numpy as np

    from radarforge.plotting import _setup_font

    _setup_font()
    rows, sizes = report["runs"], report["cpis"]

    def select(mode, size, encoding, branch):
        return [
            r
            for r in rows
            if all(
                r["specification"][k] == v
                for k, v in dict(mode=mode, cpis=size, encoding=encoding, branch=branch).items()
            )
        ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, mode in enumerate(("pd", "fmcw")):
        for encoding, label in (("legacy", "v1 数字列表"), ("binary", "v2 二进制数组")):
            for col, (branch, key, scale) in enumerate(
                (
                    ("seed_cache", "wall_s", 1),
                    ("cached", "wall_s", 1),
                    ("seed_cache", "cache_bytes", 1024**2),
                )
            ):
                values = [
                    [r[key] / scale for r in select(mode, n, encoding, branch)] for n in sizes
                ]
                axes[row, col].plot(sizes, [np.median(v) for v in values], "o-", label=label)
                axes[row, col].fill_between(
                    sizes, [min(v) for v in values], [max(v) for v in values], alpha=0.15
                )
        for col, title in enumerate(
            ("全记录处理并建立缓存", "恢复至 75% 处并输出 2 CPI", "全部缓存体积")
        ):
            axes[row, col].set(
                title=f"{mode.upper()} · {title}",
                xlabel="记录 CPI 数",
                ylabel="MiB" if col == 2 else "墙钟耗时 / s",
                ylim=(0, None),
            )
            axes[row, col].legend(fontsize=9)
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        f"空间历史状态编码对照 · 实现 {report['code']['python_sources_sha256'][:12]}\n"
        "同一含噪观测与算法；4 通道 × 32 脉冲，3 CPI 历史；阴影为重复极值，文件缓存未清理"
    )
    fig.savefig(root / "checkpoint-cost.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), constrained_layout=True)
    for ax, mode in zip(axes, ("pd", "fmcw"), strict=True):
        chosen = []
        for encoding in ("legacy", "binary"):
            matches = sorted(
                select(mode, max(sizes), encoding, "cached"), key=lambda r: r["wall_s"]
            )
            chosen.append(matches[len(matches) // 2])
        bottom = np.zeros(2)
        for key, label in (
            ("restore_load_s", "检查点读取／JSON 解析"),
            ("restore_hash_s", "检查点整体摘要校验"),
            ("restore_decode_s", "采集状态解码"),
            ("restore_plugins_s", "处理器／跟踪恢复"),
            ("source_restore_s", "来源恢复及文件前缀校验"),
            ("processing_s", "DSP 与跟踪"),
            ("hash_and_verification_s", "观测与产品核验"),
            ("read_s", "读取与 CPI 组装"),
            ("other_s", "配置等其他成本"),
            ("checkpoint_s", "区间内状态写入"),
        ):
            values = np.array([r["cost_parts_s"][key] for r in chosen])
            ax.bar(["v1 数字列表", "v2 二进制数组"], values, bottom=bottom, label=label)
            bottom += values
        ax.set(
            title=f"{mode.upper()} · {max(sizes)} CPI 记录",
            ylabel="墙钟耗时 / s",
            ylim=(0, float(max(bottom)) * 1.15),
        )
        for position, total in enumerate(bottom):
            ax.text(position, total, f"{total:.3f} s", ha="center", va="bottom")
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("恢复成本：每个分支选择耗时居中的一次运行，柱高包含全部已测墙钟时间")
    fig.savefig(root / "checkpoint-restore-parts.png", dpi=160)
    plt.close(fig)


def main():
    """独立进程顺序运行并交替编码次序；输入只读，状态与报告写入新目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", type=Path, help="示例 42 的正式实验目录，保留原始观测和基准摘要"
    )
    parser.add_argument("--cpis", nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-interval", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("artifacts/checkpoint-cost"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        codec_worker(args.worker)
        return
    if (
        args.records is None
        or args.repeats < 1
        or args.cache_interval < 1
        or len(set(args.cpis)) != len(args.cpis)
        or any(n < 8 or args.cache_interval > 3 * n // 4 for n in args.cpis)
    ):
        parser.error("需指定记录目录、不同且至少 8 CPI 的规模、正重复数及可用缓存间隔")
    from radarforge.calibration import _code_identity

    script, records = Path(__file__).resolve(), args.records.resolve()
    reference = json.loads((records / "report.json").read_text())
    if reference["status"] != "completed":
        raise ValueError("原记录规模实验尚未完成")
    root = (args.output / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    write = runpy.run_path(script.with_name("42_record_scale.py"))["write"]
    for name in (script.name, "42_record_scale.py"):
        shutil.copyfile(script.with_name(name), root / name)
    # 归档实际核心源码，旧包和旧规模实验均不修改。
    shutil.copytree(
        script.parents[1] / "python/radarforge",
        root / "source/radarforge",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    report = {
        "status": "running",
        "code": _code_identity(),
        "platform": platform.platform(),
        "records": str(records),
        "cpis": sorted(args.cpis),
        "repeats": args.repeats,
        "cache_interval": args.cache_interval,
        "runs": [],
        "generator_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "reference_report_sha256": hashlib.sha256(
            (records / "report.json").read_bytes()
        ).hexdigest(),
        "limits": "当前实现仅切换历史 snapshot 格式；新进程非冷盘；不计解释器启动；不验证实时吞吐",
    }
    write(root / "report.json", report)
    print(root, flush=True)
    try:
        for mode in ("pd", "fmcw"):
            for n in sorted(args.cpis):
                original = records / f"{mode}-{n}"
                for repeat in range(args.repeats):
                    encodings = ("legacy", "binary") if repeat % 2 == 0 else ("binary", "legacy")
                    for encoding in encodings:
                        folder = root / f"{mode}-{n}-{encoding}-{repeat}"
                        folder.mkdir()
                        (folder / "capture").symlink_to(
                            original / "capture", target_is_directory=True
                        )
                        shutil.copyfile(
                            original / "baseline-products.json", folder / "baseline-products.json"
                        )
                        for branch, block in (("seed_cache", 127), ("cached", 31)):
                            spec = folder / f"{branch}.json"
                            write(
                                spec,
                                {
                                    "mode": mode,
                                    "cpis": n,
                                    "encoding": encoding,
                                    "repeat": repeat,
                                    "branch": branch,
                                    "block_pulses": block,
                                    "cache_interval": args.cache_interval,
                                },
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
                            if item["code"] != report["code"] or not item["products_equal"]:
                                raise ValueError("实现变化或数值输出不一致，不能认定性能验证通过")
                            report["runs"].append(item)
                            write(root / "report.json", report)
                            print(
                                f"{mode} {n} {encoding} {repeat} {branch}: {item['wall_s']:.3f}s",
                                flush=True,
                            )
        draw(root, report)
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write(root / "report.json", report)


if __name__ == "__main__":
    main()
