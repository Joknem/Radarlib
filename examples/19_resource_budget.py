"""独立进程测量工作数据预算、任务长度、RSS、保存和恢复成本。"""

import argparse
import hashlib
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path


def configuration(mode, pulses, budget_mib):
    """固定 CPI 与物理参数，只有任务长度和工作数据预算参与扫描。"""
    return {
        "source": {"kind": "simulation", "streaming": True, "block_pulses": 32},
        "radar": {
            "mode": mode,
            "fc_hz": 10e9,
            "bandwidth_hz": 1e6,
            "fs_adc_hz": 4e6,
            **(
                {"pulse_width_s": 4e-6, "pri_s": 32e-6, "n_pulses": pulses, "n_fast_samples": 64}
                if mode == "pd"
                else {"chirp_duration_s": 16e-6, "chirp_period_s": 32e-6, "n_chirps": pulses}
            ),
        },
        "array": {"n_elements": 2, "spacing_m": 299792458 / 10e9 / 2},
        "targets": [{"range_m": 300, "radial_velocity_mps": 8, "azimuth_deg": 20}],
        "frontend": {
            "waveform": {"kind": "waveform", "sample_full_period": True},
            "receiver": {"kind": "continuous_receiver", "taps": [0.25, 0.5, 0.25], "decimation": 2},
        },
        "noise": {
            "model": "snr",
            "snr_db": 8,
            "reference": "fixed",
            "reference_power": 1,
            "power_unit": "normalized",
        },
        "simulation": {"noise_seed": 2026, "retain_components": False},
        "processor": {"max_detections": 4, "group_detections": True},
        "run": {"cpi_pulses": 32, "memory_budget_bytes": budget_mib * 1024**2},
    }


def worker(specification):
    """每个算例独占新进程；采样线程只保留峰值，CPI 记录逐行落盘。"""
    import platform
    from importlib.metadata import version

    import numpy as np
    import psutil

    from radarforge.config import build_run

    spec = json.loads(Path(specification).read_text())
    root = Path(specification).parent
    config = spec["config"]
    if spec["save"]:
        config["source"]["record_boundary"] = str(root / "capture")
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    digest = hashlib.sha256()
    begin = time.perf_counter()
    with (root / "cpi-metrics.jsonl").open("w") as stream:

        def event(value):
            if value["type"] == "cpi":
                rss = process.memory_info().rss
                peak[0] = max(peak[0], rss)
                stream.write(
                    json.dumps(
                        {
                            "cpi": value["index"],
                            "rss_bytes": rss,
                            "elapsed_s": time.perf_counter() - begin,
                            **value["metrics"],
                        }
                    )
                    + "\n"
                )

        try:
            run = build_run(config, output=root / "run" if spec["save"] else None, on_event=event)
            if spec.get("resume_at"):
                run.checkpoint_path = root / "checkpoint.json"
                iterator = run.iter_results()
                for _ in range(spec["resume_at"]):
                    result = next(iterator)
                    digest.update(memoryview(np.ascontiguousarray(result.rdm.data)))
                    del result
                iterator.close()
                config["run"]["resume_from"] = str(run.checkpoint_path)
                resumed = build_run(config, on_event=event)
                for result in resumed.iter_results():
                    digest.update(memoryview(np.ascontiguousarray(result.rdm.data)))
                    del result
                summary = resumed.summary()
                summary_metrics = {**summary.metrics, "first_segment_s": run.elapsed_s}
            else:
                for result in run.iter_results():
                    digest.update(memoryview(np.ascontiguousarray(result.rdm.data)))
                    del result
                summary = run.summary()
                summary_metrics = summary.metrics
        finally:
            stop.set()
            watcher.join()
    try:
        import resource
        import sys

        os_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        os_peak *= 1 if sys.platform == "darwin" else 1024
    except ImportError:
        os_peak = None
    report = {
        "complete": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "radarforge": version("radarforge"),
            "numpy": np.__version__,
            "resource_planner_sha256": hashlib.sha256(
                (
                    Path(__file__).resolve().parents[1] / "python/radarforge/resources.py"
                ).read_bytes()
            ).hexdigest(),
        },
        "specification": spec,
        "baseline_rss_bytes": baseline,
        "sampled_peak_rss_bytes": peak[0],
        "os_peak_rss_bytes": os_peak,
        "elapsed_s": time.perf_counter() - begin,
        "resource_plan": summary.resource_plan,
        "metrics": summary_metrics,
        "rdm_sha256": digest.hexdigest(),
        "cpi_count": summary.cpi_count,
        "monitor_period_s": 0.01,
        "process_id": process.pid,
    }
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {"case": root.name, "cpi_count": summary.cpi_count, "elapsed_s": report["elapsed_s"]}
        )
    )


def draw(root, reports):
    """区分基线 RSS、峰值增量与规划工作集，不把三者混称内存上限。"""
    from importlib.metadata import version

    import matplotlib.pyplot as plt
    import numpy as np

    from radarforge.plotting import _setup_font

    _setup_font()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for mode in ("pd", "fmcw"):
        rows = [r for r in reports if r["specification"]["label"].startswith(mode + "-length")]
        sizes = [r["cpi_count"] for r in rows]
        axes[0].plot(
            sizes, [r["sampled_peak_rss_bytes"] / 2**20 for r in rows], "o-", label=mode.upper()
        )
        axes[1].plot(
            sizes,
            [(r["sampled_peak_rss_bytes"] - r["baseline_rss_bytes"]) / 2**20 for r in rows],
            "o-",
            label=mode.upper() + " RSS 增量",
        )
        axes[1].plot(
            sizes,
            [r["resource_plan"]["estimated_peak_working_bytes"] / 2**20 for r in rows],
            "--",
            label=mode.upper() + " 估算工作集",
        )
        axes[2].plot(sizes, [r["elapsed_s"] for r in rows], "o-", label=mode.upper())
    axes[0].set(
        xlabel="总 CPI 数", ylabel="独立进程峰值 RSS / MiB", title="包含解释器与库；保存全部 CPI"
    )
    axes[1].set(xlabel="总 CPI 数", ylabel="MiB", title="启动后的 RSS 增量与预算估算")
    axes[2].set(xlabel="总 CPI 数", ylabel="端到端耗时 / s", title="包含前端、DSP、保存与观测摘要")
    for ax in axes:
        ax.legend(fontsize=9)
        ax.set_ylim(bottom=0)
    fig.suptitle(
        f"RadarForge {version('radarforge')} · 10 GHz / 1 MHz · 2 通道 · 每 CPI 32 脉冲"
        " · RSS 10 ms 采样"
    )
    fig.savefig(root / "length-memory-time.png", dpi=150)
    plt.close(fig)
    selected = [
        r
        for r in reports
        if "budget" in r["specification"]["label"] or "resume" in r["specification"]["label"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    labels = [r["specification"]["label"] for r in selected]
    bottom = np.zeros(len(selected))
    for key, label in (
        ("source_open_s", "初始化"),
        ("read_s", "生成/读取与 CPI"),
        ("processing_s", "DSP"),
        ("save_s", "保存"),
        ("restore_prefix_s", "恢复前缀"),
        ("first_segment_s", "停止前运行"),
    ):
        values = np.array([r["metrics"].get(key, 0) for r in selected])
        axes[0].bar(labels, values, bottom=bottom, label=label)
        bottom += values
    axes[0].set(ylabel="耗时 / s", title="阶段计时；少量哈希/调度开销另计")
    axes[0].legend(fontsize=9)
    for report in selected:
        path = root / report["specification"]["label"] / "cpi-metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        axes[1].plot(
            [r["cpi"] for r in rows], [r["rss_bytes"] / 2**20 for r in rows], label=path.parent.name
        )
    axes[1].set(
        xlabel="CPI 编号", ylabel="当前进程 RSS / MiB", title="预算变化与恢复：同一观测结果摘要一致"
    )
    axes[1].legend(fontsize=9)
    fig.suptitle(
        f"RadarForge {version('radarforge')} · PD 1024 脉冲 · 相同 seed=2026 · 固定 CPI 和物理参数"
    )
    fig.savefig(root / "budget-and-resume.png", dpi=150)
    plt.close(fig)

    large = next((r for r in reports if r["specification"]["label"] == "pd-300mhz"), None)
    if large is not None:
        terms = large["resource_plan"]["terms_bytes"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        names = {
            "source_working": "前端块",
            "cpi_assembly": "CPI 组装",
            "dsp_and_products": "DSP 与产品",
            "detection": "检测",
            "serialization": "保存预留",
            "metadata_and_io_reserve": "其他预留",
        }
        axes[0].barh(list(names.values()), [terms[k] / 2**20 for k in names])
        axes[0].set(xlabel="估算工作数据 / MiB", title="固定 32 脉冲 CPI 的主要费用")
        axes[1].bar(
            ["启动 RSS", "采样峰值 RSS", "规划工作集", "配置预算"],
            [
                large["baseline_rss_bytes"] / 2**20,
                large["sampled_peak_rss_bytes"] / 2**20,
                large["resource_plan"]["estimated_peak_working_bytes"] / 2**20,
                large["resource_plan"]["budget_bytes"] / 2**20,
            ],
        )
        axes[1].set(
            ylabel="MiB（RSS 与工作集范围不同）",
            title=f"64 脉冲 / 不保存产品 / 总耗时 {large['elapsed_s']:.2f} s",
        )
        fig.suptitle(
            f"RadarForge {version('radarforge')} · 300 MHz / fs=600 MHz · 4 通道\n"
            "0.5 μs 脉宽 / 20 μs PRI"
        )
        fig.savefig(root / "large-scene-budget.png", dpi=150)
        plt.close(fig)


def main():
    """顺序启动独立 uv 子进程，产物保存到忽略目录，避免测量互相污染。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    root = (Path("artifacts/resource-budget") / uuid.uuid4().hex[:12]).resolve()
    root.mkdir(parents=True)
    cases = [
        {"label": f"{mode}-length-{p}", "config": configuration(mode, p, 48), "save": True}
        for mode in ("pd", "fmcw")
        for p in (128, 1024, 4096, 32768)
    ]
    cases += [
        {"label": f"pd-budget-{budget}", "config": configuration("pd", 1024, budget), "save": False}
        for budget in (20, 48)
    ]
    large = configuration("pd", 64, 1024)
    large["radar"].update(
        bandwidth_hz=300e6, fs_adc_hz=600e6, pulse_width_s=0.5e-6, pri_s=20e-6, n_fast_samples=12000
    )
    large["array"]["n_elements"] = 4
    large["frontend"]["receiver"]["decimation"] = 1
    cases.append({"label": "pd-300mhz", "config": large, "save": False})
    cases += [
        {
            "label": "pd-resume",
            "config": configuration("pd", 1024, 20),
            "save": False,
            "resume_at": 16,
        }
    ]
    reports = []
    for case in cases:
        directory = root / case["label"]
        directory.mkdir()
        spec = directory / "case.json"
        spec.write_text(json.dumps(case, ensure_ascii=False, indent=2))
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                str(Path(__file__).resolve()),
                "--worker",
                str(spec),
            ],
            check=True,
        )
        reports.append(json.loads((directory / "report.json").read_text()))
    comparable = [
        r
        for r in reports
        if r["specification"]["label"] in {"pd-budget-20", "pd-budget-48", "pd-resume"}
    ]
    assert len({r["rdm_sha256"] for r in comparable}) == 1
    draw(root, reports)
    (root / "report.json").write_text(
        json.dumps(
            {
                "complete": True,
                "reports": reports,
                "equal_result_hash_across_budget_and_resume": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(json.dumps({"output": str(root), "complete": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
