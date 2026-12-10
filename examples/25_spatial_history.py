"""跨 CPI 空间统计：完整 PD/FMCW、等距转向、历史时窗、回放和状态恢复。"""

import argparse
import copy
import json
import platform
import uuid
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radarforge import MemorySource, RadarRun, save_recording
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.evaluation import indexed_seed
from radarforge.plotting import _setup_font

CASES = ("pd-stationary", "fmcw-stationary", "pd-turning", "fmcw-turning")


def configuration(case):
    """等距转向是显式刚体圆周轨迹，仅用于检验历史平稳假设，不读取真值测角。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if case.startswith("pd"):
        cfg["radar"].update(n_pulses=128, pri_s=1e-3)
    else:
        cfg["radar"] = dict(
            mode="fmcw",
            fc_hz=10e9,
            bandwidth_hz=2e6,
            fs_adc_hz=8e6,
            chirp_duration_s=20e-6,
            chirp_period_s=1e-3,
            n_chirps=128,
        )
    cfg["targets"] = [dict(range_m=600, azimuth_deg=20, radial_velocity_mps=0)]
    if case.endswith("turning"):
        cfg["geometry"] = {"model": "wideband"}
        cfg["targets"] = [
            dict(
                trajectory={"position_m": [0, 0, 0]},
                body={
                    "angular_velocity_rad_s": [0, 0, 2],
                    "quaternion_xyzw": [
                        0,
                        0,
                        float(np.sin(np.deg2rad(10))),
                        float(np.cos(np.deg2rad(10))),
                    ],
                },
                local_m=[600, 0, 0],
            )
        ]
    cfg["noise"]["snr_db"] = -18
    cfg["run"] = {"cpi_pulses": 16}
    cfg["processor"].update(max_detections=4, group_detections=True)
    return cfg


def branches(cfg, ranges):
    """两分支共享观测和检测，MUSIC 单源是假设配置，非从场景自动读取。"""
    configs = {}
    for capacity in (1, 4):
        value = copy.deepcopy(cfg)
        value["plugins"] = {
            "snapshots": dict(
                kind="history_snapshots",
                mode="range_pulses",
                range_indices=ranges,
                history_cpis=capacity,
                min_cpis=1 if capacity == 1 else 2,
                max_age_s=0.1,
            ),
            "angle": dict(kind="spatial_angle", algorithm="music", n_sources=1),
            "association": dict(kind="angle_doppler_association"),
        }
        configs[str(capacity)] = value
    return configs


def evaluate(results, case):
    """按固定距离/速度门评价，漏检与未赋角保留；不按角误差选择检测。"""
    records = []
    for result in results:
        time = float(np.mean(result.range_profiles.pulse_times_s))
        truth = 20 + (np.rad2deg(2 * time) if case.endswith("turning") else 0)
        dr = float(np.diff(result.rdm.range_axis_m)[0])
        df = float(np.diff(result.rdm.doppler_axis_hz)[0])
        candidates = [
            p
            for p in result.detections
            if abs(p.range_m - 600) <= 2 * dr and abs(p.doppler_hz) <= df
        ]
        point = max(candidates, key=lambda p: p.power) if candidates else None
        angle = None if point is None else point.azimuth_deg
        spatial = None
        if point is not None:
            spectrum = result.angle_spectra[result.detections.index(point)]
            if spectrum is not None:
                spatial = spectrum.spatial_metadata
        records.append(
            dict(
                time_s=time,
                truth_deg=float(truth),
                angle_deg=angle,
                error_deg=None if angle is None else angle - float(truth),
                detected=point is not None,
                spatial=spatial,
            )
        )
    return records


def experiment(case, root, trials):
    """独立采集是统计单位，CPI 共享历史因此不当作独立 Monte Carlo 试验。"""
    root.mkdir()
    cfg = configuration(case)
    records = []
    for trial in range(trials):
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, case, trial, "spatial-history-v1")
        source = build_run(cfg).source
        block = source.radar.acquire(source.scene, **source.options).range_profiles
        ranges = list(range(63, 160)) if case.startswith("pd") else list(range(block.data.shape[2]))
        configs = branches(cfg, ranges)
        products = {}
        for name, config in configs.items():
            proc = build_run(config).processor
            products[name] = list(
                RadarRun(
                    MemorySource(block, block_pulses=7 if name == "1" else 11), proc, cpi_pulses=16
                ).iter_results()
            )
        for a, b in zip(products["1"], products["4"], strict=True):
            np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
            np.testing.assert_array_equal(a.cfar.threshold_power, b.cfar.threshold_power)
            np.testing.assert_array_equal(a.cfar.detections, b.cfar.detections)
        records.append(
            dict(
                trial=trial,
                seed=cfg["simulation"]["noise_seed"],
                branches={name: evaluate(value, case) for name, value in products.items()},
            )
        )
        if trial == 0:
            path = save_recording(root / "observations", [block], block_pulses=5)
            for name, config in configs.items():
                config["source"] = dict(kind="recorded", path=str(path.resolve()), block_pulses=13)
                (root / f"replay-{name}.json").write_text(
                    json.dumps(config, ensure_ascii=False, indent=2)
                )
                repeated = list(build_run(config, output=root / f"history-{name}").iter_results())
                assert [x.detections for x in repeated] == [x.detections for x in products[name]]
            checkpoint = root / "checkpoint.json"
            first = copy.deepcopy(configs["4"])
            first["run"]["checkpoint_path"] = str(checkpoint.resolve())
            iterator = build_run(first).iter_results()
            for _ in range(4):
                next(iterator)
            iterator.close()
            resumed = copy.deepcopy(configs["4"])
            resumed["run"]["resume_from"] = str(checkpoint.resolve())
            continued = list(build_run(resumed, output=root / "resumed").iter_results())
            assert [x.detections for x in continued] == [x.detections for x in products["4"][4:]]
            for i, x in enumerate(continued, start=4):
                np.testing.assert_array_equal(x.rdm.data, products["4"][i].rdm.data)
            (root / "resume.json").write_text(json.dumps(resumed, ensure_ascii=False, indent=2))
            shape = list(block.data.shape)
    stats = {}
    for name in ("1", "4"):
        # 对两个算法都排除预先声明的首帧暖机，仍报告全部 8 CPI 的覆盖率。
        errors = [
            [r["error_deg"] for r in t["branches"][name][1:] if r["error_deg"] is not None]
            for t in records
        ]
        all_records = [r for t in records for r in t["branches"][name]]
        stats[name] = dict(
            available=sum(r["angle_deg"] is not None for r in all_records),
            total=8 * trials,
            detected=sum(r["detected"] for r in all_records),
            conditional_rmse_deg=float(np.sqrt(np.mean([x * x for trial in errors for x in trial])))
            if any(errors)
            else None,
            per_trial_mean_square=[float(np.mean(np.square(e))) if e else None for e in errors],
        )
    report = dict(
        case=case,
        shape=shape,
        trials=trials,
        records=records,
        statistics=stats,
        first_replay_and_resume_equal=True,
        independent_unit="full_acquisition",
    )
    paired = []
    for trial in records:
        cells = [
            (a["error_deg"], b["error_deg"])
            for a, b in zip(trial["branches"]["1"][1:], trial["branches"]["4"][1:], strict=True)
            if a["error_deg"] is not None and b["error_deg"] is not None
        ]
        paired.append(
            {
                "paired_cpis": len(cells),
                "mean_square_deg2": np.mean(np.square(cells), axis=0).tolist() if cells else None,
            }
        )
    report["paired_post_warmup"] = paired
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "case": case,
                "statistics": {
                    k: {name: value for name, value in s.items() if name != "per_trial_mean_square"}
                    for k, s in stats.items()
                },
            }
        ),
        flush=True,
    )
    return report


def figures(reports, root):
    """展示固定网格历史的稳态效果与转向滞后；角度缺失用缺口表达。"""
    _setup_font()
    stamp = f"RadarForge {version('radarforge')} · 10 GHz / 2 MHz / 8 通道 / 每 CPI 16 脉冲"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, case in zip(axes.flat, CASES, strict=True):
        first = reports[case]["records"][0]["branches"]
        for name, label in [("1", "当前 CPI"), ("4", "最多 4 CPI 历史")]:
            ax.plot(
                [x["time_s"] for x in first[name]],
                [np.nan if x["angle_deg"] is None else x["angle_deg"] for x in first[name]],
                "o-",
                label=label,
            )
        ax.plot(
            [x["time_s"] for x in first["1"]],
            [x["truth_deg"] for x in first["1"]],
            "k:",
            label="独立评估真值",
        )
        ax.set(title=case, xlabel="CPI 中心时间 / s", ylabel="已关联方位 / °")
        ax.legend()
    fig.suptitle(stamp + "\n首个采集：历史提高样本量，也可能让运动角度滞后；断点为未赋角")
    fig.savefig(root / "history-angle-time.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax in axes:
        ax.set_xticks(range(8))
        ax.set_xlabel("当前 CPI 编号")
    history = reports["pd-stationary"]["records"][0]["branches"]["4"]
    incidence = np.zeros((8, 8))
    for i, item in enumerate(history):
        if item["spatial"] is not None and not item["spatial"]["snapshots"].get("status"):
            h = item["spatial"]["snapshots"]["selection"]["history"]
            for frame in h.get("frames", []):
                incidence[i, frame["frame_id"]] = 1
    axes[0].imshow(incidence, origin="lower", cmap="Blues", vmin=0, vmax=1)
    axes[0].set(
        xlabel="参与估计的历史 CPI", ylabel="当前 CPI", title="所选检测的实际历史；未就绪时不测角"
    )
    for name, label in [("1", "当前 CPI"), ("4", "最多 4 CPI 历史")]:
        count = []
        for item in reports["pd-stationary"]["records"][0]["branches"][name]:
            spatial = item["spatial"]
            count.append(0 if spatial is None else spatial["snapshots"].get("shape", [0, 0])[1])
        axes[1].plot(range(8), count, "o-", label=label)
    axes[1].set(title="空间样本列数；不是独立样本数", ylabel="快拍列数 K")
    axes[1].legend()
    fig.suptitle(stamp + "\nDoppler FFT 始终使用当前 16 脉冲；不改变速度分辨率")
    fig.savefig(root / "history-window.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for j, case in enumerate(CASES):
        pairs = [
            p["mean_square_deg2"]
            for p in reports[case]["paired_post_warmup"]
            if p["mean_square_deg2"] is not None
        ]
        for col, label, offset in [(0, "当前 CPI", -0.15), (1, "4 CPI 历史", 0.15)]:
            values = np.sqrt(np.asarray(pairs)[:, col]) if pairs else []
            # 全部场景沿用同一算法颜色，图例才可用于横向比较。
            color = ("tab:blue", "tab:orange")[col]
            axes[0].scatter(
                np.full(len(values), j + offset),
                values,
                alpha=0.5,
                color=color,
                label=label if j == 0 else None,
            )
            stats = reports[case]["statistics"][str(1 if col == 0 else 4)]
            axes[1].bar(
                j + offset,
                stats["available"] / stats["total"],
                width=0.3,
                color=color,
                label=label if j == 0 else None,
            )
    for ax in axes:
        ax.set_xticks(range(4), CASES, rotation=12)
        ax.legend()
    axes[0].set(ylabel="每次采集的配对角度 RMSE / °", title="仅比较暖机后双方均赋角的相同 CPI")
    axes[1].set(
        ylabel="赋角 CPI / 全部 CPI", ylim=(0, 1.1), title="漏检、暖机与关联拒绝均计入覆盖率"
    )
    fig.suptitle(
        stamp + f"\n每组 {reports['pd-stationary']['trials']} 次独立采集；历史 CPI 之间并非独立试验"
    )
    fig.savefig(root / "history-error-statistics.png", dpi=150)
    plt.close(fig)


def main():
    """生成标准观测及可从工作台重开的分支，结束后写完成标记。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=32)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/spatial-history") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    manifest = dict(
        complete=False,
        python=platform.python_version(),
        version=version("radarforge"),
        numpy=np.__version__,
        scipy=version("scipy"),
        cases=CASES,
        trials=args.trials,
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    reports = {c: experiment(c, root / c, args.trials) for c in CASES}
    figures(reports, root)
    manifest["complete"] = True
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(root.resolve(), flush=True)


if __name__ == "__main__":
    main()
