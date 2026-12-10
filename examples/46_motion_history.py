"""运动历史的完整 PD/FMCW 对照：同观测、显式先验、错误先验、回放与恢复。"""

import argparse
import copy
import hashlib
import json
import runpy
import uuid
from pathlib import Path

import numpy as np

from radarforge import MemorySource, RadarRun, save_recording
from radarforge.calibration import _code_identity
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.data import plain
from radarforge.evaluation import indexed_seed


def configuration(mode, pulses=512):
    """固定阵列坐标下一个笛卡尔移动目标；1 GHz/1 kHz 避免本例速度混叠。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["radar"] = dict(mode=mode, fc_hz=1e9, bandwidth_hz=20e6)
    if mode == "pd":
        cfg["radar"].update(
            pulse_width_s=4e-6,
            pri_s=1e-3,
            n_pulses=pulses,
            fs_adc_hz=40e6,
            n_fast_samples=512,
        )
    else:
        cfg["radar"].update(
            chirp_duration_s=20e-6,
            chirp_period_s=1e-3,
            n_chirps=pulses,
            fs_adc_hz=16e6,
        )
    cfg["array"].update(n_elements=8, spacing_m=299792458 / 1e9 / 2)
    cfg["geometry"] = {"model": "wideband"}
    cfg["targets"] = [{"trajectory": {"position_m": [600, 0, 0], "velocity_mps": [10, 200, 0]}}]
    cfg["noise"]["snr_db"] = -16
    cfg["run"] = {"cpi_pulses": 64}
    cfg["processor"].update(max_detections=4, group_detections=True)
    return cfg


def branches(config, block):
    """先验独立显式配置；错误先验分支验证补偿不是无条件改善。"""
    ranges = np.flatnonzero((block.range_axis_m >= 150) & (block.range_axis_m <= 1150)).tolist()
    result = {}
    for name in ("current", "fixed", "aligned", "adaptive", "mismatched"):
        cfg = copy.deepcopy(config)
        selector = dict(
            kind="history_snapshots",
            range_indices=ranges,
            history_cpis=1 if name == "current" else 4,
            min_cpis=1 if name == "current" else 2,
            max_age_s=0.3,
        )
        if name in {"aligned", "adaptive", "mismatched"}:
            selector.update(
                kind="motion_history_snapshots",
                trajectory={
                    "position_m": [600, 0, 0],
                    "velocity_mps": [10, 200 if name == "aligned" else 100, 0],
                },
                reference_time_s=0,
                range_gate_m=50,
                interpolation_half_width=12,
                # 上扫 FMCW 近似 R_app=R+fc/K·v；PD 当前采用几何距离近似。
                range_doppler_factor_s=0.001 if config["radar"]["mode"] == "fmcw" else 0,
            )
        if name == "adaptive":
            selector["consistency"] = {
                # 这组阈值允许噪声引起的短时变化，但会剔除错误运动先验
                # 造成的较旧、不再相干的历史前缀。它不是虚警率标定。
                "max_shape_distance": 0.25,
                "max_phase_spread_rad": 0.6,
                "max_power_deviation_db": 5.0,
                "min_cpis": 2,
            }
        cfg["plugins"] = {
            "snapshots": selector,
            "angle": dict(kind="spatial_angle", algorithm="music", n_sources=1),
            "association": dict(kind="angle_doppler_association"),
        }
        result[name] = cfg
    return result


def diagnostics(results):
    """在预先固定距离门内按接收功率取点；失败保留，真值只用于独立评分。"""
    records = []
    for result in results:
        time = float(np.mean(result.range_profiles.pulse_times_s))
        points = [p for p in result.detections if 250 <= p.range_m <= 950]
        point = max(points, key=lambda p: p.power) if points else None
        spatial = None
        if point is not None:
            spatial = plain(result.angle_spectra[result.detections.index(point)].spatial_metadata)
        history = (spatial or {}).get("snapshots", {}).get("selection", {}).get("history", {})
        angle = None if point is None else point.azimuth_deg
        truth = float(np.rad2deg(np.arctan2(200 * time, 600 + 10 * time)))
        records.append(
            dict(
                time_s=time,
                truth_deg=truth,
                angle_deg=angle,
                error_deg=None if angle is None else angle - truth,
                detected=point is not None,
                spatial=spatial,
                history_used_cpis=history.get("used_cpis"),
                history_discarded_cpis=len(history.get("discarded_frame_ids", [])),
            )
        )
    return records


def alignment_diagnostic(block, config, result):
    """保留首份观测的实际插值路径和跨通道互功率相位，供独立绘图。"""
    selector = build_run(config).processor.steps["snapshots"]
    state = selector.prepare({})
    for start in range(0, block.data.shape[1], 64):
        current = block.slice_pulses(start, start + 64)
        window = selector.observe(current, state, {})
    points = [p for p in result.detections if 250 <= p.range_m <= 950]
    if not points:
        return {"status": "no_detection"}
    point = max(points, key=lambda p: p.power)
    r = point.range_bin
    selected = selector.process(current, state, dict(spatial_history=window, range_bin=r))
    frame_phases, times, shifts, gains = [], [], [], []
    for item in selected.selection["history"]["frames"]:
        frame = next(f for f in window.frames if f.frame_id == item["frame_id"])
        raw = frame.data[:, :, window.range_indices.index(r)]
        aligned = window.read(r, [item])
        frame_phases.append(
            dict(
                time_s=float(np.mean(frame.column_values)),
                before_rad=float(np.angle(np.sum(raw[3] * raw[0].conj()))),
                after_rad=float(np.angle(np.sum(aligned[3] * aligned[0].conj()))),
            )
        )
        times.extend(item["column_values"])
        shifts.extend(np.asarray(item["source_range_bins"]) - r)
        gains.extend(item["white_range_noise_gain"])
    return dict(
        status="available",
        reference_time_s=window.target_time_s,
        times_s=times,
        source_shift_bins=shifts,
        white_noise_gain=gains,
        frame_phases=frame_phases,
    )


def run_case(mode, root, trials):
    """每个独立采集分成四条链；首份数据另外验证标准回放和检查点恢复。"""
    root.mkdir()
    fingerprint = runpy.run_path(str(Path(__file__).with_name("42_record_scale.py")))["fingerprint"]
    records = []
    for trial in range(trials):
        cfg = configuration(mode)
        cfg["simulation"]["noise_seed"] = indexed_seed(2026, mode, trial, "motion-history-v1")
        source = build_run(cfg).source
        block = source.radar.acquire(source.scene, **source.options).range_profiles
        configs = branches(cfg, block)
        products = {}
        for name, config in configs.items():
            processor = build_run(config).processor
            products[name] = list(
                RadarRun(
                    MemorySource(block, block_pulses=11), processor, cpi_pulses=64
                ).iter_results()
            )
        for name in products:
            for a, b in zip(products["current"], products[name], strict=True):
                np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
                np.testing.assert_array_equal(a.cfar.threshold_power, b.cfar.threshold_power)
                np.testing.assert_array_equal(a.cfar.detections, b.cfar.detections)
        records.append(
            dict(
                trial=trial,
                seed=cfg["simulation"]["noise_seed"],
                branches={name: diagnostics(values) for name, values in products.items()},
            )
        )
        if trial == 0:
            alignment = alignment_diagnostic(block, configs["aligned"], products["aligned"][-1])
            path = save_recording(root / "observations", [block], block_pulses=7)
            for name, config in configs.items():
                config["source"] = dict(kind="recorded", path=str(path.resolve()), block_pulses=13)
                (root / f"replay-{name}.json").write_text(
                    json.dumps(config, ensure_ascii=False, indent=2)
                )
                repeated = list(build_run(config, output=root / name).iter_results())
                assert [fingerprint(r) for r in repeated] == [
                    fingerprint(r) for r in products[name]
                ]
            cfg = copy.deepcopy(configs["aligned"])
            checkpoint = root / "checkpoint.json"
            cfg["run"]["checkpoint_path"] = str(checkpoint.resolve())
            iterator = build_run(cfg).iter_results()
            for _ in range(4):
                next(iterator)
            iterator.close()
            cfg["run"].pop("checkpoint_path")
            cfg["run"]["resume_from"] = str(checkpoint.resolve())
            cfg["source"]["block_pulses"] = 19
            resumed = list(build_run(cfg).iter_results())
            assert [fingerprint(r) for r in resumed] == [
                fingerprint(r) for r in products["aligned"][4:]
            ]
            shape = list(block.data.shape)
        print(mode, trial + 1, "/", trials, flush=True)
    paired = []
    for trial in records:
        valid = [
            i
            for i in range(1, 8)
            if all(trial["branches"][name][i]["angle_deg"] is not None for name in products)
        ]
        paired.append(
            dict(
                count=len(valid),
                errors_deg={
                    name: [trial["branches"][name][i]["error_deg"] for i in valid]
                    for name in products
                },
            )
        )
    report = dict(
        mode=mode,
        shape=shape,
        trials=trials,
        records=records,
        paired_post_warmup=paired,
        statistics={
            name: dict(
                total=8 * trials,
                assigned=sum(
                    r["angle_deg"] is not None for trial in records for r in trial["branches"][name]
                ),
                paired_cpis=sum(p["count"] for p in paired),
                paired_rmse_deg=float(
                    np.sqrt(np.mean([e * e for p in paired for e in p["errors_deg"][name]]))
                )
                if any(p["count"] for p in paired)
                else None,
                mean_history_cpis=(
                    float(np.mean(history_values))
                    if (
                        history_values := [
                            r["history_used_cpis"]
                            for trial in records
                            for r in trial["branches"][name]
                            if r["history_used_cpis"] is not None
                        ]
                    )
                    else None
                ),
                discarded_history_cpis=sum(
                    r["history_discarded_cpis"]
                    for trial in records
                    for r in trial["branches"][name]
                ),
            )
            for name in products
        },
        replay_and_restore_equal=True,
        alignment_diagnostic=alignment,
        independent_unit="full_acquisition",
    )
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def draw(root, report):
    """画实际估计、配对误差与插值路径，失败为断点，先验与真值分开标注。"""
    import matplotlib.pyplot as plt

    from radarforge.plotting import _setup_font

    _setup_font()
    labels = dict(
        current="当前 CPI",
        fixed="固定格历史",
        aligned="正确先验对齐",
        adaptive="自适应窗口",
        mismatched="半速先验对齐",
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, case in enumerate(report["cases"]):
        first = case["records"][0]["branches"]
        times = [r["time_s"] for r in first["current"]]
        axes[row, 0].plot(
            times, [r["truth_deg"] for r in first["current"]], "k--", label="独立真值"
        )
        for name, label in labels.items():
            axes[row, 0].plot(times, [r["angle_deg"] for r in first[name]], ".-", label=label)
        axes[row, 0].set(
            title=case["mode"].upper() + " · 首次采集",
            xlabel="CPI 中点时间 / s",
            ylabel="方位角 / °",
        )
        axes[row, 0].legend(fontsize=8)
        values = [case["statistics"][n]["paired_rmse_deg"] for n in labels]
        axes[row, 1].bar(list(labels.values()), values)
        for i, (name, value) in enumerate(zip(labels, values, strict=True)):
            stats = case["statistics"][name]
            axes[row, 1].text(
                i,
                value,
                f"{value:.3f}°\n赋角 {stats['assigned']}/{stats['total']}",
                ha="center",
                fontsize=8,
            )
            axes[row, 1].text(
                i,
                value * 0.82 if value else 0.01,
                f"窗 {stats['mean_history_cpis']:.1f}\n丢弃 {stats['discarded_history_cpis']}",
                ha="center",
                fontsize=7,
                color="dimgray",
            )
        axes[row, 1].set(
            ylabel="共同成功 CPI 的 RMSE / °",
            title=f"配对 {case['statistics']['current']['paired_cpis']} CPI；失败另计",
        )
    fig.suptitle("历史运动对齐 · 相同实际观测与检测 · 自适应一致性窗口与错误先验对照")
    fig.supxlabel(
        "1 GHz / 20 MHz / 8 阵元 / 64 脉冲 CPI / 输入固定参考 SNR −16 dB · "
        f"{report['code']['python_sources_sha256'][:12]}",
        fontsize=8,
    )
    fig.savefig(root / "motion-history-comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, case in enumerate(report["cases"]):
        data = case["alignment_diagnostic"]
        if data["status"] != "available":
            for ax in axes[row]:
                ax.text(0.5, 0.5, "当前采集没有可展示检测", ha="center")
            continue
        axes[row, 0].plot(data["times_s"], data["source_shift_bins"])
        axes[row, 0].axvline(data["reference_time_s"], color="black", linestyle="--")
        axes[row, 0].set(
            title=case["mode"].upper() + " · 实际距离读取位置", ylabel="相对当前格的偏移 / bin"
        )
        phases = data["frame_phases"]
        for field, label in [("before_rad", "固定格原始观测"), ("after_rad", "对齐后观测")]:
            axes[row, 1].plot(
                [f["time_s"] for f in phases], [f[field] for f in phases], ".-", label=label
            )
        axes[row, 1].set(title="通道 3 相对通道 0 的互功率相位", ylabel="相位 / rad")
        axes[row, 1].legend(fontsize=8)
        axes[row, 2].plot(data["times_s"], data["white_noise_gain"])
        axes[row, 2].set(title="插值对白色距离噪声的功率增益", ylabel="Σ|w|²（线性）")
        for ax in axes[row]:
            ax.set_xlabel("观测时间 / s")
    fig.suptitle(
        "同一实际 IQ 的对齐路径与相位 · 四帧历史 → 当前 CPI 中点\n"
        "噪声增益仅针对距离白噪声；脉压/加窗后的相关噪声需按实际协方差计算"
    )
    fig.supxlabel(
        f"12 点插值半宽 · 24 点 Lanczos 支撑 · {report['code']['python_sources_sha256'][:12]}",
        fontsize=8,
    )
    fig.savefig(root / "motion-history-alignment.png", dpi=160)
    plt.close(fig)
    # 自适应窗口的诊断不能只看平均保留帧数；逐帧图显示具体是哪一项
    # 一致性指标越过门限，以及策略如何只丢弃最旧的不连续前缀。
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, case in enumerate(report["cases"]):
        consistency = None
        for record in case["records"][0]["branches"]["adaptive"]:
            spatial = record.get("spatial") or {}
            history = spatial.get("snapshots", {}).get("selection", {}).get("history", {})
            candidate = history.get("consistency")
            if candidate and history.get("discarded_frame_ids"):
                consistency = candidate
                break
        if consistency is None:
            for ax in axes[row]:
                ax.text(0.5, 0.5, "没有可展示的一致性诊断", ha="center", va="center")
            continue
        frames = consistency["frames"]
        frame_ids = [f["frame_id"] for f in frames]
        kept = np.asarray([f.get("keep", False) for f in frames])
        policy = consistency["policy"]
        metrics = [
            ("shape_distance", "形状距离", policy["max_shape_distance"], False),
            ("phase_spread_rad", "相位扩散 / rad", policy["max_phase_spread_rad"], False),
            ("power_deviation_db", "功率偏差 / dB", policy["max_power_deviation_db"], True),
        ]
        for column, (field, label, limit, absolute) in enumerate(metrics):
            values = np.asarray([f.get(field, np.nan) for f in frames], float)
            if absolute:
                values = abs(values)
            axes[row, column].plot(frame_ids, values, "o-", color="#377eb8", label=label)
            axes[row, column].axhline(limit, color="#d62728", linestyle="--", label="门限")
            axes[row, column].scatter(
                np.asarray(frame_ids)[~kept], values[~kept], color="#d62728", zorder=3, label="剔除"
            )
            axes[row, column].scatter(
                np.asarray(frame_ids)[kept], values[kept], color="#2ca02c", zorder=3, label="保留"
            )
            axes[row, column].set(xlabel="历史帧编号", ylabel=label, title=case["mode"].upper())
            axes[row, column].legend(fontsize=8)
    fig.suptitle("运动历史一致性诊断 · 红色旧前缀被剔除，绿色连续后缀保留")
    fig.supxlabel(
        "比较对象为已完成运动对齐的实际 IQ；门限是观测一致性门限，不是虚警率",
        fontsize=9,
    )
    fig.savefig(root / "motion-history-consistency.png", dpi=160)
    plt.close(fig)


def main():
    """保留配置与身份，数值及回放验收结束后才标为 completed。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials 必须为正整数")
    root = Path("artifacts/motion-history") / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    source = Path(__file__).read_bytes()
    (root / Path(__file__).name).write_bytes(source)
    report = dict(
        status="running",
        code=_code_identity(),
        generator_sha256=hashlib.sha256(source).hexdigest(),
        cases=[],
    )
    for mode in ("pd", "fmcw"):
        report["cases"].append(run_case(mode, root / mode, args.trials))
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    draw(root, report)
    report["status"] = "completed"
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(root.resolve())


if __name__ == "__main__":
    main()
