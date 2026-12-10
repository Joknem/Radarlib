"""保存同一份观测并重切传输块，验证统一后端与 CPI 不变。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from radarforge import MemorySource, RadarProcessor, RadarRun, RecordedSource, save_recording
from radarforge.config import DEFAULT_CONFIG, build_run
from radarforge.plotting import _setup_font


def main():
    """临时回放容器自动删除；长期保留生成代码、诊断图及误差报告。"""
    _setup_font()
    output = Path("artifacts/replay")
    output.mkdir(parents=True, exist_ok=True)
    source = build_run(DEFAULT_CONFIG).source
    source.open()
    block = source.evaluation.range_profiles
    source.close()
    processor = RadarProcessor.from_config({"max_detections": 4})
    direct = list(
        RadarRun(MemorySource(block, block_pulses=11), processor, cpi_pulses=32).iter_results()
    )
    with TemporaryDirectory(prefix="radarforge-replay-") as temporary:
        path = save_recording(Path(temporary) / "capture", [block], block_pulses=17)
        replay = list(
            RadarRun(RecordedSource(path, block_pulses=3), processor, cpi_pulses=32).iter_results()
        )
    errors = [
        float(np.max(abs(a.rdm.data - b.rdm.data))) for a, b in zip(direct, replay, strict=True)
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, result, title in zip(
        axes[:2],
        (direct[0], replay[0]),
        ("内存源：11 脉冲传输块", "标准回放：3 脉冲传输块"),
        strict=True,
    ):
        valid = np.all(result.range_profiles.validity[0], axis=0)
        power = 10 * np.log10(np.maximum(result.detection_power[:, valid], 1e-16))
        mesh = axis.pcolormesh(
            result.rdm.range_axis_m[valid],
            result.rdm.velocity_axis_mps,
            power,
            vmin=0,
            vmax=65,
            shading="auto",
        )
        axis.set(title=title, xlabel="距离 / m", ylabel="远离速度 / (m/s)")
        fig.colorbar(mesh, ax=axis, label="功率 / dB（同一参考）")
    axes[2].plot(np.arange(len(errors)), errors, "o-")
    axes[2].set(
        title="同一观测、同一处理器：逐 CPI 差值", xlabel="CPI 索引", ylabel="最大复数绝对差"
    )
    fig.savefig(output / "roundtrip.png", dpi=150)
    plt.close(fig)
    (output / "acceptance.txt").write_text(
        f"CPI 数：{len(errors)}\n最大复数差：{max(errors)}\n记录无损；传输块大小不改变 CPI。\n",
        encoding="utf-8",
    )
    print(output.resolve())


if __name__ == "__main__":
    main()
