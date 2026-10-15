"""RadarForge 的最小科学绘图工具。

Matplotlib 是可选依赖；核心仿真模块不导入本文件，因此没有安装绘图库时
仍可运行数值模型和测试。
"""

from __future__ import annotations

from pathlib import Path

from .results import RDMResult


def plot_rdm(
    rdm: RDMResult,
    title: str,
    output: str | Path | None = None,
    dynamic_range_db: float = 45.0,
):
    """绘制带物理距离/速度坐标的 RDM，并可保存到输出路径。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=font_path).get_name()]
    plt.rcParams["axes.unicode_minus"] = False

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    power_db = rdm.power_db
    extent = [
        float(rdm.range_axis_m[0]),
        float(rdm.range_axis_m[-1]),
        float(rdm.velocity_axis_mps[0]),
        float(rdm.velocity_axis_mps[-1]),
    ]
    image = axis.imshow(
        power_db,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=-dynamic_range_db,
        vmax=0.0,
    )
    axis.set_title(title)
    axis.set_xlabel("距离 (m)")
    axis.set_ylabel("径向速度 (m/s，远离为正)")
    figure.colorbar(image, ax=axis, label="归一化功率 (dB)")
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160)
    return figure, axis
