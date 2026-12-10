"""可选科学绘图：统一参考的功率图与期望噪声参考图。

绘图库仅在调用时加载。噪声参考图显示观测单元功率/期望噪声功率，
不把含噪观测量称为纯信号 SNR。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .results import BartlettResult, RDMResult, SignalComponents, SimulationResult


def _select_channel(data, variance, channel):
    """三维 RDM 必须显式选择接收通道，避免把通道轴误画成速度轴。"""
    if data.ndim == 3:
        if (
            isinstance(channel, bool)
            or not isinstance(channel, (int, np.integer))
            or not 0 <= channel < data.shape[0]
        ):
            raise ValueError("多通道 RDM 必须提供有效的 channel 索引")
        selected_variance = (
            None if variance is None else np.broadcast_to(variance, data.shape)[channel]
        )
        return data[channel], selected_variance
    if data.ndim != 2 or channel is not None:
        raise ValueError("二维 RDM 不设置 channel；三维 RDM 必须显式选择 channel")
    return data, variance


def _setup_font():
    """优先使用本机中文字体，支持 macOS、常见 Linux 和 Windows 路径。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for path in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=path).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False


def rdm_power_db(
    data: np.ndarray,
    *,
    reference_power: float | None = None,
    expected_noise_power: float | np.ndarray | None = None,
) -> np.ndarray:
    """计算绘图用 dB；两种参考互斥，分母始终是功率而不是幅度。

    reference_power 为统一功率参考；不提供时取该数组峰值，兼容旧图。
    expected_noise_power 为解析逐单元噪声方差，不接受负值；零方差单元
    返回 NaN（无定义），不得用极小数伪造巨大的噪声参考值。
    """
    power = np.abs(np.asarray(data)) ** 2
    if not power.size or not np.all(np.isfinite(power)):
        raise ValueError("data 必须有限且非空")
    if reference_power is not None and expected_noise_power is not None:
        raise ValueError("统一功率参考和噪声参考不能同时指定")
    if expected_noise_power is not None:
        denominator = np.broadcast_to(np.asarray(expected_noise_power, dtype=float), power.shape)
        if not np.all(np.isfinite(denominator)) or np.any(denominator < 0):
            raise ValueError("期望噪声功率必须是非负有限数")
        if not np.any(denominator > 0):
            raise ValueError("无噪声时不能绘制噪声参考图")
    else:
        denominator = (
            max(float(power.max()), np.finfo(float).tiny)
            if reference_power is None
            else reference_power
        )
        if not np.isscalar(denominator) or not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("reference_power 必须是正有限标量")
    ratio = np.full(power.shape, np.nan)
    np.divide(power, denominator, out=ratio, where=np.asarray(denominator) > 0)
    with np.errstate(divide="ignore"):
        return 10 * np.log10(ratio)


def plot_rdm(
    rdm: RDMResult,
    title: str,
    output: str | Path | None = None,
    dynamic_range_db: float = 45.0,
    *,
    reference_power: float | None = None,
    expected_noise_power: float | np.ndarray | None = None,
    limits_db: tuple[float, float] | None = None,
    axis=None,
    colorbar: bool = True,
    channel: int | None = None,
):
    """绘制 RDM，可显式设置统一功率参考或逐单元期望噪声参考。

    默认兼容旧相对峰值图；提供噪声参考时默认色域为 [-10, 45] dB。
    axis 可嵌入对照图，limits_db 让多个面板使用完全相同的色标范围。
    多接收通道结果必须用 channel 显式选阵元；二维旧结果保持 channel=None。
    """
    import matplotlib.pyplot as plt

    data, expected_noise_power = _select_channel(rdm.data, expected_noise_power, channel)
    _setup_font()
    if axis is None:
        figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    else:
        figure = axis.figure
    values = rdm_power_db(
        data, reference_power=reference_power, expected_noise_power=expected_noise_power
    )
    noise_referenced = expected_noise_power is not None
    low, high = limits_db or ((-10.0, 45.0) if noise_referenced else (-dynamic_range_db, 0.0))
    # 将两轴排序为升序并以半个频点扩展边界；避免 PD 降序速度轴翻转，
    # 同时使缩放后的栅格严格裁剪在坐标区内。
    displayed = np.where(np.isneginf(values), low, values)
    x_order, y_order = np.argsort(rdm.range_axis_m), np.argsort(rdm.velocity_axis_mps)
    x, y = rdm.range_axis_m[x_order], rdm.velocity_axis_mps[y_order]
    dx = (x[1] - x[0]) / 2 if len(x) > 1 else 0.5
    dy = (y[1] - y[0]) / 2 if len(y) > 1 else 0.5
    image = axis.imshow(
        displayed[np.ix_(y_order, x_order)],
        extent=[x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy],
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        vmin=low,
        vmax=high,
    )
    axis.set_title(title)
    axis.set_xlabel("距离 (m)")
    axis.set_ylabel("径向速度 (m/s，远离为正)")
    label = "单元功率 / 期望噪声功率 (dB)" if noise_referenced else "相对参考功率 (dB)"
    if colorbar:
        figure.colorbar(image, ax=axis, label=label)
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160)
    return figure, axis


def plot_rdm_components(
    result: SimulationResult,
    output: str | Path | None = None,
    *,
    targets: list[tuple[float, float]] | None = None,
    channel: int | None = None,
):
    """以相同参考绘制纯信号、纯噪声和接收 RDM 的两行对照。

    上排共用纯信号峰值（空场景退回接收峰值），下排共用解析噪声方差。
    无噪声时下排明确说明无定义。targets 是可选的 (距离 m, 径向速度 m/s)
    真值标记；它不是检测器输出，FMCW 距离耦合时峰值可偏离标记。
    三维结果必须显式提供 channel，SNR 色标仅对应所选阵元。
    """
    import matplotlib.pyplot as plt

    if "rdm" not in result.components:
        raise ValueError("需要 retain_components=True 才能绘制分量图")
    _setup_font()
    stage = result.components["rdm"]
    signal, variance = _select_channel(stage.signal, stage.expected_noise_power, channel)
    noise, _ = _select_channel(stage.noise, None, channel)
    received, _ = _select_channel(stage.received, None, channel)
    stage = SignalComponents(stage.stage, signal, noise, received, variance, stage.power_unit)
    peak = float(np.max(abs(stage.signal) ** 2))
    if peak == 0:
        peak = max(float(np.max(abs(stage.received) ** 2)), np.finfo(float).tiny)
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    suffix = "" if channel is None else f" · 接收通道 {channel}"
    figure.suptitle(f"{result.mode.upper()} RDM{suffix}：三列共用参考尺度，白色十字为目标真值")
    for col, (name, data) in enumerate(
        [("纯信号", stage.signal), ("本次噪声", stage.noise), ("接收结果", stage.received)]
    ):
        rdm = RDMResult(data, result.rdm.range_axis_m, result.rdm.velocity_axis_mps)
        plot_rdm(
            rdm,
            name + " · 统一功率参考",
            axis=axes[0, col],
            reference_power=peak,
            limits_db=(-65, 5),
            colorbar=False,
        )
        if np.any(np.asarray(stage.expected_noise_power) > 0):
            plot_rdm(
                rdm,
                name + " · 期望噪声参考",
                axis=axes[1, col],
                expected_noise_power=stage.expected_noise_power,
                limits_db=(-15, 45),
                colorbar=False,
            )
        else:
            axes[1, col].text(0.5, 0.5, "未启用噪声：噪声参考无定义", ha="center")
            axes[1, col].set_axis_off()
        if targets:
            for row in range(2):
                if axes[row, col].axison:
                    axes[row, col].plot(*np.asarray(targets).T, "+", color="white", markersize=9)
    for row, label in enumerate(["相对统一参考功率 (dB)", "单元功率 / 期望噪声功率 (dB)"]):
        if axes[row, 0].axison:
            figure.colorbar(axes[row, 0].images[0], ax=list(axes[row, :]), label=label)
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160)
    return figure, axes


def plot_bartlett(
    spectrum: BartlettResult,
    *,
    reference_power: float | None = None,
    label: str | None = None,
    axis=None,
    floor_db: float = -60.0,
):
    """绘制 Bartlett 功率谱，返回 (figure, axis)，不把功率谱标成 SNR。

    默认按本谱峰值归一化；多条曲线比较应显式传入同一个正 reference_power。
    零功率绘在显示下限，floor_db 只截断显示，不改变 BartlettResult。
    无信号时默认参考为 1，不从全零谱中报告目标。绘图库按需导入。
    """
    import matplotlib.pyplot as plt

    power = np.asarray(spectrum.power, dtype=float)
    angles = np.asarray(spectrum.scan_angles_deg, dtype=float)
    if (
        power.ndim != 1
        or power.size == 0
        or angles.shape != power.shape
        or not np.all(np.isfinite(power))
        or np.any(power < 0)
        or not np.all(np.isfinite(angles))
        or not np.isfinite(floor_db)
    ):
        raise ValueError("角度和功率必须为同形有限一维数组，功率非负，floor_db 有限")
    reference = (float(power.max()) or 1.0) if reference_power is None else reference_power
    if not np.isscalar(reference) or not np.isfinite(reference) or reference <= 0:
        raise ValueError("reference_power 必须为正有限标量")
    _setup_font()
    if axis is None:
        figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    else:
        figure = axis.figure
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(power / reference)
    axis.plot(angles, np.maximum(db, floor_db), label=label)
    axis.set_xlabel("方位角 (度，+x 朝 +y 为正)")
    axis.set_ylabel("相对参考功率 (dB)")
    axis.grid(alpha=0.25)
    return figure, axis
