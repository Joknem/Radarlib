"""CFAR 背景模型的独立 Monte Carlo 验收工具。

本模块只生成二维线性功率观测，用于比较 CA、OS 和上尾裁剪均值 CFAR
在声明的背景模型下的统计行为。它不是完整雷达前端，也不把二维图中的
相邻距离格当成独立试验；每次完整功率图才是一个统计重复单位。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .advanced import cfar_power_2d
from .evaluation import (
    binomial_summary,
    calibrate_threshold,
    independent_mean_summary,
    indexed_seed,
)

BACKGROUND_MODELS = (
    "iid_exponential",
    "correlated_gaussian",
    "structured_clutter",
    "range_varying",
)
METHODS = ("CA", "OS", "Trimmed")


@dataclass(frozen=True)
class CFARMatrixConfig:
    """固定一次 CFAR 背景矩阵验收的尺寸、窗口、样本量和目标假设。

    ``shape`` 使用 ``(doppler_bin, range_bin)``，``cut`` 是唯一的固定
    检测单元。标定和验证分别生成完整二维功率图；``target_power_ratio``
    只用于 H1 检测对照，不会进入 H0 门限标定。
    """

    shape: tuple[int, int] = (17, 161)
    training_cells: tuple[int, int] = (2, 8)
    guard_cells: tuple[int, int] = (1, 2)
    cut: tuple[int, int] = (8, 80)
    target_pfa: float = 0.02
    calibration_trials: int = 256
    validation_trials: int = 256
    trim_fraction: float = 0.25
    target_power_ratio: float = 18.0
    seed: int = 20261027

    def __post_init__(self):
        """在实验开始前拒绝无法形成完整训练窗的配置。"""
        if (
            len(self.shape) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 3 for v in self.shape)
            or len(self.cut) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in self.cut)
            or not 0 <= self.cut[0] < self.shape[0]
            or not 0 <= self.cut[1] < self.shape[1]
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in self.training_cells
            )
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.guard_cells)
            or not 0 < self.target_pfa < 1
            or not isinstance(self.calibration_trials, int)
            or self.calibration_trials < 16
            or not isinstance(self.validation_trials, int)
            or self.validation_trials < 1
            or not np.isfinite(self.trim_fraction)
            or not 0 <= self.trim_fraction < 1
            or not np.isfinite(self.target_power_ratio)
            or self.target_power_ratio <= 0
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("CFAR 矩阵配置非法")
        # 用零功率图只做几何检查；真正的有限性和训练区检查仍由检测核执行。
        probe = cfar_power_2d(
            np.ones(self.shape),
            training_cells=self.training_cells,
            guard_cells=self.guard_cells,
            method="ca",
            threshold_scale=1.0,
        )
        if not np.isfinite(probe.threshold_power[self.cut]):
            raise ValueError("cut 必须位于完整二维 CFAR 训练窗内")

    def describe(self) -> dict:
        """返回可直接写入 JSON 的普通 Python 配置。"""
        value = asdict(self)
        value["shape"] = list(self.shape)
        value["training_cells"] = list(self.training_cells)
        value["guard_cells"] = list(self.guard_cells)
        value["cut"] = list(self.cut)
        return value


def generate_background(
    model: str,
    rng: np.random.Generator,
    shape: tuple[int, int],
    cut: tuple[int, int],
) -> np.ndarray:
    """生成一个独立二维线性功率背景，不加入目标。

    - ``iid_exponential``：复高斯白噪声功率，作为 CA/OS 解析模型的基线。
    - ``correlated_gaussian``：距离和 Doppler 方向均有 AR 相关的复高斯功率。
    - ``structured_clutter``：训练窗左侧有局部强杂波脊，模拟污染而非白噪声。
    - ``range_varying``：距离向噪声底平滑变化，检验局部恒虚警假设。

    返回数组形状始终为 ``(doppler_bin, range_bin)``，单位为归一化线性功率。
    """
    if model not in BACKGROUND_MODELS:
        raise ValueError(f"未知背景模型：{model}")
    rows, cols = shape
    if model == "iid_exponential":
        power = rng.exponential(1.0, size=shape)
    elif model == "correlated_gaussian":
        innovation = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)
        state = np.empty_like(innovation)
        rho_range, rho_doppler = 0.82, 0.45
        state[:, 0] = innovation[:, 0]
        range_gain = np.sqrt(1.0 - rho_range**2)
        for index in range(1, cols):
            state[:, index] = rho_range * state[:, index - 1] + range_gain * innovation[:, index]
        doppler_gain = np.sqrt(1.0 - rho_doppler**2)
        for index in range(1, rows):
            state[index] = rho_doppler * state[index - 1] + doppler_gain * state[index]
        power = abs(state) ** 2
        power /= power.mean()
    elif model == "structured_clutter":
        base = rng.exponential(1.0, size=shape)
        range_axis = np.arange(cols, dtype=float)
        # 让强脊落在 CUT 左侧训练区，避开 CUT 和保护区本身。
        ridge_center = cut[1] - 8.0
        ridge = 24.0 * np.exp(-0.5 * ((range_axis - ridge_center) / 2.3) ** 2)
        doppler_texture = (
            1.0 + 0.25 * np.cos(2.0 * np.pi * (np.arange(rows) - cut[0]) / max(rows, 1))[:, None]
        )
        power = base * (1.0 + ridge[None, :]) * doppler_texture
    else:
        base = rng.exponential(1.0, size=shape)
        normalized = np.linspace(-0.5, 0.5, cols)
        scale = np.exp(1.1 * normalized)
        power = base * scale[None, :]
    return np.asarray(power, dtype=float)


def _detect(power, config: CFARMatrixConfig, method: str, threshold_scale: float):
    """执行一个分支并返回固定 CUT 与全图统计量。"""
    result = cfar_power_2d(
        power,
        training_cells=config.training_cells,
        guard_cells=config.guard_cells,
        method=method.lower(),
        pfa=None,
        threshold_scale=threshold_scale,
        trim_fraction=config.trim_fraction,
    )
    valid = np.isfinite(result.threshold_power)
    cut = config.cut
    return result, {
        "cut_event": bool(result.detections[cut]),
        "map_fraction": float(result.detections[valid].mean()),
        "background_at_cut": float(result.background_power[cut]),
        "threshold_at_cut": float(result.threshold_power[cut]),
    }


def _summary(events: list[bool], map_fractions: list[float], target_events: list[bool]):
    """按独立完整功率图汇总 H0/H1 事件和全图比例。"""
    return {
        "h0_cut_false_alarm": binomial_summary(int(sum(events)), len(events)),
        "h0_map_false_alarm_fraction": independent_mean_summary(map_fractions),
        "h1_cut_detection": binomial_summary(int(sum(target_events)), len(target_events)),
    }


def run_cfar_matrix(config: CFARMatrixConfig | None = None) -> dict:
    """运行四类背景、三类 CFAR 的独立标定与验证矩阵。

    每个 ``model`` 的每个 ``method`` 都使用自己的 H0 标定集；验证集使用
    不同具名随机流。报告中同时保留固定 CUT 虚警率、全图平均虚警比例和
    加入固定强度目标后的 CUT 检测率，不能将三者混成一个 Pfa。
    """
    config = CFARMatrixConfig() if config is None else config
    reports: dict[str, dict] = {}
    for model in BACKGROUND_MODELS:
        calibration_ratios = {method: [] for method in METHODS}
        first_background = None
        for trial in range(config.calibration_trials):
            rng = np.random.default_rng(indexed_seed(config.seed, model, trial, "calibration"))
            power = generate_background(model, rng, config.shape, config.cut)
            if first_background is None:
                first_background = power
            for method in METHODS:
                result, _ = _detect(power, config, method, threshold_scale=1.0)
                ratio = power[config.cut] / result.background_power[config.cut]
                if not np.isfinite(ratio) or ratio < 0:
                    raise ValueError(f"{model}/{method} 产生非法 CUT/背景比")
                calibration_ratios[method].append(float(ratio))
        calibration = {
            method: {
                **calibrate_threshold(values, pfa=config.target_pfa),
                "ratio_quantiles": {
                    str(q): float(np.quantile(values, q)) for q in (0.5, 0.9, 0.98)
                },
                "stream": "calibration",
            }
            for method, values in calibration_ratios.items()
        }
        events = {method: [] for method in METHODS}
        map_fractions = {method: [] for method in METHODS}
        target_events = {method: [] for method in METHODS}
        first_validation = None
        for trial in range(config.validation_trials):
            h0_rng = np.random.default_rng(indexed_seed(config.seed, model, trial, "validation_h0"))
            h0 = generate_background(model, h0_rng, config.shape, config.cut)
            h1_rng = np.random.default_rng(indexed_seed(config.seed, model, trial, "validation_h1"))
            h1 = generate_background(model, h1_rng, config.shape, config.cut)
            h1[config.cut] += config.target_power_ratio * max(float(h1.mean()), 1e-12)
            if first_validation is None:
                first_validation = {"h0": h0, "h1": h1}
            for method in METHODS:
                scale = calibration[method]["threshold_scale"]
                _, h0_stats = _detect(h0, config, method, scale)
                _, h1_stats = _detect(h1, config, method, scale)
                events[method].append(h0_stats["cut_event"])
                map_fractions[method].append(h0_stats["map_fraction"])
                target_events[method].append(h1_stats["cut_event"])
        method_reports = {}
        for method in METHODS:
            method_reports[method] = {
                "threshold_scale": calibration[method]["threshold_scale"],
                "summary": _summary(events[method], map_fractions[method], target_events[method]),
                "validation": {
                    "trials": config.validation_trials,
                    "stream_h0": "validation_h0",
                    "stream_h1": "validation_h1",
                    "cut_false_alarm_events": int(sum(events[method])),
                    "target_detection_events": int(sum(target_events[method])),
                },
            }
        reports[model] = {
            "calibration": calibration,
            "methods": method_reports,
            "first_sample": {
                "h0_cut_power": float(first_validation["h0"][config.cut]),
                "h1_cut_power": float(first_validation["h1"][config.cut]),
                "h0_map_mean": float(first_validation["h0"].mean()),
                "h1_map_mean": float(first_validation["h1"].mean()),
                "background_shape": list(config.shape),
                "background_models": [model],
            },
        }
    return {
        "schema_version": 1,
        "seed_algorithm": "radarforge-trial-seed-v1",
        "config": config.describe(),
        "background_models": list(BACKGROUND_MODELS),
        "methods": list(METHODS),
        "models": reports,
        "interpretation": (
            "每个背景/算法分支独立标定 threshold_scale；H0 固定 CUT 与全图比例的分母"
            "都是完整二维功率图。"
            "H1 只用于检验加入目标后的条件检测，不是虚警率。相关、结构化和距离变化背景的结果"
            "只适用于本报告的生成模型与参数。"
        ),
    }


def render_cfar_matrix(report: dict, output_dir: str | Path) -> list[Path]:
    """把矩阵报告渲染为中文科学图，返回实际生成的路径。"""
    import matplotlib.pyplot as plt

    from .plotting import _setup_font

    _setup_font()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    models = report["background_models"]
    methods = report["methods"]
    paths = []
    matrices = {}
    for metric, title, filename, ylabel in (
        ("h0_cut_false_alarm", "固定 CUT 虚警率", "false-alarm-rates.png", "验证集虚警率"),
        ("h1_cut_detection", "固定 CUT 目标检测率", "detection-rates.png", "验证集检测率"),
    ):
        matrix = np.array(
            [
                [
                    report["models"][model]["methods"][method]["summary"][metric]["rate"]
                    for method in methods
                ]
                for model in models
            ],
            dtype=float,
        )
        matrices[metric] = matrix
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        for row in range(len(models)):
            for col in range(len(methods)):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:.3f}",
                    ha="center",
                    va="center",
                    color="white",
                )
        ax.set(
            xticks=np.arange(len(methods)),
            xticklabels=methods,
            yticks=np.arange(len(models)),
            yticklabels=("独立指数", "相关高斯", "结构化杂波", "距离变化"),
            xlabel="CFAR 分支",
            ylabel="背景模型",
            title=f"RadarForge：{title}（独立完整功率图）",
        )
        fig.colorbar(image, ax=ax, label=ylabel)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.text(
            0.5,
            0.01,
            f"标定 Pfa={report['config']['target_pfa']}；"
            f"验证 N={report['config']['validation_trials']}；"
            "相邻距离格不扩大统计分母",
            ha="center",
            fontsize=9,
        )
        path = output / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    scales = np.array(
        [
            [report["models"][model]["methods"][method]["threshold_scale"] for method in methods]
            for model in models
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    image = ax.imshow(scales, cmap="magma", aspect="auto")
    for row in range(len(models)):
        for col in range(len(methods)):
            ax.text(col, row, f"{scales[row, col]:.2f}", ha="center", va="center", color="white")
    ax.set(
        xticks=np.arange(len(methods)),
        xticklabels=methods,
        yticks=np.arange(len(models)),
        yticklabels=("独立指数", "相关高斯", "结构化杂波", "距离变化"),
        xlabel="CFAR 分支",
        ylabel="背景模型",
        title="独立 H0 标定得到的 threshold_scale",
    )
    fig.colorbar(image, ax=ax, label="线性门限倍率")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.text(0.5, 0.01, "每个背景和算法分别标定；不能跨背景复用倍率", ha="center", fontsize=9)
    path = output / "threshold-scales.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths
