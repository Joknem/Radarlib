"""检测单元到父记录的可替换筛选；分数来自实际观测，不使用目标真值。"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, maximum_filter

from .data import readonly
from .results import CFARResult
from .stages import StatelessStage


@dataclass(frozen=True)
class CandidateSelection:
    """筛选后的父单元及诊断，indices 为只读 (N,2) 整数，顺序为 Doppler、距离。

    scores 为选中单元的排序分数；原始功率、门限和检测掩码不在此处修改。
    candidate_count 是聚合后、截断前数量，raw_cell_count 是原始检测单元数。
    正功率除以零背景时分数为正无穷，诊断 JSON 用字符串 +inf 明确表示。
    """

    indices: np.ndarray
    scores: np.ndarray
    metric: str
    group_metric: str
    raw_cell_count: int
    candidate_count: int

    def __post_init__(self):
        """检查输出结构与计数，复制数组避免插件继续修改已发布的结果。"""
        indices, scores = np.asarray(self.indices), np.asarray(self.scores, dtype=float)
        if indices.ndim != 2 or indices.shape[1] != 2 or indices.dtype.kind not in "iu":
            raise ValueError("候选 indices 必须是 (N,2) 整数数组")
        if scores.shape != (len(indices),) or np.isnan(scores).any():
            raise ValueError("候选 scores 必须与索引同长度且不含 NaN")
        if (
            any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                for v in (self.raw_cell_count, self.candidate_count)
            )
            or not 0 <= len(indices) <= self.candidate_count <= self.raw_cell_count
        ):
            raise ValueError("候选计数必须满足 选中数 ≤ 聚合数 ≤ 原始单元数")
        if not all(isinstance(v, str) and v for v in (self.metric, self.group_metric)):
            raise ValueError("候选度量必须提供非空名称")
        object.__setattr__(self, "indices", readonly(indices.astype(np.int64)))
        object.__setattr__(self, "scores", readonly(scores))

    @property
    def truncated_count(self):
        """被输出预算截断的父候选数，不是漏失真实目标数。"""
        return self.candidate_count - len(self.indices)

    def describe(self):
        """可保存诊断；单元、聚合、截断和空间分量输出使用各自计数。"""
        return {
            "indices": self.indices.tolist(),
            "scores": [
                float(v) if np.isfinite(v) else ("+inf" if v > 0 else "-inf") for v in self.scores
            ],
            "metric": self.metric,
            "score_unit": "power"
            if self.metric == "power"
            else ("dimensionless" if self.metric == "background_ratio" else "plugin_defined"),
            "group_metric": self.group_metric,
            "raw_cell_count": int(self.raw_cell_count),
            "candidate_count": int(self.candidate_count),
            "selected_count": len(self.indices),
            "truncated_count": int(self.truncated_count),
            "notice": "排序分数不是目标 SNR；选中父单元数不是空间分量点迹数",
        }


def _score_map(power, background, metric):
    """计算非负排序量；零背景不人为抬高，0/0 约定为 0。"""
    if metric == "power":
        return power
    if background is None:
        raise ValueError("background_ratio 筛选需要检测器提供 background_power")
    background = np.asarray(background)
    if (
        background.shape != power.shape
        or background.dtype.kind not in "fiu"
        or not np.isfinite(background).all()
        or np.any(background < 0)
    ):
        raise ValueError("background_power 必须为同形非负有限数组")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = np.divide(power, background, out=np.zeros_like(power), where=background > 0)
    scores[(background == 0) & (power > 0)] = np.inf
    return scores


def _received_power(context, mask):
    """从实际复数 RDM 求有效通道平均功率，供定位使用，不改检测统计量。

    每个距离格仅使用整段 CPI 有效的通道；逐通道累加模方，不先相干相加。
    工作区最多随一个 (D,R) 平面增长，避免额外创建完整 (M,D,R) 模方副本。
    """
    array = np.asarray(getattr(context.get("rdm"), "data", None))
    valid = np.asarray(context.get("valid_ranges"))
    if (
        array.ndim != 3
        or array.dtype.kind != "c"
        or array.shape[0] == 0
        or array.shape[1:] != mask.shape
        or valid.dtype != bool
        or valid.shape != (array.shape[0], array.shape[2])
    ):
        raise ValueError("received_power 需要复数 RDM (M,D,R) 及布尔 valid_ranges (M,R)")
    counts = np.count_nonzero(valid, axis=0)
    if np.any(mask[:, counts == 0]):
        raise ValueError("received_power 的检测单元没有有效接收通道")
    power = np.zeros(mask.shape, dtype=np.float64)
    for channel, usable in enumerate(valid):
        samples = array[channel][:, usable]
        if not np.isfinite(samples).all():
            raise ValueError("received_power 的有效复数观测必须有限")
        # 先提升到 float64 再平方，避免 complex64 输入在 float32 中提前溢出。
        real, imag = samples.real.astype(np.float64), samples.imag.astype(np.float64)
        with np.errstate(over="ignore"):
            power[:, usable] += real * real + imag * imag
    np.divide(power, counts[None], out=power, where=counts[None] > 0)
    if not np.isfinite(power).all():
        raise ValueError("received_power 模方超出 float64 可表示范围")
    return power


def _local_peaks(mask, score, radius):
    """保留矩形邻域的检测峰，平台去重；边界截断，不绕回 Doppler 另一端。

    只让上游已检测单元参与比较，避免被不可用单元或非检测强值抑制。
    同分平台按八连通聚合为一个行优先代表，两个有低谷分隔的峰可共存。
    半径是采样格数，不是物理分辨率；不对数据插值或凭空增加检测。
    """
    values = np.where(mask, score, -np.inf)
    maximum = maximum_filter(
        values, size=tuple(2 * r + 1 for r in radius), mode="constant", cval=-np.inf
    )
    peaks = mask & (values == maximum)
    # 任一轴半径为零时，不跨该轴合并：零半径表示该方向不做邻域抑制。
    structure = np.ones((3, 3), dtype=bool)
    if radius[0] == 0:
        structure[[0, 2], :] = False
    if radius[1] == 0:
        structure[:, [0, 2]] = False
    regions, count = label(peaks, structure=structure)
    if not count:
        return np.empty((0, 2), dtype=np.int64)
    # 每个平台的首个行优先位置；不逐平台扫描整幅 RDM。
    _, first = np.unique(regions.ravel(), return_index=True)
    first = first[regions.ravel()[first] != 0]
    return np.column_stack(np.unravel_index(np.sort(first), mask.shape))


@dataclass(frozen=True)
class CandidateSelector(StatelessStage):
    """按观测功率或背景比聚合、排序、截断；两项度量可分开指定。

    metric 控制排序；group_metric=None 时聚合也使用 metric。grouping 默认
    connected，整片八连通区域只留一个峰；local_maxima 按 peak_radius 指定的
    (Doppler,距离) 半径保留局部峰。聚合开关和输出上限沿用 ProcessorConfig。
    group_metric="received_power" 使用实际 RDM 的有效通道平均模方定位，
    检测掩码和排序仍使用检测器统计量。相同分数保持行优先顺序，保证回放可复现。
    """

    metric: str = "power"
    group_metric: str | None = None
    grouping: str = "connected"
    peak_radius: tuple[int, int] = (1, 1)

    def __post_init__(self):
        """只接受已定义的统计量名称，避免拼写错误静默回退到功率。"""
        if self.metric not in {"power", "background_ratio"} or self.group_metric not in {
            None,
            "power",
            "background_ratio",
            "received_power",
        }:
            raise ValueError("排序支持 power/background_ratio；聚合另支持 received_power")
        if self.grouping not in {"connected", "local_maxima"}:
            raise ValueError("grouping 仅支持 connected 或 local_maxima")
        try:
            radius = tuple(self.peak_radius)
        except TypeError as exc:
            raise ValueError("peak_radius 必须为两个非负整数") from exc
        if len(radius) != 2 or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0
            for v in radius
        ):
            raise ValueError("peak_radius 必须为两个非负整数")
        object.__setattr__(self, "peak_radius", tuple(int(v) for v in radius))
        if self.grouping == "connected" and self.peak_radius != (1, 1):
            raise ValueError("peak_radius 仅适用于 local_maxima，connected 请使用默认值")

    def describe(self):
        """声明标准 CFAR 到候选集合的插件契约。"""
        description = super().describe()
        if self.grouping == "connected":
            # 原默认算法身份保持不变；局部峰值配置完整进入保存和标定身份。
            description["parameters"].pop("grouping")
            description["parameters"].pop("peak_radius")
        return {
            **description,
            "contract": {"input": "cfar_result", "output": "candidate_selection"},
        }

    def process(self, data, state, context):
        """不改检测结果，使用配置的聚合与预算生成父记录索引。"""
        from .advanced import detection_peaks

        if not isinstance(data, CFARResult):
            raise TypeError("候选筛选输入必须为 CFARResult")
        power = np.asarray(context["detection_power"])
        mask = np.asarray(data.detections)
        if (
            power.ndim != 2
            or power.dtype.kind not in "fiu"
            or mask.shape != power.shape
            or mask.dtype != bool
            or not np.isfinite(power).all()
            or np.any(power < 0)
        ):
            raise ValueError("候选输入必须是同形布尔检测掩码与非负有限功率")
        power = np.asarray(power, dtype=float)
        config = context["config"]
        group_metric = self.group_metric or self.metric
        score = _score_map(power, data.background_power, self.metric)
        if config.group_detections:
            group_score = (
                _received_power(context, mask)
                if group_metric == "received_power"
                else _score_map(power, data.background_power, group_metric)
            )
            indices = (
                detection_peaks(mask, group_score)
                if self.grouping == "connected"
                else _local_peaks(mask, group_score, self.peak_radius)
            )
        else:
            indices = np.argwhere(mask)
        count = len(indices)
        scores = score[indices[:, 0], indices[:, 1]]
        order = np.argsort(-scores, kind="stable")[: config.max_detections]
        return CandidateSelection(
            indices[order], scores[order], self.metric, group_metric, int(mask.sum()), count
        )


def validate_selection(selection, detections, max_detections):
    """核心边界校验：用户插件只能保留有效检测，不能伪造、重复或绕过预算。"""
    indices = selection.indices
    if (
        len(indices) > max_detections
        or selection.raw_cell_count != np.count_nonzero(detections)
        or np.any(indices < 0)
        or np.any(indices >= np.asarray(detections.shape))
        or len(np.unique(indices, axis=0)) != len(indices)
    ):
        raise ValueError("候选索引越界、重复、计数不符或超过输出预算")
    if not np.all(detections[indices[:, 0], indices[:, 1]]):
        raise ValueError("候选筛选不能产生上游未检测的单元")
