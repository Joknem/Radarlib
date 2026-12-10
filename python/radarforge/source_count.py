"""从观测二阶矩估计可辨识源数；MDL/AIC 不读取场景或真实噪声附件。"""

from dataclasses import asdict, dataclass

import numpy as np

from .spatial import CovarianceResult
from .stages import StatelessStage


@dataclass(frozen=True, slots=True)
class SourceCountEstimate:
    """源数估计及其证据；None 表示无法估计，0 表示准则选择了无信号模型。

    scores 与 orders 对齐，越小越优；分差不是概率。eigenvalues 为去除已知
    对角加载后的降序特征值。n_samples 是原始列数，sample_count_used 不得
    通过平滑子阵或前后向平均虚增。warnings 非空时仅作模型外诊断。
    """

    n_sources: int | None
    status: str
    method: str
    eigenvalues: tuple[float, ...]
    orders: tuple[int, ...]
    scores: tuple[float, ...]
    n_samples: int
    sample_count_used: float
    warnings: tuple[str, ...] = ()
    eigenvalue_unit: str = "input_power"

    def __post_init__(self):
        """验证插件输出，拒绝非法计数、非有限评分及不一致的成功状态。"""
        eigenvalues = tuple(float(v) for v in self.eigenvalues)
        orders, scores = tuple(self.orders), tuple(float(v) for v in self.scores)
        m = len(eigenvalues)
        if (
            m < 2
            or not np.isfinite(eigenvalues).all()
            or not np.isfinite(scores).all()
            or len(orders) != len(scores)
            or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in orders)
            or orders != tuple(range(len(orders)))
            or len(orders) > m
            or not isinstance(self.method, str)
            or not self.method
            or isinstance(self.n_samples, bool)
            or not isinstance(self.n_samples, (int, np.integer))
            or not 1 <= self.sample_count_used <= self.n_samples
            or not np.isfinite(self.sample_count_used)
            or any(not isinstance(w, str) or not w for w in self.warnings)
            or self.eigenvalue_unit not in {"input_power", "noise_reference_ratio"}
        ):
            raise ValueError("源数估计的特征值、候选阶数、评分或样本数无效")
        success = self.status in {"estimated", "upper_bound_selected"}
        if self.status not in {
            "estimated",
            "upper_bound_selected",
            "insufficient_snapshots",
            "singular_covariance",
            "no_energy",
        } or success != (self.n_sources is not None):
            raise ValueError("源数估计状态与计数不一致")
        if self.n_sources is not None and (
            isinstance(self.n_sources, bool)
            or not isinstance(self.n_sources, (int, np.integer))
            or self.n_sources not in orders
        ):
            raise ValueError("源数必须属于评分候选集合")
        object.__setattr__(self, "eigenvalues", eigenvalues)
        object.__setattr__(self, "orders", orders)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "orders", tuple(int(k) for k in orders))
        object.__setattr__(self, "n_samples", int(self.n_samples))
        object.__setattr__(self, "sample_count_used", float(self.sample_count_used))
        if self.n_sources is not None:
            object.__setattr__(self, "n_sources", int(self.n_sources))

    def describe(self):
        """严格 JSON 诊断；不将条件模型的最优阶数称为真实目标数。"""
        return asdict(self)


def estimate_source_count(
    covariance: CovarianceResult,
    *,
    method="mdl",
    max_sources=None,
    sample_count=None,
    assume_iid_white=False,
    backend=None,
):
    """使用复高斯白背景模型的 MDL/AIC 估计协方差的信号子空间维数。

    输入为 M×M 观测二阶矩；候选 k=0..min(max_sources,M-1)。N 是原始
    快拍数或用户给出的较小有效样本数。L=N(M-k)(log(mean λ)-mean(log λ))，
    MDL=L+k(2M-k)log(N)/2，AIC=2L+2k(2M-k)。所有对数为自然对数。
    先归一化特征值再求对数，避免功率量纲造成上溢/下溢；扣除已知标量
    加载，但不替输入虚构噪声底。秩亏、零能量或 N<M 返回缺失状态。

    assume_iid_white 是调用者对模型的声明，不是数据检验结论。相干信号、
    确定性音调、相关背景及空间平滑的表现需独立验证；存在 noise_matrix 时
    使用广义特征值，有限训练参考的不确定性仍单独标记。
    """
    if not isinstance(covariance, CovarianceResult):
        raise TypeError("源数估计需要 CovarianceResult")
    m, n = covariance.effective_elements, covariance.n_snapshots
    if method not in {"mdl", "aic"} or not isinstance(assume_iid_white, bool):
        raise ValueError("method 必须为 mdl/aic，assume_iid_white 必须为布尔值")
    upper = m - 1 if max_sources is None else max_sources
    if isinstance(upper, bool) or not isinstance(upper, (int, np.integer)) or not 0 <= upper < m:
        raise ValueError("max_sources 必须为 0 到有效阵元数减一的整数")
    smoothing_selection = (
        covariance.metadata.get("snapshots", {})
        .get("selection", {})
        .get("planar_spatial_smoothing", {})
    )
    independent_columns = smoothing_selection.get("original_snapshot_columns")
    used = float(
        min(n, independent_columns)
        if sample_count is None and independent_columns is not None
        else n
        if sample_count is None
        else sample_count
    )
    if isinstance(sample_count, bool) or not np.isfinite(used) or not 1 <= used <= n:
        raise ValueError("sample_count 必须位于 1 到原始快拍数，不能虚增独立样本")
    warnings = [] if assume_iid_white else ["iid_white_model_not_asserted"]
    if sample_count is not None:
        warnings.append("effective_sample_count_is_user_supplied")
    meta = covariance.metadata
    if meta.get("forward_backward", False):
        warnings.append("forward_backward_is_not_independent_data")
    if meta.get("smoothing_subarrays", 1) > 1:
        warnings.append("spatial_smoothing_is_not_independent_data")
    if independent_columns is not None:
        warnings.append("planar_smoothing_columns_are_not_independent_data")
    if meta.get("snapshots", {}).get("scope", "range_pulses") != "range_pulses":
        warnings.append("doppler_columns_are_not_iid_snapshots")
    if covariance.noise_matrix is None:
        scale = max(float(np.max(abs(covariance.matrix))), np.finfo(float).tiny)
        if backend is None:
            eig = np.linalg.eigvalsh(covariance.matrix / scale)[::-1]
        else:
            eig = backend.eigh(covariance.matrix / scale)[0][::-1]
        eig = eig - covariance.loading / scale
        values = tuple(float(x) for x in eig * scale)
        unit = "input_power"
    else:
        from .spatial_noise import spatial_eigensystem

        values = tuple(float(x) for x in spatial_eigensystem(covariance, backend=backend)[0][::-1])
        eig = np.array(values) / max(max(abs(np.array(values))), np.finfo(float).tiny)
        unit = "noise_reference_ratio"
        if covariance.noise_metadata.get("estimated", True):
            warnings.append("finite_noise_reference_requires_validation")

    def result(count, status, orders=(), scores=()):
        return SourceCountEstimate(
            count, status, method, values, orders, scores, int(n), used, tuple(warnings), unit
        )

    if not np.any(abs(eig) > 64 * np.finfo(float).eps * m):
        return result(None, "no_energy")
    if used < m:
        return result(None, "insufficient_snapshots")
    if eig[-1] <= 64 * np.finfo(float).eps * m * max(1.0, abs(eig[0])):
        return result(None, "singular_covariance")
    eig = eig / eig[0]
    orders, scores = tuple(range(upper + 1)), []
    for k in orders:
        noise = eig[k:]
        likelihood = used * (m - k) * max(0.0, float(np.log(noise.mean()) - np.log(noise).mean()))
        parameters = k * (2 * m - k)
        scores.append(
            likelihood + parameters * np.log(used) / 2
            if method == "mdl"
            else 2 * likelihood + 2 * parameters
        )
    selected = int(np.argmin(scores))
    status = "upper_bound_selected" if selected == upper else "estimated"
    return result(selected, status, orders, tuple(scores))


@dataclass(frozen=True)
class SourceCountEstimator(StatelessStage):
    """可替换 source_count 节点；基于实际协方差为自动测角提供阶数。"""

    method: str = "mdl"
    max_sources: int | None = None
    sample_count: float | None = None
    assume_iid_white: bool = False

    def __post_init__(self):
        """构造阶段检查不依赖数据维度的配置。"""
        if self.method not in {"mdl", "aic"} or not isinstance(self.assume_iid_white, bool):
            raise ValueError("源数方法必须为 mdl/aic，模型声明必须为布尔值")
        if self.max_sources is not None and (
            isinstance(self.max_sources, bool)
            or not isinstance(self.max_sources, int)
            or self.max_sources < 0
        ):
            raise ValueError("max_sources 必须为非负整数或 None")
        if self.sample_count is not None and (
            isinstance(self.sample_count, bool)
            or not np.isfinite(self.sample_count)
            or self.sample_count < 1
        ):
            raise ValueError("sample_count 必须至少为 1")

    def describe(self):
        """声明协方差到源数诊断的独立节点契约。"""
        return {
            **super().describe(),
            "contract": {"input": "spatial_covariance", "output": "source_count"},
        }

    def process(self, covariance, state, context):
        """只读取观测统计，既不读取场景目标也不访问评估附件。"""
        from dataclasses import replace

        result = estimate_source_count(
            covariance, backend=context.get("matrix_backend"), **asdict(self)
        )
        if context.get("preprocessing_steps"):
            result = replace(
                result, warnings=(*result.warnings, "preprocessed_snapshots_require_validation")
            )
        if getattr(context.get("snapshots"), "scope", "").startswith("history_"):
            result = replace(
                result, warnings=(*result.warnings, "historical_stationarity_requires_validation")
            )
        return result
