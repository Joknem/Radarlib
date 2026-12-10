"""可替换后端算法：校准、杂波、运动补偿、统计检测与子空间测角。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import label
from scipy.optimize import brentq
from scipy.stats import f

from ._cfar_windows import complete_window, training_sum
from .data import RangeProfileBlock, readonly
from .power import SPEED_OF_LIGHT_MPS
from .results import BartlettResult, CFARResult
from .spatial import CovarianceResult
from .spatial_noise import spatial_eigensystem
from .stages import StatelessStage


@dataclass(frozen=True)
class ChannelCalibration(StatelessStage):
    """逐通道复数校正系数；已校准输入默认拒绝重复施加。"""

    corrections: tuple[complex, ...]
    allow_recalibration: bool = False

    def process(self, block: RangeProfileBlock, state, context):
        """施加显式校正并更新通道标记，保留输入幅度单位。"""
        gains = np.asarray(self.corrections, dtype=complex)
        if (
            gains.shape != (block.data.shape[0],)
            or not np.isfinite(gains).all()
            or np.any(abs(gains) == 0)
        ):
            raise ValueError("校准系数必须为每通道一个非零有限复数")
        if any(c.calibrated for c in block.channels) and not self.allow_recalibration:
            raise ValueError("输入已有通道校准，重复校准须显式允许")
        result = block.with_data(
            block.data * gains[:, None, None], operation="channel_calibration:1"
        )
        calibration = dict(result.calibration)
        if not np.allclose(abs(gains), abs(gains[0]), rtol=1e-12, atol=0):
            calibration["noise_channel_model"] = "unequal_after_calibration"
        return replace(
            result,
            channels=tuple(replace(c, calibrated=True) for c in result.channels),
            calibration=calibration,
        )


@dataclass(frozen=True)
class MeanRemoval(StatelessStage):
    """按 CPI 去除慢时间均值；会抑制静止目标，必须显式启用。"""

    def process(self, block, state, context):
        """仅使用有效观测估计均值，不从仿真场景读取杂波。"""
        values = np.where(block.validity, block.data, 0)
        count = np.sum(block.validity, axis=1, keepdims=True)
        mean = np.sum(values, axis=1, keepdims=True) / np.maximum(count, 1)
        return block.with_data(values - mean, operation="slow_time_mean_removal:1")


@dataclass(frozen=True)
class MTI:
    """两脉冲/三脉冲消除器，H(z)=(1-z^-1)^order；跨 CPI 保留输入记忆。"""

    order: int = 1

    def __post_init__(self):
        """只接收已有理论验收的一阶或二阶差分。"""
        if isinstance(self.order, bool) or self.order not in (1, 2):
            raise ValueError("MTI order 只支持 1 或 2")

    def describe(self):
        """显式声明有状态滤波，启动区会被裁去而非当作有效零样本。"""
        return {
            "implementation": "radarforge.advanced:MTI",
            "version": "1",
            "order": self.order,
            "stateful": True,
            "checkpoint": True,
        }

    def prepare(self, context):
        """每个运行独立保存滤波记忆。"""
        return {"data": None, "validity": None, "last_time": None, "pri": None}

    def process(self, block, state, context):
        """均匀 PRI 差分；首次或时间间断后的启动脉冲显式裁去。"""
        dt = np.diff(block.pulse_times_s)
        if not dt.size or not np.allclose(dt, dt[0], rtol=1e-8, atol=1e-14):
            raise ValueError("MTI 需要均匀脉冲时间")
        continuous = (
            state["last_time"] is not None
            and np.isclose(
                block.pulse_times_s[0] - state["last_time"], dt[0], rtol=1e-8, atol=1e-14
            )
            and np.isclose(state["pri"], dt[0], rtol=1e-8, atol=1e-14)
        )
        values = np.where(block.validity, block.data, 0)
        prefix = state["data"] if continuous else values[:, :0]
        mask_prefix = state["validity"] if continuous else block.validity[:, :0]
        combined = np.concatenate([prefix, values], axis=1)
        masks = np.concatenate([mask_prefix, block.validity], axis=1)
        if combined.shape[1] <= self.order:
            raise ValueError("MTI 启动后的有效脉冲不足")
        out = np.diff(combined, n=self.order, axis=1)
        valid = np.ones(out.shape, dtype=bool)
        for k in range(self.order + 1):
            valid &= masks[:, k : k + out.shape[1]]
        trim = 0 if continuous else self.order
        state.update(
            data=values[:, -self.order :].copy(),
            validity=block.validity[:, -self.order :].copy(),
            last_time=float(block.pulse_times_s[-1]),
            pri=float(dt[0]),
        )
        result = block.slice_pulses(trim, block.data.shape[1])
        return result.with_data(
            out, validity=valid, operation=f"mti_order_{self.order}:startup_trim={trim}"
        )

    def snapshot(self, state):
        """显式可序列化状态，复数数据分实虚保存。"""
        return {
            **{k: state[k] for k in ("last_time", "pri")},
            "real": None if state["data"] is None else state["data"].real.tolist(),
            "imag": None if state["data"] is None else state["data"].imag.tolist(),
            "validity": None if state["validity"] is None else state["validity"].tolist(),
        }

    def restore(self, saved):
        """恢复滤波记忆；检查点兼容性由运行器另行检查。"""
        return {
            "last_time": saved["last_time"],
            "pri": saved["pri"],
            "data": None
            if saved["real"] is None
            else np.asarray(saved["real"]) + 1j * np.asarray(saved["imag"]),
            "validity": None
            if saved["validity"] is None
            else np.asarray(saved["validity"], dtype=bool),
        }

    def finish(self, state, context):
        """差分器不产生观测范围以外的尾部样本。"""


@dataclass(frozen=True)
class RangeMigrationCorrection(StatelessStage):
    """按用户/估计节点提供的径向速度平移复数包络，不读取目标真值。

    默认保留载频 Doppler，只补偿距离走动；compensate_carrier=True 时同时
    补偿载频相位。FFT 零填充防止简单循环平移将目标从另一边界卷回。
    """

    velocity_mps: float
    reference_time_s: float = 0.0
    compensate_carrier: bool = False

    def process(self, block, state, context):
        """距离频域相位斜坡实现分数单元平移，输出仍为复数距离像。"""
        spacing = np.diff(block.range_axis_m)
        if not spacing.size or not np.allclose(spacing, spacing[0], rtol=1e-8, atol=1e-10):
            raise ValueError("距离走动补偿要求均匀距离网格")
        if not np.isfinite(self.velocity_mps) or not np.isfinite(self.reference_time_s):
            raise ValueError("运动补偿参数必须有限")
        shift = self.velocity_mps * (block.pulse_times_s - self.reference_time_s) / spacing[0]
        n = block.data.shape[-1]
        padding = n + int(np.ceil(np.max(abs(shift))))
        values = np.pad(
            np.where(block.validity, block.data, 0), ((0, 0), (0, 0), (padding, padding))
        )
        frequencies = np.fft.fftfreq(values.shape[-1])
        spectrum = np.fft.fft(values, axis=-1) * np.exp(2j * np.pi * shift[:, None] * frequencies)
        corrected = np.fft.ifft(spectrum, axis=-1)[..., padding : padding + n]
        if self.compensate_carrier:
            fc = block.acquisition.get("fc_hz")
            if fc is None or block.phase_convention == "unknown":
                raise ValueError("载频相位补偿需要载频和相位约定")
            sign = 1 if block.phase_convention == "receive" else -1
            corrected *= np.exp(sign * 4j * np.pi * fc / SPEED_OF_LIGHT_MPS * shift * spacing[0])[
                None, :, None
            ]
        positions = np.arange(n)[None, :] + shift[:, None]
        lo, hi = np.floor(positions).astype(int), np.ceil(positions).astype(int)
        inside = (lo >= 0) & (hi < n)
        lo, hi = np.clip(lo, 0, n - 1), np.clip(hi, 0, n - 1)
        valid = (
            inside[None]
            & np.take_along_axis(block.validity, lo[None], axis=-1)
            & np.take_along_axis(block.validity, hi[None], axis=-1)
        )
        return block.with_data(
            corrected, validity=valid, operation="range_migration:complex_frequency_shift"
        )


def cfar_power_2d(
    power,
    *,
    training_cells=(4, 4),
    guard_cells=(1, 1),
    method="ca",
    pfa=None,
    threshold_scale=None,
    rank=None,
    looks=1,
    validity=None,
    training_axis="both",
    trim_fraction=0.25,
):
    """线性功率 CA/OS/上尾裁剪均值 CFAR。

    CA 的 looks 个独立复通道功率和使用 F 分布比值。OS 的解析 Pfa 只适用于
    单 look 指数背景；多 look 的 OS 可以显式使用独立标定的 threshold_scale，
    rank 从 1 计数。training_axis="range" 只使用同一 Doppler
    单元的距离向训练，窗口二元参数仅使用第二项；不跨频率混合噪声底。
    ``trimmed`` 从训练功率中剔除最高的 ``trim_fraction`` 比例，再求剩余
    单元均值。它适合把少量局部强杂波/旁瓣从背景估计中隔离出来，但不具备
    这里的解析 Pfa 公式，必须显式指定 ``threshold_scale``，并用独立的完整
    观测做门限标定。任何方法都不消除距离相关性，脉压相关背景的实际虚警率
    须另做统计验收。
    """
    power = np.asarray(power, dtype=float)
    if power.ndim != 2 or not power.size:
        raise ValueError("CFAR 输入必须是非空二维线性功率")
    if (
        len(training_cells) != 2
        or len(guard_cells) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, int) or v < minimum
            for values, minimum in ((training_cells, 1), (guard_cells, 0))
            for v in values
        )
    ):
        raise ValueError("训练与保护单元必须是合法整数对")
    valid = np.ones(power.shape, bool) if validity is None else np.asarray(validity)
    if (
        valid.shape != power.shape
        or valid.dtype != bool
        or not np.isfinite(power[valid]).all()
        or np.any(power[valid] < 0)
    ):
        raise ValueError("CFAR 功率必须非负有限，有效区必须同形布尔")
    if (pfa is None) == (threshold_scale is None):
        raise ValueError("必须且只能指定 pfa 或 threshold_scale")
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 1:
        raise ValueError("looks 必须为正整数")
    if method not in {"ca", "os", "trimmed"}:
        raise ValueError("method 支持 ca/os/trimmed")
    if method == "os" and pfa is not None and looks != 1:
        raise ValueError("OS 的解析 Pfa 只支持单 look；多 look 请使用独立 threshold_scale")
    if not np.isfinite(trim_fraction) or not 0 <= trim_fraction < 1:
        raise ValueError("trim_fraction 必须位于 [0,1)")
    if method == "trimmed" and pfa is not None:
        raise ValueError("trimmed CFAR 没有解析 Pfa，请使用独立标定后的 threshold_scale")
    hv, hr = np.asarray(training_cells) + np.asarray(guard_cells)
    gv, gr = guard_cells
    if training_axis not in {"both", "range"}:
        raise ValueError("training_axis 必须为 both 或 range")
    if training_axis == "range":
        hv = gv = 0
    kernel = np.ones((2 * hv + 1, 2 * hr + 1), bool)
    kernel[hv - gv : hv + gv + 1, hr - gr : hr + gr + 1] = False
    n = int(kernel.sum())
    trim_cells = int(np.floor(n * trim_fraction))
    retained = n - trim_cells
    if method == "trimmed" and retained < 1:
        raise ValueError("trim_fraction 剔除后必须至少保留一个训练单元")
    if method == "os":
        rank = int(np.ceil(0.75 * n)) if rank is None else rank
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= n:
            raise ValueError("OS rank 必须位于 1 到训练单元数")
    if pfa is not None:
        if not np.isfinite(pfa) or not 0 < pfa < 1:
            raise ValueError("pfa 必须在 (0,1)")
        if method == "ca":
            scale = float(f.isf(pfa, 2 * looks, 2 * n * looks))
        else:
            factors = np.arange(n - rank + 1, n + 1, dtype=float)

            def objective(alpha):
                return np.sum(np.log(factors) - np.log(factors + alpha)) - np.log(pfa)

            upper = 1.0
            while objective(upper) > 0:
                upper *= 2
            scale = brentq(objective, 0, upper)
    else:
        scale = float(threshold_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("threshold_scale 必须正有限")
    clean = np.where(valid, power, 0)
    background = np.zeros(power.shape)
    complete = complete_window(valid, (hv, hr))
    if method == "ca":
        background = training_sum(clean, (hv, hr), (gv, gr)) / n
    elif power.shape[0] >= kernel.shape[0] and power.shape[1] >= kernel.shape[1]:
        # 逐行创建窗口视图，限制排序临时数组内存。
        for row in range(hv, power.shape[0] - hv):
            windows = np.lib.stride_tricks.sliding_window_view(
                clean[row - hv : row + hv + 1], kernel.shape
            )[0]
            training = windows[:, kernel]
            if method == "os":
                background[row, hr : power.shape[1] - hr] = np.partition(
                    training, rank - 1, axis=1
                )[:, rank - 1]
            else:
                # 只去掉上尾，保留低功率噪声样本；这比中位数更接近
                # 均匀背景下的功率尺度，且对局部强污染不敏感。
                kept = np.partition(training, retained - 1, axis=1)[:, :retained]
                background[row, hr : power.shape[1] - hr] = kept.mean(axis=1)
    threshold = np.where(complete, background * scale, np.inf)
    if method == "trimmed":
        model = f"trimmed_upper_tail:trim_fraction={trim_fraction:g}:trim_cells={trim_cells}"
    elif pfa is not None:
        model = f"{method}:iid_gamma_looks={looks}"
    else:
        model = f"{method}:explicit_scale:looks={looks}"
    return CFARResult(
        complete & (power > threshold),
        threshold,
        readonly(power),
        readonly(background),
        model + (":training_axis=range" if training_axis == "range" else ""),
    )


@dataclass(frozen=True)
class CFARDetector(StatelessStage):
    """可插入 detector 的 CA/OS/上尾裁剪均值检测器。

    ``trimmed`` 只接受独立标定得到的 ``threshold_scale``；它不会把经验
    门限伪装成解析 Pfa。多通道 ``sum_channels`` 下，OS/trimmed 也必须使用
    独立标定的显式倍率。默认 ``ca`` 与旧版本保持同一参数和数值路径。
    """

    method: str = "ca"
    pfa: float | None = 1e-4
    threshold_scale: float | None = None
    rank: int | None = None
    sum_channels: bool = False
    training_axis: str = "both"
    trim_fraction: float = 0.25

    def __post_init__(self):
        """训练方向在装配时验证；其他统计参数由实际检测核统一验证。"""
        if self.training_axis not in {"both", "range"}:
            raise ValueError("training_axis 必须为 both 或 range")
        if not np.isfinite(self.trim_fraction) or not 0 <= self.trim_fraction < 1:
            raise ValueError("trim_fraction 必须位于 [0,1)")
        if self.method == "trimmed" and self.pfa is not None:
            raise ValueError("trimmed CFAR 必须使用独立标定后的 threshold_scale")

    def describe(self):
        """保留原二维配置身份，仅显式距离向训练增加参数。"""
        result = super().describe()
        if self.training_axis == "both":
            result["parameters"].pop("training_axis")
        if self.method != "trimmed":
            result["parameters"].pop("trim_fraction")
        return result

    def process(self, data, state, context):
        """默认检测传入单通道，显式多通道积累需在上下文提供复数 RDM。"""
        config = context["config"]
        looks = 1
        power = abs(data) ** 2
        valid = context["validity"]
        if self.sum_channels:
            rdm = context["rdm"]
            looks = rdm.data.shape[0]
            power = np.sum(abs(rdm.data) ** 2, axis=0)
            valid = np.broadcast_to(np.all(context["valid_ranges"], axis=0), power.shape)
            # 独立等功率是 Pfa 标定的模型条件，不能由通道数推断。
            if (
                self.pfa is not None
                and context["block"].calibration.get("noise_channel_model")
                != "independent_equal_power"
            ):
                raise ValueError("多通道 Pfa 标定需要明确的 independent_equal_power 背景声明")
        return cfar_power_2d(
            power,
            training_cells=config.training_cells,
            guard_cells=config.guard_cells,
            method=self.method,
            pfa=self.pfa,
            threshold_scale=self.threshold_scale,
            rank=self.rank,
            looks=looks,
            validity=valid,
            training_axis=self.training_axis,
            trim_fraction=self.trim_fraction,
        )


def detection_peaks(mask, power):
    """每个八连通检测区域保留最强单元，并列时取行优先的第一个。

    标签图只扫描一次；随后只排序 K 个检测格，避免对每个区域重复扫描
    整幅 D×R 图。按区域、功率、负平面索引排序后取各组末项，保留旧
    np.argmax 的并列规则；不对功率求负，避免无符号整数溢出。
    """
    mask, power = np.asarray(mask), np.asarray(power)
    if mask.dtype != bool or mask.shape != power.shape or mask.ndim != 2:
        raise ValueError("检测掩码与功率必须为同形二维数组")
    regions, count = label(mask, structure=np.ones((3, 3)))
    if count == 0:
        return np.empty((0, 2), dtype=int)
    flat = np.flatnonzero(mask)
    labels = regions.ravel()[flat]
    values = power.ravel()[flat]
    # 旧函数接受 NaN，np.argmax 选择最先出现的 NaN。复数不同 NaN
    # 分量在排序中顺序不同，先统一为相同 NaN 键以保持该行为。
    if values.dtype.kind in "fc":
        nan = np.isnan(values)
        values[nan] = complex(np.nan, np.nan) if np.iscomplexobj(values) else np.nan
    order = np.lexsort((-flat, values, labels))
    groups = labels[order]
    last = np.r_[groups[1:] != groups[:-1], True]
    selected = flat[order[last]]
    return np.column_stack(np.unravel_index(selected, mask.shape))


def estimate_covariance(
    snapshots,
    *,
    diagonal_loading=0.0,
    forward_backward=False,
    smoothing_elements=None,
    backend=None,
):
    """样本协方差 X Xᴴ/K；空间平滑和前后向平均限等距线阵使用。

    ``backend`` 是可选的矩阵后端。后端必须把结果下载为 NumPy
    ``complex128``，因此上层的协方差协议不会暴露 CuPy 数组。
    """
    data = np.asarray(snapshots, dtype=complex)
    if data.ndim != 2 or 0 in data.shape or not np.isfinite(data).all():
        raise ValueError("快拍必须是有限非空 (M,K) 复数数组")
    if not np.isfinite(diagonal_loading) or diagonal_loading < 0:
        raise ValueError("对角加载系数必须非负有限")
    m, k = data.shape
    length = m if smoothing_elements is None else smoothing_elements
    if (
        isinstance(length, bool)
        or not isinstance(length, (int, np.integer))
        or not 2 <= length <= m
    ):
        raise ValueError("有效子阵长度必须位于 2 到阵元数")
    if backend is None:
        covariance = sum(
            data[start : start + length] @ data[start : start + length].conj().T / k
            for start in range(m - length + 1)
        ) / (m - length + 1)
        if forward_backward:
            covariance = (covariance + covariance[::-1, ::-1].conj()) / 2
        loading = float(diagonal_loading * np.trace(covariance).real / length)
        covariance = covariance + loading * np.eye(length)
        compute_backend = None
    else:
        covariance, loading = backend.covariance(
            data,
            diagonal_loading=diagonal_loading,
            forward_backward=forward_backward,
            smoothing_elements=length,
        )
        compute_backend = backend.report(include_timings=False)
    return CovarianceResult(
        readonly(covariance),
        k,
        int(length),
        loading,
        {
            "forward_backward": forward_backward,
            "smoothing_subarrays": m - length + 1,
            "demean": False,
            **({"compute_backend": compute_backend} if compute_backend is not None else {}),
        },
    )


def _spatial_model(
    snapshots,
    array,
    fc_hz,
    angles,
    phase_convention,
    covariance_options,
    *,
    backend=None,
):
    from .arrays import UniformLinearArray

    prepared = isinstance(snapshots, CovarianceResult)
    if not isinstance(array, UniformLinearArray) or (
        not prepared and np.shape(snapshots)[0] != array.n_elements
    ):
        raise ValueError("当前自适应测角要求匹配的 ULA")
    if prepared:
        if any(covariance_options.values()):
            raise ValueError("已经估计的协方差不能重复加载或平滑，请使用 angle_from_covariance")
        covariance = snapshots
        if covariance.effective_elements > array.n_elements:
            raise ValueError("协方差有效阵元数超过输入阵列孔径")
    else:
        covariance = estimate_covariance(snapshots, backend=backend, **covariance_options)
    effective = UniformLinearArray(covariance.effective_elements, array.spacing_m)
    steering = effective.steering_vector(
        np.asarray(angles), fc_hz, phase_convention=phase_convention
    )
    return covariance, steering


def mvdr_spectrum(
    snapshots,
    array,
    fc_hz,
    scan_angles_deg,
    *,
    phase_convention="receive",
    diagonal_loading=1e-3,
    forward_backward=False,
    smoothing_elements=None,
    backend=None,
):
    """Capon/MVDR 空间功率谱 1/(aᴴR⁻¹a)，使用线性求解避免显式求逆。"""
    covariance, steering = _spatial_model(
        snapshots,
        array,
        fc_hz,
        scan_angles_deg,
        phase_convention,
        dict(
            diagonal_loading=diagonal_loading,
            forward_backward=forward_backward,
            smoothing_elements=smoothing_elements,
        ),
        backend=backend,
    )
    if np.trace(covariance.matrix).real == 0:
        power = np.zeros(len(scan_angles_deg))
    else:
        try:
            if backend is None:
                solved = np.linalg.solve(covariance.matrix, steering)
                denominator = np.real(np.sum(steering.conj() * solved, axis=0))
            else:
                denominator = backend.solve_quadratic(covariance.matrix, steering)
        except np.linalg.LinAlgError as exc:
            raise ValueError("协方差奇异；增加快拍或显式加载/平滑") from exc
        power = 1 / np.maximum(denominator, np.finfo(float).tiny)
    return BartlettResult(
        np.asarray(scan_angles_deg, dtype=float),
        power,
        covariance.n_snapshots,
        phase_convention,
        "mvdr",
        "power",
        spatial_metadata={
            "compute_backend": None if backend is None else backend.report(include_timings=False),
        },
    )


def _source_count(n_sources, m):
    if (
        isinstance(n_sources, bool)
        or not isinstance(n_sources, (int, np.integer))
        or not 1 <= n_sources < m
    ):
        raise ValueError("源数必须显式指定，且位于 1 到有效阵元数减一")


def music_spectrum(
    snapshots,
    array,
    fc_hz,
    scan_angles_deg,
    *,
    n_sources,
    phase_convention="receive",
    forward_backward=False,
    smoothing_elements=None,
    backend=None,
):
    """MUSIC 噪声子空间伪谱；峰高不是接收功率或 SNR。"""
    covariance, steering = _spatial_model(
        snapshots,
        array,
        fc_hz,
        scan_angles_deg,
        phase_convention,
        dict(forward_backward=forward_backward, smoothing_elements=smoothing_elements),
        backend=backend,
    )
    m = covariance.effective_elements
    _source_count(n_sources, m)
    _, vectors = spatial_eigensystem(covariance, backend=backend)
    noise = vectors[:, : m - n_sources]
    if covariance.noise_matrix is not None:
        # 统一全局尺度，保持伪谱形状并避免背景功率量纲影响数值截断。
        noise = noise / np.linalg.norm(noise) * np.sqrt(m - n_sources)
    if backend is None:
        projection = np.sum(abs(noise.conj().T @ steering) ** 2, axis=0)
    else:
        projection = backend.subspace_power(noise, steering)
    power = 1 / np.maximum(projection, np.finfo(float).eps)
    if np.trace(covariance.matrix).real == 0:
        power[:] = 0
    return BartlettResult(
        np.asarray(scan_angles_deg, dtype=float),
        power,
        covariance.n_snapshots,
        phase_convention,
        "music",
        "pseudospectrum",
        spatial_metadata={
            "compute_backend": None if backend is None else backend.report(include_timings=False),
        },
    )


def _phase_to_angles(phases, array, fc_hz, convention):
    array.steering_vector(0.0, fc_hz, phase_convention=convention)
    if array.spacing_m > SPEED_OF_LIGHT_MPS / (2 * fc_hz) * (1 + 1e-12):
        raise ValueError("无模糊 Root-MUSIC/ESPRIT 要求间距不超过半波长")
    sign = 1 if convention == "receive" else -1
    sine = sign * np.asarray(phases) * SPEED_OF_LIGHT_MPS / (2 * np.pi * fc_hz * array.spacing_m)
    if np.any(abs(sine) > 1 + 1e-8):
        raise ValueError("子空间估计相位不对应可见角度，检查阵型/源数/快拍")
    return np.sort(np.rad2deg(np.arcsin(np.clip(sine, -1, 1))))


def root_music(
    snapshots,
    array,
    fc_hz,
    *,
    n_sources,
    phase_convention="receive",
    forward_backward=False,
    smoothing_elements=None,
    backend=None,
):
    """ULA Root-MUSIC：对噪声投影对角线和构造多项式，选择单位圆内近根。"""
    covariance, _ = _spatial_model(
        snapshots,
        array,
        fc_hz,
        [0.0],
        phase_convention,
        dict(forward_backward=forward_backward, smoothing_elements=smoothing_elements),
        backend=backend,
    )
    m = covariance.effective_elements
    _source_count(n_sources, m)
    if np.trace(covariance.matrix).real <= 0:
        raise ValueError("零输入不能估计目标角度")
    _, vectors = spatial_eigensystem(covariance, backend=backend)
    if backend is not None:
        backend.note_fallback("root_music:polynomial_cpu")
    noise = vectors[:, : m - n_sources]
    if covariance.noise_matrix is not None:
        noise = noise / np.linalg.norm(noise)
    projection = noise @ noise.conj().T
    coefficients = np.array([np.trace(projection, offset=k) for k in range(-m + 1, m)])
    roots = np.roots(coefficients[::-1])
    inside = roots[abs(roots) < 1]
    if len(inside) < n_sources:
        raise ValueError("有效单位圆内根不足，检查协方差条件")
    selected = inside[np.argsort(abs(abs(inside) - 1))[:n_sources]]
    return _phase_to_angles(np.angle(selected), array, fc_hz, phase_convention)


def esprit(
    snapshots,
    array,
    fc_hz,
    *,
    n_sources,
    phase_convention="receive",
    forward_backward=False,
    smoothing_elements=None,
    backend=None,
):
    """最小二乘 ESPRIT：相邻平移子阵的信号子空间旋转特征值给出空间相位。"""
    covariance, _ = _spatial_model(
        snapshots,
        array,
        fc_hz,
        [0.0],
        phase_convention,
        dict(forward_backward=forward_backward, smoothing_elements=smoothing_elements),
        backend=backend,
    )
    m = covariance.effective_elements
    _source_count(n_sources, m)
    if np.trace(covariance.matrix).real <= 0:
        raise ValueError("零输入不能估计目标角度")
    _, vectors = spatial_eigensystem(covariance, backend=backend)
    if backend is not None:
        backend.note_fallback("esprit:subspace_rotation_cpu")
    signal = vectors[:, -n_sources:]
    if covariance.noise_matrix is not None:
        # 广义信号向量并非物理 ULA 子空间；N v = L u 才保留平移不变性。
        signal, _ = np.linalg.qr(covariance.noise_matrix @ signal)
    if np.linalg.matrix_rank(signal[:-1]) < n_sources:
        raise ValueError("平移子阵秩不足")
    rotation = np.linalg.lstsq(signal[:-1], signal[1:], rcond=None)[0]
    return _phase_to_angles(np.angle(np.linalg.eigvals(rotation)), array, fc_hz, phase_convention)


def angle_from_covariance(
    covariance,
    array,
    fc_hz,
    scan_angles_deg,
    *,
    algorithm="bartlett",
    n_sources=1,
    phase_convention="receive",
    backend=None,
):
    """在固定二阶矩上比较算法；不再次加载、平滑或访问慢时间数据。

    Bartlett 使用 aᴴRa/L²；MVDR 使用 1/(aᴴR⁻¹a)；MUSIC 为噪声子空间
    伪谱。Root-MUSIC/ESPRIT 只返回角度候选，不构造虚假的功率谱。
    """
    from scipy.signal import find_peaks

    if not isinstance(covariance, CovarianceResult):
        raise TypeError("angle_from_covariance 需要 CovarianceResult")
    cov, steering = _spatial_model(
        covariance, array, fc_hz, scan_angles_deg, phase_convention, {}, backend=backend
    )
    if algorithm == "bartlett":
        if backend is None:
            numerator = np.real(np.sum(steering.conj() * (cov.matrix @ steering), axis=0))
        else:
            numerator = backend.quadratic_form(cov.matrix, steering)
        power = numerator / cov.effective_elements**2
        return BartlettResult(
            np.asarray(scan_angles_deg),
            np.maximum(power, 0),
            cov.n_snapshots,
            phase_convention,
            spatial_metadata={
                "compute_backend": None
                if backend is None
                else backend.report(include_timings=False),
            },
        )
    _source_count(n_sources, cov.effective_elements)
    args = (cov, array, fc_hz)
    options = {"phase_convention": phase_convention, "backend": backend}
    if algorithm in {"mvdr", "music"}:
        result = (
            mvdr_spectrum(*args, scan_angles_deg, diagonal_loading=0, **options)
            if algorithm == "mvdr"
            else music_spectrum(*args, scan_angles_deg, n_sources=n_sources, **options)
        )
        peaks = find_peaks(result.power)[0]
        selected = peaks[np.argsort(result.power[peaks])[-n_sources:]]
        return replace(result, estimated_angles_deg=np.sort(result.scan_angles_deg[selected]))
    if algorithm not in {"root_music", "esprit"}:
        raise ValueError("未知空间测角算法")
    function = root_music if algorithm == "root_music" else esprit
    angles = function(*args, n_sources=n_sources, **options)
    return BartlettResult(
        np.array([]),
        np.array([]),
        cov.n_snapshots,
        phase_convention,
        algorithm,
        "angles",
        angles,
        spatial_metadata={
            "compute_backend": None if backend is None else backend.report(include_timings=False),
        },
    )


@dataclass(frozen=True)
class CovarianceAngleEstimator(StatelessStage):
    """共用 angle 插件；快拍范围显式选择，复数数据不会被功率谱替代。

    range_pulses 使用同一距离单元的全部慢时间样本，可能包含不同速度目标；
    多个候选角不自动绑定某个 Doppler 单元。rdm_cell 只有一个空间快拍，
    多源必须使用有效空间平滑或其他独立快拍。
    """

    algorithm: str = "mvdr"
    n_sources: int = 1
    snapshot_mode: str = "range_pulses"
    diagonal_loading: float = 1e-3
    forward_backward: bool = False
    smoothing_elements: int | None = None

    def __post_init__(self):
        """旧配置保留入口，运行器将其展开成三个独立空间节点。"""
        self.spatial_steps()

    def spatial_steps(self):
        """兼容旧 angle 配置；显式 snapshots/covariance 节点可分别覆盖默认项。"""
        from .spatial import SampleCovariance, SnapshotSelector, SpatialAngleEstimator

        return {
            "snapshots": SnapshotSelector(mode=self.snapshot_mode),
            "covariance": SampleCovariance(
                diagonal_loading=self.diagonal_loading if self.algorithm == "mvdr" else 0.0,
                forward_backward=self.forward_backward,
                smoothing_elements=self.smoothing_elements,
            ),
            "angle": SpatialAngleEstimator(self.algorithm, self.n_sources),
        }

    def process(self, snapshots, state, context):
        """返回功率谱、伪谱或显式角度候选，保留各自不同的数值语义。"""
        from scipy.signal import find_peaks

        if self.snapshot_mode not in {"range_pulses", "rdm_cell"}:
            raise ValueError("快拍范围必须显式为 range_pulses 或 rdm_cell")
        if self.snapshot_mode == "range_pulses":
            block = context["block"]
            if "channel_time_offsets_s" in block.acquisition:
                raise ValueError(
                    "TDM 的 range_pulses 含 Tx 时间偏移；请选择 rdm_cell 或自定义同步快拍"
                )
            index = context["range_bin"]
            if not block.validity[:, :, index].all():
                raise ValueError("选定快拍范围含无效观测")
            snapshots = block.data[:, :, index]
        options = {
            "phase_convention": context["phase_convention"],
            "forward_backward": self.forward_backward,
            "smoothing_elements": self.smoothing_elements,
            "backend": context.get("matrix_backend"),
        }
        args = (snapshots, context["array"], context["fc_hz"])
        scan = context["scan_angles_deg"]
        _source_count(self.n_sources, self.smoothing_elements or snapshots.shape[0])
        if snapshots.shape[1] < self.n_sources and self.smoothing_elements is None:
            raise ValueError("快拍数不足以声明多个独立源；增加快拍或显式空间平滑")
        if self.algorithm in {"music", "mvdr"}:
            result = (
                music_spectrum(*args, scan, n_sources=self.n_sources, **options)
                if self.algorithm == "music"
                else mvdr_spectrum(*args, scan, diagonal_loading=self.diagonal_loading, **options)
            )
            peaks = find_peaks(result.power)[0]
            selected = peaks[np.argsort(result.power[peaks])[-self.n_sources :]]
            candidates = np.sort(result.scan_angles_deg[selected])
            return replace(
                result, estimated_angles_deg=candidates, snapshot_scope=self.snapshot_mode
            )
        if self.algorithm not in {"root_music", "esprit"}:
            raise ValueError("未知自适应测角算法")
        function = root_music if self.algorithm == "root_music" else esprit
        candidates = function(*args, n_sources=self.n_sources, **options)
        return BartlettResult(
            np.array([]),
            np.array([]),
            snapshots.shape[1],
            context["phase_convention"],
            self.algorithm,
            "angles",
            candidates,
            self.snapshot_mode,
        )
