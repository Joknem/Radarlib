"""独立试验的有限样本门限标定；真值只在离线评分时使用。

覆盖概率与置信水平是不同参数。这里控制给定场景内每次独立试验的
超阈值事件，不将数据选择后的分量比解释成理论 CFAR 单元 Pfa。
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from .data import plain


def _real(value, name):
    """拒绝布尔值、复数、数组和非有限值，避免无效试验被转换成零事件。"""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} 必须是有限实数")
    return float(value)


def _probability(value, name):
    value = _real(value, name)
    if not 0 < value < 1:
        raise ValueError(f"{name} 必须在 (0,1)")
    return value


def _hash(value):
    """规范 JSON 摘要用于防误用与完整性检查，不提供数字签名身份认证。"""

    def normalize(item):
        # 浏览器 JSON 会把 10.0 写成 10；仅归一化等值表示，不把大整数转 float。
        if isinstance(item, Mapping):
            return {k: normalize(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(v) for v in item]
        if isinstance(item, np.generic):
            return normalize(item.item())
        if isinstance(item, float) and np.isfinite(item) and item.is_integer():
            return int(item)
        return item

    return hashlib.sha256(
        json.dumps(
            normalize(plain(value)), sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def calibrate_tolerance_threshold(scores, *, event_probability, confidence=0.95, floor=0.0):
    """返回单侧非参数容忍上限，适用于下游 score >= threshold 的筛选。

    scores 每项对应一次独立同分布的完整试验；None 仅表示该试验无候选事件，
    不能代替运行异常。令 N 为样本数，选择最小秩 k，使
    P[Binomial(N,p) <= N-k] <= 1-confidence。以第 k 个次序统计量的下一
    可表示浮点数为门限，处理含等值、无事件原子的分布仍然保守。
    返回的保证针对未来同分布试验；相邻单元和相关 CPI 不能冒充独立重复。
    """
    p = _probability(event_probability, "event_probability")
    confidence = _probability(confidence, "confidence")
    floor = _real(floor, "floor")
    if floor < 0:
        raise ValueError("floor 必须非负")
    try:
        samples = [None if v is None else _real(v, "score") for v in scores]
    except TypeError as exc:
        raise ValueError("scores 必须是非空一维独立试验序列") from exc
    n = len(samples)
    if not n:
        raise ValueError("scores 必须是非空一维独立试验序列")
    log_failure = np.log1p(-confidence)
    if n * np.log1p(-p) > log_failure:
        minimum = int(np.ceil(log_failure / np.log1p(-p)))
        raise ValueError(f"独立标定试验不足：至少需要 {minimum} 次，收到 {n} 次")
    low, high = 1, n
    while low < high:
        middle = (low + high) // 2
        if binom.logcdf(n - middle, n, p) <= log_failure:
            high = middle
        else:
            low = middle + 1
    values = np.array([-np.inf if v is None else v for v in samples])
    order_value = float(np.partition(values, low - 1)[low - 1])
    with np.errstate(over="ignore"):
        threshold = float(np.nextafter(max(floor, order_value), np.inf))
    if not np.isfinite(threshold):
        raise ValueError("无法产生有限的严格上界门限")
    return {
        "method": "one_sided_order_statistic_v1",
        "event_probability": p,
        "confidence": confidence,
        "confidence_lower_bound": float(binom.sf(n - low, n, p)),
        "failure_probability_bound": float(binom.cdf(n - low, n, p)),
        "n_trials": n,
        "no_event_trials": samples.count(None),
        "rank": low,
        "order_value": None if not np.isfinite(order_value) else order_value,
        "floor": floor,
        "threshold": threshold,
        "comparison": ">=",
    }


def calibrate_stratified_threshold(strata, *, event_probability, confidence=0.95, floor=0.0):
    """各预先声明场景分配相同置信失败预算，再取公共门限最大值。

    联合保证覆盖列出的所有场景及其混合，不自动外推到新的背景、目标强度
    或处理配置。场景内必须独立同分布；场景之间无需独立即可使用联合界。
    """
    confidence = _probability(confidence, "confidence")
    if (
        not isinstance(strata, Mapping)
        or not strata
        or any(not isinstance(k, str) or not k for k in strata)
    ):
        raise ValueError("strata 必须是非空的场景名称到独立试验序列映射")
    per_confidence = 1 - (1 - confidence) / len(strata)
    if per_confidence == 1:
        raise ValueError("场景数与置信水平超出可表示精度")
    reports = {
        name: calibrate_tolerance_threshold(
            strata[name],
            event_probability=event_probability,
            confidence=per_confidence,
            floor=floor,
        )
        for name in sorted(strata)
    }
    return {
        "method": "stratified_order_statistic_union_bound_v1",
        "event_probability": float(event_probability),
        "confidence": confidence,
        "confidence_lower_bound": max(
            0.0, 1 - sum(r["failure_probability_bound"] for r in reports.values())
        ),
        "floor": float(floor),
        "threshold": max(r["threshold"] for r in reports.values()),
        "strata": reports,
    }


def binomial_upper_summary(events, trials, *, confidence=0.95):
    """独立验证事件率的单侧 Clopper–Pearson 上界；无样本时上界为 1。

    不负责丢弃程序失败；调用者必须另列未知事件并用最坏情形计数提供上界。
    多个同时验证的场景可在调用前分配置信失败预算。
    """
    confidence = _probability(confidence, "confidence")
    if (
        any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
            for v in (events, trials)
        )
        or not 0 <= events <= trials
    ):
        raise ValueError("events/trials 必须是合法非负整数计数")
    return {
        "events": int(events),
        "trials": int(trials),
        "rate": events / trials if trials else None,
        "upper_bound": 1.0
        if events == trials
        else float(beta.ppf(confidence, events + 1, trials - events)),
        "confidence": confidence,
        "method": "Clopper-Pearson-one-sided",
    }


def _finite_score_samples(values, name):
    """校验一维有限分数；拒绝把无效检测悄悄当成低质量杂波。"""
    try:
        samples = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限一维数值序列") from exc
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"{name} 必须是非空有限一维数值序列")
    return samples


def calibrate_birth_ratio_threshold(
    background_ratio_db,
    *,
    target_false_birth_rate=0.01,
    confidence=0.95,
    source="independent_no_target_background",
):
    """从无目标背景比样本标定 MHT 的新生质量门限。

    ``background_ratio_db`` 是每个独立 CPI 预先固定位置取得的
    ``10*log10(CUT/background)`` 样本。门限事件定义为
    ``background_ratio_db >= threshold_db``，与
    :class:`~radarforge.tracking.MultiHypothesisPlanarTracker` 的
    ``birth_ratio_db`` 完全一致。标定使用单侧有限样本次序统计量：在给定
    ``confidence`` 下，为同分布未来 CPI 的超门限率提供边际保证。相邻
    距离单元、同一 CPI 的多个检测或调参后样本不能冒充独立试验。

    该函数只产生门限报告，不读取真值，也不修改跟踪器。将报告接入 MHT
    时使用 :func:`apply_birth_ratio_calibration`，或把返回的
    ``threshold_db`` 写入配置中的 ``tracking.birth_ratio_db``。
    """
    samples = _finite_score_samples(background_ratio_db, "background_ratio_db")
    target_false_birth_rate = _probability(target_false_birth_rate, "target_false_birth_rate")
    confidence = _probability(confidence, "confidence")
    if not isinstance(source, str) or not source:
        raise ValueError("source 必须是非空字符串")
    statistics = calibrate_tolerance_threshold(
        samples.tolist(), event_probability=target_false_birth_rate, confidence=confidence
    )
    payload = {
        "format": "radarforge-birth-ratio-calibration-v1",
        "feature": "background_ratio_db",
        "comparison": ">=",
        "source": source,
        "target_false_birth_rate": target_false_birth_rate,
        "confidence": confidence,
        "threshold_db": statistics["threshold"],
        "calibration": statistics,
    }
    return {**payload, "sha256": _hash(payload)}


def validate_birth_ratio_threshold(
    background_ratio_db,
    threshold_db,
    *,
    confidence=0.95,
    target_false_birth_rate=None,
):
    """用独立无目标样本验证新生门限，并返回率、Wilson 区间和单侧上界。

    验证样本必须来自未参与门限选择的独立 CPI。 ``rate`` 是验证集内
    ``ratio >= threshold_db`` 的比例；``interval`` 是双侧 Wilson 区间，
    ``upper_bound`` 是单侧 Clopper--Pearson 上界，适合检查目标虚警率约束。
    ``target_false_birth_rate`` 只用于报告 ``meets_target``，不会改变统计量。
    """
    samples = _finite_score_samples(background_ratio_db, "background_ratio_db")
    threshold_db = _real(threshold_db, "threshold_db")
    confidence = _probability(confidence, "confidence")
    if target_false_birth_rate is not None:
        target_false_birth_rate = _probability(target_false_birth_rate, "target_false_birth_rate")
    events = int(np.count_nonzero(samples >= threshold_db))
    from .evaluation import binomial_summary

    summary = binomial_summary(events, len(samples), confidence=confidence)
    upper = binomial_upper_summary(events, len(samples), confidence=confidence)
    return {
        "format": "radarforge-birth-ratio-validation-v1",
        "feature": "background_ratio_db",
        "comparison": ">=",
        "threshold_db": threshold_db,
        "target_false_birth_rate": target_false_birth_rate,
        "confidence": confidence,
        "events": events,
        "trials": int(len(samples)),
        "rate": summary["rate"],
        "interval": summary["interval"],
        "upper_bound": upper["upper_bound"],
        "interval_method": summary["method"],
        "upper_bound_method": upper["method"],
        "meets_target": (
            None
            if target_false_birth_rate is None
            else bool(upper["upper_bound"] <= target_false_birth_rate)
        ),
    }


def finalize_birth_ratio_calibration(report, validation):
    """把独立验证摘要写入标定报告并重新计算完整性摘要。

    标定和验证通常来自两个独立文件或两个独立随机流。该函数把验证结果
    放入同一个可供配置引用的 JSON 报告，同时保留原始门限统计；任何字段
    改动都会改变 ``sha256``，配置装配时即可拒绝被篡改或错配的报告。
    """
    if not isinstance(report, Mapping) or report.get("format") != (
        "radarforge-birth-ratio-calibration-v1"
    ):
        raise ValueError("新生门限报告格式不符")
    payload = {key: value for key, value in report.items() if key != "sha256"}
    if report.get("sha256") != _hash(payload):
        raise ValueError("新生门限报告完整性不符")
    if not isinstance(validation, Mapping) or validation.get("format") != (
        "radarforge-birth-ratio-validation-v1"
    ):
        raise ValueError("独立验证摘要格式不符")
    if validation.get("threshold_db") != report.get("threshold_db"):
        raise ValueError("独立验证摘要使用了不同的新生门限")
    payload["validation"] = dict(validation)
    return {**payload, "sha256": _hash(payload)}


def apply_birth_ratio_calibration(tracker, report):
    """把完整新生门限报告接入一个空闲的 MHT，并返回新的空状态实例。

    处理器和跟踪器分别持有运行状态；因此不会原地修改已有跟踪器，也不会
    把标定集写入运行数据。传入带历史路径的实例会被拒绝，避免在运行中
    偷换门限造成前后统计口径不一致。
    """
    if not isinstance(report, Mapping) or report.get("format") != (
        "radarforge-birth-ratio-calibration-v1"
    ):
        raise ValueError("新生门限报告格式不符")
    if report.get("feature") != "background_ratio_db" or report.get("comparison") != ">=":
        raise ValueError("新生门限报告的质量分数契约不符")
    payload = {key: value for key, value in report.items() if key != "sha256"}
    if report.get("sha256") != _hash(payload):
        raise ValueError("新生门限报告完整性不符")
    threshold_db = _real(report.get("threshold_db"), "threshold_db")
    parameters = getattr(tracker, "parameters", lambda: {})()
    if parameters.get("kind") != "multi_hypothesis":
        raise ValueError("新生门限只能接入 MultiHypothesisPlanarTracker")
    if getattr(tracker, "_hypotheses", None):
        raise ValueError("只能给没有历史路径的空闲 MHT 接入新生门限")
    from dataclasses import replace

    return replace(tracker, birth_ratio_db=threshold_db)


@lru_cache(maxsize=1)
def _code_identity():
    """绑定安装版本与内置 Python 实现；第三方插件仍须正确声明 describe 版本。"""
    root = Path(__file__).parent
    return {
        "package_version": version("radarforge"),
        "numerical_dependencies": {name: version(name) for name in ("numpy", "scipy")},
        "python_sources_sha256": _hash(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}
        ),
    }


def _processor_identity(processor):
    description = processor.describe()
    description.pop("threshold_calibration", None)
    return _hash({"code": _code_identity(), "processor": description})


def _component_stage(processor):
    from .directions import DirectionCellResolver
    from .spatial_components import SpatialCellResolver

    stage = processor.steps.get("association")
    if type(stage) not in (SpatialCellResolver, DirectionCellResolver):
        raise ValueError("标定仅支持候选联合拟合后单调筛选的内置分量节点")
    if any(s.describe().get("stateful", True) for s in processor.execution_steps().values()):
        raise ValueError("本标定以独立 CPI 为单位；有状态链需要另行标定完整序列")
    return stage


def _input_spec(block):
    """绑定观测契约，忽略数据值、真值、来源路径及绝对时间起点。"""
    return {
        "shape": list(block.data.shape),
        "dtype": str(block.data.dtype),
        "ranges_sha256": hashlib.sha256(block.range_axis_m.astype("<f8").tobytes()).hexdigest(),
        "validity_sha256": hashlib.sha256(block.validity.tobytes()).hexdigest(),
        "channels": [asdict(c) for c in block.channels],
        "phase_convention": block.phase_convention,
        "pulse_coherent": block.pulse_coherent,
        "channel_coherent": block.channel_coherent,
        "acquisition": plain(block.acquisition),
        "calibration": plain(block.calibration),
        "pulse_offsets_s": (block.pulse_times_s - block.pulse_times_s[0]).tolist(),
    }


def calibrate_component_threshold(
    processor, block, strata, *, scope, provenance, event_probability=0.05, confidence=0.95
):
    """生成独立评估报告；strata 是各场景每 CPI 未匹配分量比最大值或 None。

    processor 必须用 0 dB 下限计算评分，scope 显式描述各场景分布和评分门限，
    provenance 记录采集种子与评分实现。输入契约由代表性原始距离像绑定。
    评分必须包含全部基线输出；运行异常应停止标定，不能传入 None。
    """
    stage = _component_stage(processor)
    if stage.min_component_ratio_db != 0:
        raise ValueError("标定基线分量门限必须为 0 dB")
    if (
        not isinstance(strata, Mapping)
        or not isinstance(scope, Mapping)
        or set(scope) != set(strata)
        or any(not isinstance(value, Mapping) or not value for value in scope.values())
        or not isinstance(provenance, Mapping)
        or not provenance
    ):
        raise ValueError("scope 必须逐场景声明分布，provenance 必须记录试验身份")
    samples = {name: list(values) for name, values in strata.items()}
    statistical = calibrate_stratified_threshold(
        samples, event_probability=event_probability, confidence=confidence
    )
    applied = processor.with_step(
        "association", replace(stage, min_component_ratio_db=statistical["threshold"])
    )
    report = {
        "format": "radarforge-component-calibration-v1",
        "code": dict(_code_identity()),
        "baseline_identity": _processor_identity(processor),
        "applied_identity": _processor_identity(applied),
        "input_spec": _input_spec(block),
        "event": "at_least_one_extra_assigned_point_per_independent_cpi",
        "scope": plain(scope),
        "provenance": plain(provenance),
        "statistics": statistical,
        "scores": samples,
    }
    # 分数/真值配置留在离线报告，正常处理器只携带小型说明与契约。
    return {**report, "sha256": _hash(report)}


def apply_component_calibration(processor, report):
    """核验完整标定报告并返回带约束的新处理器；换步骤后必须重新标定或移除说明。"""
    stage = _component_stage(processor)
    report = plain(report)
    payload = {k: v for k, v in report.items() if k != "sha256"}
    if report.get("format") != "radarforge-component-calibration-v1" or report.get(
        "sha256"
    ) != _hash(payload):
        raise ValueError("标定报告格式或完整性不符")
    baseline = processor.with_step("association", replace(stage, min_component_ratio_db=0.0))
    if (
        _processor_identity(baseline) != report["baseline_identity"]
        or report["code"] != _code_identity()
    ):
        raise ValueError("处理配置或实现已改变，不能沿用此标定")
    stats = report["statistics"]
    expected = calibrate_stratified_threshold(
        report["scores"],
        event_probability=stats["event_probability"],
        confidence=stats["confidence"],
    )
    if _hash(expected) != _hash(stats):
        raise ValueError("标定统计与原始独立试验分数不符")
    applied = processor.with_step(
        "association", replace(stage, min_component_ratio_db=stats["threshold"])
    )
    if _processor_identity(applied) != report["applied_identity"]:
        raise ValueError("标定后的处理配置不符")
    receipt = {key: report[key] for key in ("sha256", "applied_identity", "input_spec", "event")}
    receipt.update(
        statistics=stats,
        declared_strata=list(report["scope"]),
        scope_notice="仅适用于报告声明的同分布独立 CPI；元数据检查不能证明背景分布匹配",
    )
    return replace(applied, threshold_calibration=receipt)


def check_component_calibration(processor, block=None):
    """在运行入口拒绝配置漂移；原始 CPI 的轴、单位、通道和采样模式也需相符。"""
    receipt = plain(processor.threshold_calibration)
    if _processor_identity(processor) != receipt["applied_identity"]:
        raise ValueError(
            "处理配置已改变：请重新标定，或移除 threshold_calibration 后作为未标定流程运行"
        )
    if block is not None:
        actual, expected = _input_spec(block), dict(receipt["input_spec"])
        times, reference = actual.pop("pulse_offsets_s"), expected.pop("pulse_offsets_s")
        if _hash(actual) != _hash(expected) or not np.allclose(
            times, reference, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("输入 CPI 契约超出标定范围：检查形状、轴、单位、通道、时序和有效性")
