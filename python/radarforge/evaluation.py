"""独立评估工具：成对试验、固定门控匹配和明确分母的统计报告。

本模块可读取真值，算法分支只能接收实际观测。所有置信区间以独立试验
为重复单位；相邻距离/频率单元、平滑子阵均不自动增加独立样本数。
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import norm, t


def indexed_seed(seed, case_id, trial, stream="validation"):
    """由实验身份、绝对试验索引和具名流产生稳定种子，不依赖扫描顺序。"""
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (seed, trial)):
        raise ValueError("seed 和 trial 必须为非负整数")
    if not all(isinstance(x, str) and x for x in (case_id, stream)):
        raise ValueError("case_id 和 stream 必须是非空字符串")
    encoded = json.dumps(["radarforge-trial-seed-v1", seed, case_id, trial, stream]).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def binomial_summary(successes, trials, *, confidence=0.95):
    """Bernoulli 独立试验的 Wilson 区间；零命中仍有非零上界。"""
    if (
        any(
            isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (successes, trials)
        )
        or not 0 <= successes <= trials
        or not 0 < confidence < 1
    ):
        raise ValueError("成功数、试验数或置信水平非法")
    if trials == 0:
        return {"successes": int(successes), "trials": 0, "rate": None, "interval": None}
    p, z = successes / trials, float(norm.ppf((1 + confidence) / 2))
    divisor = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / divisor
    radius = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / divisor
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": p,
        "interval": [max(0.0, center - radius), min(1.0, center + radius)],
        "method": "Wilson",
        "confidence": confidence,
    }


def independent_mean_summary(values, *, confidence=0.95):
    """独立试验标量均值的 t 近似；无样本或无样本变异时不伪造精确区间。"""
    x = np.asarray(values, float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ValueError("均值统计需要有限一维样本和合法置信水平")
    mean = None if not x.size else float(x.mean())
    margin = None
    if x.size > 1 and np.ptp(x) > 0:
        margin = float(t.ppf((1 + confidence) / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return {
        "mean": mean,
        "n_trials": int(x.size),
        "interval": None if margin is None else [mean - margin, mean + margin],
        "method": "independent_trial_t_approximation",
        "confidence": confidence,
    }


def match_points(truth, estimates, gates):
    """在预先指定的逐维门限内一对一匹配，优先最多匹配，再最小化归一化误差。

    truth/estimates 为 (目标数,维数)，gates 的单位逐维与观测一致。
    一个宽峰不能同时匹配两个目标；门外最接近点仍记为漏检与未匹配估计。
    """
    gates = np.asarray(gates, float)
    if gates.ndim != 1 or not gates.size or not np.isfinite(gates).all() or np.any(gates <= 0):
        raise ValueError("匹配门限必须是正有限一维数组")
    arrays = []
    for value in (truth, estimates):
        array = np.asarray(value, float)
        if array.size == 0:
            array = array.reshape(0, len(gates))
        if array.ndim != 2 or array.shape[1] != len(gates) or not np.isfinite(array).all():
            raise ValueError("匹配坐标必须是与门限维度一致的有限二维数组")
        arrays.append(array)
    expected, observed = arrays
    n, m = len(expected), len(observed)
    matches = []
    if n and m:
        error = observed[None] - expected[:, None]
        normalized = abs(error) / gates
        valid = np.all(normalized <= 1, axis=-1)
        # 每次增加一个匹配的收益超过所有已配对误差总和，确保最大匹配数。
        penalty = n + 1.0
        cost = np.full((n, m + n), penalty)
        cost[:, :m] = np.where(valid, np.mean(normalized**2, axis=-1), 2 * penalty)
        rows, cols = linear_sum_assignment(cost)
        matches = [
            {"truth": int(i), "estimate": int(j), "error": error[i, j].tolist()}
            for i, j in zip(rows, cols, strict=True)
            if j < m and valid[i, j]
        ]
    return {
        "matches": matches,
        "missed": [i for i in range(n) if i not in {p["truth"] for p in matches}],
        "unassigned": [j for j in range(m) if j not in {p["estimate"] for p in matches}],
    }


def spectrum_peaks(spectrum, *, max_peaks, min_separation_deg=1.0):
    """只根据观测选峰，不在真值角度附近搜索；端点峰和 Root/ESPRIT 候选保留。"""
    if isinstance(max_peaks, bool) or not isinstance(max_peaks, int) or max_peaks < 1:
        raise ValueError("max_peaks 必须由实验配置显式指定正整数")
    if not np.isfinite(min_separation_deg) or min_separation_deg <= 0:
        raise ValueError("角度最小分隔必须正有限")
    if spectrum.statistic == "angles":
        return np.sort(np.asarray(spectrum.estimated_angles_deg, float))
    power, angles = np.asarray(spectrum.power), np.asarray(spectrum.scan_angles_deg)
    if not power.size or np.ptp(power) == 0:
        return np.array([], float)
    peaks = find_peaks(np.r_[-np.inf, power, -np.inf])[0] - 1
    selected = []
    for i in peaks[np.argsort(-power[peaks], kind="stable")]:
        if all(abs(angles[i] - angles[j]) >= min_separation_deg for j in selected):
            selected.append(i)
            if len(selected) == max_peaks:
                break
    return np.sort(angles[selected])


def calibrate_threshold(ratios, *, pfa):
    """由独立无目标试验的 CUT/背景比标定门限乘数，保留有限样本次序。

    取第 ceil((N+1)(1-pfa)) 个有序样本；新试验与标定集可交换时，超阈值
    概率的边际上界由秩给出。它不是对某一次标定结果的条件 Pfa 保证。
    不能把一张图里共享训练窗的比值当作本函数要求的独立标定试验。
    """
    values = np.asarray(ratios, float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("标定比值必须是非空、非负有限的一维独立试验样本")
    if not np.isfinite(pfa) or not 0 < pfa < 1:
        raise ValueError("pfa 必须位于 (0,1)")
    rank = int(np.ceil((len(values) + 1) * (1 - pfa)))
    if rank > len(values):
        raise ValueError("独立标定试验数不足以给出该 Pfa 的有限门限")
    scale = float(np.partition(values, rank - 1)[rank - 1])
    if scale <= 0:
        raise ValueError("标定分布退化，不能产生正门限")
    return {
        "threshold_scale": scale,
        "pfa_requested": pfa,
        "n_trials": len(values),
        "order_statistic_rank": rank,
        "marginal_rank_bound": (len(values) + 1 - rank) / (len(values) + 1),
    }


def paired_trials(
    generate,
    branches,
    evaluate,
    *,
    trials,
    seed=0,
    case_id="experiment",
    probability_keys=(),
    metric_keys=(),
    confidence=0.95,
    on_trial=None,
    probability_failure="missing",
):
    """每次只生成一份观测供所有分支处理，再由独立评估器接收结果与真值。

    generate(trial_seed) -> (observation, reference)，branch(observation) -> result，
    evaluate(result, reference) -> {metrics:字典, details:可选JSON}。
    probability_failure=zero 将异常计为任务不成功；missing 则单列未知事件，
    用于不能把处理异常解释成“无虚警”的统计。连续误差只统计有定义值。
    on_trial 可按需保存首个失败观测，不在内存积累全部 IQ。
    """
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1 or not branches:
        raise ValueError("需要正整数试验数和非空算法分支")
    if set(probability_keys) & set(metric_keys):
        raise ValueError("概率指标与连续指标不得重名")
    if probability_failure not in {"zero", "missing"} or not 0 < confidence < 1:
        raise ValueError("概率异常策略或置信水平无效")
    records = []
    for index in range(trials):
        trial_seed = indexed_seed(seed, case_id, index)
        record = {"trial": index, "seed": trial_seed, "branches": {}}
        observation = reference = None
        try:
            observation, reference = generate(trial_seed)
        except Exception as exc:
            record["generation_error"] = f"{type(exc).__name__}: {exc}"
        for name, branch in branches.items():
            start = perf_counter()
            try:
                if "generation_error" in record:
                    raise RuntimeError(record["generation_error"])
                assessed = evaluate(branch(observation), reference)
                metrics = assessed["metrics"]
                if any(k not in metrics for k in metric_keys):
                    raise ValueError("连续指标必须完整；无定义误差显式使用 None")
                if any(
                    k not in metrics or metrics[k] not in (True, False, 0, 1)
                    for k in probability_keys
                ):
                    raise ValueError("概率指标必须完整且为二元事件")
                if any(
                    v is not None and (not np.isscalar(v) or not np.isfinite(v))
                    for v in metrics.values()
                ):
                    raise ValueError("指标必须有限；无定义误差使用 None")
                entry = {
                    "status": "ok",
                    "metrics": {k: None if v is None else float(v) for k, v in metrics.items()},
                    "details": assessed.get("details", {}),
                }
                json.dumps(entry, allow_nan=False)
            except Exception as exc:
                entry = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            entry["elapsed_s"] = perf_counter() - start
            record["branches"][name] = entry
        records.append(record)
        if on_trial is not None:
            on_trial(observation, reference, record)
    summary = {}
    for name in branches:
        entries = [r["branches"][name] for r in records]
        ok = [e for e in entries if e["status"] == "ok"]
        summary[name] = {
            "attempted_trials": trials,
            "failed_trials": trials - len(ok),
            "probabilities": {
                k: binomial_summary(
                    sum(e["metrics"][k] == 1 for e in ok),
                    trials if probability_failure == "zero" else len(ok),
                    confidence=confidence,
                )
                for k in probability_keys
            },
            "conditional_metrics": {
                k: independent_mean_summary(
                    [e["metrics"][k] for e in ok if e["metrics"].get(k) is not None],
                    confidence=confidence,
                )
                for k in metric_keys
            },
        }
    paired = {}
    for left, right in combinations(branches, 2):
        paired[f"{right} - {left}"] = {}
        for key in probability_keys:
            pairs = [
                r
                for r in records
                if probability_failure == "zero"
                or all(r["branches"][name]["status"] == "ok" for name in (left, right))
            ]
            values = {
                name: np.array([r["branches"][name].get("metrics", {}).get(key, 0) for r in pairs])
                for name in (left, right)
            }
            delta = values[right] - values[left]
            paired[f"{right} - {left}"][key] = {
                "mean_difference": float(delta.mean()) if len(delta) else None,
                "right_only": int(np.sum(delta > 0)),
                "left_only": int(np.sum(delta < 0)),
                "ties": int(np.sum(delta == 0)),
                "n_pairs": len(pairs),
            }
    return {
        "schema_version": 1,
        "seed_algorithm": "radarforge-trial-seed-v1",
        "seed": seed,
        "case_id": case_id,
        "records": records,
        "summary": summary,
        "paired": paired,
        "probability_failure": probability_failure,
    }
