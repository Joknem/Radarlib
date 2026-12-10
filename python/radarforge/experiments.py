"""独立试验与参数扫描；保留失败试验，不把相关谱单元当作独立重复。"""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.stats import t


def parameter_grid(parameters):
    """按字典顺序生成笛卡尔积，每组参数为独立字典。"""
    names = tuple(parameters)
    values = [tuple(parameters[name]) for name in names]
    if any(not choices for choices in values):
        raise ValueError("参数候选集合不能为空")
    for combination in product(*values):
        yield dict(zip(names, combination, strict=True))


def monte_carlo(experiment, *, trials, seed=0, confidence=0.95):
    """调用 experiment(trial_seed) 返回指标字典，记录独立试验及均值 t 区间。

    置信区间针对独立试验均值，有限样本下采用 t 近似。失败试验仍出现在
    records 中；统计量明确记录成功样本数，不隐式填充为零误差。
    """
    if (
        isinstance(trials, bool)
        or not isinstance(trials, int)
        or trials < 1
        or not 0 < confidence < 1
    ):
        raise ValueError("试验数或置信水平非法")
    streams = np.random.SeedSequence(seed).spawn(trials)
    records = []
    for index, stream in enumerate(streams):
        trial_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
        start = perf_counter()
        record = {"trial": index, "seed": trial_seed}
        try:
            metrics = experiment(trial_seed)
            if not isinstance(metrics, dict) or any(
                not np.isscalar(v) or not np.isfinite(v) for v in metrics.values()
            ):
                raise ValueError("指标必须是有限标量字典；无定义指标应显式报告失败")
            record.update(status="ok", metrics={k: float(v) for k, v in metrics.items()})
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record["elapsed_s"] = perf_counter() - start
        records.append(record)
    names = sorted({k for r in records if r["status"] == "ok" for k in r["metrics"]})
    summary = {}
    for name in names:
        values = np.array(
            [r["metrics"][name] for r in records if r["status"] == "ok" and name in r["metrics"]]
        )
        mean = float(np.mean(values))
        margin = (
            float(
                t.ppf((1 + confidence) / 2, len(values) - 1)
                * np.std(values, ddof=1)
                / np.sqrt(len(values))
            )
            if len(values) > 1
            else None
        )
        summary[name] = {
            "mean": mean,
            "n_trials": len(values),
            "mean_confidence_interval": None if margin is None else [mean - margin, mean + margin],
        }
    return {
        "seed": seed,
        "confidence": confidence,
        "records": records,
        "summary": summary,
        "failed_trials": sum(r["status"] == "failed" for r in records),
    }
