"""检测与定位分开：同一检测掩码比较检测功率峰和实际有效通道平均功率峰。

四分支均采用局部峰、(1,1) 格半径、背景比排序和最多 4 个父单元。
每分支单独标定，使用新的独立种子流；完整正确与误输出同时验收。
"""

import runpy
from pathlib import Path

from radarforge import CandidateSelector

PREVIOUS = runpy.run_path(Path(__file__).with_name("39_local_peak_candidates.py"))
ENGINE = PREVIOUS["ENGINE"]
LABELS = ("single_statistic", "single_received", "adaptive_statistic", "adaptive_received")
NAMES = ("单通道／检测功率峰", "单通道／接收功率峰", "白化／检测功率峰", "白化／接收功率峰")
CALIBRATION_STREAM = "received-peak-candidates-calibration-v1"
VALIDATION_STREAM = "received-peak-candidates-validation-v1"


def acquire(case, index, stream):
    """完整前端生成同一复数观测；选峰节点不读取目标真值。"""
    cfg, original, source = ENGINE["acquire"](case, index, stream)
    processors = {}
    for prefix, detector in (("single", "baseline"), ("adaptive", "adaptive")):
        for suffix, metric in (("statistic", "power"), ("received", "received_power")):
            processors[f"{prefix}_{suffix}"] = original[detector].with_step(
                "candidates", CandidateSelector("background_ratio", metric, "local_maxima", (1, 1))
            )
    return cfg, processors, source


def main():
    """共用逐次评分、保存、审计分母和绘图流程，显式记录本实验的不同处理分支。"""
    PREVIOUS["main"](
        profile=dict(
            acquisition=acquire,
            labels=LABELS,
            branch_names=NAMES,
            calibration_stream=CALIBRATION_STREAM,
            validation_stream=VALIDATION_STREAM,
            script_path=Path(__file__),
            output=Path("artifacts/received-peak-candidates"),
            plot_prefix="received-peak",
            experiment_title="检测统计与观测峰位分离",
            parameters={
                "metric": "background_ratio",
                "group_metrics": ["power", "received_power"],
                "grouping": "local_maxima",
                "peak_radius": [1, 1],
                "max_detections": 4,
            },
        )
    )


if __name__ == "__main__":
    main()
