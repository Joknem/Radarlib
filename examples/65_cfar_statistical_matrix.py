"""运行 CA/OS/Trimmed 三类 CFAR 的独立背景统计矩阵。

示例默认生成小型但完整的 H0 标定、H0 验证和 H1 目标检测报告；正式输出
放在 ``artifacts/cfar-statistical-matrix/``，该目录由 Git 忽略。它只使用
归一化线性功率背景，不能替代真实 PD/FMCW 前端的相关背景验收。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from radarforge import CFARMatrixConfig, render_cfar_matrix, run_cfar_matrix


def main() -> None:
    """解析样本预算、运行矩阵并写入报告和中文诊断图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/cfar-statistical-matrix"),
        help="被 Git 忽略的输出目录",
    )
    parser.add_argument("--calibration-trials", type=int, default=256)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args()
    config = CFARMatrixConfig(
        calibration_trials=args.calibration_trials,
        validation_trials=args.trials,
        seed=args.seed,
    )
    report = run_cfar_matrix(config)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    paths = render_cfar_matrix(report, args.output)
    rates = {
        model: {
            method: report["models"][model]["methods"][method]["summary"]
            for method in report["methods"]
        }
        for model in report["background_models"]
    }
    print(
        json.dumps(
            {
                "report": str(report_path),
                "figures": [str(path) for path in paths],
                "calibration_trials": config.calibration_trials,
                "validation_trials": config.validation_trials,
                "rates": rates,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
