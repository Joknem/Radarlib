"""软件雷达命令行：与浏览器共用配置与运行入口。"""

import argparse
import json
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .config import build_run, load_config, resolve_config_paths, validate_config
from .io import NumpyRangeProfileSource, RecordedSource


def main(argv=None):
    """运行配置检查、仿真/回放、数据检查或本地界面。"""
    parser = argparse.ArgumentParser(prog="radarforge", description="RadarForge 统一软件雷达")
    parser.add_argument(
        "--version", action="version", version=f"RadarForge {version('radarforge')}"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        command = sub.add_parser(name)
        command.add_argument("config", type=Path)
        if name == "run":
            command.add_argument("--output", type=Path)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("path", type=Path)
    calibrate = sub.add_parser(
        "calibrate-birth", help="由独立 background_ratio_db 样本生成 MHT 新生门限报告"
    )
    calibrate.add_argument("calibration", type=Path, help="标定集 .npy，一 CPI 一个分数")
    calibrate.add_argument("--validation", type=Path, required=True, help="独立验证集 .npy")
    calibrate.add_argument("--output", type=Path, required=True, help="输出 JSON 报告路径")
    calibrate.add_argument("--target-false-birth-rate", type=float, default=0.01)
    calibrate.add_argument("--confidence", type=float, default=0.95)
    calibrate.add_argument("--source", default="cli-independent-no-target")
    recover = sub.add_parser("recover", help="从采集检查点创建保留原记录的恢复分支")
    recover.add_argument("checkpoint", type=Path)
    recover.add_argument("--output", type=Path, required=True)
    recover.add_argument("--config", type=Path)
    recover.add_argument("--memory-budget-mib", type=int, default=64)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            import uvicorn

            from .webapp import create_app

            uvicorn.run(create_app(args.output_root), host="127.0.0.1", port=args.port)
            return 0
        if args.command == "calibrate-birth":
            from .calibration import (
                calibrate_birth_ratio_threshold,
                finalize_birth_ratio_calibration,
                validate_birth_ratio_threshold,
            )

            calibration_samples = np.load(args.calibration, allow_pickle=False)
            validation_samples = np.load(args.validation, allow_pickle=False)
            calibration_report = calibrate_birth_ratio_threshold(
                calibration_samples,
                target_false_birth_rate=args.target_false_birth_rate,
                confidence=args.confidence,
                source=args.source,
            )
            validation_report = validate_birth_ratio_threshold(
                validation_samples,
                calibration_report["threshold_db"],
                confidence=args.confidence,
                target_false_birth_rate=args.target_false_birth_rate,
            )
            value = finalize_birth_ratio_calibration(calibration_report, validation_report)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            value = {"output": str(args.output.resolve()), "report": value}
            print(json.dumps(value, ensure_ascii=False, indent=2))
            return 0
        if args.command == "recover":
            from .recovery import recover_checkpoint

            config = (
                None
                if args.config is None
                else resolve_config_paths(load_config(args.config), args.config.resolve().parent)
            )
            value = recover_checkpoint(
                args.checkpoint,
                args.output,
                configuration=config,
                memory_budget_bytes=args.memory_budget_mib * 1024**2,
            )
        elif args.command == "inspect":
            if (args.path / "manifest.json").exists():
                from .frontend_io import FrontendRecordedSource

                manifest = json.loads((args.path / "manifest.json").read_text(encoding="utf-8"))
                source = (
                    FrontendRecordedSource
                    if manifest.get("format")
                    in {"radarforge-frontend", "radarforge-frontend-stream"}
                    else NumpyRangeProfileSource
                    if manifest.get("format") == "radarforge-numpy-range-profile"
                    else RecordedSource
                )
                instance = source(args.path)
                value = (
                    instance.inspect() if source is NumpyRangeProfileSource else instance.describe()
                )
            else:
                value = json.loads((args.path / "status.json").read_text(encoding="utf-8"))
        else:
            config = resolve_config_paths(load_config(args.config), args.config.resolve().parent)
            if args.command == "validate":
                value = validate_config(config, base_dir=args.config.resolve().parent)
            else:
                if args.output is None and "output" not in config.get("run", {}):
                    args.output = Path("artifacts/runs") / uuid.uuid4().hex[:12]
                if (
                    config.get("source", {}).get("kind", "simulation") == "simulation"
                    and args.output is not None
                    and not config.get("run", {}).get("resume_from")
                ):
                    config.setdefault("source", {"kind": "simulation"}).setdefault(
                        "record_boundary", str((args.output / "capture").resolve())
                    )
                run = build_run(config, base_dir=args.config.resolve().parent, output=args.output)
                from .io import SimulationSource

                if (
                    isinstance(run.source, SimulationSource)
                    and run.source.record_boundary is None
                    and run.resume_from is None
                ):
                    run.source.record_boundary = run.output / "capture"
                    config.setdefault("source", {})["record_boundary"] = str(
                        run.source.record_boundary.resolve()
                    )
                    run.configuration = config
                value = asdict(run.run())
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, TypeError, OSError, KeyError, ImportError) as exc:
        parser.exit(2, f"RadarForge：{exc}\n")


if __name__ == "__main__":
    main()
