"""在仓库外分别验证纯核心与 UI wheel；不安装开发依赖、原生扩展或 GPU。"""

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def check_core(configs):
    """走实际 CLI 入口，保存、回放、替换测角，并检查全部 CPI 的产品。"""
    import numpy as np

    from radarforge import (
        NumpyRangeProfileSource,
        RadarProcessor,
        RadarRun,
        save_numpy_range_profile,
    )
    from radarforge.cli import main
    from radarforge.runtime import load_result_input

    def command(args):
        """捕获 CLI 的 JSON，避免验收摘要混入用户输出。"""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert main(args) == 0
        return json.loads(output.getvalue())

    records = []
    for name, config in configs.items():
        frontend_config = copy.deepcopy(config)
        file = Path(f"{name}.json").resolve()
        file.write_text(json.dumps(config))
        command(["validate", str(file)])
        original = Path(f"{name}-simulation").resolve()
        command(["run", str(file), "--output", str(original)])
        command(["inspect", str(original / "capture")])
        config["source"] = {
            "kind": "recorded",
            "path": str(original / "capture"),
            "block_pulses": 3,
        }
        file.write_text(json.dumps(config))
        replay = Path(f"{name}-replay").resolve()
        command(["run", str(file), "--output", str(replay)])
        assert command(["inspect", str(replay)])["status"] == "completed"
        shapes = []
        for left in sorted(original.glob("cpi_*")):
            right = replay / left.name
            for array in left.glob("*.npy"):
                np.testing.assert_array_equal(np.load(array), np.load(right / array.name))
            first = json.loads((left / "result.json").read_text())
            again = json.loads((right / "result.json").read_text())
            assert first["detections"] == again["detections"]
            shapes.append(list(np.load(left / "rdm.npy").shape))
        channels = (
            len(config["geometry"]["rx_positions_m"])
            if "geometry" in config
            else config["array"]["n_elements"]
        )
        assert shapes and all(s[0] == channels for s in shapes)
        directions_checked = name == "pd-directions"
        if directions_checked:
            assert len(first["detections"]) == 2
            assert all(p["elevation_deg"] is not None for p in first["detections"])
            assert all(
                s["dimensions"] == 2 and s["axis_order"] == ["elevation", "azimuth"]
                for s in first["angle_spectra"]
            )
        components_checked = name == "pd-components"
        if components_checked:
            points = first["detections"]
            assert len(points) == 2
            assert {p["association_status"] for p in points} == {"resolved_multiple"}
            assert len({(p["doppler_bin"], p["range_bin"]) for p in points}) == 1
            np.testing.assert_allclose([p["azimuth_deg"] for p in points], [-20, 30], atol=1)
            assert all(p["component_power"] > 0 for p in points)
        weighted_checked = name == "pd-weighted-components"
        if weighted_checked:
            diagnostics = [
                s["spatial_metadata"]["association"]["background_metadata"]
                for s in first["angle_spectra"]
            ]
            assert diagnostics and all(d["status"] == "available" for d in diagnostics)
            assert all(d["fit_metric"] == "inverse_background_shape" for d in diagnostics)
            assert all(len(d["reference"]["matrix_real"]) == channels for d in diagnostics)
        switched = False
        if channels > 1:
            if directions_checked:
                config["plugins"]["angle"]["algorithm"] = "mvdr"
            else:
                config["plugins"] = {
                    "covariance": {"kind": "covariance", "diagonal_loading": 0.001},
                    "angle": {"kind": "spatial_angle", "algorithm": "mvdr", "n_sources": 1},
                }
            file.write_text(json.dumps(config))
            branch = Path(f"{name}-mvdr").resolve()
            command(["run", str(file), "--output", str(branch)])
            for left in sorted(original.glob("cpi_*")):
                right = branch / left.name
                for field in ("rdm", "threshold_power", "detections"):
                    np.testing.assert_array_equal(
                        np.load(left / f"{field}.npy"), np.load(right / f"{field}.npy")
                    )
                result = json.loads((right / "result.json").read_text())
                assert result["detections"]
                assert any(s and s["method"] == "mvdr" for s in result["angle_spectra"])
            switched = True
        if name == "pd-300mhz":
            axis = np.load(original / "cpi_000000/range_axis_m.npy")
            np.testing.assert_allclose(np.diff(axis), 299792458 / (2 * 600e6), rtol=1e-10)
        numpy_source_equal = False
        if name == "pd-4":
            # 安装包也验证未来实测适配的通用 NPY 边界，而不是只在源码测试中导出该类。
            imported = load_result_input(original / "cpi_000000")
            imported_path = Path(f"{name}-numpy-adapter").resolve()
            save_numpy_range_profile(imported_path, imported, metadata={"fixture": "install-check"})
            imported_results = list(
                RadarRun(
                    NumpyRangeProfileSource(imported_path, block_pulses=3),
                    RadarProcessor.from_config({"slow_window": "hann", "max_detections": 32}),
                    cpi_pulses=imported.data.shape[1],
                ).iter_results()
            )
            assert len(imported_results) == 1
            np.testing.assert_array_equal(
                imported_results[0].rdm.data,
                np.load(original / "cpi_000000/rdm.npy"),
            )
            numpy_source_equal = True
        stream_checked = direct_checked = seek_checked = False
        if name in {"pd-4", "fmcw-4"}:
            # 安装包也必须恢复真实 MTI 状态，不能仅凭仓库导入的测试证明定位可用。
            seek_config = copy.deepcopy(config)
            seek_config.setdefault("plugins", {})["clutter"] = {"kind": "mti", "order": 1}
            file.write_text(json.dumps(seek_config))
            seek_full = Path(f"{name}-seek-full").resolve()
            command(["run", str(file), "--output", str(seek_full)])
            seek_config["run"].update(
                start_cpi=1,
                stop_cpi=2,
                checkpoint_directory=str(Path(f"{name}-seek-cache").resolve()),
                checkpoint_interval_cpis=1,
            )
            file.write_text(json.dumps(seek_config))
            for label, restored in (("warm", 0), ("cached", 1)):
                target = Path(f"{name}-seek-{label}").resolve()
                outcome = command(["run", str(file), "--output", str(target)])
                assert outcome["metrics"]["restored_cpis"] == restored
                assert outcome["metrics"]["warmup_cpis"] == 1 - restored
                assert outcome["metrics"]["emitted_cpis"] == 1
                for array in (seek_full / "cpi_000001").glob("*.npy"):
                    np.testing.assert_array_equal(
                        np.load(array), np.load(target / "cpi_000001" / array.name)
                    )
            seek_checked = True
            # 只安装核心也要能写入/回放新前端格式，不能依赖开发环境或 UI。
            raw = Path(f"{name}-frontend").resolve()
            frontend_config["source"] = {
                "kind": "simulation",
                "streaming": True,
                "block_pulses": 7,
                "record_frontend": {"receiver": str(raw)},
            }
            direct_config = copy.deepcopy(frontend_config)
            file.write_text(json.dumps(frontend_config))
            left = Path(f"{name}-stream-simulation").resolve()
            command(["run", str(file), "--output", str(left)])
            assert command(["inspect", str(raw)])["storage"] == "radarforge-frontend-stream"
            frontend_config["source"] = {
                "kind": "frontend_recorded",
                "path": str(raw),
                "block_pulses": 3,
            }
            file.write_text(json.dumps(frontend_config))
            right = Path(f"{name}-stream-replay").resolve()
            command(["run", str(file), "--output", str(right)])
            for cpi in left.glob("cpi_*"):
                for array in cpi.glob("*.npy"):
                    np.testing.assert_array_equal(
                        np.load(array), np.load(right / cpi.name / array.name)
                    )
            stream_checked = True
            # 停止后销毁 Python 进程，再由实际安装包的 CLI 直接恢复采集。
            direct_raw = Path(f"{name}-direct-iq").resolve()
            direct_state = Path(f"{name}-direct-state.json").resolve()
            direct_first = Path(f"{name}-direct-first").resolve()
            direct_config["source"]["record_frontend"] = {"receiver": str(direct_raw)}
            direct_config["run"]["checkpoint_path"] = str(direct_state)
            file.write_text(json.dumps(direct_config))
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from radarforge.config import build_run, load_config; import sys; "
                    "r=build_run(load_config(sys.argv[1]), output=sys.argv[2]); "
                    "it=r.iter_results(); next(it); it.close()",
                    str(file),
                    str(direct_first),
                ],
                check=True,
            )
            assert json.loads(direct_state.read_text())["schema_version"] == 2
            earlier_state = Path(f"{name}-earlier-state.json").resolve()
            earlier_state.write_bytes(direct_state.read_bytes())
            direct_config["source"]["block_pulses"] = 3
            direct_config["run"]["resume_from"] = str(direct_state)
            file.write_text(json.dumps(direct_config))
            direct_next = Path(f"{name}-direct-next").resolve()
            outcome = command(["run", str(file), "--output", str(direct_next)])
            assert outcome["metrics"]["restore_prefix_s"] == 0
            assert outcome["metrics"]["restore_direct_s"] > 0
            for cpi in left.glob("cpi_*"):
                target = direct_first if cpi.name == "cpi_000000" else direct_next
                for array in cpi.glob("*.npy"):
                    np.testing.assert_array_equal(
                        np.load(array), np.load(target / cpi.name / array.name)
                    )
            assert command(["inspect", str(direct_raw)])["storage"] == "radarforge-frontend-stream"
            # 此时原记录已超出旧检查点，recover 必须另建分支，保留原文件。
            branch = Path(f"{name}-recovery").resolve()
            original_index = (direct_raw / "chunks.jsonl").read_bytes()
            command(["recover", str(earlier_state), "--output", str(branch), "--config", str(file)])
            command(["run", str(branch / "resume.json")])
            for array in (left / "cpi_000001").glob("*.npy"):
                np.testing.assert_array_equal(
                    np.load(array), np.load(branch / "run/cpi_000001" / array.name)
                )
            assert (direct_raw / "chunks.jsonl").read_bytes() == original_index
            direct_checked = True
        records.append(
            dict(
                case=name,
                shapes=shapes,
                replay_equal=True,
                angle_replaced=switched,
                frontend_stream_replay_equal=stream_checked,
                direct_acquisition_resume_equal=direct_checked,
                recovery_branch_equal=direct_checked,
                spatial_components_equal=components_checked,
                observed_weighted_components_equal=weighted_checked,
                directions_equal=directions_checked,
                indexed_stateful_seek_equal=seek_checked,
                numpy_source_equal=numpy_source_equal,
            )
        )
    return records


@contextlib.contextmanager
def local_server(root):
    """用安装包启动实际 HTTP 服务；退出时等待工作线程并释放端口。"""
    import uvicorn

    from radarforge.webapp import create_app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    address = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(create_app(root), log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("安装包 HTTP 服务未正常启动")
            time.sleep(0.02)
        yield address
    finally:
        server.should_exit = True
        thread.join(15)
        sock.close()
        assert not thread.is_alive(), "HTTP 服务未释放"


def check_ui(config, calibrated=None):
    """使用标准库请求安装包的工作台，无 httpx/pytest 开发依赖。"""

    def request(base, path, value=None, raw=False):
        """执行真实 HTTP 请求；失败保留状态及响应以定位安装问题。"""
        payload = None if value is None else json.dumps(value).encode()
        req = urllib.request.Request(
            base + path, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            data = response.read()
        return data if raw else json.loads(data)

    def run(base, config):
        """等待一个有限任务完成；409 只重试前一工作线程的关闭窗口。"""
        deadline = time.monotonic() + 30
        while True:
            try:
                identity = request(base, "/api/runs", config)["id"]
                break
            except urllib.error.HTTPError as error:
                if error.code != 409 or time.monotonic() > deadline:
                    raise
                time.sleep(0.02)
        while time.monotonic() < deadline:
            state = request(base, f"/api/runs/{identity}")
            if state["status"] in {"completed", "failed", "stopped"}:
                assert state["status"] == "completed", state
                return identity, state
            time.sleep(0.02)
        raise RuntimeError("安装包运行超时")

    root = Path("ui-runs").resolve()
    with local_server(root) as base:
        assets = {
            path: len(request(base, path, raw=True))
            for path in ("/", "/static/app.js", "/static/style.css", "/assets/plotly.min.js")
        }
        assert all(size > 100 for size in assets.values())
        request(base, "/api/validate", config)
        original, state = run(base, config)
        config["source"] = {"kind": "recorded", "path": state["capture"], "block_pulses": 7}
        config["plugins"] = {
            "covariance": {"kind": "covariance", "diagonal_loading": 0.001},
            "angle": {"kind": "spatial_angle", "algorithm": "mvdr", "n_sources": 1},
        }
        replay, _ = run(base, config)
    with local_server(root) as base:
        identities = {row["id"] for row in request(base, "/api/runs")["runs"]}
        assert {original, replay} <= identities
        product = request(base, f"/api/runs/{replay}/results/0")
        point = product["detections"][0]
        detail = request(
            base,
            f"/api/runs/{replay}/results/0/snapshot?d={point['doppler_bin']}&r={point['range_bin']}",
        )
        assert len(detail["phase_rad"]) == config["array"]["n_elements"]
        comparison = request(
            base,
            "/api/compare",
            {"left": original, "right": replay, "left_index": 0, "right_index": 0},
        )
        assert comparison["same_input"] and comparison["rdm_max_abs_difference"] == 0
        assert comparison["detection_mask_equal"] and comparison["threshold_equal"]
        config["run"].update(
            start_cpi=1,
            stop_cpi=2,
            checkpoint_directory=str(Path("ui-seek-cache").resolve()),
            checkpoint_interval_cpis=1,
        )
        for restored in (0, 1):
            sought, state = run(base, config)
            assert state["cpi_span"] == {"start": 1, "count": 1}
            assert state["metrics"]["restored_cpis"] == restored
            comparison = request(
                base,
                "/api/compare",
                {"left": replay, "right": sought, "left_index": 1, "right_index": 1},
            )
            assert comparison["same_input"] and comparison["rdm_max_abs_difference"] == 0
        calibration_checked = []
        for name, candidate in (calibrated or {}).items():
            if not name.endswith(
                ("-symmetric", "-adaptive_ranked", "-adaptive_peaks", "-adaptive_received")
            ):
                continue
            request(base, "/api/validate", candidate)
            identity, _ = run(base, candidate)
            result = request(base, f"/api/runs/{identity}/results/0")
            assert any("标定" in flag for flag in result["quality_flags"])
            assert result["detections"]
            if name.endswith(("-adaptive_ranked", "-adaptive_peaks", "-adaptive_received")):
                assert result["candidate_selection"]["metric"] == "background_ratio"
                assert result["detector_metadata"]["statistic"] == "adaptive_energy"
            if name.endswith("-adaptive_received"):
                assert result["candidate_selection"]["group_metric"] == "received_power"
            calibration_checked.append(name)
    return dict(
        assets=assets,
        restart=True,
        replay_and_algorithm_comparison=True,
        indexed_seek=True,
        calibrated_replays=calibration_checked,
    )


def check_calibrated_replays(configs):
    """真实标定回放同一观测；分开检查相同检测器和不同检测器的分支。"""
    import numpy as np

    from radarforge.config import build_run

    results = []
    references = {}
    detection_references = {}
    for name, config in configs.items():
        mode, label = name.split("-", 1)
        processor_run = build_run(config)
        result = list(processor_run.iter_results())[0]
        assert result.detections
        assert any("标定" in flag for flag in result.quality_flags)
        reference = references.setdefault(mode, result)
        np.testing.assert_array_equal(result.rdm.data, reference.rdm.data)
        # 换排序不应改变 CFAR；换检测器允许改变门限，但不改变复数观测。
        key = (mode, json.dumps(config.get("plugins", {}).get("detector"), sort_keys=True))
        detection = detection_references.setdefault(key, result)
        np.testing.assert_array_equal(result.cfar.threshold_power, detection.cfar.threshold_power)
        np.testing.assert_array_equal(result.cfar.detections, detection.cfar.detections)
        if label in {"baseline", "ranked", "adaptive", "adaptive_ranked"}:
            assert result.candidate_selection.metric == (
                "background_ratio" if "ranked" in label else "power"
            )
            if label.startswith("adaptive"):
                assert result.cfar.metadata["statistic"] == "adaptive_energy"
        if label in {
            "single_connected",
            "single_peaks",
            "adaptive_connected",
            "adaptive_peaks",
            "single_statistic",
            "single_received",
            "adaptive_statistic",
            "adaptive_received",
        }:
            assert result.candidate_selection.metric == "background_ratio"
            assert result.candidate_selection.group_metric == (
                "received_power" if label.endswith("_received") else "power"
            )
            assert processor_run.processor.steps["candidates"].grouping == (
                "connected" if label.endswith("_connected") else "local_maxima"
            )
            if label.startswith("adaptive"):
                assert result.cfar.metadata["statistic"] == "adaptive_energy"
        if label == "symmetric":
            metadata = [
                s.spatial_metadata.get("association", {}).get("background_metadata", {})
                for s in result.angle_spectra
                if s is not None
            ]
            available = [m for m in metadata if m.get("status") == "available"]
            assert available and all("unstructured_reference" in m for m in available)
            assert all(
                m["covariance_structure"]["independent_samples_added"] == 0 for m in available
            )
        results.append(
            dict(
                case=name,
                shape=list(result.rdm.data.shape),
                points=len(result.detections),
                calibration_sha256=processor_run.processor.threshold_calibration["sha256"],
                candidate_metric=getattr(
                    getattr(result, "candidate_selection", None), "metric", None
                ),
                detector_statistic=(getattr(result.cfar, "metadata", None) or {}).get(
                    "statistic", "channel_power"
                ),
            )
        )
    return results


def select_calibrated_cases(bundles):
    """按实际安装的实现和数值依赖选唯一报告组；缺失或重复时明确拒绝。"""
    from radarforge.calibration import _code_identity

    identity = _code_identity()
    matches = [bundle for bundle in bundles if bundle["code"] == identity]
    if len(matches) != 1:
        raise ValueError(f"标定报告组应唯一匹配当前实现，实际匹配 {len(matches)} 组：{identity}")
    return matches[0]["cases"]


def copy_calibration_bundles(sources, destination):
    """复制真实报告与观测，保持报告原始字节；仅重定位配置中的本地路径。"""
    bundles = []
    for index, source in enumerate(sources):
        audit = json.loads((source / "report.json").read_text())
        if audit.get("status") != "completed":
            raise ValueError(f"标定实验尚未完成：{source}")
        fixture = destination / str(index)
        fixture.mkdir(parents=True)
        cases = {}
        identity = None
        for mode in ("pd", "fmcw"):
            labels = tuple(audit["calibration"][mode])
            if set(labels) not in (
                {"original", "pooled", "symmetric"},
                {"baseline", "ranked", "adaptive", "adaptive_ranked"},
                {"single_connected", "single_peaks", "adaptive_connected", "adaptive_peaks"},
                {"single_statistic", "single_received", "adaptive_statistic", "adaptive_received"},
            ):
                raise ValueError(f"未识别的正式标定分支：{labels}")
            observation = source.resolve() / "observations" / f"{mode}-two"
            capture = fixture / f"{mode}-capture"
            shutil.copytree(observation / "capture", capture)
            for label in labels:
                report_name = f"{mode}-{label}-calibration.json"
                report_path = fixture / report_name
                shutil.copy2(source / report_name, report_path)
                report = json.loads(report_path.read_text())
                identity = report["code"] if identity is None else identity
                if report["code"] != identity:
                    raise ValueError(f"同组报告的实现或数值依赖不一致：{source}")
                candidate = json.loads((observation / f"{label}.json").read_text())
                candidate["source"]["path"] = str(capture)
                candidate["threshold_calibration"]["path"] = str(report_path)
                cases[f"{mode}-{label}"] = candidate
        bundles.append({"code": identity, "cases": cases})
    return bundles


def worker(profile):
    """只在仓库外隔离环境执行，明确证明可选库未被预先安装。"""
    from importlib.metadata import version

    import radarforge
    from radarforge.calibration import _code_identity

    absent = ["radarforge_native", "wgpu", "matplotlib", "pytest", "httpx"]
    if profile == "core":
        absent += ["fastapi", "uvicorn", "plotly"]
    assert all(importlib.util.find_spec(name) is None for name in absent), absent
    command = subprocess.run(
        [sys.executable, "-m", "radarforge.cli", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert command.stdout.strip() == f"RadarForge {version('radarforge')}"
    configs = json.loads(Path("cases.json").read_text())
    calibrated_path = Path("calibrated-cases.json")
    calibrated = (
        select_calibrated_cases(json.loads(calibrated_path.read_text()))
        if calibrated_path.exists()
        else {}
    )
    calibration_results = check_calibrated_replays(calibrated)
    results = check_core(configs) if profile == "core" else check_ui(configs["pd-4"], calibrated)
    return dict(
        profile=profile,
        python=sys.version.split()[0],
        module=radarforge.__file__,
        package_version=version("radarforge"),
        code_identity=_code_identity(),
        optional_packages_absent=absent,
        results=results,
        calibrated_replays=calibration_results,
    )


def main():
    """从锁文件导出最小依赖，通过 uv 创建隔离安装，所有临时数据自动删除。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", nargs="+", default=["3.11", "3.12", "3.13"])
    parser.add_argument("--packages-dir", type=Path, help="指定本轮构建目录")
    parser.add_argument(
        "--calibration-dir",
        nargs="+",
        type=Path,
        help="各数值依赖环境对应的示例 36/37/39/41 正式报告目录",
    )
    parser.add_argument("--worker", choices=["core", "ui"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker), ensure_ascii=False))
        return
    root = Path(__file__).resolve().parents[1]
    packages = (args.packages_dir or root / "artifacts/packages").resolve()
    import tomllib

    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    wheel = packages / f"radarforge-{version}-py3-none-any.whl"
    if not wheel.is_file():
        raise FileNotFoundError(f"请先构建核心 wheel：{wheel}")
    configs = {}
    for mode, channels in [("pd", 1), ("pd", 4), ("fmcw", 1), ("fmcw", 4), ("pd_300mhz", 4)]:
        config = tomllib.loads((root / f"examples/configs/{mode}.toml").read_text())
        config["array"]["n_elements"] = channels
        config["processor"]["max_detections"] = 2
        if mode != "pd_300mhz":
            config["radar"]["n_pulses" if mode == "pd" else "n_chirps"] = 64
        configs["pd-300mhz" if mode == "pd_300mhz" else f"{mode}-{channels}"] = config
    configs["pd-components"] = tomllib.loads(
        (root / "examples/configs/pd_components.toml").read_text()
    )
    configs["pd-directions"] = tomllib.loads(
        (root / "examples/configs/pd_directions.toml").read_text()
    )
    configs["pd-weighted-components"] = tomllib.loads(
        (root / "examples/configs/pd_weighted_components.toml").read_text()
    )
    report = dict(
        wheel=str(wheel), sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(), installs=[]
    )
    for profile in ["core", "ui"]:
        export = [
            "uv",
            "export",
            "--locked",
            "--package",
            "radarforge",
            "--no-dev",
            "--no-emit-workspace",
            "--no-hashes",
            "--format",
            "requirements-txt",
        ]
        if profile == "ui":
            export += ["--extra", "ui"]
        requirements = subprocess.run(
            export, cwd=root, check=True, capture_output=True, text=True
        ).stdout
        for python in args.python:
            with tempfile.TemporaryDirectory(prefix="radarforge-minimal-install-") as directory:
                work = Path(directory)
                local = shutil.copy2(wheel, work / wheel.name)
                script = shutil.copy2(__file__, work / "verify.py")
                (work / "requirements.txt").write_text(requirements)
                (work / "cases.json").write_text(json.dumps(configs))
                if args.calibration_dir is not None:
                    calibrated = copy_calibration_bundles(
                        args.calibration_dir, work / "calibration"
                    )
                    (work / "calibrated-cases.json").write_text(json.dumps(calibrated))
                output = subprocess.run(
                    [
                        "uv",
                        "run",
                        "--no-project",
                        "--isolated",
                        "--python",
                        python,
                        "--with-requirements",
                        str(work / "requirements.txt"),
                        "--with",
                        local,
                        "python",
                        script,
                        "--worker",
                        profile,
                    ],
                    cwd=work,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if output.returncode:
                    raise RuntimeError(
                        f"{profile} / Python {python}：\n{output.stdout}\n{output.stderr}"
                    )
                item = json.loads(output.stdout)
                assert str(root / "python") not in item["module"]
                assert item["package_version"] == version
                report["installs"].append(item)
                print(f"{profile} / Python {item['python']} 通过", flush=True)
    (packages / "minimal-install-check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
