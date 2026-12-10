"""CI 独立浏览器验收；普通核心测试不要求安装浏览器。"""

import copy
import json
import os
import socket
import subprocess
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RADARFORGE_BROWSER_TEST") != "1", reason="浏览器验收在独立 CI 作业启用"
)


def test_simulation_save_replay_and_cell_inspection(tmp_path):
    """真实页面走完仿真→保存→单元检查→回放，检查 JS 异常与本地资源。"""
    playwright = pytest.importorskip("playwright.sync_api")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        [
            "uv",
            "run",
            "radarforge",
            "serve",
            "--port",
            str(port),
            "--output-root",
            str(tmp_path / "runs"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(200):
            if server.poll() is not None:
                pytest.fail("界面服务提前退出")
            try:
                with urlopen(url, timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("界面启动超时")
        with playwright.sync_playwright() as engine:
            browser = engine.chromium.launch()
            page = browser.new_page()
            errors = []
            external = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on(
                "request",
                lambda request: (
                    external.append(request.url) if not request.url.startswith(url) else None
                ),
            )
            page.goto(url)
            page.locator("#config").wait_for()
            page.get_by_role("button", name="检查配置", exact=True).click()
            playwright.expect(page.locator("#message")).to_contain_text("配置检查通过")
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#count")).to_have_text("4")
            # 完成事件与结果 HTTP 响应异步；固定同一个 CPI，并等对应观测渲染完成。
            page.locator("#frame").fill("3")
            page.locator("#frame").press("Tab")
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "3")
            playwright.expect(page.locator("#detections tr").first).to_be_visible()
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#sample")).to_contain_text("Doppler 单元")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("测角输入 (8, 1)")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("角度对应所选")
            before = page.locator("#detections").inner_text()
            original_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.get_by_role("button", name="使用本次记录回放", exact=True).click()
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(original_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#frame").fill("3")
            page.locator("#frame").press("Tab")
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "3")
            playwright.expect(page.locator("#detections")).to_have_text(before, use_inner_text=True)
            # 页面刷新从 URL 恢复运行及 CPI；历史列表可选原运行进行同输入比较。
            page.reload()
            playwright.expect(page.locator("#detections")).to_have_text(before, use_inner_text=True)
            page.locator("#compareRun").select_option(original_id)
            page.get_by_role("button", name="比较选中单元", exact=True).click()
            playwright.expect(page.locator("#compareSummary")).to_contain_text(
                "输入一致（complex_range_profile 边界）"
            )
            playwright.expect(page.locator("#compareSummary")).to_contain_text("0.000e+0")
            playwright.expect(page.locator("#compareSummary")).to_contain_text("检测掩码相同")
            playwright.expect(page.locator("#compareSummary")).to_contain_text("门限相同")
            page.get_by_text("配置差异与对比报告", exact=True).click()
            playwright.expect(page.locator("#exportComparison")).to_be_visible()
            # 任意区间仍保留绝对 CPI 编号；重复定位命中状态，刷新可重开子区间。
            page.get_by_text("按 CPI 范围重新处理", exact=True).click()
            page.locator("#seekStart").fill("2")
            page.locator("#seekStop").fill("4")
            page.locator("#seekCache").fill(str(tmp_path / "seek-cache"))
            page.locator("#seekInterval").fill("1")
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.get_by_role("button", name="按范围重新处理", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#message")).to_contain_text(
                "前序重演 2 CPI；本次输出 2 CPI"
            )
            playwright.expect(page.locator("#frame")).to_have_attribute("min", "2")
            playwright.expect(page.locator("#detections")).to_have_text(before, use_inner_text=True)
            page.locator("#seekStart").fill("3")
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.get_by_role("button", name="按范围重新处理", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#message")).to_contain_text(
                "状态恢复 3 CPI；前序重演 0 CPI；本次输出 1 CPI；缓存命中"
            )
            page.reload()
            playwright.expect(page.locator("#frame")).to_have_value("3")
            playwright.expect(page.locator("#detections")).to_have_text(before, use_inner_text=True)
            page.locator("#compareRun").select_option(original_id)
            page.locator("#compareFrame").fill("3")
            page.get_by_role("button", name="比较选中单元", exact=True).click()
            playwright.expect(page.locator("#compareSummary")).to_contain_text("0.000e+0")
            page.get_by_text("按 CPI 范围重新处理", exact=True).click()
            page.screenshot(path=str(tmp_path / "replay-seek-workbench.png"), full_page=True)
            # 同距不同速度：MUSIC 给两个候选，association 在复数单元上完成配对。
            from radarforge.config import DEFAULT_CONFIG

            config = copy.deepcopy(DEFAULT_CONFIG)
            config["radar"]["n_pulses"] = 64
            config["run"]["cpi_pulses"] = 64
            config["targets"][1]["range_m"] = 300
            config["noise"]["snr_db"] = 15
            config["frontend"] = {
                "noise": {
                    "kind": "correlated_noise",
                    "channel_correlation": [
                        [1 if i == j else 0.9 for j in range(8)] for i in range(8)
                    ],
                }
            }
            config["plugins"] = {
                "snapshots": {"kind": "snapshots", "mode": "range_pulses"},
                "noise_reference": {
                    "kind": "range_noise_reference",
                    "range_indices": [145, 149, 153, 157],
                    "screening": {"policy": "trim"},
                },
                "source_count": {"kind": "source_count"},
                "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": "auto"},
                "association": {"kind": "angle_doppler_association"},
            }
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.locator("#config").fill(json.dumps(config))
            page.locator("#sourceKind").select_option("simulation")
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("已关联方位")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("非 SNR")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("源数估计 2")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("空间预白化参考")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text(
                "训练一致性 consistent"
            )
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            config["radar"]["n_pulses"] = 128
            config["run"]["cpi_pulses"] = 32
            config["plugins"]["snapshots"] = {
                "kind": "history_snapshots",
                "mode": "range_pulses",
                "range_indices": list(range(63, 160)),
                "history_cpis": 3,
                "min_cpis": 2,
                "max_age_s": 0.1,
            }
            page.locator("#config").fill(json.dumps(config))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#frame").fill("0")
            page.locator("#frame").press("Tab")
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "0")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("空间快拍不可用")
            page.locator("#frame").fill("1")
            page.locator("#frame").press("Tab")
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "1")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("跨 CPI 历史 2/2 帧")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("速度分辨率不变")
            # 运动先验必须在真实单元诊断中可见，不能只把配置保存下来。
            import runpy
            from pathlib import Path

            motion_example = runpy.run_path(
                str(Path(__file__).parents[2] / "examples/46_motion_history.py")
            )
            motion_config = motion_example["configuration"]("pd", 256)
            motion_config["plugins"] = {
                "snapshots": {
                    "kind": "motion_history_snapshots",
                    "range_indices": list(range(200, 450)),
                    "trajectory": {
                        "position_m": [600, 0, 0],
                        "velocity_mps": [10, 200, 0],
                    },
                    "range_gate_m": 50,
                    "max_age_s": 0.3,
                    "interpolation_half_width": 12,
                },
                "angle": {"kind": "spatial_angle", "algorithm": "music", "n_sources": 1},
                "association": {"kind": "angle_doppler_association"},
            }
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.locator("#config").fill(json.dumps(motion_config))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#frame").fill("3")
            page.locator("#frame").press("Tab")
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "3")
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("显式运动先验对齐至")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("跨 CPI 历史 4/4 帧")
            playwright.expect(page.locator("#spatialMetadata")).to_contain_text(
                "white_range_noise_gain"
            )
            # 真实按钮创建恢复分支，随后“开始运行”不能丢失分支记录路径。
            import numpy as np
            from tests.integration.test_recovery import config_for_crash, file_hashes

            from radarforge.config import build_run

            original = tmp_path / "interrupted"
            original.mkdir()
            config = config_for_crash(original)
            first = build_run(config)
            iterator = first.iter_results()
            next(iterator)
            first.source.read()
            iterator.close()
            before_files = file_hashes(original)
            expected_config = copy.deepcopy(config)
            expected_config["source"] = {"kind": "simulation", "streaming": True}
            expected_config["run"].pop("checkpoint_path")
            expected = list(build_run(expected_config).iter_results())[-1]
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.locator("#config").fill(json.dumps(config))
            page.get_by_text("从采集检查点恢复", exact=True).click()
            page.locator("#recoveryPath").fill(str(tmp_path / "recovered"))
            page.get_by_role("button", name="生成恢复分支", exact=True).click()
            playwright.expect(page.locator("#message")).to_contain_text(
                "恢复分支已就绪", timeout=20000
            )
            configuration = json.loads(page.locator("#config").input_value())
            assert configuration["source"]["record_boundary"] == str(tmp_path / "recovered/range")
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#detections")).to_have_attribute("data-cpi", "1")
            identity = parse_qs(urlsplit(page.url).fragment)["run"][0]
            actual = np.load(tmp_path / "runs" / identity / "cpi_000001/rdm.npy")
            np.testing.assert_array_equal(actual, expected.rdm.data)
            assert file_hashes(original) == before_files
            page.screenshot(path=str(tmp_path / "recovery-workbench.png"), full_page=True)
            # 同单元双方向需显示两行点迹和分量功率；点击后显示共同拟合证据。
            from tests.integration.test_component_pipeline import configuration as component_config

            previous_id = identity
            page.locator("#config").fill(json.dumps(component_config()))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#detections tr")).to_have_count(2)
            playwright.expect(page.locator("#detections tr").first).to_have_attribute(
                "data-component", "0"
            )
            playwright.expect(page.locator("#detections tr").last).to_have_attribute(
                "data-component", "1"
            )
            page.locator("#detections tr").last.click()
            playwright.expect(page.locator("#spatialSummary")).to_contain_text(
                "同一单元输出 2 个方向"
            )
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("非 SNR / 概率")
            page.screenshot(path=str(tmp_path / "components-workbench.png"), full_page=True)
            # 二维谱必须真正渲染为热图；同一 IQ 回放替换算法后并列展示两张谱。
            from tests.integration.test_direction_pipeline import configuration as direction_config

            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.locator("#config").fill(json.dumps(direction_config()))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#detections tr")).to_have_count(2)
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("俯仰")
            page.wait_for_function("document.getElementById('angle').data?.[0]?.type==='heatmap'")
            assert page.evaluate("document.getElementById('angle').data[0].z.length") == 41
            assert page.evaluate("document.getElementById('angle').data[0].z[0].length") == 61
            direction_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            page.get_by_role("button", name="使用本次记录回放", exact=True).click()
            replay = json.loads(page.locator("#config").input_value())
            replay["plugins"]["angle"]["algorithm"] = "mvdr"
            page.locator("#config").fill(json.dumps(replay))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(direction_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#compareRun").select_option(direction_id)
            page.get_by_role("button", name="比较选中单元", exact=True).click()
            playwright.expect(page.locator("#compareSummary")).to_contain_text("0.000e+0")
            page.wait_for_function(
                "document.getElementById('angleCompare').data?.filter(t=>t.type==='heatmap').length===2"
            )
            page.wait_for_function(
                "Math.abs(document.getElementById('angleCompare')._fullLayout.width-document.getElementById('angleCompare').clientWidth)<2"
            )
            page.wait_for_function(
                "Math.abs(document.getElementById('profileCompare')._fullLayout.width-document.getElementById('profileCompare').clientWidth)<2"
            )
            page.screenshot(path=str(tmp_path / "directions-workbench.png"), full_page=True)
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            replay["plugins"]["association"]["background"] = {
                "range_indices": list(range(128, 160)),
                "shrinkage": 0.05,
            }
            page.locator("#config").fill(json.dumps(replay))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("白化残差")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("分解背景")
            page.screenshot(
                path=str(tmp_path / "weighted-components-workbench.png"), full_page=True
            )
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            replay["plugins"]["association"]["background"].update(
                forward_backward=True, doppler_half_width=1
            )
            page.locator("#config").fill(json.dumps(replay))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("几何配对")
            playwright.expect(page.locator("#spatialSummary")).to_contain_text("显式假设")
            page.screenshot(
                path=str(tmp_path / "structured-background-workbench.png"), full_page=True
            )
            # 多通道检测必须说明加权统计量和候选数量，避免把图当作单通道原功率。
            from tests.integration.test_candidate_pipeline import configuration as candidate_config

            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            config = candidate_config("fmcw")
            config["plugins"]["candidates"].update(
                grouping="local_maxima", peak_radius=[1, 1], group_metric="received_power"
            )
            config["plugins"]["detector"] = {
                "kind": "adaptive_energy",
                "range_indices": list(range(20, 40)),
                "guard_bins": 2,
                "pfa": 0.01,
            }
            # 数据源选择器具有优先级，不能让上一项二维 PD 回放覆盖这次 FMCW 仿真。
            page.locator("#sourceKind").select_option("simulation")
            page.locator("#config").fill(json.dumps(config))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#rdmTitle")).to_contain_text("自适应白化平均功率")
            playwright.expect(page.locator("#quality")).to_contain_text("候选筛选")
            playwright.expect(page.locator("#quality")).to_contain_text("background_ratio")
            playwright.expect(page.locator("#quality")).to_contain_text("received_power")
            playwright.expect(page.locator("#quality")).to_contain_text("(8, 32, 40)")
            playwright.expect(page.locator("#detections tr").first).to_be_visible()
            page.locator("#detections tr").first.click()
            playwright.expect(page.locator("#sample")).to_contain_text("Doppler 单元")
            page.screenshot(
                path=str(tmp_path / "received-power-detection-workbench.png"), full_page=True
            )
            previous_id = parse_qs(urlsplit(page.url).fragment)["run"][0]
            config["plugins"]["detector"]["range_indices"] = [20, 21]
            page.locator("#config").fill(json.dumps(config))
            page.get_by_role("button", name="开始运行", exact=True).click()
            playwright.expect(page.locator("#currentRun")).not_to_contain_text(previous_id)
            playwright.expect(page.locator("#status")).to_have_text("已完成", timeout=20000)
            playwright.expect(page.locator("#quality")).to_contain_text("不可用")
            page.wait_for_function(
                "document.getElementById('rdm').data[0].z.flat().every(x=>x===null)"
            )
            assert not errors and not external
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
