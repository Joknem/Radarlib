"""当前 Doppler 背景的观测来源、孔径、回放、失败与资源契约。"""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.integration.test_component_pipeline import configuration
from tests.integration.test_direction_pipeline import configuration as direction_configuration

from radarforge import (
    ComponentBackground,
    MemorySource,
    RadarRun,
    RecordedSource,
    SpatialCellResolver,
)
from radarforge.config import build_run
from radarforge.spatial import CovarianceResult, SpatialSnapshots
from radarforge.webapp import snapshot_view


def reference(mode="pd"):
    """训练选区是显式配置，位于本例目标之外；算法不读真值自动选择。"""
    return dict(
        range_indices=list(range(128, 160) if mode == "pd" else range(20, 40)),
        guard_bins=4,
        shrinkage=0.05,
    )


def test_experiment_slow_correlation_does_not_accidentally_lower_input_snr():
    """场景名称不能隐式耦合变量；慢时间相关实验保持原输入参考功率。"""
    module = runpy.run_path(str(Path(__file__).parents[2] / "examples/33_weighted_components.py"))
    configure = module["configuration"]
    baseline, _ = configure("pd-two")
    slow, _ = configure("pd-slow")
    low, _ = configure("fmcw-low")
    assert baseline["noise"] == slow["noise"]
    assert baseline["noise"]["snr_db"] == -20
    assert low["noise"]["snr_db"] == -35
    assert baseline["targets"] == slow["targets"]
    assert baseline["frontend"]["noise"]["slow_taps"] == [1]
    assert slow["frontend"]["noise"]["slow_taps"] == [1, 0.8]


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("correlated", [False, True])
def test_weighted_pipeline_observed_reference_same_input_replay_and_saved_diagnostics(
    mode, correlated, tmp_path
):
    """参考是当前 Doppler、完整 8 通道；上游平滑到 6 通道的参考不被误用。"""
    cfg = configuration(mode)
    if correlated:
        cfg["frontend"] = {
            "noise": {
                "kind": "correlated_noise",
                "channel_correlation": (0.08 * np.eye(8) + 0.92 * np.ones((8, 8))).tolist(),
            }
        }
        cfg["plugins"]["noise_reference"] = {"kind": "range_noise_reference", **reference(mode)}
    cfg["plugins"]["association"]["background"] = reference(mode)
    cfg["source"]["record_boundary"] = str(tmp_path / "observations")
    run = build_run(cfg, output=tmp_path / "direct")
    direct = list(run.iter_results())
    replay = list(
        RadarRun(
            RecordedSource(tmp_path / "observations", block_pulses=3), run.processor, cpi_pulses=32
        ).iter_results()
    )
    for a, b in zip(direct, replay, strict=True):
        assert a.detections == b.detections
        assert len(a.detections) == 2
        white = run.processor.with_step("association", SpatialCellResolver()).process(a.input_block)
        np.testing.assert_array_equal(a.rdm.data, white.rdm.data)
        np.testing.assert_array_equal(a.cfar.detections, white.cfar.detections)
        np.testing.assert_array_equal(a.cfar.threshold_power, white.cfar.threshold_power)
        point = a.detections[0]
        info = a.angle_spectra[0].spatial_metadata["association"]["background_metadata"]
        assert info["fit_metric"] == "inverse_background_shape"
        record = info["reference"]
        meta = record["metadata"]
        assert meta["scope"] == "rdm_cell"
        assert meta["columns"] == [point.doppler_bin]
        assert meta["smoothing_subarrays"] == 1 and meta["forward_backward"] is False
        assert len(record["matrix_real"]) == 8
        x = a.rdm.data[:, point.doppler_bin, list(meta["range_indices"])]
        expected = x @ x.conj().T / x.shape[1]
        expected = 0.95 * expected + 0.05 * np.trace(expected).real / 8 * np.eye(8)
        actual = np.asarray(record["matrix_real"]) + 1j * np.asarray(record["matrix_imag"])
        np.testing.assert_allclose(actual, expected)
        assert meta["independent_samples"] is None
    point = direct[0].detections[0]
    view = snapshot_view(tmp_path / "direct/cpi_000000", point.doppler_bin, point.range_bin, cfg)
    assert (
        view["spatial_metadata"]["association"]["background_metadata"]["scope"]
        == "current_rdm_observed_training"
    )
    assert json.loads((tmp_path / "direct/cpi_000000/result.json").read_text())["detections"]


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
def test_direction_components_use_same_weighting_contract(mode):
    """二维方向对在白化后保持配对及实际功率单位。"""
    cfg = direction_configuration(mode)
    cfg["plugins"]["association"]["background"] = reference(mode)
    result = next(build_run(cfg).iter_results())
    assert len(result.detections) == 2
    for point, spectrum in zip(result.detections, result.angle_spectra, strict=True):
        assert point.elevation_deg is not None and point.component_power > 0
        info = spectrum.spatial_metadata["association"]["background_metadata"]
        assert len(info["reference"]["matrix_real"]) == 16
        assert info["cut_doppler_bin"] == point.doppler_bin


def test_unavailable_or_screened_reference_keeps_parent_without_white_fallback():
    """训练不足和筛选不足都保留父检测及候选，禁止默默给出无权重方向。"""
    for background in (
        {**reference(), "range_indices": [130, 131]},
        {**reference(), "screening": {}},
    ):
        cfg = configuration()
        cfg["plugins"]["association"]["background"] = background
        result = next(build_run(cfg).iter_results())
        assert len(result.detections) == 1
        point = result.detections[0]
        assert point.azimuth_deg is None and point.association_status == "background_unavailable"
        assert result.cfar.detections[point.doppler_bin, point.range_bin]
        info = result.angle_spectra[0].spatial_metadata["association"]["background_metadata"]
        assert info["status"] == "insufficient_training"


def test_reference_uses_selected_channels_current_rdm_and_explicit_neighbor_bins():
    """用两种不同频率结构验证不读慢时间协方差；训练保护区不含 CUT。"""
    run = build_run(configuration())
    result = next(run.iter_results())
    block = result.range_profiles
    d, r = result.detections[0].doppler_bin, result.detections[0].range_bin
    indices = [1, 2, 3, 4]
    snapshots = SpatialSnapshots(
        block.data[indices, :, r],
        tuple(block.channels[i] for i in indices),
        10e9,
        block.phase_convention,
        block.calibration["iq_unit"],
        "range_pulses",
    )
    # 与真实空间背景完全不同的上游协方差，分量背景不应读取它。
    context = dict(
        block=block,
        rdm=result.rdm,
        snapshots=snapshots,
        doppler_bin=d,
        range_bin=r,
        covariance=CovarianceResult(np.eye(2) * 1e9, block.data.shape[1], 2, 0),
    )
    background = ComponentBackground(
        tuple(sorted((*range(125, 160), r))),
        guard_bins=2,
        doppler_half_width=1,
        shrinkage=0.05,
        min_training_cells=8,
    )
    matrix, info = background.estimate(context)
    assert r not in info["reference"]["metadata"]["range_indices"]
    bins = info["reference"]["metadata"]["columns"]
    assert bins == [d - 1, d, d + 1]
    selected = info["reference"]["metadata"]["range_indices"]
    x = result.rdm.data[np.ix_(indices, bins, selected)].reshape(4, -1)
    expected = x @ x.conj().T / x.shape[1]
    expected = 0.95 * expected + 0.05 * np.trace(expected).real / 4 * np.eye(4)
    np.testing.assert_allclose(matrix, expected)
    # 只修改父检测格，参考应逐位不变；候选与参考训练之间没有读取真值的接口。
    changed = np.array(result.rdm.data, copy=True)
    changed[:, d, r] *= 1e4
    second, _ = background.estimate({**context, "rdm": replace(result.rdm, data=changed)})
    np.testing.assert_array_equal(matrix, second)


def test_background_preflight_budget_and_external_plugin_are_source_independent(tmp_path):
    """外部封装只依赖上下文，内存和回放共用实现；预算计入额外矩阵与诊断。"""
    cfg = configuration()
    cfg["source"]["record_boundary"] = str(tmp_path / "capture")
    original = build_run(cfg)
    block = next(original.iter_results()).input_block
    stage = SpatialCellResolver(background=reference())

    def external(value, context):
        assert not {"scene", "targets", "signal", "noise"} & context.keys()
        return stage.process(value, None, context)

    processor = original.processor.with_step("association", external)
    a = next(RadarRun(MemorySource(block), processor, cpi_pulses=32).iter_results())
    # 使用完整关闭的独立记录，防止提前关闭流式源留下未完成清单。
    from radarforge import save_recording

    save_recording(tmp_path / "single", [block])
    b = next(RadarRun(RecordedSource(tmp_path / "single"), processor, cpi_pulses=32).iter_results())
    assert a.detections == b.detections
    from radarforge.resources import plan_resources

    baseline = plan_resources(MemorySource(block), original.processor, 32, 256 * 1024**2)
    weighted = original.processor.with_step("association", stage)
    plan = plan_resources(MemorySource(block), weighted, 32, 256 * 1024**2)
    assert plan["terms_bytes"]["spatial"] > baseline["terms_bytes"]["spatial"]
    invalid = original.processor.with_step(
        "association", SpatialCellResolver(background={"range_indices": [999]})
    )
    with pytest.raises(ValueError, match="分量背景训练索引"):
        invalid.process(block)


def test_neighbor_reference_screening_keeps_homogeneous_cells_and_removes_power_outlier():
    """每格五列正交参考提供相同形状，一个大功率异常格由显式 trim 排除。"""
    result = next(build_run(configuration()).iter_results())
    block = result.range_profiles
    d, r = result.detections[0].doppler_bin, result.detections[0].range_bin
    channels, ranges = list(range(4)), list(range(128, 160))
    bins = list(range(d - 2, d + 3))
    x = np.exp(2j * np.pi * np.arange(4)[:, None] * np.arange(5)[None, :] / 5)
    data = np.array(result.rdm.data, copy=True)
    data[np.ix_(channels, bins, ranges)] = x[:, :, None]
    data[np.ix_(channels, bins, [ranges[0]])] *= 4
    snapshots = SpatialSnapshots(
        data[channels, d, r][:, None],
        block.channels[:4],
        10e9,
        block.phase_convention,
        block.calibration["iq_unit"],
        "rdm_cell",
    )
    node = ComponentBackground(
        tuple(ranges),
        doppler_half_width=2,
        screening={"policy": "trim", "min_cell_snapshots": 5},
    )
    matrix, info = node.estimate(
        dict(
            block=block,
            snapshots=snapshots,
            rdm=replace(result.rdm, data=data),
            doppler_bin=d,
            range_bin=r,
        )
    )
    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-14)
    metadata = info["reference"]["metadata"]
    assert metadata["range_indices"] == ranges[1:]
    assert metadata["columns"] == bins
    assert metadata["independent_samples"] is None
