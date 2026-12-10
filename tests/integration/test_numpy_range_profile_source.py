"""显式元数据 NPY 距离像适配源的协议、回放和配置验收。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    ChannelDescriptor,
    EndOfStream,
    MemorySource,
    NumpyRangeProfileSource,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    Scene,
    save_numpy_range_profile,
)
from radarforge.cli import main
from radarforge.config import DEFAULT_CONFIG, build_run, validate_config


@pytest.fixture
def block():
    """生成已完成脉压的多通道复数距离像，模拟设备适配器的输出。"""
    radar = PulsedLFMRadar(
        10e9,
        2e6,
        8e-6,
        32e-6,
        20,
        8e6,
        160,
        rx_array=None,
    )
    value = radar.acquire(Scene([PointTarget(300, radial_velocity_mps=4)])).range_profiles
    return replace(value, data=value.data.astype(np.complex64))


def test_numpy_range_profile_round_trip_and_same_processor(block, tmp_path):
    """NPY 适配源按不同块长回放时，RDM、检测和输入轴保持一致。"""
    path = save_numpy_range_profile(tmp_path / "array", block, metadata={"device": "fixture"})
    source = NumpyRangeProfileSource(path, block_pulses=3)
    description = source.describe()
    assert description["format"] == "radarforge-numpy-range-profile"
    assert description["shape"] == list(block.data.shape)
    assert description["dtype"] == "<c8"
    assert description["user_metadata"] == {"device": "fixture"}

    source.open()
    chunks = []
    try:
        while not isinstance(item := source.read(), EndOfStream):
            chunks.append(item)
    finally:
        source.close()
    np.testing.assert_array_equal(
        np.concatenate([item.data for item in chunks], axis=1), block.data
    )
    np.testing.assert_array_equal(
        np.concatenate([item.pulse_times_s for item in chunks]), block.pulse_times_s
    )

    processor = RadarProcessor.from_config({"max_detections": 2})
    direct = list(RadarRun(MemorySource(block), processor, cpi_pulses=8).iter_results())
    replay = list(
        RadarRun(
            NumpyRangeProfileSource(path, block_pulses=5), processor, cpi_pulses=8
        ).iter_results()
    )
    assert len(direct) == len(replay) == 2
    for left, right in zip(direct, replay, strict=True):
        np.testing.assert_array_equal(left.rdm.data, right.rdm.data)
        assert left.detections == right.detections


def test_numpy_range_profile_config_and_seek(block, tmp_path):
    """配置入口与随机脉冲定位共用同一个适配器，不创建仿真场景。"""
    path = save_numpy_range_profile(tmp_path / "array", block)
    source = NumpyRangeProfileSource(path, block_pulses=4)
    source.open()
    source.seek(8)
    part = source.read()
    source.close()
    np.testing.assert_array_equal(part.data, block.data[:, 8:12])

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config["source"] = {"kind": "numpy_range_profile", "path": "array", "block_pulses": 5}
    config["run"] = {"cpi_pulses": 8}
    config["processor"] = {"max_detections": 2}
    run = build_run(config, base_dir=tmp_path, output=tmp_path / "run")
    summary = run.run()
    assert summary.status == "completed"
    assert summary.cpi_count == 2
    assert json.loads((tmp_path / "run" / "run.json").read_text())["source"]["format"] == (
        "radarforge-numpy-range-profile"
    )


def test_numpy_range_profile_rejects_incomplete_or_tampered_data(block, tmp_path):
    """适配目录未提交或数组摘要改变时必须在进入处理链前失败。"""
    path = save_numpy_range_profile(tmp_path / "array", block)
    (path / "INCOMPLETE").write_text("unfinished", encoding="utf-8")
    with pytest.raises(ValueError, match="尚未完成"):
        NumpyRangeProfileSource(path).describe()
    (path / "INCOMPLETE").unlink()
    with (path / "data.npy").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="完整性"):
        NumpyRangeProfileSource(path).describe()


def test_numpy_range_profile_inspect_reports_iq_axes_and_channel_phase(block, tmp_path, capsys):
    """导入预览报告幅度、轴和通道复相干性，且 CLI 与 API 使用同一结果。"""
    channel_phase = np.exp(0.37j)
    data = np.concatenate([block.data, block.data * channel_phase], axis=0)
    channels = (
        ChannelDescriptor("rx0", "rx", (0.0, 0.0, 0.0), True),
        ChannelDescriptor("rx1", "rx", (0.015, 0.0, 0.0), True),
    )
    measured = replace(
        block,
        data=data,
        validity=np.ones_like(data, dtype=bool),
        channels=channels,
        channel_coherent=True,
    )
    path = save_numpy_range_profile(tmp_path / "array", measured)

    preview = NumpyRangeProfileSource(path).inspect()
    assert preview["preview"]["status"] == "ready"
    assert preview["preview"]["axes"]["range_m"]["uniform"]
    assert preview["preview"]["axes"]["pulse_time_s"]["count"] == block.data.shape[1]
    assert preview["preview"]["iq"]["valid_fraction"] == pytest.approx(1.0)
    pair = preview["preview"]["channel_phase"]["pairs"][0]
    assert pair["coherence"] == pytest.approx(1.0, abs=1e-12)
    assert pair["mean_phase_rad"] == pytest.approx(0.37, abs=1e-12)
    assert preview["preview"]["capabilities"]["array_angle"]["available"]

    assert main(["inspect", str(path)]) == 0
    cli_value = json.loads(capsys.readouterr().out)
    assert cli_value["preview"] == preview["preview"]


def test_numpy_range_profile_inspect_marks_limited_capabilities(block, tmp_path):
    """缺少载频、阵元坐标或相位约定时只降低能力，不填默认物理参数。"""
    channels = tuple(replace(channel, position_m=None) for channel in block.channels)
    limited = replace(
        block,
        channels=channels,
        phase_convention="unknown",
        acquisition={"range_method": "external"},
        pulse_coherent=True,
        channel_coherent=True,
    )
    path = save_numpy_range_profile(tmp_path / "limited", limited)
    preview = NumpyRangeProfileSource(path).inspect()["preview"]
    assert preview["status"] == "limited"
    assert set(preview["missing_fields"]) == {
        "phase_convention",
        "acquisition.fc_hz",
        "channels[].position_m",
    }
    assert not preview["capabilities"]["speed_mps"]["available"]
    assert not preview["capabilities"]["array_angle"]["available"]


def test_validate_config_includes_import_preview(block, tmp_path):
    """运行前配置检查直接携带 NPY 导入诊断，避免首个 CPI 才暴露能力缺口。"""
    path = save_numpy_range_profile(tmp_path / "array", block)
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config["source"] = {
        "kind": "numpy_range_profile",
        "path": "array",
        "block_pulses": 4,
    }
    config["run"] = {"cpi_pulses": 8}
    report = validate_config(config, base_dir=tmp_path)
    assert report["valid"]
    # 这个单通道样例没有阵元坐标，因此阵列测角能力受限；验证报告仍应
    # 暴露可用的 Doppler 能力，而不是把整份来源误判为不可读取。
    assert report["source_preview"]["preview"]["status"] == "limited"
    assert report["source_preview"]["preview"]["capabilities"]["doppler_hz"]["available"]
    assert report["source_preview"]["preview"]["capabilities"]["speed_mps"]["available"]
    assert report["source_preview"]["path"] == str(path)
