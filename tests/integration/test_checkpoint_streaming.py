"""跨进程语义恢复与绝对索引流式前端的回归验收。"""

from dataclasses import replace

import numpy as np
import pytest

from radarforge import (
    MTI,
    FMCWRadar,
    MemorySource,
    PointTarget,
    PulsedLFMRadar,
    RadarProcessor,
    RadarRun,
    Scene,
    SNRNoise,
    StreamingSimulationSource,
)
from radarforge.runtime import load_result_input


def test_checkpoint_restores_mti_and_preserves_original_input(tmp_path):
    """停止后换传输块大小恢复，滤波记忆和数值结果保持一致。"""
    radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 48, 8e6, 160)
    block = radar.acquire(Scene([PointTarget(300, radial_velocity_mps=6)])).range_profiles
    processor = RadarProcessor().with_step("clutter", MTI(1))
    expected = list(RadarRun(MemorySource(block), processor, cpi_pulses=16).iter_results())
    checkpoint = tmp_path / "checkpoint.json"
    first = RadarRun(
        MemorySource(block, block_pulses=3),
        processor,
        cpi_pulses=16,
        checkpoint_path=checkpoint,
        output=tmp_path / "first",
    )
    iterator = first.iter_results()
    next(iterator)
    iterator.close()
    restored_input = load_result_input(first.result_paths[0])
    np.testing.assert_array_equal(restored_input.data, block.data[:, :16])
    restored = RadarRun(
        MemorySource(block, block_pulses=7), processor, cpi_pulses=16, resume_from=checkpoint
    )
    continuation = list(restored.iter_results())
    assert restored.cpi_count == 3
    for a, b in zip(expected[1:], continuation, strict=True):
        np.testing.assert_array_equal(a.rdm.data, b.rdm.data)
    altered = replace(block, data=block.data * 2)
    with pytest.raises(ValueError, match="观测值"):
        RadarRun(MemorySource(altered), processor, cpi_pulses=16, resume_from=checkpoint).run()
    with pytest.raises(ValueError, match="配置"):
        RadarRun(
            MemorySource(block),
            processor.with_step("clutter", MTI(2)),
            cpi_pulses=16,
            resume_from=checkpoint,
        ).run()


@pytest.mark.parametrize("mode", ["pd", "fmcw"])
@pytest.mark.parametrize("reference", ["window", "fixed"])
def test_streaming_block_size_does_not_change_noise_motion_or_snr(mode, reference):
    """绝对时间、全局 SNR 与具名噪声不随前端分块改变。"""
    radar = (
        PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160)
        if mode == "pd"
        else FMCWRadar(10e9, 30e6, 30e-6, 50e-6, 32, 2e6)
    )
    options = {} if reference == "window" else {"reference_power": 1, "power_unit": "normalized"}
    noise = SNRNoise(snr_db=5, reference=reference, **options)
    outputs, references = [], []
    for chunks in (1, 7, 32):
        source = StreamingSimulationSource(
            radar,
            Scene([PointTarget(300, radial_velocity_mps=10)]),
            block_pulses=chunks,
            noise=noise,
            noise_seed=293,
        )
        outputs.append(list(RadarRun(source, cpi_pulses=16).iter_results()))
        references.append(source.global_noise_reference)
    assert references[0] == references[1] == references[2]
    for cpi in range(2):
        for output in outputs[1:]:
            np.testing.assert_array_equal(outputs[0][cpi].rdm.data, output[cpi].rdm.data)


def test_cleanup_failure_reports_failed():
    """资源结束失败不能被完成标记掩盖。"""

    class BrokenClose(MemorySource):
        def close(self):
            super().close()
            raise RuntimeError("close failed")

    run = RadarRun(BrokenClose([]), cpi_pulses=16)
    with pytest.raises(RuntimeError, match="close failed"):
        run.run()
    assert run.status == "failed"
