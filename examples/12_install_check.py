"""在仓库外的临时 uv 环境验证 wheel、用户插件与标准回放；结束后删除临时文件。"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path


def main():
    """依赖版本来自 uv.lock，Python 解释器也由 uv 选择。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", nargs="+", default=["3.11", "3.12", "3.13"])
    parser.add_argument("--packages-dir", type=Path, help="指定本轮构建目录，拒绝混用不同版本")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    packages = (args.packages_dir or root / "artifacts/packages").resolve()
    expected_version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    core = packages / f"radarforge-{expected_version}-py3-none-any.whl"
    natives = list(packages.glob(f"radarforge_native-{expected_version}-*.whl"))
    if not core.is_file() or len(natives) != 1:
        raise ValueError("构建目录须包含当前版本核心 wheel 和唯一的当前平台原生 wheel")
    native = natives[0]
    requirements = subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-emit-workspace",
            "--no-hashes",
            "--extra",
            "ui",
            "--extra",
            "viz",
            "--format",
            "requirements-txt",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    plugin = '''"""独立用户插件，只读观测与显式统计门限。"""
from radarforge import CovarianceResult, MatchedFilterStage, cfar_power_2d
import numpy as np
def detect(data, context):
    return cfar_power_2d(abs(data)**2, pfa=None, threshold_scale=8,
                         validity=context['validity'])
def covariance(snapshots, context):
    # 独立用户估计器仅保留通道自功率，用平坦 Bartlett 谱证明节点实际生效。
    matrix=np.diag(np.mean(abs(snapshots.data)**2, axis=1))
    return CovarianceResult(matrix,snapshots.data.shape[1],snapshots.data.shape[0],0,
                            {'estimator':'external_diagonal'})
def resources(context):
    return {'working_bytes':1048576,'persistent_bytes':0,'preserves_shape':True}
detect.resource_requirements=resources
covariance.resource_requirements=resources
def distance(block, context):
    assert not {'scene','radar','components','noise'} & set(context)
    assert not block.data.flags.writeable
    return MatchedFilterStage(normalization='unit_response').process(block,None,context)
def associate(spectrum, context):
    from radarforge import AngleAssociation
    assert not {'scene','signal','noise','targets'} & set(context)
    return AngleAssociation(context['angle_candidates_deg'],'ambiguous',method='external_hold')
def source_count(covariance, context):
    from radarforge import SourceCountEstimator
    assert not {'scene','signal','noise','targets'} & set(context)
    return SourceCountEstimator().process(covariance,None,context)
def noise_reference(covariance, context):
    from radarforge import RangeNoiseReference
    assert not {'scene','signal','noise','targets'} & set(context)
    return RangeNoiseReference((145,149,153,157),screening={'policy':'trim'}).process(
        covariance,None,context)
from radarforge import HistorySnapshotSelector
class UserHistory(HistorySnapshotSelector):
    """用户项目可复用相同历史协议。"""
    def observe(self, block, state, context):
        assert not {'scene','targets','noise','signal'} & set(context)
        return super().observe(block,state,context)
'''
    script = """import json, sys
import numpy as np
import radarforge
from pathlib import Path
from external_plugin import (detect, covariance, distance, associate,
                             source_count, noise_reference, UserHistory)
from radarforge import *
radar=PulsedLFMRadar(10e9,2e6,8e-6,32e-6,32,8e6,160,
                    rx_array=UniformLinearArray(4,299792458/10e9/2))
scene=Scene([PointTarget(300,6)])
reference=radar.acquire(scene,backend='cpu').range_profiles
front=FrontendPipeline().with_step('range',distance)
captured=radar.acquire(scene,backend='cpu',frontend=front,retain_frontend=True)
block=captured.range_profiles
np.testing.assert_allclose(block.data,reference.data/64)
processor=RadarProcessor.from_config({'max_detections':4}).with_step('detector',detect)
processor=processor.with_step('covariance',covariance)
left=list(RadarRun(MemorySource(block,block_pulses=7),processor,cpi_pulses=16).iter_results())
save_recording('capture',[block],block_pulses=3)
replay=RadarRun(RecordedSource('capture'),processor,cpi_pulses=16,
               memory_budget_bytes=128*1024**2,output='budgeted')
right=list(replay.iter_results())
summary=replay.summary()
assert summary.resource_plan['estimated_peak_working_bytes'] <= 128*1024**2
assert isinstance(summary.result_paths,ResultPaths) and len(summary.result_paths)==2
assert json.loads(Path('budgeted/status.json').read_text())['schema_version']==2
assert json.loads(Path('capture/manifest.json').read_text())['schema_version']==2
save_frontend_record('frontend',captured.frontend_captures['receiver'])
source=FrontendRecordedSource('frontend',frontend=front,block_pulses=5)
continued=list(RadarRun(source,processor,cpi_pulses=16).iter_results())
for a,b in zip(left,continued,strict=True):
    np.testing.assert_array_equal(a.rdm.data,b.rdm.data)
for a,b in zip(left,right,strict=True):
    np.testing.assert_array_equal(a.rdm.data,b.rdm.data)
    assert a.detections==b.detections
    assert any('external_plugin:detect' in h for h in a.history)
    assert any('external_plugin:covariance' in h for h in a.history)
    for spectrum, replay in zip(a.angle_spectra,b.angle_spectra,strict=True):
        np.testing.assert_allclose(spectrum.power,spectrum.power[0])
        np.testing.assert_array_equal(spectrum.power,replay.power)
        assert spectrum.spatial_metadata['covariance']['metadata']['estimator']=='external_diagonal'
assert (Path(radarforge.__file__).parent/'web/index.html').exists()
from radarforge.validation import ValidationCase, run_case
assert binomial_summary(0,64)['interval'][1]>0
case=ValidationCase('installed',family='detection',channels=1,
                    targets=(PointTarget(1200,8),),snr_db=15)
statistics=run_case(case,trials=2)
assert all(s['failed_trials']==0 for s in statistics['summary'].values())
assert all(s['probabilities']['all_detected']['successes']==2
           for s in statistics['summary'].values())
continuous = (FrontendPipeline()
    .with_step('waveform', WaveformStage(sample_full_period=True))
    .with_step('receiver', ContinuousReceiverStage(ReceiverChain(taps=(0.25,0.5,0.25)))))
with continuous.session(radar,scene,noise_stream='receiver',noise_seed=3) as session:
    session.acquire(pulse_count=4)
    middle=session.acquire(pulse_start=4,pulse_count=4,retain_frontend=True)
save_frontend_record('continuous',middle.frontend_captures['mixing'],include_evaluation=True)
capture=load_frontend_record('continuous')
assert capture.evaluation_states=={}
resumed=FrontendPipeline().resume(capture)
np.testing.assert_array_equal(resumed.range_profiles.data,middle.range_profiles.data)
small=PulsedLFMRadar(10e9,0.4e6,2e-6,8e-6,8,2e6,16,
                    rx_array=UniformLinearArray(2,299792458/10e9/2))
joint_front=continuous.with_step('noise',CorrelatedNoiseStage(
    slow_taps=(0.5,1,0.4j),channel_correlation=((1,0.6j),(-0.6j,1)),joint_statistics=True))
joint_noise=SNRNoise(snr_db=0,reference='fixed',reference_power=1,power_unit='normalized')
joint_result=small.simulate(Scene([]),frontend=joint_front,noise=joint_noise,noise_seed=31)
part=joint_result.components['rdm']
cov=part.joint_covariance.covariance_at([[0,4,6],[1,4,6]])
np.testing.assert_allclose(cov.diagonal().real,part.expected_noise_power[:,4,6])
np.testing.assert_allclose(cov[0,1]/cov[0,0],0.6j,atol=1e-12)
with joint_front.session(small,Scene([]),noise=joint_noise,noise_seed=31) as session:
    session.acquire(pulse_count=3)
    middle=session.acquire(pulse_start=3,pulse_count=3,retain_frontend=True)
save_frontend_record('joint',middle.frontend_captures['mixing'],include_evaluation=True)
resumed=FrontendPipeline().resume(load_frontend_record('joint',read_evaluation=True))
np.testing.assert_array_equal(resumed.range_profiles.data,middle.range_profiles.data)
np.testing.assert_allclose(resumed.components['range_compressed'].expected_noise_power,
                           middle.components['range_compressed'].expected_noise_power)
association_processor=processor.with_step('association',associate)
am=list(RadarRun(MemorySource(block),association_processor,cpi_pulses=16).iter_results())
ar=list(RadarRun(RecordedSource('capture'),association_processor,cpi_pulses=16).iter_results())
for a,b in zip(am,ar,strict=True):
    assert a.detections==b.detections
    assert a.detections and all(d.association_status=='ambiguous' for d in a.detections)
    assert all(s.spatial_metadata['association']['method']=='external_hold'
               for s in a.angle_spectra)
sample=(1+2j)*np.exp(1j*np.pi*np.arange(4)*np.sin(np.deg2rad(-20)))
assert associate_doppler_cell(sample,radar.rx_array,10e9,[-20,30]).azimuth_deg==-20
noisy=radar.acquire(scene,noise=SNRNoise(snr_db=10,reference='fixed',
                    reference_power=1,power_unit='normalized'),noise_seed=19).range_profiles
save_recording('auto-input',[noisy],block_pulses=5)
auto=(RadarProcessor.from_config({'max_detections':2,'group_detections':True})
      .with_step('snapshots',SnapshotSelector('range_pulses'))
      .with_step('source_count',source_count)
      .with_step('noise_reference',noise_reference)
      .with_step('angle',SpatialAngleEstimator('music','auto'))
      .with_step('association',AngleDopplerAssociator()))
direct=list(RadarRun(MemorySource(noisy),auto,cpi_pulses=16).iter_results())
repeated=list(RadarRun(RecordedSource('auto-input'),auto,cpi_pulses=16).iter_results())
for a,b in zip(direct,repeated,strict=True):
    assert a.detections==b.detections
    assert a.angle_spectra[0].spatial_metadata['source_count']['n_sources']==1
    assert a.detections[0].azimuth_deg is not None
    assert (a.angle_spectra[0].spatial_metadata['source_count']['eigenvalue_unit']
            =='noise_reference_ratio')
    assert 'noise_reference' in a.angle_spectra[0].spatial_metadata['covariance']
    ref=a.angle_spectra[0].spatial_metadata['covariance']['noise_reference']
    assert ref['metadata']['screening']['status']=='consistent'
history=auto.with_step('snapshots',UserHistory(range_indices=tuple(range(63,160)),
                        history_cpis=3,min_cpis=2,max_age_s=1))
ha=list(RadarRun(MemorySource(noisy),history,cpi_pulses=16).iter_results())
hb=list(RadarRun(RecordedSource('auto-input'),history,cpi_pulses=16).iter_results())
assert [v.detections for v in ha]==[v.detections for v in hb]
assert ha[0].angle_spectra[0].snapshot_scope=='history_unavailable'
assert ha[1].angle_spectra[0].n_snapshots==32
print(json.dumps({'python':sys.version.split()[0], 'module':radarforge.__file__,
                  'cpi_count':len(left),'plugin_replay_equal':True,
                  'external_covariance_consumed':True,'external_frontend_consumed':True,
                  'frontend_file_resume_equal':True,'paired_statistics':True,
                  'resource_budget_replay_equal':True,'compact_index':True,
                  'continuous_receiver_resume_equal':True,'joint_covariance_resume_equal':True,
                  'external_association_replay_equal':True,'external_source_count_equal':True,
                  'external_noise_reference_equal':True,'training_screening_equal':True,
                  'external_history_equal':True}))
"""
    reports = []
    script += """
from importlib.metadata import version
assert version('radarforge') == sys.argv[1]
assert version('radarforge-native') == sys.argv[1]
import radarforge_native
assert radarforge_native.__version__ == sys.argv[1]
"""
    for version in args.python:
        with tempfile.TemporaryDirectory(prefix="radarforge-install-") as directory:
            work = Path(directory)
            (work / "requirements.txt").write_text(requirements)
            (work / "external_plugin.py").write_text(plugin)
            # 开发版版本号可能未变：唯一文件路径防止 uv 复用上次同版本 wheel。
            wheels = work / "wheels"
            wheels.mkdir()
            local_core = shutil.copy2(core, wheels / core.name)
            local_native = shutil.copy2(native, wheels / native.name)
            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--isolated",
                    "--python",
                    version,
                    "--with-requirements",
                    str(work / "requirements.txt"),
                    "--with",
                    str(local_core),
                    "--with",
                    str(local_native),
                    "python",
                    "-c",
                    script,
                    expected_version,
                ],
                cwd=work,
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(f"Python {version} 独立安装验收失败：\n{result.stderr}")
            report = json.loads(result.stdout)
            report["package_version"] = expected_version
            assert str(root / "python") not in report["module"]
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    (packages / "install-check.json").write_text(
        json.dumps(
            {
                "version": expected_version,
                "wheels": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (core, native)
                },
                "installs": reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
