"""可选回波叠加后端；高精度路径准备与 NumPy/SciPy DSP 显式留在主机。"""

from __future__ import annotations

import importlib
import time

import numpy as np

from .cuda_backend import CudaComputeBackend
from .power import SPEED_OF_LIGHT_MPS

SHADER = """
@group(0) @binding(0) var<storage, read> envelope: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> phase: array<f32>;
@group(0) @binding(2) var<storage, read> dimensions: vec2<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = dimensions.x;
    if (id.x >= n) { return; }
    var sum = vec2<f32>(0.0, 0.0);
    for (var path_index = 0u; path_index < dimensions.y; path_index += 1u) {
        let i = path_index * n + id.x;
        let a = envelope[i];
        let c = cos(phase[i]);
        let s = sin(phase[i]);
        sum += vec2<f32>(a.x*c - a.y*s, a.x*s + a.y*c);
    }
    output[id.x] = sum;
}
"""


class EchoBackend:
    """一次前端运行的后端实例和实际计时；auto 允许回退，其余请求严格执行。

    reference/cpu 使用 float64 相位与 complex128 累加。wgpu 使用主机
    float64 约化相位，再上传 float32，GPU 计算复旋转与目标叠加。
    这属于明确的混合执行；并非整个传播或 FFT 已迁移到 GPU。
    """

    def __init__(self, requested="reference", *, precision="accurate", parallel=True):
        """解析依赖与设备；accurate 禁止降为 GPU 单精度。"""
        if requested not in {"reference", "cpu", "cuda", "wgpu", "auto"}:
            raise ValueError("backend 必须为 reference、cpu、cuda、wgpu 或 auto")
        if precision not in {"accurate", "balanced"}:
            raise ValueError("precision 必须为 accurate 或 balanced")
        if requested == "wgpu" and precision != "balanced":
            raise ValueError("wgpu backend 需要显式 precision='balanced'")
        self.requested, self.precision, self.parallel = requested, precision, parallel
        self.actual, self.fallbacks = "numpy-reference", []
        self.timings = dict(
            prepare_s=0.0, initialize_s=0.0, upload_s=0.0, compute_s=0.0, download_s=0.0
        )
        self.device = self.native = self.cuda = None
        candidates = (
            (
                ["cuda", "wgpu", "cpu", "reference"]
                if precision == "balanced"
                else ["cuda", "cpu", "reference"]
            )
            if requested == "auto"
            else [requested]
        )
        start = time.perf_counter()
        for candidate in candidates:
            try:
                if candidate == "cpu":
                    self.native = importlib.import_module("radarforge_native")
                    self.actual = "rust-rayon" if parallel else "rust-serial"
                elif candidate == "cuda":
                    self.cuda = CudaComputeBackend("cuda", precision=precision)
                    self.timings = self.cuda.timings
                    self.actual = "cuda-cupy"
                elif candidate == "wgpu":
                    self._initialize_gpu()
                    self.actual = "wgpu-hybrid"
                break
            except Exception as exc:
                if requested != "auto":
                    raise RuntimeError(f"请求的 {requested} backend 不可用：{exc}") from exc
                self.fallbacks.append(f"{candidate}: {exc}")
        self.timings["initialize_s"] = time.perf_counter() - start

    def _initialize_gpu(self):
        import wgpu

        self.wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            raise RuntimeError("没有可用的 WebGPU 设备")
        self.device = adapter.request_device_sync()
        self.device_info = dict(adapter.info)
        shader = self.device.create_shader_module(code=SHADER)
        self.pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": shader, "entry_point": "main"}
        )

    def accumulate(self, envelopes, phases):
        """计算 sum(envelope*exp(j*phase), target)，所有后端使用相同输入。"""
        envelopes = np.asarray(envelopes, dtype=np.complex128)
        phases = np.asarray(phases, dtype=np.float64)
        if envelopes.ndim != 2 or phases.shape != envelopes.shape or not envelopes.shape[1]:
            raise ValueError("包络和相位必须为同形的 [target,sample] 非空采样数组")
        if not np.all(np.isfinite(envelopes)) or not np.all(np.isfinite(phases)):
            raise ValueError("包络和相位必须有限")
        if not envelopes.shape[0]:
            return np.zeros(envelopes.shape[1], complex)
        start = time.perf_counter()
        if self.actual == "cuda-cupy":
            try:
                return self.cuda.accumulate_paths(envelopes, phases)
            except Exception as exc:
                if self.requested != "auto":
                    raise
                self.fallbacks.append(f"cuda runtime: {exc}")
                self._fallback_from_cuda()
        if self.actual == "wgpu-hybrid":
            try:
                return self._gpu_accumulate(envelopes, phases)
            except Exception as exc:
                if self.requested != "auto":
                    raise
                self.fallbacks.append(f"wgpu runtime: {exc}")
                # ``auto + balanced`` 的降级顺序必须与初始化顺序一致：
                # GPU 运行时故障后先尝试 Rust，再使用 NumPy 参考实现。
                # 不能因为 GPU 已经选中就把可用的原生扩展丢掉，否则
                # result.backend 会错误地报告为 numpy-reference。
                self._fallback_from_gpu()
        if self.native is None:
            # 顺序累加与 Rust 保持相同目标顺序，避免并行归约改变相消结果。
            result = np.zeros(envelopes.shape[1], complex)
            for e, p in zip(envelopes, phases, strict=True):
                result += e * np.exp(1j * p)
        else:
            result = self.native.accumulate(envelopes, phases, self.parallel)
        self.timings["compute_s"] += time.perf_counter() - start
        return result

    def _fallback_from_cuda(self):
        """处理 auto 模式的 CUDA 运行时失败，保留 Rust/Rayon CPU 回退。"""

        if self.requested != "auto" or self.actual != "cuda-cupy":
            raise RuntimeError("只有 auto 模式的 CUDA 路径允许运行时回退")
        if self.precision == "balanced":
            try:
                self._initialize_gpu()
            except Exception as exc:
                self.fallbacks.append(f"wgpu after cuda: {exc}")
            else:
                self.actual = "wgpu-hybrid"
                return
        self.cuda = None
        try:
            self.native = importlib.import_module("radarforge_native")
        except Exception as exc:
            self.native = None
            self.fallbacks.append(f"rust fallback: {exc}")
            self.actual = "numpy-reference"
        else:
            self.actual = "rust-rayon" if self.parallel else "rust-serial"

    def _fallback_from_gpu(self):
        """处理 ``auto`` 模式的 GPU 运行时故障，并记录真实降级路径。

        初始化阶段没有同时加载 Rust 扩展，因为 GPU 可能已经可用；运行时
        故障发生后再按需导入扩展。导入失败只影响本次后端选择，不掩盖 GPU
        的原始错误，原因会留在 ``fallbacks`` 供结果报告和诊断图读取。
        """
        if self.requested != "auto" or self.actual != "wgpu-hybrid":
            raise RuntimeError("只有 auto 模式的 wgpu 路径允许运行时回退")
        self.timings["compute_s"] = 0.0
        self.timings["download_s"] = 0.0
        try:
            self.native = importlib.import_module("radarforge_native")
        except Exception as exc:
            self.native = None
            self.fallbacks.append(f"rust fallback: {exc}")
            self.actual = "numpy-reference"
        else:
            self.actual = "rust-rayon" if self.parallel else "rust-serial"

    def _gpu_accumulate(self, envelopes, phases):
        start = time.perf_counter()
        # 不把 100 km 的大相位直接转换 float32；先在 float64 内约化。
        phase = np.asarray(np.remainder(phases + np.pi, 2 * np.pi) - np.pi, dtype=np.float32)
        envelope = np.asarray(envelopes, dtype=np.complex64)
        count = envelopes.shape[1]
        arrays = [envelope, phase, np.asarray([count, envelopes.shape[0]], dtype=np.uint32)]
        self.timings["prepare_s"] += time.perf_counter() - start
        buffers = []
        try:
            start = time.perf_counter()
            for array in arrays:
                buffers.append(
                    self.device.create_buffer_with_data(
                        data=array, usage=self.wgpu.BufferUsage.STORAGE
                    )
                )
            buffers.append(
                self.device.create_buffer(
                    size=count * 8,
                    usage=self.wgpu.BufferUsage.STORAGE | self.wgpu.BufferUsage.COPY_SRC,
                )
            )
            bind = self.device.create_bind_group(
                layout=self.pipeline.get_bind_group_layout(0),
                entries=[{"binding": i, "resource": {"buffer": b}} for i, b in enumerate(buffers)],
            )
            self.timings["upload_s"] += time.perf_counter() - start
            start = time.perf_counter()
            encoder = self.device.create_command_encoder()
            compute = encoder.begin_compute_pass()
            compute.set_pipeline(self.pipeline)
            compute.set_bind_group(0, bind)
            compute.dispatch_workgroups((count + 63) // 64)
            compute.end()
            self.device.queue.submit([encoder.finish()])
            result = np.frombuffer(self.device.queue.read_buffer(buffers[-1]), np.complex64).astype(
                complex
            )
            # 同步读取包含等待计算完成；不把提交时间冒充纯 GPU 内核耗时。
            self.timings.setdefault("compute_and_download_s", 0.0)
            self.timings["compute_and_download_s"] += time.perf_counter() - start
            self.timings["compute_s"] = self.timings["download_s"] = None
            return result
        finally:
            for buffer in buffers:
                buffer.destroy()

    def scene_echo(
        self,
        waveform,
        scene,
        times_s,
        fc_hz,
        *,
        link_budget=None,
        rx_array=None,
        memory_budget_bytes=64 * 1024**2,
    ):
        """按内存预算分块准备路径；支持 Python 连续波形评价器与径向点目标。

        预算限制本核工作区，不包含调用者持有的完整输入/输出及 DSP 内存。
        物理时间使用输入绝对时间，分块不重置运动或相位。
        """
        from .propagation import _validate_physical_target, waveform_peak_amplitude

        times = np.asarray(times_s, dtype=float)
        m = 1 if rx_array is None else rx_array.n_elements
        shape = (m, *times.shape)
        output = np.empty(np.prod(shape), complex)
        # Python 包络/相位与 native 输入复制等临时工作区的保守预算。
        per_sample = max(1, len(scene.targets)) * 128 + 64
        size = int(memory_budget_bytes) // per_sample
        if size < 1:
            raise ValueError("memory_budget_bytes 不足以容纳一个样本的路径工作区")
        flattened_times = times.ravel()
        for start in range(0, output.size, size):
            indices = np.arange(start, min(start + size, output.size))
            t = flattened_times[indices % times.size]
            channels = indices // times.size
            began = time.perf_counter()
            envelopes, phases = [], []
            for target in scene.targets:
                ranges = target.range_at(t)
                delays = 2 * ranges / SPEED_OF_LIGHT_MPS
                envelope = target.complex_scattering * waveform.evaluate(t - delays)
                if link_budget is not None:
                    _validate_physical_target(target)
                    amplitude = waveform_peak_amplitude(waveform)
                    if amplitude != 1:
                        raise ValueError("功率标定要求单位幅度波形")
                    envelope *= np.sqrt(link_budget.received_power_w(ranges, target.rcs_m2, fc_hz))
                if rx_array is not None:
                    envelope *= rx_array.steering_vector(target.azimuth_deg, fc_hz)[channels]
                envelopes.append(envelope)
                phases.append(-2 * np.pi * fc_hz * delays)
            self.timings["prepare_s"] += time.perf_counter() - began
            if not envelopes:
                output[indices] = 0
            else:
                output[indices] = self.accumulate(envelopes, phases)
        result = output.reshape(shape)
        return result[0] if rx_array is None else result

    def report(self):
        """报告真实执行路径与计时，不把 GPU 提交时间当作纯内核时间。"""
        return {
            "requested": self.requested,
            "actual": self.actual,
            "precision": self.precision,
            "fallbacks": list(self.fallbacks),
            "timings": dict(self.timings),
            "device": getattr(self, "device_info", None),
            "cuda_backend": None if self.cuda is None else self.cuda.report(),
            "scope": "路径准备在 Python；复旋转/相干叠加在所列后端；DSP 在 NumPy/SciPy",
        }
