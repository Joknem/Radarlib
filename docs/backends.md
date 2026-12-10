# 执行后端、精度与性能

## 安装与执行路径

```bash
# 普通 CPU：只有 NumPy/SciPy
uv sync --locked --extra viz

# Rust/PyO3/Rayon：本地构建可选扩展，需 Rust 1.87+
uv sync --locked --extra viz --extra native

# GPU：wgpu-py → wgpu-native → Metal/Vulkan/DX12
uv sync --locked --extra viz --extra native --extra gpu
RADARFORGE_TEST_GPU=1 uv run pytest tests/theory/test_native_backends.py
uv run examples/11_backend_benchmark.py

# NVIDIA CUDA/CuPy（服务器上使用 CUDA 12.x）
uv sync --locked --extra viz --extra native --extra cuda
uv run examples/68_cuda_matrix_benchmark.py
# 要求本次报告不能回退到 CPU
uv run examples/68_cuda_matrix_benchmark.py --require-cuda
```

| 请求 | 实际执行 | 失败行为 |
|---|---|---|
| reference | 原有 NumPy 点目标前端，complex128；SciPy/NumPy DSP | 报错 |
| cpu | Python 准备路径和包络，Rust/Rayon 相干叠加，complex128；共用 DSP | 缺扩展时报错 |
| wgpu + balanced | 主机 float64 准备及约化相位，GPU float32 复旋转与叠加，complex128 DSP | 缺设备、依赖或执行失败时报错 |
| cuda | CuPy/CUDA 复数叠加、协方差、空间谱与 FFT；结果下载为 NumPy complex128 | CuPy、驱动或设备不可用时报错 |
| auto + accurate | CUDA → Rust/Rayon → NumPy | 每一步失败原因写入报告 |
| auto + balanced | CUDA → wgpu → Rust/Rayon → NumPy；矩阵节点 CUDA → NumPy | 记录实际路径及回退原因 |

`result.backend` 与 `metadata.echo_backend` 保存实际路径、准备/初始化/传输/计算计时及设备描述。`precision` 是数值策略，三维传播的 wideband/retarded/narrowband 是物理模型选择，两者分别记录。

`auto` 的选择和故障路径如下。初始化时只创建被选中的设备，GPU 在第一次实际提交时才可能暴露驱动或设备丢失；此时
前端 `auto + balanced` 会按 **CUDA → wgpu → Rust/Rayon → NumPy** 顺序切换；矩阵节点
会按 **CUDA → NumPy** 切换，并把每次失败原因追加到
`report()["fallbacks"]`。显式请求 `wgpu` 仍会把原始错误抛给调用者，避免把精度或设备问题藏在静默回退中。

```mermaid
flowchart TD
    A[前端 backend=auto] --> B{precision}
    B -->|accurate| C[CUDA/CuPy]
    C -->|不可用/失败| D[Rust/Rayon]
    D -->|扩展不可用| E[NumPy reference]
    B -->|balanced| F[CUDA/CuPy]
    F -->|不可用/失败| G[wgpu hybrid]
    G -->|不可用/失败| D
    E --> H[记录实际路径与 fallback 原因]
    D --> H
    F --> H
    G --> H
```

## CUDA/CuPy 矩阵后端

`CudaComputeBackend` 位于 `python/radarforge/cuda_backend.py`，只处理数值数组和
设备生命周期，不读取场景、文件或真值。`ProcessorConfig.matrix_backend` 控制后端
处理器中的协方差、空间谱、源数特征分解和 Doppler/距离 FFT；前端回波叠加仍由
仿真入口的 `backend` 控制。两者可以独立选择：例如前端使用 Rust/Rayon，后端矩阵
使用 CUDA，或在没有显卡的机器上全部自动回退到 NumPy。

矩阵接口的 shape 固定如下：

| 数据 | shape | 含义 |
|---|---|---|
| 空间快拍 | `(B,M,K)` | B 个距离/试验批次，M 个通道，K 个慢时间快拍 |
| 协方差 | `(B,M,M)` | `X Xᴴ/K`，保留通道相位关系 |
| 导向矢量 | `(Q,M)` | Q 个扫描角、M 个阵元 |
| Bartlett 谱 | `(B,Q)` | 每个批次在 Q 个角度的 `aᴴRa` |
| RDM FFT | 与输入相同轴形 | 只替换 FFT 计算，不改变距离、时间和速度轴 |

`accurate` 使用 `complex128`，用于幅相基准和远距离微位移；`balanced` 在 CUDA
上使用 `complex64`，大相位先在主机 `float64` 中约化到 `[-π,π]`。所有结果在进入
`CovarianceResult`、`RDMResult` 或角度结果前下载为 NumPy `complex128`，所以插件
不需要同时支持 NumPy/CuPy。显式 `matrix_backend="cuda"` 失败即报错；`auto` 才允许
回退，并在 `compute_backend` 元数据中保存实际路径和失败原因。

目前 GPU 下沉的范围是批量协方差、二次型、MVDR 线性求解、MUSIC 投影、Hermitian
特征分解和 FFT。Root-MUSIC 的多项式根、ESPRIT 的最小二乘旋转、SciPy 广义特征值
以及 CFAR/点迹/状态机仍在 CPU；结果报告会把这些 CPU 残留写入 `fallbacks`，不把
整条处理链误称为 GPU 执行。性能计时分为初始化、上传、计算和下载，端到端基准还
单独记录前端、DSP、保存和总时间。

精度和性能基准：

```bash
uv run --extra viz examples/68_cuda_matrix_benchmark.py
cat artifacts/cuda-backend/report.json
```

图中应同时观察三件事：`(B,M,K) → (B,M,M)` 的矩阵形状是否保持、最大相位/相对
幅度误差是否低于部署门槛、上传和下载是否抵消了 GPU 内核的收益。无 NVIDIA 设备时
脚本仍会生成 NumPy 自对照报告；这用于验证协议，不代表 CUDA 性能。服务器上应安装
与驱动匹配的 `cupy-cuda12x`，再使用 `--require-cuda` 生成真正的设备报告。

故障注入测试覆盖 GPU 已初始化但运行时设备丢失、存在 Rust 扩展和缺少 Rust 扩展两条分支，
确保 `actual` 与报告内容反映真正执行的累加器。

```mermaid
flowchart LR
  Scene[绝对时间 / 点目标 / Python 波形] --> Host[float64 路径、时延、包络与增益]
  Host --> CPU[PyO3 数组转换 / 释放 GIL]
  CPU --> Core[Rust / Rayon 复旋转与相干叠加]
  Host --> Phase[float64 相位约化]
  Phase --> Upload[上传 float32 缓冲区]
  Upload --> WGSL[WGSL 每输出样本依次累加目标]
  WGSL --> Download[同步下载]
  Core --> IQ[实际 IQ + 同一噪声输入]
  Download --> IQ
  IQ --> DSP[共用距离处理 / 后端处理]
```

Rust 核与 PyO3 分离。Python 绑定在释放 GIL 前复制数组，避免其他线程同时修改输入。Rayon 并行不同输出样本，同一样本内按固定目标顺序求和；串行与并行因此逐比特一致。

GPU 当前是相干叠加的混合执行核，路径准备、时延与 DSP 仍在主机。Python 波形可继续参与路径准备；该能力不代表 GPU 执行任意 Python 回调。三维/刚体完整前端当前使用 NumPy 参考路径。

## 100 km / 1 mm 专项

10 GHz 下双程微位移相位变化为 `Δφ=-4πfcΔR/c`。如果先把 100 km 距离或大相位转换为 float32，再相减，会丢失毫米级信息。本实现先在 float64 中计算并约化相位，再上传 GPU。

2026-10-25 本机 Apple M1 Max / Metal 实测：

| 后端 | 1 mm 端点差分相位误差绝对值 | 验收门槛 |
|---|---|---|
| NumPy / Rust 串行 / Rayon | 约 3.11×10⁻⁹ rad | accurate CPU 10⁻⁶ rad |
| wgpu 混合核 | 约 6.04×10⁻⁸ rad | balanced GPU 10⁻³ rad |

该结果验证相同输入及声明模型下的数值路径。不同 GPU、模型和规模应运行同一专项测试。几何近似误差不包含在浮点误差指标中。

## 性能报告如何读

固定 8 路径、65,536 输出样本的本机叠加基准，中位墙钟时间约为 NumPy 17.34 ms、Rust 串行 11.12 ms、Rayon 3.89 ms、GPU 29.81 ms。小型完整 PD 前端→处理→保存约为 NumPy 31.64 ms、Rayon 31.83 ms、GPU 39.64 ms。这组数据表明原生核加速不自动转化为小场景的端到端加速。

报告记录参数、平台、版本、初始化、主机准备、上传以及计算/下载。当前 GPU 同步 API 的测量把执行等待与下载合并为 `compute_and_download_s`，`compute_s/download_s` 为 `null`；没有把 CPU 提交命令的时间写成 GPU 内核耗时。

`python_traced_peak_bytes` 是 Python 跟踪分配峰值，`process_peak_rss_bytes` 是整个基准进程累计的常驻内存峰值。两者都不是独立的 GPU 显存峰值。更严格的部署预算需要单后端独立进程和设备内存仪表。

## 发布检查

CI 已配置 Python 3.11/3.12/3.13，以及 Linux/macOS/Windows 的可选原生构建、核心回归和 wheel 构建；UI 有独立 HTTP/浏览器作业。本机完成 macOS 构建与 GPU 验收，其他平台需由 CI 执行后确认。纯 Python wheel 和可选原生 wheel 分开构建：

```bash
uv build --package radarforge
uv build --package radarforge-native
```

CI 另设 `minimal-install` 矩阵，在三个系统、三个 Python 版本构建后运行最小核心/UI 安装检查；原生矩阵在构建后运行项目外插件验收。配置存在不代表作业已通过，实际执行结果单独记录。

PyO3 使用 Python 3.11+ abi3。尚未向包索引发布；工作区中的 `native` extra 由 uv workspace 解析。本地生成 wheel 后，独立用户项目先安装对应平台原生 wheel，再安装核心 wheel。核心的普通安装无需 GPU 或 Rust。

实现依据：[PyO3 0.23 文档](https://pyo3.rs/v0.23.5/)、[wgpu-py 设备与计算接口](https://wgpu-py.readthedocs.io/en/stable/guide.html)。接口版本由 uv/Cargo 锁文件固定。


独立安装验证运行 `uv run examples/12_install_check.py`，报告写入 `artifacts/packages/install-check.json`。本机 Python 3.11.14、3.12.12、3.13.9 均从仓库外加载构建 wheel，通过原生调用、外部插件和标准回放等价检查；临时用户项目自动删除。

纯核心与工作台最小安装使用 `uv run examples/26_minimal_install_check.py`，报告为 `artifacts/packages/minimal-install-check.json`。它按 `uv.lock` 导出不含 dev 的依赖，在仓库外分别安装核心 wheel 和 UI 依赖；显式检查没有原生、GPU、Matplotlib、pytest 或 httpx。核心配置覆盖 PD/FMCW 单/多通道和 300 MHz，共 5 组保存/回放，多通道另换 MVDR；UI 配置通过实际 HTTP 服务检查本地资源、仿真、回放换算法、服务重启和同输入比较。本机三个 Python 版本均已通过。

该安装检查不运行浏览器渲染或 WebSocket 客户端；这些由真实浏览器回归另行覆盖。最小依赖结果与组合原生安装结果分别记录，不能互相替代，也不代替 Linux/Windows 实际作业。
