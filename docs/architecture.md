# RadarForge 项目结构与模块边界

本文档规定仓库中每一层负责什么、允许依赖什么，以及未来 Rust、PyO3 和 GPU 代码应该放在哪里。新增功能先更新这里的边界，再开始写实现。

## 当前目录

```text
radarlib/
├── pyproject.toml                 # Python 包、uv 依赖和工具配置
├── uv.lock                        # uv 锁定的 Python 依赖
├── .python-version                # uv 管理的 Python 版本
├── Cargo.toml                     # Rust workspace
├── Cargo.lock                     # Rust 依赖锁定
├── README.md                      # 项目入口与最短运行说明
├── RadarForge_ROADMAP.md          # 长期路线图
├── python/radarforge/
│   ├── __init__.py                # 稳定公共 API 的唯一汇总入口
│   ├── models.py                  # Scene、PointTarget 等物理对象
│   ├── waveforms.py               # LFM、脉冲串等发射波形定义
│   ├── propagation.py             # 时延、传播相位、场景回波和接收窗口
│   ├── results.py                 # 输出数据结构和时间元数据协议
│   ├── reference.py               # 旧导入路径兼容层
│   ├── processing.py              # 匹配滤波、Range/Doppler FFT、基础 CFAR
│   ├── radar.py                   # 统一 Radar.pulsed_lfm/fmcw 入口
│   ├── plotting.py                # 可选 Matplotlib 科学绘图
│   └── backends/                  # Rust/GPU 后端稳定后再创建具体实现
├── crates/
│   ├── radarforge-core/           # 与 Python 无关的纯 Rust 数值核心
│   ├── radarforge-py/             # 未来的 PyO3 薄绑定
│   └── radarforge-gpu/            # 未来的 wgpu/WGSL 后端
├── tests/
│   ├── theory/                    # 公式、符号、单位和解析结果
│   ├── integration/               # Python 公共 API 跨模块测试
│   └── regression/                # 已发布行为和黄金数据回归
├── examples/                     # 可运行教学案例和可视化脚本
├── benchmarks/                   # 只记录性能实验，不混入正确性测试
└── docs/
    ├── conventions.md            # 数学、坐标、时间和数组约定
    ├── architecture.md           # 本文档
    ├── development.md            # 开发命令和协作流程
    ├── learning/                 # 每个阶段的中文学习记录
    └── adr/                      # 需要长期保留的架构决策
```

目录中的未来模块只在第一次有真实实现时创建，避免产生大量没有职责的空文件夹。

## 当前实际存在的每个目录

下面按当前工作区实际目录逐一说明。带有“本地生成”标记的目录不属于源码交付物，不应提交到 Git。

| 目录 | 类型 | 职责 | 应否提交 |
|---|---|---|---|
| `.git/` | Git 本地元数据 | 保存提交、分支、索引和对象数据库 | 不直接提交，Git 自动维护 |
| `.github/workflows/` | CI 配置 | 定义 Python 3.11～3.13 和 Rust 的自动检查 | 应提交 |
| `.venv/` | 本地生成 | `uv sync` 创建的 Python 虚拟环境和已安装库 | 不提交 |
| `artifacts/` | 实验输出 | 教学图、性能报告和本地生成结果；只保留 `.gitkeep` 作为目录占位 | 目录可提交，输出文件不提交 |
| `crates/` | Rust 源码集合 | 放置所有 Rust crate，按核心、Python 绑定、GPU 后端拆分 | 应提交 |
| `crates/radarforge-core/` | Rust 核心 crate | 与 Python 无关、可独立测试的数值和物理计算 | 应提交 |
| `crates/radarforge-core/src/` | Rust 源码 | `radarforge-core` 的实现和单元测试 | 应提交 |
| `docs/` | 项目文档 | 数学约定、架构、开发规则、ADR 和学习材料 | 应提交 |
| `docs/adr/` | 架构决策 | 记录公共 API、数据布局和后端选择等长期决策 | 应提交 |
| `docs/learning/` | 学习记录 | 每个阶段的中文原理、观察结果、自测题和复盘 | 应提交 |
| `examples/` | 教学示例 | 可以直接用 `uv run` 执行的仿真和可视化脚本 | 应提交 |
| `python/` | Python 包源码根目录 | 采用 `src` 之外的显式包根，供 setuptools 找到 `radarforge` | 应提交 |
| `python/radarforge/` | Python 公共库 | Python API、模型、波形、传播和结果协议 | 应提交 |
| `tests/` | 自动化测试集合 | 按理论、集成和回归性质组织测试 | 应提交 |
| `tests/theory/` | 理论测试 | 验证公式、单位、符号、边界和解析结果 | 应提交 |
| `target/` | 本地生成 | Cargo 编译产物、测试二进制和增量缓存 | 不提交 |

未来真正开始对应工作时，再创建：

- `crates/radarforge-py/`：PyO3 薄绑定，只做 Rust/Python 数据转换。
- `crates/radarforge-gpu/`：wgpu/WGSL 设备、缓冲区和 GPU kernel。
- `python/radarforge/backends/`：Python 侧后端选择和 CPU/GPU 调度。
- `python/radarforge/backends/`：Python 侧后端选择和 CPU/GPU 调度。
- `tests/integration/`：跨模块公共 API 测试。
- `tests/regression/`：发布后必须保持的黄金数据回归测试。
- `benchmarks/`：固定场景的性能实验和报告脚本。

## 依赖方向

```mermaid
flowchart TD
    API[radarforge.__init__ 公共 API]
    Models[models.py 物理对象]
    Waveforms[waveforms.py 波形]
    Propagation[propagation.py 传播与接收]
    Results[results.py 结果协议]
    Processing[processing.py 后处理]
    Core[radarforge-core 纯 Rust]
    Binding[radarforge-py PyO3]
    GPU[radarforge-gpu wgpu]

    API --> Models
    API --> Waveforms
    API --> Propagation
    API --> Results
    Propagation --> Models
    Propagation --> Waveforms
    Propagation --> Results
    Processing --> Results
    Binding --> Core
    API -.未来后端.-> Binding
    Core -.未来 GPU 调度.-> GPU
```

关键规则：

- `models.py` 不依赖 DSP、Rust 或绘图库。
- `waveforms.py` 只描述波形，不知道目标和接收机。
- `propagation.py` 组合波形与场景，当前是 NumPy 高精度参考实现。
- `results.py` 不执行计算，只定义数据 shape、时间轴和元数据。
- `processing.py` 只消费结果，不重新实现传播物理。
- `radarforge-core` 不依赖 PyO3；绑定层只做参数和数组转换。
- GPU 后端必须与 Python 参考实现共享同一测试场景和误差指标。

## 阶段边界

### 当前已完成：Python MVP

包括 LFM、LFM 脉冲串、点目标、匀速运动、双程时延、载频传播相位、复数相干叠加、PD 原始接收窗口、匹配滤波、距离-多普勒图、FMCW Dechirp、FMCW 二维 FFT 和基础二维 CA-CFAR。

### 下一阶段：工程真实性与后端

下一阶段加入 RCS、雷达方程、噪声、加速度、Rust CPU 对照和 PyO3。它们读取现有结果协议，不修改已经验证的数学约定；`radar.py` 负责把配置、传播和处理组合成统一 MVP 入口。

### 再后续：后端替换

先让 Rust core 逐采样对齐 Python 参考，再加入 PyO3；GPU 只在 CPU 正确性和性能基线稳定后进入 `crates/radarforge-gpu`。
