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
│   ├── processing.py              # 下一阶段加入匹配滤波、FFT、CFAR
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

### 当前已完成：脉冲压缩前

包括 LFM、LFM 脉冲串、点目标、匀速运动、双程时延、载频传播相位、复数相干叠加和 PD 原始接收窗口。

### 下一阶段：脉冲压缩与 Doppler

将在 `processing.py` 中加入匹配滤波、距离轴、慢时间 FFT 和 RDM。它们读取 `PDReceiveWindow`，不修改传播模型。

### 再后续：后端替换

先让 Rust core 逐采样对齐 Python 参考，再加入 PyO3；GPU 只在 CPU 正确性和性能基线稳定后进入 `crates/radarforge-gpu`。
