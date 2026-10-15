# RadarForge

RadarForge 是一个以教学和科研验证为目标的 Python + Rust 雷达信号级仿真库。项目先建立可独立推导的 Python 数值参考，再逐步加入 Rust CPU、PyO3 和 wgpu 后端。

当前阶段已经实现理想 LFM 复基带波形、LFM 脉冲串、径向匀速点目标、双程时延、载频传播相位、多目标相干叠加，以及 PD 匹配滤波前的原始复基带接收窗口。脉冲压缩和 Doppler FFT 将在下一阶段加入。

## 环境

Python 版本和依赖由 `uv` 管理：

```bash
uv python install 3.11
uv python pin 3.11
uv sync --all-groups --extra viz
```

## 检查

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

## 生成第一张教学图

```bash
uv run --extra viz python examples/plot_lfm.py
```

图像会写入 `artifacts/lfm_waveform.png`，不会进入 Git 提交。

传播和多目标相干叠加图：

```bash
uv run --extra viz python examples/plot_precompression.py
```

输出为 `artifacts/precompression_propagation.png`。

项目结构和依赖边界见 [`docs/architecture.md`](docs/architecture.md)，日常开发命令和协作规则见 [`docs/development.md`](docs/development.md)。

## 架构

```mermaid
flowchart LR
    Scene[场景与目标] --> Python[Python 公共 API]
    Python --> Ref[NumPy 高精度参考模型]
    Python --> PyO3[PyO3 薄绑定]
    PyO3 --> Rust[纯 Rust 数值核心]
    Rust --> CPU[CPU 后端]
    Rust --> GPU[未来 wgpu 后端]
    Ref --> Result[统一 SimulationResult]
    CPU --> Result
    GPU --> Result
```

## 学习方式

每个 Issue 都先讲物理和数学，再定义接口、写最小实现、运行测试并观察图形。阶段学习记录位于 `docs/learning/`，数学约定位于 `docs/conventions.md`。
