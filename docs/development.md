# RadarForge 开发规则

## Python 环境

```bash
uv python pin 3.11
uv sync --all-groups --extra viz
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

禁止直接使用系统 Python 安装项目依赖。新增依赖通过 `uv add` 或编辑 `pyproject.toml` 后运行 `uv lock`。

## Rust 检查

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

Rust core 的公开函数必须有中文 `///` 文档，测试必须能脱离 Python 运行。

## 开发顺序

按“需求与物理假设 → 输入输出协议 → 实现 → 理论/集成验证 → 工程文档”推进。信号算法和物理模型在重要节点提供诊断可视化，正确性验收后再进入性能优化。当前已形成统一入口、回放、运行器和界面，后续工作优先完成实施记录中的跨平台与真实场景验收。真实文件尚不可得，设备格式适配后续补充，通用核心继续开发。产品目标见 [软件雷达愿景](vision.md)。

## 个人学习与产品要求

项目拥有者希望在开发中理解和巩固雷达原理，因此继续提供中文解释、关键节点图形和必要的代码复盘，已有记录保留在 `docs/learning/`。教学、预测题、阶段小测和个人学习进度不属于软件产品能力或发布验收条件。中文代码注释、接口文档、自动化测试与工程诊断仍按开发要求维护。

## 输出文件

教学图、性能结果和本地实验输出写入 `artifacts/`，该目录被 Git 忽略。长期有价值的生成脚本放在 `examples/`，临时脚本和临时测试完成后立即删除。


## 可选作业与构建

```bash
uv sync --locked --all-extras --all-groups
RADARFORGE_TEST_GPU=1 uv run pytest
uv build --package radarforge --out-dir artifacts/packages
uv build --package radarforge-native --out-dir artifacts/packages
```

浏览器端 E2E 测试在独立 CI 作业设置 `RADARFORGE_BROWSER_TEST=1`，普通核心测试跳过该项。GPU 专项必须实际安装依赖并有设备；普通 CI 不假装运行 GPU。性能图复现命令见 backends.md。打包文件和输出一并写入被忽略的 artifacts。
