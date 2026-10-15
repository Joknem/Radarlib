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

一个功能按“公式与假设 → 最小接口 → 理论测试 → 直观实现 → 可视化 → 复盘文档”的顺序完成。没有通过理论测试和可视化检查，不进入优化、绑定或 GPU 阶段。

## 输出文件

教学图、性能结果和本地实验输出写入 `artifacts/`，该目录被 Git 忽略。长期有价值的生成脚本放在 `examples/`，临时脚本和临时测试完成后立即删除。
