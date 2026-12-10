# 安装与多机使用

仓库：<https://github.com/Joknem/Radarlib>。仓库目录名为 `Radarlib`，Python 分发包、
导入名和命令行名均为 `radarforge`。项目采用 [MIT 许可证](../LICENSE)，
第三方数据保留原始署名。当前版本是开发候选，平台验收记录见
[发布状态](release-readiness.md)。

## 1. 安装 Git 和 uv

先安装 [Git](https://git-scm.com/downloads)，并确认 `git --version` 可用。
Python 解释器及依赖统一交给 uv 管理，无需复制旧电脑的 Python 或 `.venv`。

macOS 已有 Homebrew 时：

```bash
brew install uv
```

Linux 使用 uv 官方安装器：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell 使用 WinGet：

```powershell
winget install --id astral-sh.uv -e
```

安装后重新打开终端，确认 `uv --version` 可用。其他安装方式见
[uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)。

## 2. 克隆并运行本地工作台

三种系统使用相同的项目命令：

```bash
git clone https://github.com/Joknem/Radarlib.git
cd Radarlib
uv python install 3.11
uv sync --locked --extra ui --extra viz
uv run --locked --extra ui --extra viz radarforge --version
uv run --locked --extra ui --extra viz radarforge serve
```

浏览器打开 `http://127.0.0.1:8765`，在终端按 `Ctrl+C` 停止服务。
端口占用时可添加 `--port 8766`。命令在仓库根目录执行；运行配置和输出也相对于
当前工作目录解析。核心不依赖 Rust/CUDA，先用这一组命令即可完成仿真和回放。

`--locked` 校验并使用已有锁文件；不会为新电脑擅自升级依赖。`uv sync` 创建本机
环境，`uv run` 使用该环境执行命令，无需手动激活虚拟环境。见
[uv 项目工作流](https://docs.astral.sh/uv/guides/projects/)。

## 3. 首次 PD 仿真、保存和回放

```bash
uv run --locked --extra ui --extra viz radarforge validate examples/configs/pd.toml
uv run --locked --extra ui --extra viz radarforge run examples/configs/pd.toml --output artifacts/runs/first-pd
uv run --locked --extra ui --extra viz radarforge inspect artifacts/runs/first-pd
uv run --locked --extra ui --extra viz radarforge inspect artifacts/runs/first-pd/capture
uv run --locked --extra ui --extra viz radarforge serve
```

`first-pd/capture/` 保存实际复数距离像；`cpi_*` 子目录保存逐 CPI 的 RDM、门限和
点迹，`status.json` 保存运行摘要。输出路径首次使用应为空；再次运行换一个输出目录。
工作台默认扫描 `artifacts/runs/`，选择这次实验即可使用其记录回放并替换测角算法。
回放复用保存的观测值，不重新生成噪声。详细界面步骤见
[PD 工作台实跑](workbench-walkthrough.md)。

FMCW 将配置文件替换为 `examples/configs/fmcw.toml` 并使用新的输出目录。

## 4. 按机器能力选择依赖

| 用途 | 安装命令 | 额外条件 |
|---|---|---|
| 核心、命令行和算法 | `uv sync --locked` | CPU 即可 |
| 本地界面和科学图 | `uv sync --locked --extra ui --extra viz` | 普通首选 |
| Rust/Rayon 回波核 | `uv sync --locked --extra ui --extra viz --extra native` | Rust 1.87+ 与本机编译工具 |
| NVIDIA CUDA 矩阵 | `uv sync --locked --extra ui --extra viz --extra cuda` | 支持 CUDA 的 NVIDIA GPU、兼容驱动和 CUDA 12.x 运行环境 |
| NVIDIA 加 Rust 回退 | `uv sync --locked --extra ui --extra viz --extra cuda --extra native` | 同时满足上两项 |
| wgpu 混合回波核 | `uv sync --locked --extra ui --extra viz --extra gpu` | Metal/Vulkan/DX12 适配器 |

用到哪个 extra，就在后续 `uv run` 中保留对应的 `--extra`；更新时也使用同一组
`uv sync` 参数。不要直接在 macOS 使用 `--all-extras`，其中包含只面向 NVIDIA
环境的 `cupy-cuda12x`。

Rust 通过 [rustup](https://rustup.rs/) 安装；Windows 原生编译还需要相应的 MSVC
C++ 构建工具。`native` 从仓库中的 `crates/radarforge-py` 构建，不能把 macOS 的
原生扩展二进制复制到 Windows/Linux。

NVIDIA 服务器先确认 `nvidia-smi` 能看到显卡。当前 `cuda` extra 锁定
`cupy-cuda12x`，NVIDIA 驱动及系统 CUDA 环境由机器部署负责，uv 管理 Python 依赖。
依赖要求见 [CuPy 官方安装说明](https://docs.cupy.dev/en/stable/install.html)。
安装完成后执行：

```bash
uv run --locked --extra cuda --extra viz examples/68_cuda_matrix_benchmark.py --require-cuda
```

该命令要求实际使用 CUDA，报告保存到 `artifacts/cuda-backend/`。
安装 extra 只提供执行能力，仿真和处理配置仍负责选择后端。例如在已有配置中修改：

```toml
[simulation]
backend = "auto"
precision = "accurate"

[processor]
matrix_backend = "auto"
matrix_precision = "accurate"
```

这两段分别控制前端回波和后端矩阵，合并进原章节并保留其他参数，不要重复同名
TOML 章节。现有 `auto` 策略的范围和实际后端报告见 [后端文档](backends.md)；
NVIDIA 性能以服务器实际生成的报告为准。

## 5. 在自己的 Python 项目中调用

需要修改雷达库时，建议把两个仓库并列存放：

```text
workspace/
├── Radarlib/          # 雷达库源码
└── radar-experiment/  # 自己的分析、配置和实验
```

在父目录执行：

```bash
uv init --python 3.11 radar-experiment
cd radar-experiment
uv add --editable ../Radarlib
uv run python -c "import radarforge; print(radarforge.__file__)"
```

只引用发布源码、无需修改雷达库时，可在已有 uv 项目中使用 Git 依赖：

```bash
uv add "radarforge @ git+https://github.com/Joknem/Radarlib.git"
```

`uv.lock` 会记录解析到的 Git 提交；以后在实验项目中运行
`uv lock --upgrade-package radarforge` 和 `uv sync --locked` 才主动更新版本。
源码仓库与自己的实验项目分别保留锁文件。

以上外部引用先安装纯 Python 核心。需要原生扩展时，先在自己的项目中执行
`uv add --editable ../Radarlib/crates/radarforge-py`，再添加核心库；原生扩展和核心
版本须一致。只有克隆并在 Radarlib 根目录运行时，才自动使用仓库定义的 uv workspace。
项目尚未发布到 PyPI，当前安装入口使用这个 Git 地址或本地源码路径。

## 6. 两台电脑同步代码和实验数据

开发电脑把需要共享的源码提交并推送；另一台电脑在没有未提交源码修改时更新：

```bash
git pull --ff-only
uv sync --locked --extra ui --extra viz
uv run --locked --extra ui --extra viz radarforge serve
```

Git 同步源码、文档、配置、`.python-version` 和 `uv.lock`；`.venv/`、`target/`、
`artifacts/` 不进入 Git。已有仿真或实测实验需另外复制完整实验目录到新电脑的
`artifacts/runs/`，包括 JSON 清单及其引用的 NPY 文件；只拷贝一张图不能恢复 IQ。
跨电脑移动后，配置快照中的绝对路径需要在工作台中重新选择；从保存的 capture
读取观测继续处理即可。

需要复现同一次结果时，除 Git 提交外，还要保留采集记录、配置、噪声种子及实际
后端身份。切换 CPU/GPU 或数值库环境可能引入浮点差异，按幅相容差核对。

## 7. 服务器计算，本机浏览器查看

服务当前绑定服务器的 `127.0.0.1`。在服务器仓库运行 `radarforge serve` 后，
在自己的电脑另开终端建立 SSH 转发（替换用户名和地址）：

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@SERVER
```

然后本机浏览器打开 `http://127.0.0.1:8765`。计算和文件保存在服务器，浏览器
在自己的电脑显示；SSH 会话断开后重新连接即可。

## 8. 首次发布到这个 GitHub 仓库

将需要公开的源码、文档、配置、测试和上游数据许可证一起提交。
首次推送命令为：

```bash
git status --short
git remote -v
git add .
git diff --cached --stat
git commit -m "发布 RadarForge 软件雷达源码与安装文档"
git push -u origin main
```

本仓库的 `origin` 应指向 `https://github.com/Joknem/Radarlib.git`；如果尚未配置，
先执行 `git remote add origin https://github.com/Joknem/Radarlib.git`。查看暂存统计
后确认没有本地环境、实验产物或私有数据。推送使用本机配置的 GitHub 凭据或 SSH，
不把访问令牌放进源码或远程地址。

源码上 GitHub 后即可克隆使用；PyPI 包、预编译 wheel 和 GitHub Release 可以
后续独立发布。项目许可证、源数据出处和真实 CI 结果应随仓库提供。
