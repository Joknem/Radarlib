# 0.2.0rc6 候选构建与独立安装

当前候选版本为 rc6；本页给出构建、源码包重建与独立安装的复核命令。rc1～rc6 的已冻结产物保持原目录，不能被这些命令覆盖。实际完成的测试与安装以对应版本的实施记录和验收 JSON 为准；构建成功本身不代表安装通过。

本版本是本地开发候选；rc1 的固定验收产物保留在 `artifacts/releases/0.2.0rc1/`，后续开发不覆盖它。它将完整仿真、标准保存/回放、可替换前后端和工作台作为共同交付，现有物理与算法扩展按各自已验证范围使用。完整目标继续保留，见[愿景](vision.md)与[发布门槛](release-readiness.md)。

## 版本与构建输入

Python 核心和原生包均为 `0.2.0rc6`，对应 Cargo 的 `0.2.0-rc.6`。核心的 native extra 精确要求同版本，避免混用旧绑定。CLI 的 `uv run radarforge --version` 从安装元数据读取身份，原生模块从编译时 crate 版本导出 `__version__`。

`.python-version`、`uv.lock` 和 `Cargo.lock` 随源码包交付；构建后端固定为已验收的 setuptools 84.2.1 / maturin 1.15.0。核心源码包同时包含中文文档、示例配置、测试、界面静态资源和 Rust 工作区；wheel 只包含运行时 Python/界面文件及分发元数据。生成图片、实验记录、环境、缓存和编译目录不进入源码包。

```mermaid
flowchart LR
    S["候选源码＋锁文件"] --> C["核心 sdist / wheel"]
    S --> N["原生 sdist / 平台 wheel"]
    C --> A["内容、版本、依赖与 SHA256 核对"]
    N --> A
    A --> B["仓库外由两个 sdist 分别重建 wheel"]
    B --> I["uv 隔离安装：核心 / UI / 原生"]
    I --> R["实际仿真、保存、回放、插件与恢复验收"]
```

## 从当前源码构建

以下命令在仓库根目录执行，需要 uv 和 Rust 工具链。构建不要求 Git 工作区干净；交付身份由实际文件和分发包摘要记录。

```bash
uv sync --locked --extra viz --extra ui --extra native --extra gpu --group browser
uv build --package radarforge --out-dir artifacts/releases/0.2.0rc6
uv build --package radarforge-native --out-dir artifacts/releases/0.2.0rc6
uv run examples/32_release_check.py --packages-dir artifacts/releases/0.2.0rc6 --rebuild-sdists
uv run examples/26_minimal_install_check.py --packages-dir artifacts/releases/0.2.0rc6
uv run examples/12_install_check.py --packages-dir artifacts/releases/0.2.0rc6
```

`release-check.json` 保存源码文件与四个分发文件的 SHA256、版本/锁文件一致性、源码包覆盖、核心 wheel 负载逐字节比较和本地文档链接结果。它不是总体验收结论；构建日志、测试报告与独立安装报告必须一起保留。

安装完成后，可运行 `uv run examples/32_release_check.py --packages-dir artifacts/releases/0.2.0rc6 --rebuild-sdists --draw-install-matrix` 生成 `install-matrix.png`（需 viz）。图从实际安装记录读取状态并核对包摘要，缺失记录显示待验收；它不把本机结果外推为 Linux/Windows 已通过。该命令重新核验并更新报告，同时保留本次源码包重建证据。

重建结果放入 `rebuilt/`。再对重建包执行安装流程，证明交付的源码归档可以独立工作：

```bash
uv run examples/26_minimal_install_check.py --python 3.11 --packages-dir artifacts/releases/0.2.0rc6/rebuilt
uv run examples/12_install_check.py --python 3.11 --packages-dir artifacts/releases/0.2.0rc6/rebuilt
```

三种安装验收使用仓库外临时目录，结束后自动清理。纯核心/UI 不预装原生、GPU、Matplotlib、pytest 或 httpx；原生组合另行验证实际编译模块和外部插件。核心产品流程包括 PD/FMCW、单/多通道、300 MHz、同单元多方向及二维方向场景。真实浏览器和 GPU 回归由独立测试执行。

有限样本标定报告绑定实际安装版本与实现。旧 rc3/rc4 报告保留其原始身份，在 rc6 上会明确拒绝；不修改旧报告的版本或摘要来迁移概率说明。当前实际接收功率定位使用示例 41 及两组已完成的正式报告，安装验收分别加载与依赖匹配的一组：

```bash
uv run examples/26_minimal_install_check.py --packages-dir artifacts/releases/0.2.0rc6 \
  --calibration-dir artifacts/received-peak-candidates/ca3db340b617 \
  artifacts/releases/0.2.0rc6/received-peaks/statistics-numpy25/f1e74157eaab
```

锁文件为 Python 3.11 选择 NumPy 2.4.6 / SciPy 1.17.1，为 Python 3.12/3.13 选择 NumPy 2.5.4 / SciPy 1.18.1。标定绑定实际数值依赖，因此跨这两组环境必须分别生成报告。可在 `--calibration-dir` 后提供多个目录，安装程序在目标环境中精确选择唯一匹配组；缺失或重复匹配会报错，不放宽核心身份检查。各组报告应在对应的 uv 隔离环境运行相同实验生成，不能修改原报告字段迁移。上述两组是相同种子数值重演，不能合并统计样本。

例如，在临时项目环境中重演 Python 3.12 的正式实验，不改变当前开发环境；输出目录保持在 `artifacts/`，临时环境退出时删除：

```bash
(
  numeric_env="$(mktemp -d)"
  trap 'rm -rf "$numeric_env"' EXIT
  UV_PROJECT_ENVIRONMENT="$numeric_env" uv run --locked --python 3.12 --extra viz \
    examples/41_received_peak_candidates.py --calibration-trials 256 --trials 256 \
    --output artifacts/releases/0.2.0rc6/statistics-numpy25
)
uv run examples/26_minimal_install_check.py --packages-dir artifacts/releases/0.2.0rc6 \
  --calibration-dir artifacts/releases/0.2.0rc6/statistics/第一组目录 \
                    artifacts/releases/0.2.0rc6/statistics-numpy25/第二组目录
```

验收复制每组 PD/FMCW 的实际观测、八份报告和配置到仓库外临时目录，保持报告字节不变，使用安装包进行回放及身份检查。UI 环境另外通过 HTTP 加载两个自适应检测／背景比排序分支，并保留标定适用范围提示。安装记录保存实际实现、数值依赖和所用报告摘要。人工测试分数只用于单元契约，不替代该正式报告流程。重新安装后是否能载入报告与算法统计效果是两项不同验收；同一组种子在另一数值环境重演不增加独立统计样本，复杂背景的漏检和模型外失败继续保留。

## 在用户目录使用候选包

把核心 wheel 放入自己的 uv 项目，以该文件路径安装即可。工作台还需 UI extra，uv 会根据 wheel 元数据安装依赖：

```bash
uv init --python 3.11 radarforge-user
cd radarforge-user
uv add /候选目录/radarforge-0.2.0rc6-py3-none-any.whl --extra ui
uv run radarforge --version
uv run radarforge serve
```

UI 默认绑定 `127.0.0.1:8765`，Plotly 资源从本机安装包提供。配置文件可从源码包的 `examples/configs/` 复制到用户目录；保存路径以自己的配置/输出目录为准。可选原生包需安装与当前系统架构匹配的 wheel，普通 NumPy 核心流程不依赖 Rust 或 GPU。

升级前保留实际观测和配置快照。旧容器与旧配置兼容范围见 [API 契约](api-contract.md)；改变节点实现或参数后使用回放重新处理，检查点只按匹配的执行身份恢复。

## 尚待正式发布的条件

- Linux/Windows 实际 CI 及当前最终包的结果；本机 macOS 和多个 Python 版本不替代其他系统。
- 项目已采用 [MIT 许可证](../LICENSE)；分发包须保留根许可证和[第三方声明](../THIRD_PARTY_NOTICES.md)。
- 稳定版本的源码基线、发布记录与外部分发；当前未上传包索引。

设备接入待实际脉压后 IQ 文件和标定信息。复杂背景统计、更一般 MIMO、长时定位成本及大规模性能按完整计划继续推进；规则平面阵列二维相干源已可用空间平滑处理，但仍需更广的宽带与阵列失配组合验收。
