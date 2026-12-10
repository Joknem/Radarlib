# 崩溃记录的恢复分支

`recover_checkpoint()` 从运行检查点创建独立的可续算分支。它校验并复制检查点确认过的观测前缀，保留原目录中的全部文件，包括完整的额外块、断裂索引和半写 NPY。复制完成后，用原来的采集状态、随机种子、CPI 余量与后端状态继续运行。

本功能支持运行检查点 schema 2，适用于声明直接恢复能力的流式仿真。标准文件回放的 schema 1 恢复继续采用原有前缀校验。它不实现任意时间跳转，也不把损坏的已确认观测重新仿真成“原始数据”。

## 1. 为什么采集位置和处理位置不同

每 CPI 32 脉冲、每传输块 7 脉冲时，处理完 2 个 CPI 后，前端已生成 70 脉冲：

```text
已处理 K×P = 64
缓存余量 Q = 6，绝对脉冲索引为 64～69
检查点采集位置 G = 70 = K×P + Q
```

假设随后又写了 7 脉冲，程序在下一个 CPI 提交前退出。磁盘可能到达 77 脉冲，检查点仍在 70；各保存边界还可能停在不同位置。把所有索引直接截断会删除原实验字节，直接从 77 继续又缺少对应的节点状态。

恢复分支只复制每个记录器快照确认的索引前缀与文件。从检查点读取的 6 个缓存脉冲先参与后端组装，再从绝对索引 70 继续采集。分支中的后续噪声由原种子与绝对索引生成；原目录里未确认的观测仍保留供检查。

```mermaid
flowchart TB
    O["原记录：确认前缀 + 额外块 / 半写后缀"] --> V["校验检查点及确认前缀摘要"]
    K["检查点：已处理 64 / 已采集 70 / 余量 6"] --> V
    V --> C["新分支：copying，逐文件复制与校验"]
    C -->|中断后用同一目录重试| C
    C --> R["原子提交恢复标记：ready"]
    R --> N["恢复缓存和节点，从索引 70 继续"]
    N --> F["采集 EOF 后提交记录完成标记"]
    F --> P["标准回放与共用后端"]
    V -->|确认前缀损坏| E["报错，原文件保持原样"]
```

`ready` 表示恢复分支已经准备好，不表示整次采集完成。续算期间记录仍带 `INCOMPLETE`，正常到达 EOF 后才可作为完整记录回放。

## 2. 命令行与工作台

先找到原运行的 `config_snapshot.json` 和检查点。配置快照包含自动确定的实际保存路径，比最初未解析的配置更适合作为恢复依据。

```bash
uv run radarforge recover artifacts/original/state.json \
  --config artifacts/original/run/config_snapshot.json \
  --output artifacts/recovered
uv run radarforge run artifacts/recovered/resume.json
uv run radarforge inspect artifacts/recovered/range
```

上述路径为示意；`range/` 仅在原采集启用了距离像记录时存在。恢复命令同时支持原有 noise、mixing、receiver 三处前端记录。未提供 `--config` 时只生成分支检查点与报告，API 调用者需自行使用相同物理配置并把记录路径指向新分支。

工作台操作：

1. 加载原 `config_snapshot.json`，结束当前活跃运行。
2. 展开“从采集检查点恢复”，填写检查点路径；留空时使用配置中的检查点字段。
3. 点击“生成恢复分支”。默认新建目录；复制中断后的重试填写提示中的同一目录。
4. 成功后配置框显示 `resume.json` 的内容，包含分支记录路径与 `resume_from`。点击“开始运行”继续采集。
5. 结束后使用本次记录回放，与完整参考或相同观测的其他处理配置比较。

传输块大小可以变化；物理模型、后端步骤、CPI 长度和节点版本仍须匹配。浏览器将 JSON 的 `10000000000.0` 写成 `10000000000` 时，两者按相同实数参数解释；数组 dtype、协议版本类型和实际参数变化仍受检查。

续算运行的 CPI 编号保留绝对进度，结果目录只包含这次新完成的 CPI。原来已经完成的 CPI 产品保留在原运行目录；新分支的完整观测在 EOF 后可以从头重新处理，生成一套完整的新结果。

## 3. Python API 与重试语义

```python
from radarforge import recover_checkpoint
from radarforge.config import build_run, load_config, resolve_config_paths

config = resolve_config_paths(load_config("artifacts/original/run/config_snapshot.json"))
report = recover_checkpoint(
    "artifacts/original/state.json",
    "artifacts/recovered",
    configuration=config,
    memory_budget_bytes=64 * 1024**2,
)
summary = build_run(load_config(report["configuration"])).run()
```

配置若含相对路径，向 `resolve_config_paths()` 传入配置文件的父目录；运行快照本身已保存解析路径。恢复只处理显式 JSON/数组编码，不执行用户波形或插件；后续 `build_run` 按普通插件配置加载用户实现。

| 情况 | 行为 |
|---|---|
| 完整额外块、断裂索引、孤立半写 NPY | 原样保留；分支复制确认前缀 |
| 检查点、确认索引或确认数组摘要不符 | 报错，不通过重新生成掩盖损坏 |
| 复制中再次中断 | 同一检查点、配置、目标目录可重试；已校验副本复用 |
| 最终标记尚为 `copying` | 运行器拒绝用该分支检查点开始续写 |
| 分支已经 `ready`，甚至已经续算 | 再次恢复返回原报告，不重新复制、不回滚记录 |
| 同一分支同时执行两次恢复 | 进程级非阻塞锁拒绝第二个操作；进程退出后锁释放 |
| 目标与原检查点/记录路径重叠，或属于其他任务 | 拒绝，要求独立恢复目录 |

原子 JSON 提交与逐文件校验用于进程中断恢复。若掉电或存储故障损坏了检查点确认的数据，需从其他完好副本恢复；本功能不提供硬件持久化保证。原采集进程应已停止，恢复锁只协调同一恢复目录的操作，不管理外部采集器。

## 4. 文件、单位与成本

分支根目录包括 `checkpoint.json`、可选 `resume.json`、`recovery.json` 和相应记录目录。续算配置把新检查点写到 `continued.json`，避免覆盖用于创建分支的初始状态。`recovery.json` 的格式为 `radarforge-recovery`、schema 1。

报告保存已处理/采集脉冲数、每处确认块数、索引前缀字节数、保留的索引后缀字节数、校验文件数、复制字节数及耗时。`copied_bytes_this_attempt` 和 `elapsed_s` 描述最终成功提交的那次恢复尝试；返回已有 ready 报告时，这些历史指标不变。后缀字节数仅统计索引，不代表半写数组或全部额外观测的大小。

数组逐文件按 1 MiB 缓冲复制，元数据解码检查工作区预算；预算是工程估算，不是 OS RSS 硬上限。恢复复制和摘要核对的 I/O 成本随确认前缀长度增长，并需要副本磁盘空间；它省去物理前缀重演，不是常数时间定位。

分支保留实际观测、参考波形和正常处理节点状态；纯信号/纯噪声等独立评估附件留在原实验。删除评估附件不会改变正常处理结果。后续 `restore_direct_s` 统计运行器的状态恢复，与此前创建分支的 `elapsed_s` 分开记录。

## 5. 实验、图形与验收

```bash
uv run --extra viz python examples/29_recovery_branch.py
uv run pytest tests/integration/test_recovery.py
RADARFORGE_BROWSER_TEST=1 uv run pytest tests/browser
```

示例保存实际崩溃记录、分支、配置、报告及 `recovery.png`，位于 `artifacts/recovery/<实验编号>/`。两体制均为 10 GHz、四通道、96 脉冲、远离速度 20 m/s、方位 20°、固定输入参考 SNR 15 dB，使用连续三抽头 FIR 与二倍抽取。PD 每 CPI 的距离像为 `(4,32,111)`，FMCW 为 `(4,32,15)`；SNR 是注入级设定，不是该图的输出 SNR。

| 图形 | 观察与理论预期 | 异常时先检查 |
|---|---|---|
| 左列距离格相位 | 蓝点与完整参考重合；橙区为 6 个缓存脉冲。PD 远离相位递减，FMCW 混频约定对应递增 | 绝对时间、相位约定、FIR 记忆、种子与 SNR 全局参考 |
| 中列复数 RDM 差值 | 恢复结果及分支文件回放，与完整参考逐 CPI 最大差值为零 | 缓存余量、块边界、有效掩码、处理参数 |
| 右列原记录后缀 | 四个保存边界均保留未确认索引，原文件修改数为零 | 是否误用原路径、是否删除或截断原文件 |

测试覆盖 PD/FMCW、不同提交位置、确认前缀损坏、复制/提交中断重试、进程锁、真实 `os._exit`、旧 v2 数字身份、CLI/HTTP/浏览器入口，以及新分支完成后的标准回放。协议测试与物理连续性对照共同验收；随机定位、长时现场吞吐及设备接入继续独立推进。
