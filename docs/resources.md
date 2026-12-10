# 工作数据预算、长任务索引与成本测量

`RadarRun(memory_budget_bytes=...)` 在采集前规划来源、CPI、DSP、空间处理、保存与状态所需的工作数据。它只缩小传输块，不修改物理参数、CPI 长度、FFT 尺寸或算法。预算不足以容纳最小工作集时明确拒绝；未指定预算时不启用这个约束。

这是保守的工作集估算，版本为 `working-set-v1`。它不是操作系统 RSS 或 GPU 显存的硬限制；Python 解释器、共享库、调用者保留的结果、浏览器和并发查询需要另计。

## 预算作用在哪一层

```mermaid
flowchart LR
    C["配置：内存预算、固定 CPI、处理器"] --> P["采集前资源规划"]
    P --> B["选择来源块长 Q"]
    B --> S["来源：M × Q × R"]
    S --> A["组装 CPI：M × P × R"]
    A --> D["DSP、检测、快拍与角度谱"]
    D --> O["逐 CPI 保存，返回紧凑结果索引"]
    P --> E["最小工作集过大 → 拒绝"]
```

`M/P/R` 分别是通道数、CPI 脉冲数和距离格数。Q 是传输块长，可以与 P 不同。规划器按 `complex128` 计算主要工作区；保存仍保留输入 dtype。

设固定工作集为 F、来源每脉冲工作区为 U、预算为 B，可交付脉冲上限为 `floor((B-F)/U)`。可调来源取这个上限、请求块长和 CPI 长度的最小值。F 已包含完整 CPI 与下游结果；因此减少 Q 不能解决过大的 CPI 或二维扫描网格。

## 使用方式

在 TOML 中启用 128 MiB 的工作数据预算：

```toml
[source]
kind = "simulation"
streaming = true
block_pulses = 32

[run]
cpi_pulses = 32
memory_budget_bytes = 134217728
```

上述片段需与完整雷达、目标及处理器配置合并。`uv run radarforge validate 配置.toml` 返回 `resource_plan`；实际执行前重新规划并应用块长。Python 入口为：

```python
from radarforge import PointTarget, PulsedLFMRadar, RadarRun, Scene, StreamingSimulationSource

radar = PulsedLFMRadar(10e9, 1e6, 4e-6, 32e-6, 64, 4e6, 64)
source = StreamingSimulationSource(radar, Scene([PointTarget(300)]), block_pulses=16)
run = RadarRun(source, cpi_pulses=32, memory_budget_bytes=128 * 1024**2)
plan = run.resource_preflight()  # 只检查；实际运行时才应用来源块长。
print(plan["estimated_peak_working_bytes"], plan["source_chunk_pulses"])
summary = run.run()  # 默认不把全部 CPI 结果留在内存。
print(summary.cpi_count, summary.metrics)
```

## 报告字段

`resource_plan` 随运行摘要保存，可从工作台或 `inspect` 查看：

| 字段 | 含义 |
|---|---|
| `budget_bytes` | 用户显式给定的字节预算 |
| `estimated_peak_working_bytes` | 各工作区的保守合计，必须不超过预算 |
| `source_chunk_pulses` | 规划后的传输脉冲数 |
| `channels/range_bins/cpi_pulses` | 预计的最大数据尺寸 |
| `scan_angles` | 一维扫描点数，或二维网格的 `E × A` |
| `spatial_snapshot_columns` | 含跨 CPI 历史的快拍列数上界 |
| `terms_bytes` | 来源常驻/状态/工作区、CPI 组装、DSP、检测、空间谱、序列化、插件和跟踪等分项 |
| `plugin_declarations` | 外部节点明确声明的持续状态和工作区 |

启用检查点时额外预留数组复制、编码与 JSON 序列化空间。空间历史、参考背景矩阵、OS 训练窗和同单元多方向点迹也增加费用。多个点迹可能重复保存同一角度谱，不能只按一个父检测估算。

分量节点的 `ComponentBackground` 另计完整孔径的训练矩阵、Cholesky/白化工作区、可选逐格筛选和每条点迹的参考诊断。该费用与上游测角参考分开：上游可能使用历史或平滑子阵，不能拿其较小矩阵预算替代当前 RDM 的完整孔径。扩大训练距离数、Doppler 邻域或输出分量数都会增加预算。

rc5 的 `CandidateSelector` 另计 `(D,R)` 分数、聚合与排序工作区，以及父记录诊断。`AdaptiveEnergyDetector` 计入完整复数 RDM 副本、批量 `(D,M,K)` 参考样本、`(D,M,M)` 矩阵与特征分解工作区和 `(D,R)` 输出。只缓存最近一组参考集合，不让矩阵缓存随距离格数倍增。这仍是内置算法的保守工作集估算，不代替进程 RSS 或外部插件的资源声明。

选峰启用 `group_metric="received_power"` 时，额外预留 `96×D×R+8×R` 字节，覆盖逐通道复数选取、float64 实虚部转换、模方／累加平面及有效通道计数。它不创建完整 `(M,D,R)` 模方副本；这个额外预算不等于新的源数据常驻费用，也不改变 CPI 大小或检测器门限。

rc5 后续源码将默认连通域选峰改为一次标签扫描和仅检测格排序，避免区域数增加时反复扫描整幅 RDM。工作区仍随一个 `(D,R)` 平面及检测格数增长，保持现有保守预算。长物理时长与 300 MHz 四通道场景的实测方法、数据率和 RSS 边界见[长采集验收](long-capture.md)。

进一步的 [CFAR 矩形分解](cfar-performance.md)单列 `cfar_window_extension`：在常规检测平面之外，补计一维全卷积的边缘扩展和窗口核。大训练窗会增加最小固定工作集，不能靠缩小传输块规避；预算失败在打开来源前返回。

## 来源与插件契约

| 来源 | 预算行为 |
|---|---|
| `MemorySource` | 已在内存的全部块计入常驻费用；缩小交付块不会释放调用者原数据 |
| `SimulationSource` | 有限采集按完整生成费用规划；预算不足时需显式改用 streaming |
| `StreamingSimulationSource` | 根据完整前端模型估算每脉冲工作区，再调整 capacity |
| `RecordedSource` | v2 使用分块索引/布局上界；v1 的内嵌清单费用仍需纳入 |
| `FrontendRecordedSource` | 已保存原始块的读取费用独立于下游交付粒度；过大的原始保存块不能靠切小交付块规避 |

外部来源提供 `resource_requirements({"cpi_pulses": P})`，返回 `channels`、`range_bins`、`chunk_pulses`、`dtype_bytes`、`resident_bytes`、`fixed_bytes`、`per_pulse_bytes`、`adjustable` 和 `adapter`。未知前端不能靠执行一次采集来猜内存，需要来源显式声明。

外部处理节点提供 `resource_requirements(context)`：

```python
def resource_requirements(context):
    """按本算法的实际临时量估算，不把输出 shape 当成全部内存。"""
    size = context["channels"] * context["cpi_pulses"] * context["range_bins"]
    return {
        "working_bytes": size * 16,
        "persistent_bytes": 0,
        "preserves_shape": True,
    }
```

上下文另含 `scan_angles`、`max_detections`。返回值为非负整数字节；改变输入 shape 的自定义节点需要专门规划器，不能声明保持形状后实际扩张。运行时核对来源和节点的实际尺寸；此检查发生在插件返回后，不是任意 Python 插件的内存沙箱。

## 长任务与计时

`iter_results()` 每次交付一个 CPI；调用者使用 `list(...)` 会主动持有全部结果。`run()` 逐 CPI 处理并返回 `RunResult`。保存结果时 `ResultPaths` 仅存 `root/start/count/step`，按需计算路径；索引本身不随 CPI 数量累计路径字符串。

运行摘要记录来源读取、处理（含可选跟踪）、保存、检查点及总墙钟时间。恢复检查点还可能扫描索引；崩溃分支要复制已确认前缀，成本随数据量增长。直接恢复、重演前缀和复制恢复具有不同成本，见[直接恢复](direct-checkpoint.md)及[崩溃恢复](recovery.md)。标准记录已支持按脉冲读取及按 CPI 范围状态重演，详见[随机回放](replay-seek.md)；长时定位成本和现场实时吞吐仍需专门验收。

永久实验：

```bash
uv run --extra viz examples/19_resource_budget.py
```

该实验用独立进程扫描 PD/FMCW 的任务长度与预算，记录进程 RSS、每 CPI 指标、保存和恢复成本；另含 300 MHz 配置。输出写入 `artifacts/resource-budget/`。图中应观察：任务长度增加时工作集是否稳定、块长变化后观测摘要是否相同、保存是否成为耗时主体。预算是预测值，RSS 是进程实测，GPU 显存需独立仪表；三个量不能互相替代。

标准记录的规模扫描另见[记录与定位成本](record-scale.md)及 `examples/42_record_scale.py`。它单独测量完整记录处理、缓存建立、前缀校验及状态定位，核对 MTI、空间历史和航迹的连续性。重复运行范围与物理时长显式保存，不能将小记录的单次加速比当作长时吞吐结论。

理论和行为依据为 `tests/integration/test_resources.py`、状态恢复测试及二维空间网格预算测试。异常时先检查来源是否有限采集、CPI 与扫描网格大小、插件持续状态和调用者是否保留所有结果，再核对估算与独立进程实测。


## 标准记录随机定位的资源

可选 `pulse_index.npy` 为 `(保存块数,3)` 的 int64 表。规划器将 `24×块数+256` 字节计入元数据预算，保守计入全部映射页。自动状态缓存与显式检查点一样需要序列化工作区；原状态的大块余量不会因恢复时缩小读取块而消失。

定位避免重做已恢复前缀的 DSP，但仍校验前缀文件；`restore_direct_s` 包含这部分 I/O。状态缓存文件数量随运行长度和间隔增加，当前不自动淘汰；没有正在使用缓存的任务时，可删除整个缓存目录，下一次定位会从头重演。缓存目录扫描和索引校验成本均需计入长任务测量。
