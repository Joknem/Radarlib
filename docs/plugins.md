# 用户插件与运行契约

本文说明用户扩展需要遵守的数据、版本和运行契约；完整公共接口以 [API 契约](api-contract.md)为准。当前源码为 0.2.0rc6 开发候选，[发布验收表](release-readiness.md)记录交付状态。第 6 节给出外部候选插件和生命周期示例。

## 1. 版本各自约束什么

升级 Python 包，不意味着已有观测、配置或状态必须全部换版本。

| 标识 | 当前写入 / 接受 | 约束范围 |
|---|---|---|
| 包版本 | `0.2.0rc6` 开发候选 | 安装包与发布说明 |
| 配置 `config_version` | 写入 1；接受整数 1 或旧无版本配置 | TOML/JSON 的语法和解释规则 |
| 距离像 `stage/schema_version` | `complex_range_profile` / 1 | 复数观测、轴、相位、单位和有效性 |
| 距离像容器 `schema_version` | 写入 2；读取 1、2 | 文件布局、分块索引和完整性 |
| 前端观测容器 `schema_version` | 1 | 脉压前观测、参考、下游块前状态及独立评估附件 |
| 前端流式容器 `schema_version` | 1，format 为 `radarforge-frontend-stream` | 单块观测序列、JSONL 索引及完整性；不与单块格式混用 |
| 前端描述 `frontend_version` | 1 | 六个命名节点的阶段解释；内置续算另查节点版本 |
| 处理器描述 `pipeline_version` | 2 | 后端执行约定、步骤和配置身份 |
| 运行状态检查点 `schema_version` | 1、2 | v1 重演前缀；v2 直接恢复采集与 CPI 余量，见[恢复契约](direct-checkpoint.md) |
| 单 CPI `result.json` 的 `schema_version` | 1、2 | 一维结果仍写 1；包含二维角度谱写 2，显式标记轴顺序 |
| 运行摘要 `status.json` 的 `schema_version` | 写入 2；历史界面读取 1、2 | 运行状态、指标及结果索引 |

数字版本必须为整数，`true`、`1.0` 和字符串 `"1"` 都不是合法版本。未知版本在对应解释边界拒绝，不能靠相似字段猜测。CLI 原样展示 JSON 与能够处理该协议是两种能力。

节点 `describe().version` 是插件自己的实现版本字符串。改变结果语义、参数解释或状态结构时，插件作者须更新它；它与上面的整数 schema 分开。

```mermaid
flowchart TD
    I["配置 / 观测 / 检查点"] --> T{类型与版本}
    T --> C["旧无版本配置 → config_version=1"]
    T --> D["容器 v1/v2 → 相同距离像协议"]
    T --> S["检查点 → 核对执行身份、节点及输入摘要"]
    T --> E["未知版本 / 错误类型 → 报错"]
    C --> R["统一运行入口"]
    D --> R
    S --> R
    R --> O["保存实际协议版本、配置及产品"]
```

## 2. 核心 Python 入口

下列类型从 `radarforge` 导入。参数名、关键字调用方式、数据轴和职责是兼容契约；增加可选参数不能改变已有调用的语义。

| 入口 | 调用与返回 | 职责 |
|---|---|---|
| `PulsedLFMRadar` / `FMCWRadar` | 参数构造；`acquire(scene, **options)` 返回 `SimulationResult` | 前端运行至距离像，入口为 `result.range_profiles` |
| `radar.simulate(...)` / `Radar.pulsed_lfm(...)` / `Radar.fmcw(...)` | 保留旧入口和结果字段 | 兼容已有仿真脚本，共用 DSP |
| `RangeProfileBlock` | 构造校验；`slice_pulses(start,stop)`；`with_data(data, *, validity=None, operation=None)` | 实际观测与坐标一致，复制只读，不携带 Scene/真实目标数 |
| `MemorySource` / `SimulationSource` / `StreamingSimulationSource` / `RecordedSource` | `describe/open/read/close` | 提供同一距离像协议 |
| `RadarProcessor.from_config(config=None)` | 返回处理器 | 装配后端，不读文件或生成场景 |
| `processor.with_step(name, stage)` | 返回新处理器 | 替换步骤，原配置与已有运行保持独立 |
| `processor.session(*, resource_plan=None)` | 返回独占状态会话 | 支持 `with` 或 `try/finally close()` |
| `processor.process(block, *, session=None)` | 返回 `ProcessingResult` | 消费一个 CPI；无 session 时本次调用独立准备、执行和释放 |
| `RadarRun(source, processor=None, *, cpi_pulses, ...)` | `iter_results()` 逐 CPI；`run()` 返回 `RunResult` | 来源生命周期、CPI、状态、保存和运行控制 |
| `save_recording(path, blocks, *, block_pulses=None, metadata=None)` | 返回保存目录 | 保存观测和完整性记录，拒绝覆盖 |
| `FrontendPipeline.with_step(name,stage)` / `session(radar,scene,...)` / `resume(capture,...)` | 前端替换、连续状态与观测续算 | 保持明确的距离处理边界 |
| `FrontendRecordingWriter` / `iter_frontend_records` | 逐块写入/读取前端观测；结束才提交完成标记 | 流式格式 `radarforge-frontend-stream`，schema 1；旧单块格式继续读取 |
| `FrontendRecordedSource` / `FrontendPipeline.resume_session(capture)` | 共同 Source 入口 / 连续续算会话 | 只在首块恢复状态，后续保留本次会话状态；详见[流式协议](frontend-stream.md) |

配置入口位于 `radarforge.config`：

- `load_config(path)` 只读取 TOML/JSON 原始结构，不导入插件。
- `normalize_config(config)` 检查顶层、章节和插件引用结构，复制并写入 `config_version=1`；不读观测或执行用户插件。
- `resolve_config_paths(config, base_dir=None)` 规范化后把路径锚定配置目录，不修改调用者对象。
- `build_run(config, *, base_dir=None, output=None, on_event=None)` 装配来源、处理器和运行器。外部 `module:symbol` 在此导入，属于可执行用户代码。
- `validate_config(config, *, base_dir=None)` 执行装配和预检查，返回版本、来源、资源计划及待数据检查项；不生成采集或创建输出。插件模块的顶层代码仍会在导入时执行，因此这不是不可信插件沙箱。

## 3. 数据与状态语义

`RangeProfileBlock.data` 始终为 `(M,P,R)`：通道、脉冲、距离格。M=1 仍保留通道轴；输入保留 complex64/complex128，默认计算使用 complex128。旧无阵列 `simulate()` 的二维结果字段继续兼容。物理轴使用米、秒、Hz、度；IQ 标定由元数据声明。

普通 RDM 为 `(M,D,R)`，默认 D=P。TDM 等显式前处理可能改变有效通道数和慢时间长度，须同步更新坐标和通道描述。缺载频可保留 Doppler Hz，速度缺失；缺阵列或通道标定时不填测角值。`None`、零值、漏检和空间估计不可用有不同含义。

Source 的 `read()` 返回数据块或 `EndOfStream`。传输块不决定 CPI 边界；`cpi_pulses` 必填且至少为 2。尾部不足一个 CPI 时丢弃并记录。普通 FFT 拒绝缺脉冲和不均匀时序；其他策略需显式插件。

正常链直接处理接收观测。真值、精确信噪声属于独立评估；`background_ratio_db` 不是真值 SNR，MUSIC 伪谱峰高不是接收功率。空间选区与关联语义见[空间处理链](spatial-pipeline.md)和[数据格式](data-format.md)。

同一处理器可共享配置，各次运行独占状态。会话关闭后不能再次进入或处理；上下文正常/异常退出都会释放节点。一个 `finish` 失败仍会尝试释放其他节点并报告失败。恢复要求执行身份、插件参数/版本及全部有状态节点匹配；不支持恢复的节点会拒绝创建检查点。

以下示例可直接运行，展示公开会话的跨 CPI 状态用法：

```python
from radarforge import MTI, PointTarget, PulsedLFMRadar, RadarProcessor, Scene

radar = PulsedLFMRadar(10e9, 2e6, 8e-6, 32e-6, 32, 8e6, 160)
block = radar.acquire(Scene([PointTarget(300, radial_velocity_mps=4)])).range_profiles
processor = RadarProcessor().with_step("clutter", MTI(order=1))
with processor.session() as session:
    for start in (0, 16):
        result = processor.process(block.slice_pulses(start, start + 16), session=session)
        print(result.range_profiles.data.shape, result.rdm.data.shape)
```

MTI 首次启动可能缩短有效脉冲轴；持续状态让下一 CPI 使用上一 CPI 的末尾输入。不能跨独立任务复用这些状态。

## 4. 配置章节与插件扩展

| 顶层字段 | 形状与含义 |
|---|---|
| `config_version` | 整数 1；旧文件缺失时规范化为 1 |
| `source` | 对象；kind 为 simulation、recorded、`numpy_range_profile` 或 frontend_recorded，其余参数按来源构造器 |
| `radar` | 对象；仿真需要 mode=pd/fmcw 和对应体制参数 |
| `array` | 对象；ULA 的 n_elements/spacing_m |
| `targets` | 对象数组；径向参数或 geometry 模式的轨迹/刚体参数 |
| `noise` / `link_budget` | 对象；噪声模式和参数 / 雷达方程参数 |
| `simulation` | 对象；后端、精度、噪声种子、距离窗和分量/前端诊断保留等选项 |
| `processor` | 对象；ProcessorConfig 字段，默认检测通道 0 |
| `run` | 对象；至少有 cpi_pulses，可指定输出、检查点、恢复、暂停和内存预算 |
| `plugins` / `frontend` | 位置名 → 内置节点对象或 module:symbol |
| `geometry` / `tracking` | 对象；三维物理 / 可选平面跟踪配置；`tracking.kind` 可选择 `planar`、`gnn` 或 `multi_hypothesis`，后者声明有限路径预算；MHT 可用 `birth_ratio_calibration={path,sha256}` 加载独立标定门限 |

未知字段、错误章节类型和引用结构明确报错。物理范围由对应模型继续校验；结构正确不等于物理可执行。切换为回放时，可保留原 radar/targets/noise 等章节作为背景，但它们不重新生成观测；实际采集语义来自记录，不能用仿真默认值覆盖设备的未知信息。

后端位置为 `calibration、clutter、motion、doppler、detector、candidates、snapshots、covariance、noise_reference、source_count、angle、association`。前端位置为 `waveform、propagation、noise、mixing、receiver、range`。内置对象通过 kind 选节点，外部节点通过显式导入字符串接入，不把任意代码字符串作为表达式执行。

association 可选 `kind="spatial_components"`，输出同父单元的多个方向。`Detection` 增加可选分量字段，原检测统计量保持父单元语义；`max_detections` 限制父单元，输出点迹数可更多。旧单方向节点和状态身份不变，见[分量协议](spatial-components.md)。

完整插件提供 `describe/prepare/process/finish`，纯函数使用包装。恢复插件另声明 checkpoint 并实现 snapshot/restore。历史快拍可声明 cpi_observer，每 CPI 收集一次、按检测只读选择。启用资源预算时外部节点另声明工作区和持续状态。空间节点输入输出见[空间处理契约](spatial-pipeline.md)，前端见[前端契约](frontend-pipeline.md)。

### 4.1 可选的结果后处理钩子

有状态节点可以额外实现 `after_result(state, result, context)`。运行器只在
`RadarRun` 完成当前 CPI 的检测、测角和可选跟踪之后调用它；因此该钩子适合
建立“当前结果更新状态、下一 CPI 读取状态”的因果链，不适合修改当前 CPI
已经生成的距离像、检测或角度谱。钩子返回值会被忽略，更新必须写入节点的
独占 `state`。

这不是必需的 `Stage` 方法，旧插件不需要修改即可继续运行。实现该钩子的节点
应同时满足：

1. `describe()` 明确声明新增状态和恢复能力；
2. `snapshot/restore` 保存和恢复下一 CPI 所需的全部历史；
3. 只读取 `ProcessingResult` 及 `context` 中的公开信息，不读取 `Scene`、真值
   或其他节点的隐式可变状态；
4. 对没有可用先验、航迹刚启动或目标发生歧义的情况返回可审计的状态，而不是
   悄悄使用未来数据。

内置 `MotionAlignedHistorySelector.from_online()` 是参考实现：第一批 CPI 使用
当前 RDM 单元的 `(M, 1)` 启动快拍，跟踪器在 CPI 结束后写入历史，后续 CPI 才
使用 `(M, K)` 的运动对齐快拍。示例和因果检查点见
[`examples/49_online_motion_prior.py`](../examples/49_online_motion_prior.py) 与
[`在线运动先验`](motion-prior.md)。

### 4.2 交叉目标的离线身份解析

`radarforge.resolve_track_sequence` 是一个独立的回放工具，不属于 `Stage`，也
不会被 `RadarRun` 自动调用。输入 `observations[T,N,2]` 是已经完成检测和坐标转换的
二维位置，输出 `IdentityResolutionResult.assignments[T,N]`、
`positions[T,N,2]` 以及总加速度残差、最优/次优代价间隔和 `status`。它枚举每帧的
有限排列，并用整段未来数据寻找匀速路径；固定 `N≤4` 是为了限制组合数，漏检和
目标数变化必须由上游另行处理。

`status="ambiguous"` 表示最优和次优路径在 `tie_tolerance` 内，调用者必须把这
个结果保留为歧义，不能把第一条路径当成真实身份。这个工具适合标准记录的整段
回放、身份切换诊断和生成运动先验；在线处理仍应使用 `PlanarTracker` 或后续真正
的因果多假设节点。

## 5. 兼容与迁移规则

| 变化 | 处理规则 |
|---|---|
| 配置无版本 | 保持既有语义；保存解析快照时补 config_version=1 |
| 错误结构或未来配置版本 | 导入插件及计算前拒绝结构问题；CLI 报错，HTTP 返回 422 |
| 容器 v1→v2 | 旧读取器迭代后写入新目录；复数观测、轴和 dtype 保真，不重新生成噪声 |
| 插件实现或参数改变 | 可以重放输入；旧状态身份不符则拒绝恢复 |
| 结果新增可选诊断 | 按结果 schema 管理；旧结果缺可选字段按原记录显示 |
| 数值运算顺序变化 | 按幅相容差验收；不能借容差隐藏来源差异 |
| 原生/GPU 不可用 | 显式请求报错；允许回退的 auto 策略记录实际后端及原因 |

不要直接修改文件版本号或状态身份来绕过检查。格式确需变化时，增加迁移步骤与回归数据，更新版本及说明。标准输入重放是主要升级路径；状态检查点只承诺相同执行约定下继续。

流式仿真在节点声明能力时支持 v2 直接采集恢复，文件回放及旧 v1 保留前缀校验。`recover_checkpoint(checkpoint,destination,configuration=None,memory_budget_bytes=...)` 可从 v2 创建独立恢复分支；报告格式 `radarforge-recovery` schema 1，未提交分支通过 `recovery_guard` 拒绝运行，详见[恢复分支契约](recovery.md)。设备格式和标定待实测验证，通用协议通过不表示设备已经接入。

## 6. 回归证据

`tests/integration/test_public_contract.py` 覆盖无版本/v1 配置等价、快照版本、错误结构在导入前失败、HTTP 错误、会话状态与异常关闭、旧容器读取、检查点及各版本边界。原有来源、前端、空间和工作台测试继续覆盖完整行为。

修改本契约时，先添加表达预期行为的兼容/迁移用例。可选步骤不自动改变默认算法或既有数据解释；确需改变时提供新的执行版本、迁移说明和同观测对照。

## 二维方向扩展

`AngleMapResult` 保留 `power[E,A]` 与成对 `estimated_directions_deg[K,2]`。`DirectionAngleEstimator`、`DirectionCellResolver` 和声明 `spatial_dimensions=2` 的用户节点采用相同协方差/关联边界。Detection 新增可选俯仰与成对候选；旧 ULA 返回类型和字段保持兼容。二维结果使用 result schema 2，旧版本读取器应拒绝未知版本；当前工作台同时读取 1、2。距离像容器、配置和检查点版本不随之改变。详细接口见[二维测角](direction-maps.md)。

## 二维角度结果与迁移

包含 `AngleMapResult` 的 CPI 使用 `result.json` schema **2**。二维谱以 `dimensions=2`、`axis_order=["elevation","azimuth"]` 标记，保存 `azimuth_scan_deg[A]`、`elevation_scan_deg[E]`、`power[E,A]` 与 `estimated_directions_deg[K,2]`。`Detection.elevation_deg` 与 `direction_candidates_deg` 保持方向配对。只有一维谱的结果仍写 schema 1，当前读取器兼容两版；旧读取器会因未知 schema 2 拒绝，不会把二维矩阵误当一维谱。标准距离像无需迁移，可直接用二维处理器重放。详见[方向协议](direction-maps.md)。

二维节点声明 `spatial_dimensions=2`，运行器提供 `DirectionalArray`，不要求 +y ULA。纯函数可用 `FunctionStage(fn, input_kind="spatial_covariance", spatial_dimensions=2)` 包装测角，或用 `FunctionStage(fn, spatial_dimensions=2)` 包装关联；后者返回带 `candidate_elevations_deg` 的 `AngleAssociation`。运行器检查维度与配对不被静默改变。示例、半空间先验和适用范围见[二维测角](direction-maps.md)。


## 6. 外部候选插件：最小例子与完整生命周期

在独立用户包 `my_radar_plugin` 中定义：

```python
from radarforge import CandidateSelector


def select_candidates(cfar, context):
    """按背景比保留父候选；聚合位置继续使用功率峰值。"""
    return CandidateSelector(metric="background_ratio", group_metric="power").process(
        cfar, None, context
    )
```

在同一 uv 环境安装用户包，例如 `uv add --editable /用户项目/my-radar-plugin`。Python 中使用 `processor.with_step("candidates", select_candidates)`；完整 CLI/工作台配置可加入：

```toml
[plugins]
candidates = "my_radar_plugin:select_candidates"
```

函数入口为 `fn(value, context)`，自动包装为 `FunctionStage`。显式 `module:symbol` 也可指向节点实例或无参节点类；有参数的外部类可在模块中导出已配置实例。函数语义变化时用 `FunctionStage(fn, version="2")` 更新身份。

候选节点输入只读 `CFARResult`，`context["detection_power"]` 为实际 `(D,R)` 检测统计功率，输出 `CandidateSelection`。索引是 `(N,2)` 的 Doppler／距离格；核心校验唯一性、范围、原始掩码和预算。背景比不是目标 SNR，正常接口不提供 `Scene` 或真实目标数。参见[完整候选协议](detection-candidates.md)。

完整节点使用以下生命周期：

1. `describe()` 返回可序列化实现、版本、参数、状态能力和可选契约；候选契约为 `{"input":"cfar_result","output":"candidate_selection"}`。
2. `prepare(context)` 为当前独立会话分配并返回状态。
3. `process(value, state, context)` 处理数据；历史放进独占 state，不放进全局变量或共享节点对象。
4. `finish(state, context)` 释放资源。独立 `processor.process()` 自动管理会话；连续任务由 `RadarRun` 管理。

有状态节点声明 `stateful=True`。支持恢复时另声明 `checkpoint=True`，实现 `snapshot(state)` 与 `restore(saved)`，完整保留后续运行所需历史。启用预算时外部节点还需提供 `resource_requirements(context)`；函数对象也可附加这个方法。参数和单位见[资源契约](resources.md)。继承 `StatelessStage` 可复用无状态生命周期与 dataclass 参数序列化。

比较算法时先保存同一观测，再建立独立处理器分支。换检测、筛选、快拍或测角会改变完整候选分布，已有概率报告需重新标定，不能修改摘要或版本字段绕过约束。标准观测仍可回放。外部候选跨内存／回放、非法输出及独立会话恢复由 `tests/integration/test_candidate_pipeline.py` 验证。
