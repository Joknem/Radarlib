# v0.2 候选核心 API、配置版本与兼容规则

本文固定统一软件雷达的核心接入与运行契约，作为 v0.2 发布候选的兼容依据。当前包为 0.2.0rc6 开发候选；[发布验收表](release-readiness.md)记录交付状态。高级算法的参数与物理假设见各专题文档。

rc4 候选包含可选 `threshold_calibration` 和几何分量背景，rc1～rc3 冻结包不包含这两项接口。标定报告严格绑定安装版本；跨候选版本应重新运行标定。完整说明见[有限样本标定](component-calibration.md)。旧配置和未标定处理器行为保持不变。

## 1. 版本各自约束什么

升级 Python 包，不意味着已有观测、配置或状态必须全部换版本。

| 标识 | 当前写入 / 接受 | 约束范围 |
|---|---|---|
| 包版本 | `0.2.0rc6` 开发候选 | 安装包与发布说明；原生 extra 固定为同版本 |
| 配置 `config_version` | 写入 1；接受整数 1 或旧无版本配置 | TOML/JSON 的语法和解释规则 |
| 距离像 `stage/schema_version` | `complex_range_profile` / 1 | 复数观测、轴、相位、单位和有效性 |
| 距离像容器 `schema_version` | 写入 2；读取 1、2 | 文件布局、分块索引和完整性 |
| 前端观测容器 `schema_version` | 1 | 脉压前观测、参考、下游块前状态及独立评估附件 |
| 前端流式容器 `schema_version` | 1，format 为 `radarforge-frontend-stream` | 单块观测序列、JSONL 索引及完整性；不与单块格式混用 |
| 前端描述 `frontend_version` | 1 | 六个命名节点的阶段解释；内置续算另查节点版本 |
| 处理器描述 `pipeline_version` | 2 | 后端执行约定、步骤和配置身份 |
| 运行状态检查点 `schema_version` | 1、2 | v1 重演前缀；v2 直接恢复采集与 CPI 余量，见[恢复契约](direct-checkpoint.md) |
| 内置空间历史状态 `version` | 1、2；写 2 | v1 实虚列表、v2 二进制数组；独立于运行器 schema 和算法版本，见[编码兼容](checkpoint-cost.md) |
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
| `MemorySource` / `SimulationSource` / `StreamingSimulationSource` / `RecordedSource` / `NumpyRangeProfileSource` | `describe/open/read/close`；NPY 另有 `inspect()` | 提供同一距离像协议；NPY 适配源额外报告轴、IQ 幅度、通道相位和可用能力，不猜测设备格式 |
| `RadarProcessor.from_config(config=None)` | 返回处理器 | 装配后端，不读文件或生成场景 |
| `processor.with_step(name, stage)` | 返回新处理器 | 替换步骤，原配置与已有运行保持独立 |
| `processor.session(*, resource_plan=None)` | 返回独占状态会话 | 支持 `with` 或 `try/finally close()` |
| `processor.process(block, *, session=None)` | 返回 `ProcessingResult` | 消费一个 CPI；无 session 时本次调用独立准备、执行和释放 |
| `resolve_track_sequence(observations, *, times_s=None, ...)` | `(T,N,2) → IdentityResolutionResult` | 对固定目标数的整段二维量测做离线匀速多假设解析；使用未来帧，不是在线跟踪器 |
| `calibrate_component_threshold(...)` / `apply_component_calibration(processor, report)` | 独立评估报告 / 带约束处理器 | 报告绑定输入和处理身份；正常处理不读取真值；改变配置须重新标定或显式移除说明 |
| `calibrate_birth_ratio_threshold(...)` / `validate_birth_ratio_threshold(...)` | 新生质量门报告 / 独立验证统计 | 输入是一 CPI 一个 `background_ratio_db` 的一维独立样本；返回门限、事件率、Wilson 区间和单侧上界 |
| `finalize_birth_ratio_calibration(report, validation)` | 带验证摘要和 SHA256 的 JSON 报告 | 把两组独立统计合成可供 CLI、工作台和配置装配的完整报告 |
| `apply_birth_ratio_calibration(tracker, report)` | 空状态 MHT 副本 | 将报告的 `threshold_db` 写入 `birth_ratio_db`；已有路径或非 MHT 明确拒绝 |
| `RadarRun(source, processor=None, *, cpi_pulses, ...)` | `iter_results()` 逐 CPI；`run()` 返回 `RunResult` | 来源生命周期、CPI、状态、保存和运行控制 |
| `save_recording(path, blocks, *, block_pulses=None, metadata=None)` | 返回保存目录 | 保存观测和完整性记录，拒绝覆盖 |
| `save_numpy_range_profile(path, block, *, metadata=None)` | 返回导入目录 | 为外部设备适配器保存单块 `(M,P,R)` NPY 观测及摘要；长记录应使用 `save_recording` |
| `FrontendPipeline.with_step(name,stage)` / `session(radar,scene,...)` / `resume(capture,...)` | 前端替换、连续状态与观测续算 | 保持明确的距离处理边界 |
| `FrontendRecordingWriter` / `iter_frontend_records` | 逐块写入/读取前端观测；结束才提交完成标记 | 流式格式 `radarforge-frontend-stream`，schema 1；旧单块格式继续读取 |
| `FrontendRecordedSource` / `FrontendPipeline.resume_session(capture)` | 共同 Source 入口 / 连续续算会话 | 只在首块恢复状态，后续保留本次会话状态；详见[流式协议](frontend-stream.md) |

配置入口位于 `radarforge.config`：

- `load_config(path)` 只读取 TOML/JSON 原始结构，不导入插件。
- `normalize_config(config)` 检查顶层、章节和插件引用结构，复制并写入 `config_version=1`；不读观测或执行用户插件。
- `resolve_config_paths(config, base_dir=None)` 规范化后把路径锚定配置目录，不修改调用者对象。
- `build_run(config, *, base_dir=None, output=None, on_event=None)` 装配来源、处理器和运行器。外部 `module:symbol` 在此导入，属于可执行用户代码。
- 可选顶层 `threshold_calibration` 必须包含报告 `path` 与 `sha256`；路径固定后验证报告完整性和处理身份。标定失败预算针对报告声明的分布，不对未知实测背景自动生效。
- `validate_config(config, *, base_dir=None)` 执行装配和预检查，返回版本、来源、资源计划及待数据检查项；当来源是 `numpy_range_profile` 时，额外在 `source_preview` 返回只读 IQ 导入诊断和能力清单。不生成采集或创建输出。插件模块的顶层代码仍会在导入时执行，因此这不是不可信插件沙箱。

## 3. 数据与状态语义

`RangeProfileBlock.data` 始终为 `(M,P,R)`：通道、脉冲、距离格。M=1 仍保留通道轴；输入保留 complex64/complex128，默认计算使用 complex128。旧无阵列 `simulate()` 的二维结果字段继续兼容。物理轴使用米、秒、Hz、度；IQ 标定由元数据声明。

普通 RDM 为 `(M,D,R)`，默认 D=P。TDM 等显式前处理可能改变有效通道数和慢时间长度，须同步更新坐标和通道描述。缺载频可保留 Doppler Hz，速度缺失；缺阵列或通道标定时不填测角值。`None`、零值、漏检和空间估计不可用有不同含义。

Source 的 `read()` 返回数据块或 `EndOfStream`。传输块不决定 CPI 边界；`cpi_pulses` 必填且至少为 2。尾部不足一个 CPI 时丢弃并记录。普通 FFT 拒绝缺脉冲和不均匀时序；其他策略需显式插件。

正常链直接处理接收观测。真值、精确信噪声属于独立评估；`background_ratio_db` 不是真值 SNR，MUSIC 伪谱峰高不是接收功率。空间选区与关联语义见[空间处理链](spatial-pipeline.md)和[数据格式](data-format.md)。

`radarforge.webapp` 中的离线 `result_view/snapshot_view/compare_view` 查询只使用核心依赖；`create_app()` 才加载 FastAPI 等 UI 依赖。未安装 UI 时启动服务给出安装提示，不影响普通处理和离线诊断。HTTP/WebSocket 的行为在独立 UI 作业验证。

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
| `processor` | 对象；ProcessorConfig 字段，默认检测通道 0；`matrix_backend` 可为 `auto/reference/cpu/cuda`，`matrix_precision` 可为 `accurate/balanced` |
| `run` | 对象；至少有 cpi_pulses，可指定输出、检查点、恢复、暂停和内存预算 |
| `plugins` / `frontend` | 位置名 → 内置节点对象或 module:symbol |
| `geometry` / `tracking` | 对象；三维物理 / 可选平面跟踪配置；`kind` 可为 `planar`、`gnn` 或 `multi_hypothesis`，后者保留有限因果路径；MHT 可用 `birth_ratio_calibration={path,sha256}` 加载独立标定门限 |

未知字段、错误章节类型和引用结构明确报错。物理范围由对应模型继续校验；结构正确不等于物理可执行。切换为回放时，可保留原 radar/targets/noise 等章节作为背景，但它们不重新生成观测；实际采集语义来自记录，不能用仿真默认值覆盖设备的未知信息。

后端位置为 `calibration、clutter、motion、doppler、detector、candidates、snapshots、covariance、noise_reference、source_count、angle、association`。前端位置为 `waveform、propagation、noise、mixing、receiver、range`。内置对象通过 kind 选节点，外部节点通过显式导入字符串接入，不把任意代码字符串作为表达式执行。

`matrix_backend` 只选择协方差、空间谱、源数特征分解和距离/Doppler FFT 的数值实现；
它不改变来源协议，也不把真值附件送入处理链。`auto` 会优先尝试 CUDA/CuPy，缺少
设备时回到 NumPy；显式 `cuda` 失败即报错。结果中的 `compute_backend` 保存实际执行
路径，性能计时另由 `CudaComputeBackend.report()` 提供。前端传播叠加的 `simulation.backend`
仍可独立选择 Rust/Rayon 或 CUDA。

association 可选 `kind="spatial_components"`，输出同父单元的多个方向。`Detection` 增加可选分量字段，原检测统计量保持父单元语义；`max_detections` 限制父单元，输出点迹数可更多。旧单方向节点和状态身份不变，见[分量协议](spatial-components.md)。

rc5 增加 `candidates` 节点，输入只读 `CFARResult`、输出 `CandidateSelection`；默认沿用功率聚合、排序与预算。检测器可选 `AdaptiveEnergyDetector`，使用实际多通道 RDM 的参考协方差。`ProcessingResult.candidate_selection`、`CFARResult.metadata` 和保存字段 `detector_metadata` 为可选扩展，旧结果缺失时保持可读。新统计量仍保留原复数 RDM，单位、参考模型与配置见[检测与候选协议](detection-candidates.md)。更换节点后须重新标定依赖该处理器的概率报告。

`CFARDetector(method="trimmed", trim_fraction=q, pfa=None, threshold_scale=s)` 是可选的上尾裁剪均值检测器。它删除训练功率最高的 `floor(q*N)` 个样本后估计背景；由于没有解析 Pfa，配置必须给出独立标定的 `threshold_scale`。`CFARResult.background_model` 保存裁剪比例和删除数量，不能把 CA/OS 的 Pfa 报告复用于该节点，详见[上尾裁剪均值 CFAR](trimmed-cfar.md)。

候选节点可选 `grouping="local_maxima"` 和 `peak_radius=(Doppler 半径,距离半径)`，只在 `ProcessorConfig.group_detections=True` 时生效。半径是非负整数采样格数，边界截断、平台去重；既有 `connected` 模式的参数身份保持不变。新模式的半径参与配置保存与恢复校验，不能沿用另一聚合方式的标定报告。

`group_metric="received_power"` 可使用实际 RDM 的有效通道平均模方选峰。该模式依赖上下文中的复数 `rdm.data[M,D,R]` 和布尔 `valid_ranges[M,R]`，仅聚合使用；`metric` 排序仍支持 `power/background_ratio`。输入有效性和资源检查仍由统一运行链执行，检测掩码、门限与坐标不变。

完整插件提供 `describe/prepare/process/finish`，纯函数使用包装。恢复插件另声明 checkpoint 并实现 snapshot/restore。历史快拍可声明 cpi_observer，每 CPI 收集一次、按检测只读选择。启用资源预算时外部节点另声明工作区和持续状态。详细输入输出见[插件契约](plugins.md)。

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

## 观测背景加权分量

两种分量节点接受可选 `background=ComponentBackground(...)` 或等价配置字典。背景来自当前 RDM 的实际训练区，通道顺序与拟合向量相同；不复用其他快拍范围或平滑子阵的参考。无背景参数时维持旧节点身份和数值路径；启用时身份包含完整选区、收缩与筛选参数。

关联结果可选 `background_metadata` 保留参考与白化诊断。背景不可用使用 `background_unavailable`，保留未赋角父检测，不自动退回白背景。纯函数支持 `noise_covariance`，调用者须保证数据级别与通道语义匹配。该扩展不改变文件 schema，旧结果继续读取；分量比仍是诊断量，详见[加权分量文档](weighted-components.md)。

`ComponentBackground.forward_backward` 默认为 `False`，开启时要求实际所选通道已校准且几何中心对称。`reference` 始终记录实际使用矩阵，另以 `unstructured_reference` 保存平均前矩阵；`covariance_structure` 保存几何配对及假设。公共纯函数 `centrosymmetric_permutation`、`forward_backward_covariance` 返回只读结果。关闭时节点描述省略新参数，默认身份兼容；开启或修改实现后须重新标定门限。详见[几何背景协议](structured-background.md)。


## CPI 区间与缓存

`RadarRun` 可配置 `start_cpi=0`、`stop_cpi=None`、`checkpoint_directory=None` 和 `checkpoint_interval_cpis=16`。起止使用原记录的全局 CPI 编号；范围为左闭右开。运行器恢复最近状态并重演未覆盖前序，只发布请求范围；直接游标 `RecordedSource.seek(pulse)` 只移动观测位置。完整状态、完整性及成本契约见 [随机回放](replay-seek.md)。

标准记录来源新增 `replay_identity()`、`seek()`、`snapshot()`、`restore()`。后两者需要记录带可选脉冲索引。`Source.describe()` 用 `random_access/direct_checkpoint` 声明能力。没有稳定记录身份的来源可通过不设自动缓存进行前序重演。
