# 标准距离像、结果与状态的保存格式

本文按 `data.py`、`io.py` 和 `runtime.py` 的实际读写实现说明格式。运行与插件契约见 [API 契约](api-contract.md)，任意 CPI 定位见 [随机回放](replay-seek.md)。Python 包版本、配置版本、数据 schema 和检查点版本各自独立。

## 统一距离像协议

`RangeProfileBlock` 的 `schema_version=1`，`stage="complex_range_profile"`。它承载已完成距离处理的实际观测，仿真、标准文件和未来设备适配使用相同对象。

| 字段 | 尺寸与含义 |
|---|---|
| `data` | `(M,P,R)`，非空 `complex64/complex128`；保留输入 dtype，单通道仍保留 M 轴 |
| `range_axis_m` | `(R,)`，米，有限且严格递增；来自实际距离标定 |
| `pulse_times_s` | `(P,)`，相对共同时间原点的秒，有限且严格递增；普通 FFT 另检查等间隔 |
| `validity` | `(M,P,R)` 布尔；有效样本必须有限，缺失不能伪装成零回波 |
| `channels` | M 个 `ChannelDescriptor`，唯一 ID、类型、可选三维米制坐标、标定状态 |
| `phase_convention` | `receive`、`conjugated` 或 `unknown`；影响速度和阵列导向符号 |
| `pulse_coherent/channel_coherent` | 显式声明脉冲间、通道间相干性 |
| `acquisition` | JSON 元数据，必须含 `range_method`，取 `matched_filter/range_fft/external`；可含实际 `fc_hz`、带宽等 |
| `calibration` | JSON 元数据，必须含 `iq_unit`；未知物理标定可使用 `adc_counts` |
| `time_reference` | `origin_s` 与 `clock`，默认相对时钟；跨块保持一致 |
| `provenance` | 来源、处理历史、可选前端逐脉冲摘要；切块时同步切摘要 |

数组拥有独立只读存储，元数据递归冻结。普通算法只看到观测与采集事实；目标真值、精确信号/噪声分量放在独立评估附件中。缺载频可输出 Doppler Hz，缺阵列几何或相干性会限制测角能力。参考 [数学约定](conventions.md)。

300 MHz 带宽描述分辨尺度，不能推断数组长度、距离采样间距、PRI 或载频。实际文件由适配器明确提供坐标和通道含义。已完成距离处理的数据不再进入脉压或 Range FFT。

## 标准距离像容器

当前写 v2，读 v1/v2。目录必须是新建路径，写入过程中存在 `INCOMPLETE`；全部数据和清单提交后才删除该标记。

```text
capture/
  manifest.json
  blocks.jsonl
  pulse_index.npy                    # 新记录的可选定位表
  00000000_metadata.json
  00000000_data.npy
  00000000_range_axis_m.npy
  00000000_pulse_times_s.npy
  00000000_validity.npy
  00000001_...                       # 下一保存块
```

`manifest.json` 的核心结构：

```json
{
  "format": "radarforge-recording",
  "schema_version": 2,
  "complete": true,
  "block_count": 1,
  "index": {"file": "blocks.jsonl", "sha256": "实际文件摘要"},
  "pulse_index": {"format": "pulse-offsets-v1", "file": "pulse_index.npy", "sha256": "实际文件摘要"},
  "layout": {"max_shape": [4, 32, 128], "max_itemsize": 16, "pulses": 32, "max_metadata_bytes": 1024},
  "metadata": {}
}
```

上例描述结构，数值必须由写入器按实际文件计算。每行 `blocks.jsonl` 对应一个保存块，包含：

- `metadata`：元数据 JSON 的文件名和 SHA256，内容对应协议的非数组字段。
- `arrays`：`data/range_axis_m/pulse_times_s/validity` 四个 NPY 文件的名称和 SHA256。
- 新写入的 `pulse_start/pulse_count`：该块在整个记录中的脉冲起点和数量。旧行可以缺失，读取器保留兼容。

所有 NPY 以 `allow_pickle=False` 读取。读取器先校验文件摘要、路径、数组头部与声明布局，再按需映射保存块；返回的距离像复制当前交付部分并设为只读。文件读取不重新生成噪声。`block_pulses` 只影响交付粒度，不改变已保存样本或 CPI 网格。

## 可选脉冲定位表

`pulse_index.npy` 是 little-endian `int64` 的 `(B,3)` 表，B 为保存块数。三列依次为：绝对脉冲起点、块脉冲数量、该块 JSON 行在 `blocks.jsonl` 中的字节偏移。结束记录时顺序构建；旧检查点续写的早期行缺计数时，从 NPY 头部读取数量。

打开记录校验定位表摘要、dtype、shape、连续脉冲区间和总数。定位时二分查找起点，核对 JSON 行的偏移、脉冲数和实际 NPY 尺寸。定位表约占 `24×B` 字节及 NPY 头；它仍需要打开时的顺序校验，JSONL 摘要也需读取索引文件。

v1 把块条目内嵌在 `manifest.blocks`，没有 JSONL 定位能力；早期 v2 可以没有定位表。两者均可顺序读取和通过扫描前缀定位。新增定位表作为 v2 的可选字段，保留旧记录读取能力。

## 完整性与恢复范围

完成标记、清单版本、SHA256、数组 shape/dtype、坐标和有效性分别校验。标记 `complete=true` 但仍有 `INCOMPLETE` 的目录也拒绝回放。摘要用于发现文件损坏，不是数字签名。

普通读取按实际访问的块验证文件，不声称已检查未读取的后缀。数据游标 `seek()` 不验证未消费 IQ 前缀。状态恢复则必须验证已消费块的元数据和数组字节，包含部分消费块的完整文件；只有这样才能继续使用这些观测生成的旧滤波/跟踪状态。该校验有前缀 I/O 成本。

未完成采集不能直接作为完整记录。支持的仿真检查点可匹配尾部续写；额外后缀通过 [恢复分支](recovery.md) 复制已确认前缀，不覆盖原实验。完整记录的回放游标用 `resume_from` 或范围处理恢复，不走采集分支复制流程。

## 处理结果与运行目录

```text
run/
  config_snapshot.json              # CLI/工作台解析后的配置，供复现
  run.json                          # 来源、处理器、插件、CPI、预算和请求范围
  status.json                       # 最终状态、指标和紧凑结果索引
  cpi_000005/
    input/                          # 原始接入距离像，换算法应从这里开始
    processed_input/                # 本次校准、MTI 等之后的诊断距离像
    rdm.npy                         # (channel,doppler_bin,range_bin)，复数
    range_axis_m.npy
    doppler_axis_hz.npy
    velocity_axis_mps.npy            # 有载频与合法约定时才存在
    detection_power.npy             # (doppler_bin,range_bin)
    detections.npy                  # 同形原始检测布尔掩码
    threshold_power.npy             # 同形门限；不可检测区可为 NaN
    background_power.npy            # 背景估计存在时保存
    result.json                     # 点迹、角度结果、质量标记、历史及可选航迹
```

`input/processed_input` 都采用标准距离像容器。范围回放保留全局 CPI 编号，未输出的前序不创建空结果目录。`status.json` 当前 schema 为 2，历史工作台接受 1/2；`result_paths` 用根目录、起点和数量表示连续结果区间。

单 CPI `result.json` 一维结果写 schema 1，出现二维角度谱写 schema 2。二维谱明确 `axis_order=["elevation","azimuth"]`，方向候选按 `(方位,俯仰)` 成对保存。一维算法的纯角度解可没有扫描功率。MUSIC 是伪谱，点迹背景比和拟合分量比不是仿真真值 SNR。

结果数组目前没有与采集容器相同的逐文件 SHA256 清单；`result.json` 最后提交，用于识别完成的 CPI。不能把采集文件的完整性承诺扩展为所有派生结果都已具备相同校验。

## 检查点与其他容器

运行检查点 schema 1 保存后端/跟踪状态和输入前缀摘要，恢复要重读前缀。schema 2 保存来源状态、CPI 余量、观测摘要链和检查点整体摘要；显式数组编码保留 dtype/shape/字节，禁止 pickle。实际检查点应由运行器生成，不手工拼写。

新标准记录的来源状态格式为 `radarforge-recorded-cursor`、schema 1，含完成清单摘要与 `next_pulse`。运行器还保存未消费余量，满足 `已读取脉冲=完成 CPI×CPI 长度+余量`。单独恢复来源游标不等于恢复完整处理任务，详见 [直接恢复](direct-checkpoint.md)。

脉压前噪声、混频和接收边界的有限观测使用独立前端容器，见 [前端记录](frontend-recording.md)；流式前端容器使用 `radarforge-frontend-stream`、schema 1，见 [前端流](frontend-stream.md)。它们从所存边界之后继续执行前端，不能直接冒充 `RangeProfileBlock`。

当前没有猜测设备私有文件格式，也没有设备专用迁移命令。设备适配应先转换出完整距离像协议，再复用标准写入器和处理器；旧 v1/v2 兼容由读取器完成。

## NPY 适配目录与导入预览

为了在真实设备文件到位前验证“适配器只转换数据、不复制后端”的边界，当前提供
`save_numpy_range_profile()` 与 `NumpyRangeProfileSource`。它们使用一个明确的
`radarforge-numpy-range-profile`、schema 1 目录：

```text
array/
  manifest.json
  data.npy             # (channel, pulse, range_bin)，complex64/complex128
  range_axis_m.npy     # (range_bin,)，米
  pulse_times_s.npy    # (pulse,)，秒
  validity.npy         # 与 data 同形的 bool
```

清单固定四个数组的相对文件名和 SHA-256，并内嵌 `RangeProfileBlock` 的通道、相位、相干性、
采集和标定元数据。打开时会拒绝 `INCOMPLETE`、路径越界、摘要不一致、shape/dtype 不符、
重复距离处理阶段或缺少 `iq_unit` 的目录；数据以 `allow_pickle=False` 的只读 memmap 打开，
按 `block_pulses` 交付给同一个 `RadarRun`。示例：

```python
from radarforge import NumpyRangeProfileSource, RadarRun, save_numpy_range_profile

save_numpy_range_profile("array", range_profile, metadata={"device": "vendor-export-v1"})
source = NumpyRangeProfileSource("array", block_pulses=32)
summary = RadarRun(source, processor, cpi_pulses=128).run()
```

```mermaid
flowchart LR
    A["设备导出文件"] --> B["设备专用解码与标定\n由用户适配器负责"]
    B --> C["RangeProfileBlock\n(M,P,R) + 轴/通道/相位元数据"]
    C --> D["save_numpy_range_profile\nJSON + NPY + SHA256"]
    D --> E["NumpyRangeProfileSource\n校验与分块 memmap"]
    E --> F["RadarRun / RadarProcessor\n检测、Doppler、测角、保存"]
```

图中应检查：`B→C` 是否保留复数相位、通道和实际轴，`D→E` 是否只做格式验证，`E→F`
是否没有再次脉压或重新生成噪声。若结果异常，先查看 `describe()` 的 shape、dtype、
`phase_convention`、`pulse_coherent`、`channel_coherent` 和 `calibration.iq_unit`，再检查
距离轴与脉冲时间是否来自设备标定。

这个格式是通用导入边界，不是某个设备的私有格式。设备适配器仍必须负责解码原始文件、
通道重排、共轭/缩放、距离轴和时间轴标定，并把每次转换写入 `provenance`；拿不到这些事实时
应拒绝处理或标记未知，不能用 300 MHz、默认 PRI 或仿真阵列参数补齐。长记录仍应使用上面的
标准分块容器，以获得脉冲索引、断点恢复和逐块完整性验证。
