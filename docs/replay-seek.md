# 随机定位回放与连续处理状态

本功能从完整的标准距离像记录中选择原采集的 CPI 区间，仍调用同一个 `RadarRun → RadarProcessor`。工作台、CLI 和 Python 使用相同实现。记录中实际复数 IQ、噪声、时间和通道保持不变。

## 定位分为两层

`RecordedSource.seek(pulse)` 只移动读取游标，参数是从 0 开始的绝对脉冲索引。`RadarRun(start_cpi=K)` 同时保证处理状态与顺序运行一致；CPI 长度由 `cpi_pulses` 定义，边界始终从记录起点计算。更换传输块大小不改变 CPI 网格。

```mermaid
flowchart LR
    Request["请求 CPI [K,L)"] --> Identity["记录、算法、CPI 与跟踪身份"]
    Identity --> Cache["选择不晚于 K 的最近缓存 J；没有则 J=0"]
    Cache --> Restore["校验前缀文件，恢复状态与未消费脉冲"]
    Restore --> Warm["执行 J 到 K 之前的 CPI，更新状态，不保存结果"]
    Warm --> Output["执行并保存 K 到 L 之前的 CPI"]
```

以两脉冲 MTI 为例，`y[p]=x[p]-x[p-1]`。在第 K 个 CPI 直接创建新状态，会丢失上一个 CPI 的最后一个脉冲。本实现的 MTI 将启动脉冲裁去，因此输入 32 脉冲会产生 31 脉冲的输出，Doppler 频率网格也发生变化。空间历史需要先前快拍，跟踪器需要位置、速度、协方差、命中次数和时间。正确定位必须恢复这些事实。

缓存缺失时从头计算前序，不仅跳过读取；缓存命中时恢复后继续计算尚未覆盖的前序。已消费文件的字节仍做 SHA256 校验，恢复成本包含前缀 I/O，并非与记录长度无关。缓存损坏或身份不匹配直接报错。

## 工作台与配置

1. 完成一次仿真保存，或选择已有的“标准距离像回放”目录。
2. 展开“按 CPI 范围重新处理”，填写起始 CPI 和结束 CPI。区间左闭右开，`[5,7)` 输出 CPI 5、6，留空结束位置则处理至记录末尾。
3. 指定状态缓存目录及保存间隔。留空目录则从头重演前序。
4. 点击“按范围重新处理”。它创建独立运行，并把解析后的范围、路径和算法写入配置快照。
5. 从历史运行重开，或与原顺序运行的同编号 CPI 比较。状态栏分别显示恢复、前序重演和本次输出数量。

更换算法或 CPI 长度会使用另一个缓存命名空间；“使用本次记录回放”清除区间起止和显式续算状态，恢复完整回放选择。界面已有“上一/下一 CPI”只浏览已保存结果，不触发计算。

```toml
[source]
kind = "recorded"
path = "../artifacts/my-run/capture"
block_pulses = 11

[run]
cpi_pulses = 32
start_cpi = 5
stop_cpi = 7
checkpoint_directory = "../artifacts/my-cache"
checkpoint_interval_cpis = 2
```

上例是配置片段，保留需要的 `processor/plugins/tracking` 章节。文件路径由配置文件所在目录解析，工作台直接输入 JSON 的路径按服务工作目录解析。

```bash
uv run radarforge validate replay.toml
uv run radarforge run replay.toml --output artifacts/my-range-run
uv run radarforge inspect artifacts/my-range-run
```

Python 示例：

```python
from radarforge import RadarRun, RecordedSource

run = RadarRun(
    RecordedSource("artifacts/my-run/capture", block_pulses=11),
    cpi_pulses=32,
    start_cpi=5,
    stop_cpi=7,
    checkpoint_directory="artifacts/my-cache",
    checkpoint_interval_cpis=2,
    output="artifacts/my-range-run",
)
summary = run.run()
```

## 数据与生命周期契约

- 区间起止为整数，起点非负，终点大于起点。已知长度时提前拒绝越界；未知长度来源在 EOF 前未满足显式区间则报错。未指定终点时沿用尾部不足一个 CPI 丢弃并计数的规则。
- 每个输出目录保留绝对编号，例如 `cpi_000005/`；`result_paths.start/count` 表示本次保存范围。`cpi_count` 是原记录中的处理位置，不等于本次输出数量。
- `metrics.restored_cpis` 是已恢复的前序 CPI 数，`warmup_cpis` 是本次重新执行的前序数量，`emitted_cpis` 是本次发布的结果数量。正常完成区间时，三者之和为全局处理位置。
- 源可能提前交付多个 CPI。直接检查点保存读取位置 `G`、完成数量 `J` 和余量 `Q`，保持 `G=J×P+Q`；恢复先消费余量，再从 G 读取。读取块大小可以改变。
- 预热也经过时序、有效性和处理节点校验。暂停、单步和停止仍在 CPI 边界生效；单步可能只推进一个前序 CPI。前缀文件完整性校验本身不按 CPI 中断。
- `resume_from` 是显式选择，优先于自动缓存；其完成位置不得越过指定起点或终点。更换算法需创建新运行，不沿用原算法检查点。
- 缓存只接受提供稳定 `replay_identity()` 的来源；当前内置标准记录支持。内存或其他来源可不设缓存，通过重演前序使用范围处理。有状态插件若不能恢复，仍可不设检查点从头重演。
- 缓存文件原子提交，来源身份绑定完成清单及其文件摘要，处理身份绑定节点实现版本、参数、CPI 长度和跟踪参数。插件改变语义时必须更新 `describe()`。缓存按当前声明状态工作，不会代替插件实现恢复逻辑。
- 新记录写可选脉冲索引，旧 v1/v2 记录保持可读。旧记录使用前缀读取校验的 schema 1 检查点；有脉冲索引的标准记录使用 schema 2，见[数据格式](data-format.md)。

## 可复现实验及图形

```bash
uv run examples/34_replay_seek.py
```

实验生成 PD/FMCW 各一份 256 脉冲实际观测，四通道、32 脉冲/CPI、4 MHz 带宽、8 MHz 采样率、目标 300 m / 远离 20 m/s / 方位 20°。距离和采样参数保证目标位于完整 CFAR 训练窗可用区。比较顺序基准、从头重演、缓存定位和故意冷启动四条路径。所有正常路径使用相同含噪输入，冷启动只用于展示错误状态的后果。

`state-continuity.png` 展示所选 CPI 起点的 MTI 输出、真实 Doppler 轴上的谱及测角历史/航迹数量。正常路径应重合；冷启动会裁掉一个脉冲并重新累计历史。坐标不同时不直接逐元素相减。异常先查状态和实际时间，再查 Doppler 长度与历史选区。

PD 的确认航迹数包含一条约 168.6 m 的额外航迹，图形和结果均保留；这里验证同观测、同状态能重现同一结果，航迹数量不是正确率。检测和跟踪的误迹控制仍需独立场景统计。

`seek-cost.png` 展示请求 `[5,7)` 的恢复、重演和输出区间，并分别报告恢复校验、处理、保存及其他墙钟成本。缓存间隔为 2，首次重演 5 CPI，第二次从 CPI 边界 4 恢复再重演 1 CPI。两种正常路径的复数 RDM、坐标、门限、点迹和航迹与顺序基准一致。

所有参数、处理器身份、版本和脚本摘要保存于 `report.json`；单次本机计时用于解释组成，不用来宣称长期吞吐或固定加速比。长时间现场流、更多物理组合及跨平台验收继续单独推进。
