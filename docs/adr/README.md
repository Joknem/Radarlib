# 架构决策记录

每当改变公共 API、数学约定、后端边界或数据布局时，新增一份 `ADR-NNN-title.md`，记录问题、候选方案、最终选择、放弃原因和重审条件。

已记录：[ADR-005：输入端功率波与复白噪声标定](ADR-005-power-noise.md)。

已记录：[ADR-006：保留分量、显式 SNR 参考与解析噪声方差](ADR-006-snr-components.md)。

已记录：[ADR-007：远场窄带接收 ULA 与 Bartlett 测角](ADR-007-ula-bartlett.md)。

计划中的第一批 ADR：

- `ADR-001`：单站点目标复基带作为第一阶段模型。
- `ADR-002`：传播相位包含运动多普勒，避免重复乘多普勒指数。
- `ADR-003`：Rust core 与 PyO3 绑定分离。
- `ADR-004`：FFT 保留在 Python/SciPy，直到性能数据证明需要下沉。

- [ADR-008：统一软件雷达距离像边界](ADR-008-unified-software-radar.md)
