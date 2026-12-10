"""单站链路预算：接收端功率波 IQ 满足 |IQ|² = 功率（W）。"""

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT_MPS = 299_792_458.0


def _finite(value, name: str, *, minimum: float | None = None, positive: bool = False):
    """统一拒绝非有限值及超出物理范围的输入。"""
    data = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name} 必须是有限数")
    if minimum is not None and np.any(data < minimum):
        raise ValueError(f"{name} 必须 >= {minimum}")
    if positive and np.any(data <= 0):
        raise ValueError(f"{name} 必须 > 0")
    return data


def rcs_dbsm_to_m2(rcs_dbsm: float | np.ndarray):
    """将 dBsm 转为 m²；-inf dBsm 表示零 RCS，其余输入必须有限。"""
    value = np.asarray(rcs_dbsm, dtype=float)
    if np.any(np.isnan(value) | np.isposinf(value)):
        raise ValueError("rcs_dbsm 不能是 NaN 或 +inf")
    with np.errstate(over="ignore"):
        result = 10.0 ** (value / 10.0)
    return _finite(result, "rcs_m2", minimum=0)


def rcs_m2_to_dbsm(rcs_m2: float | np.ndarray):
    """将 m² 转为 dBsm；零 RCS 返回 -inf，负值非法。"""
    value = _finite(rcs_m2, "rcs_m2", minimum=0)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(value)


@dataclass(frozen=True, slots=True)
class RadarEquation:
    """自由空间单站雷达方程参数，所有增益/损耗输入为显式 dB。

    tx_power_w 是发射开启时的功率（PD 峰值、FMCW 激活期连续功率）。
    tx_gain_db/rx_gain_db 是天线功率增益；system_loss_db 是信号通路总损耗。
    结果折算到接收输入端，不含放大器电压增益或阻抗变换。
    """

    tx_power_w: float
    tx_gain_db: float = 0.0
    rx_gain_db: float = 0.0
    system_loss_db: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.tx_power_w, "tx_power_w", minimum=0)
        _finite(self.tx_gain_db, "tx_gain_db")
        _finite(self.rx_gain_db, "rx_gain_db")
        _finite(self.system_loss_db, "system_loss_db", minimum=0)
        _finite(self._gain_factor(), "线性增益")

    def _gain_factor(self):
        with np.errstate(over="ignore"):
            return np.power(10.0, (self.tx_gain_db + self.rx_gain_db - self.system_loss_db) / 10)

    def received_power_w(self, range_m, rcs_m2, fc_hz: float):
        """返回 Pr=Pt Gt Gr λ² σ / ((4π)³ R⁴ L)，支持 NumPy 广播。

        R 必须为正，σ 可为零。这里只计算开启期间的功率，不包含占空比。
        """
        ranges = _finite(range_m, "range_m", positive=True)
        sigma = _finite(rcs_m2, "rcs_m2", minimum=0)
        _finite(fc_hz, "fc_hz", positive=True)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            power = (
                self.tx_power_w
                * self._gain_factor()
                * (SPEED_OF_LIGHT_MPS / fc_hz) ** 2
                * sigma
                / ((4 * np.pi) ** 3 * ranges**4)
            )
        return _finite(power, "接收功率", minimum=0)
