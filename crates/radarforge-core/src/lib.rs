//! RadarForge 纯 Rust 数值核心。
//!
//! 当前只保留一个与 Python 参考模型对应的纯函数，作为跨语言数值对照的
//! 最小起点。PyO3 绑定会在 Python API 稳定后单独加入。

/// 计算线性调频复基带相位，单位为弧度。
///
/// 数学定义为 `2π f0 t + π S t² + phase0`，其中 `S` 是 Hz/s。
/// 该函数不负责脉冲门控，也不负责复指数计算，便于单独测试公式。
pub fn lfm_phase_radians(
    time_seconds: f64,
    start_frequency_hz: f64,
    slope_hz_per_s: f64,
    initial_phase_rad: f64,
) -> f64 {
    2.0 * std::f64::consts::PI * start_frequency_hz * time_seconds
        + std::f64::consts::PI * slope_hz_per_s * time_seconds.powi(2)
        + initial_phase_rad
}

#[cfg(test)]
mod tests {
    use super::lfm_phase_radians;

    #[test]
    fn zero_time_returns_initial_phase() {
        let phase = lfm_phase_radians(0.0, 1.0e6, 2.0e12, 0.75);
        assert!((phase - 0.75).abs() < 1.0e-12);
    }

    #[test]
    fn phase_difference_matches_frequency_integral() {
        let t = 2.0e-6;
        let f0 = -5.0e6;
        let slope = 2.0e12;
        let expected =
            2.0 * std::f64::consts::PI * f0 * t + std::f64::consts::PI * slope * t.powi(2);
        let actual = lfm_phase_radians(t, f0, slope, 0.0);
        assert!((actual - expected).abs() < 1.0e-12);
    }
}
