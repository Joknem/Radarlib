//! RadarForge 纯 Rust 数值核心。
//!
//! 路径的高精度相位与复包络由前端准备；这里执行确定顺序的相干叠加。

use num_complex::Complex64;
use rayon::prelude::*;

/// 对目标优先排列的包络和传播相位求和，输出每个观测样本的复回波。
///
/// 两个输入的布局均为 `[target, sample]`，相位单位 rad。
/// Rayon 仅并行不同输出样本，同一采样点始终按目标顺序累加。
pub fn accumulate_paths(
    envelopes: &[Complex64],
    phases: &[f64],
    samples: usize,
    parallel: bool,
) -> Result<Vec<Complex64>, &'static str> {
    if samples == 0 || envelopes.len() != phases.len() || !envelopes.len().is_multiple_of(samples) {
        return Err("数组形状不一致，或采样数为零");
    }
    if phases.iter().any(|x| !x.is_finite())
        || envelopes
            .iter()
            .any(|x| !x.re.is_finite() || !x.im.is_finite())
    {
        return Err("包络和相位必须有限");
    }
    let calculate = |sample| {
        let mut result = Complex64::new(0.0, 0.0);
        for index in (sample..envelopes.len()).step_by(samples) {
            result += envelopes[index] * Complex64::from_polar(1.0, phases[index]);
        }
        result
    };
    Ok(if parallel {
        (0..samples).into_par_iter().map(calculate).collect()
    } else {
        (0..samples).map(calculate).collect()
    })
}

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
    fn coherent_sum_and_parallel_order() {
        use super::{accumulate_paths, Complex64};
        let envelope = vec![Complex64::new(1.0, 0.0); 8];
        let phase = vec![0.0, 0.1, 0.2, 0.3, std::f64::consts::PI, 0.1, 0.2, 0.3];
        let serial = accumulate_paths(&envelope, &phase, 4, false).unwrap();
        assert_eq!(
            serial,
            accumulate_paths(&envelope, &phase, 4, true).unwrap()
        );
        assert!(serial[0].norm() < 1e-14);
        assert!((serial[1].norm() - 2.0).abs() < 1e-14);
        assert!(accumulate_paths(&envelope, &phase, 0, false).is_err());
    }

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
