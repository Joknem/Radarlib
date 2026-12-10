//! NumPy 与纯 Rust 核之间的薄绑定，不包含场景或 DSP 算法。
use numpy::{Complex64, IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// 相干叠加 [target,sample] 包络与传播相位，返回 complex128。
#[pyfunction]
fn accumulate<'py>(
    py: Python<'py>,
    envelopes: PyReadonlyArray2<'py, Complex64>,
    phases: PyReadonlyArray2<'py, f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let e = envelopes.as_array();
    let p = phases.as_array();
    if e.shape() != p.shape() {
        return Err(PyValueError::new_err("包络与相位必须同形"));
    }
    let samples = e.shape()[1];
    // 释放 GIL 前复制输入，避免另一 Python 线程修改共享 NumPy 底层内存。
    let envelope: Vec<_> = e.iter().copied().collect();
    let phase: Vec<_> = p.iter().copied().collect();
    let output = py
        .allow_threads(|| radarforge_core::accumulate_paths(&envelope, &phase, samples, parallel))
        .map_err(PyValueError::new_err)?;
    Ok(output.into_pyarray(py))
}

/// 注册公开的纯数组接口。
#[pymodule]
fn radarforge_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(accumulate, module)?)?;
    // Python 使用 PEP 440，Cargo 使用 SemVer；版本来源保持为编译时的 crate 元数据。
    module.add(
        "__version__",
        env!("CARGO_PKG_VERSION").replace("-rc.", "rc"),
    )?;
    Ok(())
}
