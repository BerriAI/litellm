use litellm_host_python::{release_count, runtime_started};
use pyo3::{prelude::*, types::PyDict};

#[pyfunction]
pub(crate) fn gil_stats(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let stats = PyDict::new(py);
    stats.set_item("releases", release_count())?;
    Ok(stats.into_any().unbind())
}

/// True when this build carries the AWS-LC FIPS module, as the FIPS image builds it. That build
/// runs in fips_mode.
#[pyfunction]
pub(crate) fn fips_build() -> bool {
    cfg!(feature = "fips")
}

/// True once this process has started the Rust runtime, which does not survive `fork()`.
#[pyfunction]
pub(crate) fn process_state_started() -> bool {
    runtime_started()
}

/// Declares that this process only forks workers: from now on every Rust route raises here,
/// so the runtime can never start. Raises if it already has. Forked workers are unaffected.
#[pyfunction]
pub(crate) fn reserve_process_for_forking() -> PyResult<()> {
    Ok(litellm_host_python::reserve_process_for_forking()?)
}

/// Resolves once every log line a Rust task queued so far has gone through Python's handlers.
#[pyfunction]
pub(crate) fn rust_log_lines_delivered(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    litellm_host_python::run_async_value(py, async {
        crate::logger::wait_until_delivered().await;
        Ok(())
    })
}

#[cfg(feature = "panic-test")]
#[pyfunction]
pub(crate) fn _panic_for_test() {
    panic!("intentional PyO3 panic smoke test");
}
