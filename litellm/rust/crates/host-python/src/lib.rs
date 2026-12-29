//! The CPython runtime adapter: value marshalling, interpreter detachment, the tokio and
//! asyncio glue, and the driver that runs a Rust [`Machine`](litellm_host::machine::Machine)
//! against a Python binding, host services and active call hooks. Everything here is Python-specific by
//! construction; another host language gets its own crate of the same shape.

mod argument;
mod binding;
mod caller;
mod conversion_cache;
mod depythonize;
mod driver;
mod error;
mod file_reader;
mod fork_gate;
mod gil;
mod handle;
mod hooks;
mod marshal;
mod owned;
mod runtime;
mod rust;
mod services;

pub use argument::{effective_py_args, lookup, present};
pub use binding::PythonBinding;
pub use conversion_cache::{FromPythonCache, ToPythonCache};
pub use driver::{CallOptions, run_call};
pub use error::{Error, InvokeError};
pub use file_reader::{FileContent, PythonFileReader, py_bytes};
pub use fork_gate::RuntimeAlreadyStarted;
pub use gil::{PythonContext, attach_blocking, release_count, release_gil};
pub use handle::{Execution, ExecutionBody, ExecutionStep, StepTypes, Suspension};
pub use hooks::{HookChain, HookResume, HookStep, PythonCallEvent, PythonCallHooks, PythonRuntime};
pub use marshal::{
    Pythonized, from_py, from_py_argument, json_decode_error, json_dumps, json_from_py, json_loads,
    json_object_field, json_parse, json_to_py, panic_to_pyerr, to_py,
};
pub use owned::PythonOwned;
pub use runtime::{
    ForkedAfterRustRuntimeStarted, ProcessReservedForForking, enter_rust, poll_async_value,
    ready_future, reserve_process_for_forking, run_async, run_async_value, run_isolated, run_sync,
    run_sync_value, runtime_handle, runtime_started,
};
pub use services::PythonHostCalls;

/// Starts the interpreter and imports the standard modules the tests share, once, so
/// parallel test threads never race a first import of `asyncio`.
#[cfg(test)]
pub(crate) fn initialize_python() {
    static IMPORTED: std::sync::Once = std::sync::Once::new();
    pyo3::Python::initialize();
    IMPORTED.call_once(|| {
        pyo3::Python::attach(|py| {
            py.import("asyncio").expect("asyncio imports");
        });
    });
}

#[cfg(test)]
pub(crate) struct InitializedPython;

#[cfg(test)]
impl InitializedPython {
    pub(crate) fn attach<F, R>(&self, f: F) -> R
    where
        F: for<'py> FnOnce(pyo3::Python<'py>) -> R,
    {
        pyo3::Python::attach(f)
    }
}

#[cfg(test)]
#[rstest::fixture]
#[once]
pub(crate) fn initialized_python() -> InitializedPython {
    initialize_python();
    InitializedPython
}
