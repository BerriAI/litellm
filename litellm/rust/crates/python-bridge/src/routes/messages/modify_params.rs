use litellm_host::hooks::CallHooks;
use litellm_host_python::{PythonOwned, PythonRuntime};
use pyo3::{
    exceptions::PyException,
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::PyDict,
};

use super::host::ROUTE_HOST_MODULE;

pub(super) struct ModifyParams {
    positional: Option<Py<PyDict>>,
}

impl ModifyParams {
    pub(super) fn new(positional: &Bound<'_, PyDict>) -> Self {
        Self {
            positional: Some(positional.clone().unbind()),
        }
    }
}

impl CallHooks<PythonRuntime> for ModifyParams {
    fn arguments_prepared(&mut self, py: Python<'_>, arguments: &Py<PyDict>) -> PyResult<()> {
        let Some(positional) = &self.positional else {
            return Ok(());
        };
        let clamped = py
            .import(ROUTE_HOST_MODULE)
            .and_then(|module| module.getattr("clamped_max_tokens"))
            .and_then(|clamp| clamp.call1((positional, arguments)))
            .and_then(|clamped| {
                if clamped.is_none() {
                    Ok(())
                } else {
                    arguments.bind(py).set_item("max_tokens", clamped)
                }
            });
        match clamped {
            Err(error) if !error.is_instance_of::<PyException>(py) => Err(error),
            _ => Ok(()),
        }
    }
}

impl PythonOwned for ModifyParams {
    fn close(&mut self, _: Python<'_>) {
        self.positional = None;
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(positional) = &self.positional {
            visit.call(positional)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pyo3::{prelude::*, types::PyDict};
    use rstest::rstest;

    use super::{ModifyParams, ROUTE_HOST_MODULE};
    use litellm_host::hooks::CallHooks;

    #[rstest]
    #[case::exception_leaves_max_tokens("ValueError", true)]
    #[case::base_exception_propagates("KeyboardInterrupt", false)]
    fn a_failing_clamp_behaves_like_the_client_wrappers_swallowed_try(
        #[case] raised: &str,
        #[case] swallowed: bool,
    ) {
        Python::initialize();
        Python::attach(|py| {
            let locals = PyDict::new(py);
            locals.set_item("name", ROUTE_HOST_MODULE).unwrap();
            locals.set_item("raised", raised).unwrap();
            py.run(
                c"
import builtins, sys, types
for parent in ('litellm', 'litellm.rust_bridge', 'litellm.rust_bridge.host', 'litellm.rust_bridge.host.routes'):
    sys.modules.setdefault(parent, types.ModuleType(parent))
saved = sys.modules.get(name)
stub = types.ModuleType(name)
def clamped_max_tokens(positional, kwargs):
    raise getattr(builtins, raised)()
stub.clamped_max_tokens = clamped_max_tokens
sys.modules[name] = stub
",
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            let kwargs = PyDict::new(py);
            kwargs
                .set_item("model", "anthropic/claude-sonnet-4-5")
                .unwrap();
            let mut hook = ModifyParams::new(&PyDict::new(py));
            let result = hook.arguments_prepared(py, &kwargs.clone().unbind());
            py.run(
                c"
if saved is None:
    sys.modules.pop(name, None)
else:
    sys.modules[name] = saved
",
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            assert_eq!(result.is_ok(), swallowed);
            if let Err(error) = result {
                assert!(error.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py));
            }
        });
    }
}
