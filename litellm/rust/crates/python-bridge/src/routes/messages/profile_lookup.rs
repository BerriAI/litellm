use litellm_host::hooks::CallHooks;
use litellm_host_python::{Error, HookStep, PythonOwned, PythonRuntime, effective_py_args};
use pyo3::{
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::PyDict,
};

use super::host::ROUTE_HOST_MODULE;

pub(super) struct ProfileLookup {
    base: Option<Py<PyDict>>,
    arguments: Option<Py<PyDict>>,
}

impl ProfileLookup {
    pub(super) fn new(base: &Bound<'_, PyDict>) -> Self {
        Self {
            base: Some(base.clone().unbind()),
            arguments: None,
        }
    }

    fn resume(
        &mut self,
        _: Python<'_>,
        result: PyResult<Py<PyAny>>,
    ) -> PyResult<HookStep<Self, Py<PyDict>>> {
        result?;
        self.arguments
            .take()
            .map(HookStep::Ready)
            .ok_or_else(|| Error::MissingState.into())
    }
}

impl CallHooks<PythonRuntime> for ProfileLookup {
    fn prepare_arguments(
        &mut self,
        py: Python<'_>,
        arguments: Py<PyDict>,
        _: f64,
    ) -> PyResult<HookStep<Self, Py<PyDict>>> {
        let Some(base) = &self.base else {
            return Ok(HookStep::Ready(arguments));
        };
        let request = effective_py_args(base.bind(py), arguments.bind(py))?;
        let lookup = py
            .import(ROUTE_HOST_MODULE)?
            .getattr("profile_lookup")?
            .call1((request,))?;
        if lookup.is_none() {
            return Ok(HookStep::Ready(arguments));
        }
        self.arguments = Some(arguments);
        Ok(HookStep::Await(lookup.unbind(), Self::resume))
    }
}

impl PythonOwned for ProfileLookup {
    fn close(&mut self, _: Python<'_>) {
        self.base = None;
        self.arguments = None;
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(base) = &self.base {
            visit.call(base)?;
        }
        if let Some(arguments) = &self.arguments {
            visit.call(arguments)?;
        }
        Ok(())
    }
}
