//! The Messages route hook that starts a Bedrock application inference profile lookup once the call has
//! passed the SDK preflight, right before the provider request, and prices the call as the profile's
//! model once the provider answers.

use std::sync::PoisonError;

use litellm_host::{
    hooks::CallHooks,
    interceptors::{RequestContext, WireRequest},
    lifecycle::ExecutionEvent,
};
use litellm_host_python::{
    Error, HookStep, PythonCallEvent, PythonOwned, PythonRuntime, effective_py_args,
};
use pyo3::{
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::PyDict,
};

use super::{agentic::HookedRequest, host::ROUTE_HOST_MODULE};

/// Holds the request a profile lookup was started for, and prices that request, or the one a
/// pre-request hook rewrote, through the Python host's `price_if_settled` when the provider responds.
pub(super) struct ProfileLookup {
    base: Option<Py<PyDict>>,
    arguments: Option<Py<PyDict>>,
    looked_up: Option<Py<PyDict>>,
    wire: Option<Box<WireRequest>>,
    hooked: HookedRequest,
}

impl ProfileLookup {
    pub(super) fn new(base: &Bound<'_, PyDict>, hooked: HookedRequest) -> Self {
        Self {
            base: Some(base.clone().unbind()),
            arguments: None,
            looked_up: None,
            wire: None,
            hooked,
        }
    }

    fn priced_request(&self, py: Python<'_>) -> Option<Py<PyDict>> {
        self.hooked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .or(self.looked_up.as_ref())
            .map(|request| request.clone_ref(py))
    }

    fn resume(
        &mut self,
        _: Python<'_>,
        result: PyResult<Py<PyAny>>,
    ) -> PyResult<HookStep<Self, Box<WireRequest>>> {
        result?;
        self.wire
            .take()
            .map(HookStep::Ready)
            .ok_or_else(|| Error::MissingState.into())
    }
}

impl CallHooks<PythonRuntime> for ProfileLookup {
    fn arguments_prepared(&mut self, py: Python<'_>, arguments: &Py<PyDict>) -> PyResult<()> {
        self.arguments = Some(arguments.clone_ref(py));
        Ok(())
    }

    fn before_provider_request(
        &mut self,
        py: Python<'_>,
        wire: Box<WireRequest>,
        _: &RequestContext,
    ) -> PyResult<HookStep<Self, Box<WireRequest>>> {
        let (Some(base), Some(arguments)) = (self.base.take(), self.arguments.take()) else {
            return Ok(HookStep::Ready(wire));
        };
        let request = effective_py_args(base.bind(py), arguments.bind(py))?;
        let lookup = py
            .import(ROUTE_HOST_MODULE)?
            .getattr("profile_lookup")?
            .call1((&request,))?;
        if lookup.is_none() {
            return Ok(HookStep::Ready(wire));
        }
        self.looked_up = Some(request.unbind());
        self.wire = Some(wire);
        Ok(HookStep::Await(lookup.unbind(), Self::resume))
    }

    fn on_event(
        &mut self,
        py: Python<'_>,
        event: PythonCallEvent<'_>,
    ) -> PyResult<HookStep<Self, ()>> {
        if let PythonCallEvent::Execution(ExecutionEvent::ProviderResponseReceived { .. }) = event
            && let Some(request) = self.priced_request(py)
        {
            py.import(ROUTE_HOST_MODULE)?
                .getattr("price_if_settled")?
                .call1((request.bind(py),))?;
        }
        Ok(HookStep::Ready(()))
    }
}

impl PythonOwned for ProfileLookup {
    fn close(&mut self, _: Python<'_>) {
        self.base = None;
        self.arguments = None;
        self.looked_up = None;
        self.wire = None;
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(base) = &self.base {
            visit.call(base)?;
        }
        if let Some(arguments) = &self.arguments {
            visit.call(arguments)?;
        }
        if let Some(request) = &self.looked_up {
            visit.call(request)?;
        }
        Ok(())
    }
}
