//! The Python side of one Decisions call: the public arguments become the route's request, and its
//! reply or failure becomes what `litellm.decisions` and `litellm.systemone` return or raise

use std::convert::Infallible;

use litellm_auth::VertexParams;
use litellm_core_utils::decline::Decline;
use litellm_host_python::{InvokeError, PythonBinding, PythonHostCalls, PythonOwned, json_from_py};
use litellm_inference_decisions::{
    Error, resolve,
    route::{Decisions, ReadRequest},
    types::{
        CallerFormat, CatalogFacts, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
        DeploymentCapabilities,
    },
};
use litellm_llms_types::formats::decisions::{OpenAIDecisionResponse, SystemOneResponse};
use litellm_secret_value::SecretValue;
use pyo3::{
    exceptions::PyException,
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::PyDict,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{HOST_MODULE, body};
use crate::{
    errors::{RequestMarker, route_failure},
    marshal::{optional_timeout, public_json_response},
    routes::{RequestView, model_catalog::live_catalog},
};

const READ_BY_PYTHON: &str = "decisions request python reads";

/// The call as the Python host module's `native_call` settles it
#[derive(Deserialize)]
struct SettledCall {
    format: CallerFormat,
    body: Value,
    model: String,
    custom_llm_provider: Option<String>,
    api_base: Option<String>,
    api_key: Option<String>,
    extra_headers: Vec<(String, String)>,
    timeout_seconds: Option<f64>,
    connect_timeout_seconds: Option<f64>,
    caller_drop_params: bool,
    drop_params: bool,
    model_info: Map<String, Value>,
    vertex: VertexParams,
}

impl SettledCall {
    fn request(self, catalog: CatalogFacts) -> Result<DecisionsRequest, Error> {
        let body = body::read(
            self.format,
            self.body,
            &self.model,
            self.custom_llm_provider.as_deref(),
        )
        .ok_or(Error::Declined(Decline::new(READ_BY_PYTHON)))?;
        Ok(DecisionsRequest {
            body,
            catalog,
            model: self.model,
            custom_llm_provider: self.custom_llm_provider,
            api_base: self.api_base,
            api_key: self.api_key.map(SecretValue::new),
            extra_headers: self.extra_headers,
            provider_specific_header: None,
            timeout: optional_timeout(self.timeout_seconds),
            connect_timeout: optional_timeout(self.connect_timeout_seconds),
            caller_drop_params: self.caller_drop_params,
            drop_params: self.drop_params,
            deployment: DeploymentCapabilities::read(&self.model_info),
            vertex: self.vertex,
            pricing: None,
        })
    }
}

/// The reply as the Python host module's `response` reads it
#[derive(Serialize)]
struct PublicReply<'a> {
    systemone: Option<&'a SystemOneResponse>,
    openai: Option<&'a OpenAIDecisionResponse>,
    custom_llm_provider: &'a str,
    model: &'a str,
    response_model: Option<&'a str>,
    provider_cost: Option<f64>,
}

/// One Decisions call, holding the arguments the caller gave until the call ends, since the Python
/// host module names the model and provider from them when the call fails
pub(super) struct DecisionsPythonHost {
    view: RequestView,
    format: CallerFormat,
}

impl DecisionsPythonHost {
    pub fn new(view: RequestView, format: CallerFormat) -> Self {
        Self { view, format }
    }

    fn request(
        &mut self,
        py: Python<'_>,
        arguments: &Bound<'_, PyDict>,
    ) -> Result<ReadRequest, InvokeError<Error>> {
        self.view
            .resolve(py, arguments)
            .map_err(InvokeError::Python)?;
        let settled = py
            .import(HOST_MODULE)
            .and_then(|module| module.getattr("native_call"))
            .and_then(|call| call.call1((<&str>::from(self.format), self.view.request(py)?)))
            .map_err(InvokeError::Python)?;
        let settled: SettledCall = json_from_py(&settled)
            .ok()
            .and_then(|settled| serde_json::from_value(settled).ok())
            .ok_or_else(|| declined(READ_BY_PYTHON))?;
        let (provider, upstream_model) =
            resolve(&settled.model, settled.custom_llm_provider.as_deref())
                .ok_or_else(|| declined("decisions provider not ported"))?;
        let catalog = live_catalog(py).map_err(InvokeError::Python)?;
        let catalog = CatalogFacts::read(&catalog, upstream_model, Some(provider));
        Ok(Box::new(move || settled.request(catalog)))
    }

    fn map_failure(&self, py: Python<'_>, error: PyErr) -> PyResult<PyErr> {
        if !error.is_instance_of::<PyException>(py) {
            return Ok(error);
        }
        py.import(HOST_MODULE)?
            .getattr("map_failure")?
            .call1((error.value(py), self.view.request(py)?))
            .map(PyErr::from_value)
    }
}

fn declined(reason: &'static str) -> InvokeError<Error> {
    InvokeError::Rust(Error::Declined(Decline::new(reason)))
}

impl PythonBinding for DecisionsPythonHost {
    type Protocol = Decisions;
    type Failure = PyErr;
    type Decoded = ReadRequest;

    fn decode_request(
        &mut self,
        py: Python<'_>,
        arguments: &Bound<'_, PyDict>,
    ) -> Result<ReadRequest, InvokeError<Error>> {
        self.request(py, arguments)
    }

    fn encode_response(&mut self, py: Python<'_>, reply: DecisionsReply) -> PyResult<Py<PyAny>> {
        let (systemone, openai) = match &reply.body {
            DecisionsResponseBody::SystemOne(body) => (Some(body), None),
            DecisionsResponseBody::OpenAi(body) => (None, Some(body)),
        };
        public_json_response(
            py,
            HOST_MODULE,
            &PublicReply {
                systemone,
                openai,
                custom_llm_provider: reply.custom_llm_provider,
                model: &reply.model,
                response_model: reply.response_model.as_deref(),
                provider_cost: reply.provider_cost,
            },
        )
    }

    fn encode_stream_head(&mut self, _: Python<'_>, head: Infallible) -> PyResult<Py<PyAny>> {
        match head {}
    }

    fn encode_chunk(&mut self, _: Python<'_>, chunk: Infallible) -> PyResult<Py<PyAny>> {
        match chunk {}
    }

    fn map_error(&self, py: Python<'_>, error: Error) -> PyResult<PyErr> {
        route_failure(py, error, RequestMarker::Decisions, |rust| {
            self.map_failure(py, rust)
        })
    }

    fn host_error(error: &PyErr) -> Error {
        crate::routes::inference::host_call_error(error)
    }
}

impl PythonHostCalls<Decisions> for DecisionsPythonHost {
    fn handle_host_call(
        &mut self,
        _: Python<'_>,
        op: Infallible,
    ) -> Result<(), InvokeError<Error>> {
        match op {}
    }
}

impl PythonOwned for DecisionsPythonHost {
    fn close(&mut self, _: Python<'_>) {
        self.view.close();
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.view.traverse(visit)
    }
}
