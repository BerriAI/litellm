//! Runs `litellm.decisions`, `systemone` and their async twins on the Rust Decisions route, and tells
//! the Python dispatcher which calls the route serves

mod body;
mod credentials;
mod host;

use std::sync::Arc;

use litellm_callbacks_legacy_python::LoggingOperation;
use litellm_env::ProcessEnvironment;
use litellm_host_python::{PythonContext, effective_py_args};
use litellm_http::{ClientVariant, media::MediaFetcher};
use litellm_inference_decisions::{
    DecisionsRoute, resolve, serves,
    types::{CallerFormat, CatalogFacts},
};
use litellm_llms::base_llm::ocr::settings::max_download_bytes;
use pyo3::prelude::*;

use super::{RustCall, model_catalog::live_catalog};
use crate::{errors::RustBridgeDeclined, http};
pub(crate) use body::decisions_reads_body;
use credentials::PythonCredentials;
use host::DecisionsPythonHost;

const HOST_MODULE: &str = "litellm.rust_bridge.host.routes.decisions";

fn run_decisions(
    py: Python<'_>,
    call: RustCall<'_>,
    format: CallerFormat,
    asynchronous: bool,
) -> PyResult<Py<PyAny>> {
    let operation = match format {
        CallerFormat::OpenAi => LoggingOperation::Decisions,
        CallerFormat::SystemOne => LoggingOperation::SystemOne,
    };
    let (arguments, hooks) = crate::routes::call_hooks(py, operation, &call, asynchronous)?;
    let base = call.base.clone().unbind();
    crate::routes::run_public_call(
        py,
        arguments,
        move |py, arguments, request| {
            let config = http::call_config(py, arguments, asynchronous)?;
            let client = http::pool()
                .client(&config, ClientVariant::Provider)
                .map_err(http::client_error)?;
            let media = MediaFetcher::new(http::pool(), &config, http::url_policy(py)?)
                .map_err(http::client_error)?;
            let route = DecisionsRoute::new(
                client,
                media,
                http::resources().auth.clone(),
                crate::secrets::source(py)?,
            )
            .with_max_download_bytes(max_download_bytes(&ProcessEnvironment))
            .with_host_credentials(Arc::new(PythonCredentials::new(
                PythonContext::capture(py)?,
                effective_py_args(base.bind(py), arguments)?.unbind(),
            )));
            Ok(route.machine(request, None))
        },
        DecisionsPythonHost::new(call.view()?, format),
        hooks.with_decline_type(py.get_type::<RustBridgeDeclined>().unbind()),
        asynchronous,
    )
}

#[pyfunction]
pub(crate) fn decisions(py: Python<'_>, call: RustCall<'_>) -> PyResult<Py<PyAny>> {
    run_decisions(py, call, CallerFormat::OpenAi, false)
}

#[pyfunction]
pub(crate) fn adecisions(py: Python<'_>, call: RustCall<'_>) -> PyResult<Py<PyAny>> {
    run_decisions(py, call, CallerFormat::OpenAi, true)
}

#[pyfunction]
pub(crate) fn systemone(py: Python<'_>, call: RustCall<'_>) -> PyResult<Py<PyAny>> {
    run_decisions(py, call, CallerFormat::SystemOne, false)
}

#[pyfunction]
pub(crate) fn asystemone(py: Python<'_>, call: RustCall<'_>) -> PyResult<Py<PyAny>> {
    run_decisions(py, call, CallerFormat::SystemOne, true)
}

/// The provider and upstream model the route serves `model` as, or `None` for a call it does not
/// serve
#[pyfunction]
#[pyo3(signature = (model, custom_llm_provider))]
pub(crate) fn decisions_resolve(
    py: Python<'_>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> PyResult<Option<(&'static str, String)>> {
    let Some((provider, upstream_model)) = resolve(model, custom_llm_provider) else {
        return Ok(None);
    };
    let facts = CatalogFacts::read(&*live_catalog(py)?, upstream_model, Some(provider));
    Ok(serves(model, custom_llm_provider, facts.decisions_mode)
        .then(|| (provider, upstream_model.to_owned())))
}
