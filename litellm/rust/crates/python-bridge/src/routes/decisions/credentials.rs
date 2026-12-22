//! The credentials Python mints for a Decisions call with no key of its own, each asked for on the
//! blocking pool so a token exchange never holds the caller's event loop

use std::sync::Arc;

use futures_util::{FutureExt, future::BoxFuture};
use litellm_host_python::{PythonContext, attach_blocking};
use litellm_inference_decisions::{
    DecisionsProvider, Error,
    credentials::{Headers, HostCredentials, UnsignedRequest},
};
use litellm_secret_value::SecretValue;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};

use super::HOST_MODULE;
use crate::routes::messages::workload_identity::provider_error;

/// Asks the Python host module for them with the arguments of one call
pub(super) struct PythonCredentials {
    context: PythonContext,
    arguments: Arc<Py<PyDict>>,
}

impl PythonCredentials {
    pub fn new(context: PythonContext, arguments: Py<PyDict>) -> Self {
        Self {
            context,
            arguments: Arc::new(arguments),
        }
    }

    fn ask<T: Send + 'static>(
        &self,
        ask: impl for<'py> FnOnce(&Bound<'py, PyModule>, &Bound<'py, PyDict>) -> PyResult<T>
        + Send
        + Sync
        + 'static,
    ) -> BoxFuture<'static, Result<Option<T>, Error>> {
        let context = self.context.clone();
        let arguments = Arc::clone(&self.arguments);
        async move {
            attach_blocking(context, move |py| {
                ask(&py.import(HOST_MODULE)?, arguments.bind(py))
            })
            .await
            .flatten()
            .map(Some)
            .map_err(|error| Python::attach(|py| provider_error(py, error)).into())
        }
        .boxed()
    }
}

fn nothing_to_add<T: Send + 'static>() -> BoxFuture<'static, Result<Option<T>, Error>> {
    std::future::ready(Ok(None)).boxed()
}

impl HostCredentials for PythonCredentials {
    fn api_key<'a>(
        &'a self,
        provider: DecisionsProvider,
        api_base: &'a str,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, Error>> {
        if !matches!(
            provider,
            DecisionsProvider::OpenAi | DecisionsProvider::Databricks
        ) {
            return nothing_to_add();
        }
        let name: &'static str = provider.into();
        let api_base = api_base.to_owned();
        self.ask(move |host, arguments| {
            host.getattr("mint_api_key")?
                .call1((name, api_base, arguments))?
                .extract::<Option<String>>()
        })
        .map(|minted| Ok(minted?.flatten().map(SecretValue::new)))
        .boxed()
    }

    fn auth_headers(
        &self,
        provider: DecisionsProvider,
    ) -> BoxFuture<'_, Result<Option<Headers>, Error>> {
        if !matches!(
            provider,
            DecisionsProvider::Azure | DecisionsProvider::AzureAi
        ) {
            return nothing_to_add();
        }
        let name: &'static str = provider.into();
        self.ask(move |host, arguments| {
            host.getattr("mint_auth_headers")?
                .call1((name, arguments))?
                .extract()
        })
    }

    fn sign<'a>(
        &'a self,
        provider: DecisionsProvider,
        request: UnsignedRequest<'a>,
    ) -> BoxFuture<'a, Result<Option<Headers>, Error>> {
        if provider != DecisionsProvider::StrandsDecider || !request.api_base.starts_with("arn:") {
            return nothing_to_add();
        }
        let UnsignedRequest {
            api_base,
            url,
            headers,
            body,
            has_api_key,
        } = request;
        let (api_base, url) = (api_base.to_owned(), url.to_owned());
        let (headers, body) = (headers.to_vec(), body.to_vec());
        self.ask(move |host, arguments| {
            let body = PyBytes::new(host.py(), &body);
            host.getattr("sign_agentcore_request")?
                .call1((api_base, url, headers, body, has_api_key, arguments))?
                .extract()
        })
    }
}
