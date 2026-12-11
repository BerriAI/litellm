use std::{sync::Arc, time::Duration};

use litellm_host_python::{PythonContext, attach_blocking};
use litellm_redis_connect::{CredentialSource, CredentialStage, Error, Expiring, SourceFuture};
use litellm_secret_value::SecretValue;
use pyo3::prelude::*;

const CREDENTIALS_MODULE: &str = "litellm.rust_bridge.host.redis_credentials";

/// A redis-py `CredentialProvider` the SDK caller passed in `cache_kwargs`, asked through the host
/// module the way redis-py's async connection asks it.
pub(crate) struct PythonCredentialSource {
    provider: Arc<Py<PyAny>>,
    context: PythonContext,
    refresh_every: Option<Duration>,
}

impl PythonCredentialSource {
    pub(crate) fn new(
        py: Python<'_>,
        provider: Py<PyAny>,
        context: PythonContext,
    ) -> PyResult<Self> {
        let refresh_every = py
            .import(CREDENTIALS_MODULE)?
            .getattr("refresh_seconds")?
            .call1((provider.bind(py),))?
            .extract::<Option<f64>>()?
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok());
        Ok(Self {
            provider: Arc::new(provider),
            context,
            refresh_every,
        })
    }
}

impl CredentialSource for PythonCredentialSource {
    fn refresh_every(&self) -> Option<Duration> {
        self.refresh_every
    }

    fn fetch(&self) -> SourceFuture<'_> {
        let provider = Arc::clone(&self.provider);
        let context = self.context.clone();
        Box::pin(async move {
            let (username, password) = attach_blocking(context, move |py| {
                py.import(CREDENTIALS_MODULE)?
                    .getattr("credentials")?
                    .call1((provider.bind(py),))?
                    .extract::<(Option<String>, String)>()
            })
            .await
            .and_then(|credentials| credentials)
            .map_err(Error::credential(CredentialStage::Provider))?;
            Ok(Expiring {
                username,
                password: SecretValue::new(password),
                expires_at: None,
            })
        })
    }
}
