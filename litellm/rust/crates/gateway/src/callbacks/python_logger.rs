//! Runs a configured synchronous success logger in the gateway's embedded Python interpreter.

use std::{
    path::Path,
    sync::{Arc, LazyLock},
};

use futures_util::future::BoxFuture;
use litellm_callbacks::{
    Callback, CallbackError, ErasedCallback, Field, FieldSet, Hook, HookInput, HookOutput,
    Manifest, Outcome, Selection, Subscription, typed,
};
use litellm_redaction::SecretRedactor;
use pyo3::{prelude::*, types::PyTracebackMethods};

use super::Registered;

struct PythonLogger {
    manifest: Manifest,
    dispatch: Arc<Py<PyAny>>,
}

pub(crate) fn load(name: &str, config_file: Option<&Path>) -> PyResult<Registered> {
    Python::initialize();
    let dispatch = Python::attach(|py| {
        py.import("litellm.rust_bridge.host.gateway_success_callback")?
            .call_method1("load", (name, config_file.map(Path::as_os_str)))
            .map(Bound::unbind)
    })?;
    let callback: Arc<dyn ErasedCallback> = Arc::new(PythonLogger {
        manifest: Manifest {
            selection: Selection::named(name.to_lowercase()),
            subscriptions: vec![Subscription {
                reads: FieldSet::of(&[Field::Outcome, Field::StandardLoggingPayload]),
                ..Subscription::on(Hook::AttemptEnded)
            }],
            has_request_state: false,
        },
        dispatch: Arc::new(dispatch),
    });
    Ok(callback.into())
}

fn callback_error(py: Python<'_>, error: PyErr) -> CallbackError {
    static REDACTOR: LazyLock<SecretRedactor> = LazyLock::new(|| SecretRedactor::new(16));
    let frames = error
        .traceback(py)
        .and_then(|traceback| traceback.format().ok());
    CallbackError::Failed(REDACTOR.redact(&format!("{}{error}", frames.as_deref().unwrap_or(""))))
}

impl Callback for PythonLogger {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(&'a self, input: &'a HookInput, _: Option<&'a ()>) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            if input.fields.get::<typed::Outcome>()? != Some(Outcome::Success) {
                return Ok(None);
            }
            let payload = input
                .fields
                .raw(Field::StandardLoggingPayload)?
                .ok_or_else(|| {
                    CallbackError::Failed(
                        "the completed call has no standard logging payload".into(),
                    )
                })?;
            let document = serde_json::to_string(payload)
                .map_err(|error| CallbackError::Failed(error.to_string()))?;
            let dispatch = Arc::clone(&self.dispatch);
            tokio::task::spawn_blocking(move || {
                Python::attach(|py| {
                    dispatch
                        .bind(py)
                        .call1((document,))
                        .map(drop)
                        .map_err(|error| callback_error(py, error))
                })
            })
            .await
            .map_err(|error| CallbackError::Failed(error.to_string()))??;
            Ok(None)
        })
    }
}
