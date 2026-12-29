use std::fmt;

use bytes::Bytes;
use litellm_host::protocol::Reply;
use litellm_host_python::to_py;
use litellm_inference_messages::{Error, Sent, SentBody, TransportCall};
use litellm_llms::{
    anthropic::common_utils::untrimmed_messages_url, vertex_ai::common_utils::join_api_base,
};
use litellm_python_compat::unicode::isspace;
use pyo3::{
    exceptions::{PyBaseException, PyException, PyStopAsyncIteration},
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::{PyBytes, PyDict},
};

use super::host::ROUTE_HOST_MODULE;

#[derive(thiserror::Error)]
#[error("the Python HTTP client failed")]
struct HostTransportFailure {
    error: Py<PyBaseException>,
    raw: bool,
}

impl fmt::Debug for HostTransportFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("HostTransportFailure")
    }
}

fn failed(py: Python<'_>, error: PyErr, raw: bool) -> Error {
    Error::transport(HostTransportFailure {
        error: error.into_value(py),
        raw,
    })
}

/// The URL as Python sends it: the Rust builders trim the caller's `api_base`, which Python's
/// Anthropic and Bedrock ones keep as given.
fn sent_url(py: Python<'_>, request: &Bound<'_, PyDict>, url: String) -> PyResult<String> {
    let api_base = request
        .get_item("api_base")?
        .and_then(|api_base| api_base.extract::<String>().ok())
        .filter(|api_base| api_base != api_base.trim_matches(isspace));
    let Some(api_base) = api_base else {
        return Ok(url);
    };
    let provider: String = py
        .import(ROUTE_HOST_MODULE)?
        .getattr("failure_provider")?
        .call1((request,))?
        .extract()?;
    Ok(match provider.as_str() {
        "anthropic" => untrimmed_messages_url(&api_base),
        "bedrock" => url
            .strip_prefix(&format!(
                "{}/",
                api_base.trim_matches(isspace).trim_end_matches('/')
            ))
            .map_or_else(|| url.clone(), |route| join_api_base(&api_base, route)),
        _ => url,
    })
}

pub(super) fn python_failure(
    py: Python<'_>,
    error: &(dyn std::error::Error + 'static),
) -> Option<(PyErr, bool)> {
    litellm_error::find::<HostTransportFailure>(error).map(|failure| {
        (
            PyErr::from_value(failure.error.clone_ref(py).into_bound(py).into_any()),
            failure.raw,
        )
    })
}

enum Pending {
    Send(Reply<Result<Sent, Error>>),
    Read(Reply<Result<Option<Bytes>, Error>>),
}

pub(super) struct Selected {
    pub(super) hosted: bool,
    pub(super) read: Vec<(String, Option<String>)>,
}

#[derive(Default)]
pub(super) struct HostedTransport {
    handler: Option<Py<PyAny>>,
    chunks: Option<Py<PyAny>>,
    pending: Option<Pending>,
}

impl HostedTransport {
    /// Whether the call sends through Python's client, and the secrets the host read to decide it,
    /// which the Rust route reuses rather than reading again.
    pub(super) fn select(
        &mut self,
        py: Python<'_>,
        request: &Bound<'_, PyDict>,
    ) -> PyResult<Selected> {
        let (handler, read): (Bound<'_, PyAny>, Vec<(String, Option<String>)>) = py
            .import(ROUTE_HOST_MODULE)?
            .getattr("transport_handler")?
            .call1((request,))?
            .extract()?;
        self.handler = (!handler.is_none()).then(|| handler.unbind());
        Ok(Selected {
            hosted: self.handler.is_some(),
            read,
        })
    }

    pub(super) fn pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn begin(
        &mut self,
        py: Python<'_>,
        call: TransportCall,
        request: &Bound<'_, PyDict>,
    ) -> PyResult<Option<Py<PyAny>>> {
        match call {
            TransportCall::Send {
                request: sent,
                reply,
            } => {
                let handler = self
                    .handler
                    .as_ref()
                    .ok_or(litellm_host_python::Error::MissingState)?;
                let awaitable = py
                    .import(ROUTE_HOST_MODULE)?
                    .getattr("transport_send")?
                    .call1((
                        handler,
                        request,
                        sent_url(py, request, sent.url)?,
                        to_py(py, &sent.headers)?,
                        PyBytes::new(py, &sent.body),
                        sent.stream,
                    ))?;
                self.pending = Some(Pending::Send(reply));
                Ok(Some(awaitable.unbind()))
            }
            TransportCall::Read { reply } => {
                let Some(chunks) = self.chunks.as_ref() else {
                    reply.send(Ok(None));
                    return Ok(None);
                };
                let awaitable = chunks.bind(py).call_method0("__anext__")?;
                self.pending = Some(Pending::Read(reply));
                Ok(Some(awaitable.unbind()))
            }
        }
    }

    pub(super) fn resume(
        &mut self,
        py: Python<'_>,
        result: PyResult<Py<PyAny>>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let result = match result {
            Err(error) if !error.is_instance_of::<PyException>(py) => {
                self.pending = None;
                return Err(error);
            }
            result => result,
        };
        match self.pending.take() {
            Some(Pending::Send(reply)) => {
                reply.send(match result {
                    Ok(sent) => self.read_sent(py, sent.bind(py))?,
                    Err(error) => Err(self.send_failure(py, error)?),
                });
            }
            Some(Pending::Read(reply)) => reply.send(match result {
                Ok(chunk) => Ok(Some(Bytes::copy_from_slice(
                    chunk.bind(py).cast::<PyBytes>()?.as_bytes(),
                ))),
                Err(error) if error.is_instance_of::<PyStopAsyncIteration>(py) => {
                    self.chunks = None;
                    Ok(None)
                }
                Err(error) => {
                    self.chunks = None;
                    Err(failed(py, error, true))
                }
            }),
            None => return Err(litellm_host_python::Error::MissingState.into()),
        }
        Ok(None)
    }

    fn send_failure(&self, py: Python<'_>, error: PyErr) -> PyResult<Error> {
        let raw = py
            .import(ROUTE_HOST_MODULE)?
            .getattr("RawTransportFailure")?;
        if error.value(py).is_instance(&raw)? {
            let raised = error.value(py).getattr("error")?;
            return Ok(failed(py, PyErr::from_value(raised), true));
        }
        Ok(failed(py, error, false))
    }

    fn read_sent(
        &mut self,
        py: Python<'_>,
        sent: &Bound<'_, PyAny>,
    ) -> PyResult<Result<Sent, Error>> {
        let status: u16 = sent.getattr("status")?.extract()?;
        let headers: Vec<(String, String)> = sent.getattr("headers")?.extract()?;
        let text: Option<String> = sent.getattr("text")?.extract()?;
        let rejection = sent.getattr("rejection")?;
        let chunks = sent.getattr("chunks")?;
        let body = if !rejection.is_none() {
            SentBody::Rejected {
                text: text.unwrap_or_default(),
                error: failed(py, PyErr::from_value(rejection), false),
            }
        } else if !chunks.is_none() {
            self.chunks = Some(chunks.unbind());
            SentBody::Stream
        } else {
            SentBody::Text(text.unwrap_or_default())
        };
        Ok(Ok(Sent {
            status,
            headers,
            body,
        }))
    }

    pub(super) fn close(&mut self) {
        self.pending = None;
        self.chunks = None;
        self.handler = None;
    }

    pub(super) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.handler)?;
        visit.call(&self.chunks)
    }
}
