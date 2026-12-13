//! Python's OpenAI Live sessions on the Rust relay. Python keeps auth, routing, the frame gate and logging, and hands
//! the client socket and the gate to `relay_live_session` as awaitable objects the relay calls back into

use std::{collections::BTreeMap, time::Duration};

use litellm_host_python::to_py;
use litellm_http::{ClientVariant, websocket::MessageLimit};
use litellm_inference_live::{
    Attach, CLOSE_DEADLINE, LiveEnd, LiveOutcome as Outcome, LiveSession, Opening, relay,
};
use litellm_llms::{
    base_llm::live::{LiveUpstream, start_for_deployment},
    openai::live::openai_live_upstream as resolve_openai_upstream,
};
use litellm_llms_types::formats::live::SessionStart;
use litellm_secret_value::SecretValue;
use litellm_ws_relay::{ClientSocket, Close, FrameGate, Gated, Ungated, WebSocketProvider};
use pyo3::{
    call::PyCallArgs,
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList, PyMapping},
};

/// `websockets.connect`'s default `open_timeout`, which the Python relay used
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The client socket, as Python's adapter exposes it: `receive()` answers `None` once the client is gone
struct PyClient(Py<PyAny>);

impl PyClient {
    async fn call(
        &self,
        method: &str,
        args: impl for<'py> PyCallArgs<'py> + Send,
    ) -> PyResult<Py<PyAny>> {
        let pending = Python::attach(|py| {
            pyo3_async_runtimes::tokio::into_future(self.0.bind(py).call_method1(method, args)?)
        })?;
        pending.await
    }
}

impl ClientSocket for PyClient {
    type Error = PyErr;

    async fn recv(&self) -> PyResult<Option<String>> {
        let frame = self.call("receive", ()).await?;
        Python::attach(|py| frame.extract(py))
    }

    async fn send(&self, frame: String) -> PyResult<()> {
        self.call("send", (frame,)).await.map(drop)
    }

    async fn close(&self, close: Close) -> PyResult<()> {
        self.call("close", (close.code, close.reason))
            .await
            .map(drop)
    }
}

/// Python's `LiveClientFrameGate`: called with a frame, answers an object with `frame` and `denial`
struct PyGate(Py<PyAny>);

impl FrameGate for PyGate {
    type Error = PyErr;

    async fn gate(&self, frame: String) -> PyResult<Gated> {
        let pending = Python::attach(|py| {
            pyo3_async_runtimes::tokio::into_future(self.0.bind(py).call1((frame,))?)
        })?;
        let relayed = pending.await?;
        Python::attach(|py| {
            let relayed = relayed.bind(py);
            Ok(
                match relayed.getattr("denial")?.extract::<Option<String>>()? {
                    Some(denial) => Gated::Deny(denial),
                    None => Gated::Relay(relayed.getattr("frame")?.extract()?),
                },
            )
        })
    }
}

/// What a connected session metered, for Python's logging
#[pyclass(frozen, name = "LiveOutcome")]
pub(crate) struct LiveOutcome {
    #[pyo3(get)]
    events: Py<PyList>,
    #[pyo3(get)]
    billed_seconds: f64,
    #[pyo3(get)]
    ended_abnormally: bool,
}

impl LiveOutcome {
    fn new(py: Python<'_>, outcome: &Outcome) -> PyResult<Self> {
        let events = outcome
            .events
            .iter()
            .map(|event| to_py(py, event))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            events: PyList::new(py, events)?.unbind(),
            billed_seconds: outcome.billed.as_secs_f64(),
            ended_abnormally: outcome.ended_abnormally,
        })
    }
}

fn upstream(url: String, headers: BTreeMap<String, String>) -> LiveUpstream {
    LiveUpstream {
        url: SecretValue::new(url),
        headers: headers
            .into_iter()
            .map(|(name, value)| (name, SecretValue::new(value)))
            .collect(),
    }
}

fn duration(seconds: f64, name: &str) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))
}

/// Relays one Live session. Answers `None` when the provider never took it, else the `LiveOutcome`. The client has
/// been told about every failure, and closed, by the time it answers
#[pyfunction]
#[pyo3(signature = (*, client, gate, url, headers, session_start, model, attach_session_id, metered_seconds, max_message_size, elapsed_before_connect_seconds))]
#[expect(
    clippy::too_many_arguments,
    reason = "keyword-only Python entry point, one argument per session fact"
)]
pub(crate) fn relay_live_session<'py>(
    py: Python<'py>,
    client: Py<PyAny>,
    gate: Option<Py<PyAny>>,
    url: String,
    headers: &Bound<'py, PyMapping>,
    session_start: Option<String>,
    model: String,
    attach_session_id: Option<String>,
    metered_seconds: Option<f64>,
    max_message_size: Option<usize>,
    elapsed_before_connect_seconds: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let opening = match (attach_session_id, session_start) {
        (Some(session_id), _) => Opening::Attach(Attach {
            session_id,
            metered: metered_seconds
                .map(|seconds| duration(seconds, "metered_seconds"))
                .transpose()?,
        }),
        (None, Some(start)) => Opening::Start(start_for_deployment(
            SessionStart::parse(&start).ok_or_else(|| {
                PyValueError::new_err("session_start is not a usable session.start frame")
            })?,
            &model,
        )),
        (None, None) => {
            return Err(PyValueError::new_err(
                "a Live session needs session_start or attach_session_id",
            ));
        }
    };
    let headers = headers
        .items()?
        .iter()
        .map(|item| item.extract::<(String, String)>())
        .collect::<PyResult<BTreeMap<_, _>>>()?;
    let session = LiveSession {
        upstream: upstream(url, headers),
        opening,
        elapsed_before_connect: duration(
            elapsed_before_connect_seconds,
            "elapsed_before_connect_seconds",
        )?,
        close_deadline: CLOSE_DEADLINE,
    };
    let limit = max_message_size.map_or(MessageLimit::Unlimited, MessageLimit::Bytes);
    let http = crate::http::host_client(py, ClientVariant::WebSocket)?;
    let client = PyClient(client);
    let gate = gate.map(PyGate);
    crate::execution::run_async_value(py, async move {
        let provider = WebSocketProvider {
            http: &http,
            limit,
            connect_timeout: Some(CONNECT_TIMEOUT),
        };
        let end = match &gate {
            Some(gate) => relay(&provider, session, &client, gate).await,
            None => relay(&provider, session, &client, &Ungated).await,
        };
        match end {
            LiveEnd::NotConnected(_) => Ok(None),
            LiveEnd::Connected(outcome) => {
                Python::attach(|py| LiveOutcome::new(py, &outcome)).map(Some)
            }
        }
    })
}

/// `(frame, model)` of a usable `session.start` frame, else `None`
#[pyfunction]
pub(crate) fn parse_live_session_start(
    py: Python<'_>,
    text: &str,
) -> PyResult<Option<(Py<PyAny>, String)>> {
    SessionStart::parse(text)
        .map(|start| Ok((to_py(py, &start)?, start.session.model)))
        .transpose()
}

/// `(url, headers)` of the OpenAI Live endpoint under `api_base`
#[pyfunction]
pub(crate) fn openai_live_upstream<'py>(
    py: Python<'py>,
    api_base: &str,
    api_key: String,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    let upstream = resolve_openai_upstream(api_base, &SecretValue::new(api_key))
        .map_err(|error| PyValueError::new_err(litellm_error::Report::new(&error).to_string()))?;
    let headers = PyDict::new(py);
    upstream
        .headers
        .iter()
        .try_for_each(|(name, value)| headers.set_item(name, value.expose()))?;
    Ok((upstream.url.expose().to_owned(), headers))
}
