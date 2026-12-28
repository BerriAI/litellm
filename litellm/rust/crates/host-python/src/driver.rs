use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use parking_lot::{Mutex, MutexGuard};
use pyo3::exceptions::{PyBaseException, PyException, PyRuntimeError};
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use litellm_coroutine::{Coroutine, CoroutineState};
use litellm_host::{
    call::HostedCompletion,
    lifecycle::{CallEvent, ExecutionEvent, FailureOrigin, Timing, epoch_seconds},
    machine::{HostFailure, Machine, MachineStep},
    observation::ObservationSender,
    protocol::{
        HostRequest, InterceptRequest, Offered, Protocol, Reply, StreamDelivery, UnobservedTail,
    },
};

use std::ops::ControlFlow;
#[cfg(unix)]
use std::os::fd::IntoRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

use crate::PythonHostCalls;
use crate::caller::{PythonCaller, PythonResult, Yielded};
use crate::handle::{Execution, ExecutionBody, ExecutionStep, StepTypes};
use crate::hooks::{HookStep, PythonCallEvent, PythonCallHooks};
#[cfg(unix)]
use crate::rust::PipeOutput;
use crate::rust::{RustMachine, RustPoll};
use crate::{Error, InvokeError, PythonBinding};

type ProtocolOf<H> = <H as PythonBinding>::Protocol;
type ErrorOf<H> = <ProtocolOf<H> as Protocol>::Error;
type ResponseOf<H> = <ProtocolOf<H> as Protocol>::Response;
type ChunkOf<H> = <ProtocolOf<H> as Protocol>::Chunk;
type Interruption<H> = Option<HostFailure<ErrorOf<H>>>;
type StartMachine<D, M> =
    Box<dyn FnOnce(Python<'_>, &Bound<'_, PyDict>, D) -> PyResult<M> + Send + Sync>;
type Body = Coroutine<Yielded, PyResult<Py<PyAny>>>;

pub struct CallOptions {
    pub asynchronous: bool,
    pub steps: StepTypes,
    pub observers: Option<ObservationSender>,
}

impl CallOptions {
    pub fn new(asynchronous: bool, steps: StepTypes) -> Self {
        Self {
            asynchronous,
            steps,
            observers: None,
        }
    }
}

fn is_cancellation(py: Python<'_>, error: &PyErr) -> bool {
    !error.is_instance_of::<PyException>(py)
}

struct Observation {
    observers: Option<ObservationSender>,
    observing: bool,
    started_at: f64,
    ended_at: Option<f64>,
    terminal: Option<CallEvent>,
}

impl Observation {
    fn timing(&self) -> Timing {
        Timing {
            start_time: self.started_at,
            end_time: self.ended_at.unwrap_or_else(epoch_seconds),
        }
    }

    fn emit(&self, event: &PythonCallEvent<'_>) {
        if let Some(observers) = &self.observers {
            observers.emit(event.snapshot());
        }
    }

    fn retain_terminal(&mut self, event: &PythonCallEvent<'_>) {
        self.terminal = self.observers.as_ref().map(|_| event.snapshot());
    }

    fn finish(&mut self) {
        if let Some(event) = self.terminal.take()
            && let Some(observers) = &self.observers
        {
            observers.emit(event);
        }
        self.observing = false;
    }
}

/// What the running call shares with its handle: the binding and hooks the handle
/// traverses and closes, and the Python values the call retains across a suspension.
struct Parts<H, L> {
    binding: H,
    hooks: L,
    arguments: Option<Py<PyDict>>,
    interrupted: Option<Py<PyBaseException>>,
    selected: Option<Py<PyAny>>,
    observation: Observation,
}

type SharedParts<H, L> = Arc<Mutex<Parts<H, L>>>;

enum Setup<E> {
    Host(PyErr),
    Decode(InvokeError<E>),
}

/// The chunks a pipe wrote, handed to the stream hooks once: when the caller resumes the call
/// at the pipe's end, or when the call is dropped mid-pipe so abandoned-stream usage counts them.
#[cfg(unix)]
struct PipedChunks<H: PythonBinding, L: PythonCallHooks> {
    parts: SharedParts<H, L>,
    output: PipeOutput<ChunkOf<H>>,
}

#[cfg(unix)]
impl<H: PythonBinding, L: PythonCallHooks> PipedChunks<H, L> {
    /// Whether the reader went away before the pipe ended.
    fn observe(&self) -> PyResult<bool> {
        let piped = self.output.lock().take();
        let mut parts = self.parts.lock();
        let Parts { binding, hooks, .. } = &mut *parts;
        Python::attach(|py| {
            piped.observed.into_iter().try_for_each(|chunk| {
                let chunk = binding.encode_chunk(py, chunk)?;
                hooks.on_stream_chunk(py, &chunk)
            })
        })?;
        Ok(piped.detached)
    }
}

#[cfg(unix)]
impl<H: PythonBinding, L: PythonCallHooks> Drop for PipedChunks<H, L> {
    fn drop(&mut self) {
        if let Err(error) = self.observe() {
            Python::attach(|py| error.write_unraisable(py, None));
        }
    }
}

/// The route's public exception for a Rust failure. When classification itself fails,
/// that failure is raised with the Rust error's text as its `__context__`.
fn to_public_error<H: PythonBinding>(py: Python<'_>, binding: &H, error: ErrorOf<H>) -> PyErr {
    let rust = litellm_error::Report::new(&error).to_string();
    let classifier_error = match binding.map_error(py, error) {
        Ok(failure) => return failure.into(),
        Err(classifier_error) => classifier_error,
    };
    classifier_error.set_context(py, Some(PyRuntimeError::new_err(rust)));
    classifier_error
}

/// The call as one async body. Every hook step and host call is awaited in place on the
/// caller's task; the parts lock is never held across an await.
struct CallBody<H, M, L>
where
    H: PythonBinding,
    M: Machine,
{
    caller: PythonCaller,
    parts: SharedParts<H, L>,
    rust: RustMachine<M>,
    start: Option<StartMachine<<H as PythonBinding>::Decoded, M>>,
    streaming: bool,
    detached: bool,
    drains: bool,
    unobserved_tail: Option<UnobservedTail>,
}

impl<H, M, L> CallBody<H, M, L>
where
    L: PythonCallHooks + 'static,
    H: PythonBinding + PythonHostCalls<H::Protocol> + 'static,
    M: Machine<Protocol = H::Protocol> + 'static,
    M::Complete: Into<HostedCompletion<ResponseOf<H>>>,
{
    fn parts(&self) -> MutexGuard<'_, Parts<H, L>> {
        self.parts.lock()
    }

    async fn run(mut self) -> PyResult<Py<PyAny>> {
        match self.begin().await {
            Ok(()) => self.execute().await,
            Err(Setup::Host(error)) => self.failure(error, FailureOrigin::Host).await,
            Err(Setup::Decode(InvokeError::Python(error))) => {
                self.failure(error, FailureOrigin::Call).await
            }
            Err(Setup::Decode(InvokeError::Rust(error))) => self.machine_failed(error).await,
        }
    }

    async fn begin(&mut self) -> Result<(), Setup<ErrorOf<H>>> {
        let started_at = epoch_seconds();
        let started = {
            let mut parts = self.parts();
            parts.observation.started_at = started_at;
            parts.observation.observing = true;
            let event = PythonCallEvent::Started {
                start_time: started_at,
            };
            parts.observation.emit(&event);
            Python::attach(|py| parts.hooks.on_event(py, event)).map_err(Setup::Host)?
        };
        self.settle(started).await.map_err(Setup::Host)?;
        let arguments = self
            .parts()
            .arguments
            .take()
            .ok_or_else(|| Setup::Host(Error::MissingState.into()))?;
        let prepare = {
            let mut parts = self.parts();
            Python::attach(|py| parts.hooks.prepare_arguments(py, arguments, started_at))
                .map_err(Setup::Host)?
        };
        let prepared = self.settle(prepare).await.map_err(Setup::Host)?;
        let request = {
            let mut parts = self.parts();
            let Parts {
                binding,
                hooks,
                arguments,
                ..
            } = &mut *parts;
            Python::attach(|py| {
                hooks
                    .arguments_prepared(py, &prepared)
                    .map_err(Setup::Host)?;
                let decoded = binding.decode_request(py, prepared.bind(py));
                *arguments = Some(prepared);
                decoded.map_err(Setup::Decode)
            })?
        };
        let start = self
            .start
            .take()
            .ok_or_else(|| Setup::Host(Error::MissingState.into()))?;
        let machine = {
            let parts = self.parts();
            let arguments = parts
                .arguments
                .as_ref()
                .ok_or_else(|| Setup::Host(Error::MissingState.into()))?;
            Python::attach(|py| start(py, arguments.bind(py), request)).map_err(Setup::Host)?
        };
        self.rust.start(machine);
        Ok(())
    }

    /// Runs one hook step to its value, handing each awaitable it produces to the caller.
    async fn settle<T>(&self, step: HookStep<L, T>) -> PyResult<T> {
        let mut step = step;
        loop {
            let (awaitable, resume) = match step {
                HookStep::Ready(value) => return Ok(value),
                HookStep::Await(awaitable, resume) => (awaitable, resume),
            };
            let result = self.caller.await_python(awaitable).await;
            step = {
                let mut parts = self.parts();
                Python::attach(|py| resume(&mut parts.hooks, py, result))?
            };
        }
    }

    async fn execute(&mut self) -> PyResult<Py<PyAny>> {
        let mut interruption: Interruption<H> = None;
        loop {
            let poll = Python::attach(|py| self.rust.resume(py, interruption.take()))?;
            let result = match poll {
                RustPoll::Ready(result) => result,
                RustPoll::Suspend(awaitable) => match self.caller.await_python(awaitable).await {
                    Ok(_) => self.rust.take_result()?,
                    Err(error) if self.drains_after(&error) => {
                        self.detached = true;
                        Python::attach(|py| {
                            self.parts().interrupted = Some(error.into_value(py));
                        });
                        continue;
                    }
                    Err(error) if self.parts().interrupted.is_none() => {
                        interruption = Some(self.interrupt(error));
                        continue;
                    }
                    Err(error) => return Err(error),
                },
            };
            let op = match result {
                Ok(MachineStep::Suspended(op)) => op,
                Ok(MachineStep::Complete(completion)) => {
                    return self.finish_completion(completion).await;
                }
                Err(error) => return self.machine_failed(error).await,
            };
            interruption = match self.handle_op(op).await {
                Ok(()) => None,
                Err(InvokeError::Rust(error)) => Some(HostFailure::Error(error)),
                Err(InvokeError::Python(error))
                    if self.detached && Python::attach(|py| is_cancellation(py, &error)) =>
                {
                    return Err(error);
                }
                Err(InvokeError::Python(error)) => Some(self.interrupt(error)),
            };
        }
    }

    fn drains_after(&self, error: &PyErr) -> bool {
        self.drains
            && self.streaming
            && !self.detached
            && self.parts().interrupted.is_none()
            && Python::attach(|py| is_cancellation(py, error))
    }

    fn interrupt(&self, error: PyErr) -> HostFailure<ErrorOf<H>> {
        Python::attach(|py| {
            let cancelled = is_cancellation(py, &error);
            let rust = H::host_error(&error);
            self.parts().interrupted = Some(error.into_value(py));
            if cancelled {
                HostFailure::Cancelled(rust)
            } else {
                HostFailure::Error(rust)
            }
        })
    }

    /// Answers one machine op. A Python error interrupts the call as raised, a Rust
    /// rejection resumes the machine with it.
    async fn handle_op(
        &mut self,
        op: HostRequest<ProtocolOf<H>>,
    ) -> Result<(), InvokeError<ErrorOf<H>>> {
        match op {
            HostRequest::HostCall(call) => self.host_call(call).await,
            HostRequest::Intercept(InterceptRequest::BeforeProviderRequest {
                wire,
                context,
                reply,
            }) => {
                let step = {
                    let mut parts = self.parts();
                    Python::attach(|py| parts.hooks.before_provider_request(py, wire, &context))?
                };
                let wire = self.settle(step).await?;
                reply.send(*wire);
                Ok(())
            }
            HostRequest::Intercept(InterceptRequest::ResultReady { facts, reply }) => {
                self.notify(PythonCallEvent::Execution(ExecutionEvent::ResultReady {
                    facts,
                }))
                .await?;
                reply.send(Ok(()));
                Ok(())
            }
            HostRequest::Intercept(InterceptRequest::AfterProviderResponse { raw, reply }) => {
                self.notify(PythonCallEvent::Execution(
                    ExecutionEvent::ProviderResponseReceived { raw: &raw },
                ))
                .await?;
                reply.send(Ok(()));
                Ok(())
            }
            HostRequest::Intercept(InterceptRequest::ProviderRequestRetried { retry, reply }) => {
                self.notify(PythonCallEvent::Execution(
                    ExecutionEvent::ProviderRequestRetried { retry },
                ))
                .await?;
                reply.send(Ok(()));
                Ok(())
            }
            HostRequest::Stream(StreamDelivery::Offer(head, chunks, reply)) => {
                reply.send(Offered::Declined(head, chunks));
                Ok(())
            }
            HostRequest::Stream(StreamDelivery::Open(head, reply)) => {
                self.streaming = true;
                self.drains =
                    ProtocolOf::<H>::detached_drain(&head).is_some_and(|drain| drain.limit > 0);
                self.unobserved_tail = ProtocolOf::<H>::unobserved_tail(&head);
                let head = {
                    let mut parts = self.parts();
                    let Parts { binding, hooks, .. } = &mut *parts;
                    Python::attach(|py| {
                        let head = binding.encode_stream_head(py, head)?;
                        hooks.on_stream_open(py, &head)?;
                        Ok::<_, PyErr>(head)
                    })?
                };
                reply.send(self.caller.open_stream(head).await);
                Ok(())
            }
            HostRequest::Stream(StreamDelivery::Chunk(chunk, reply)) => {
                let flow = self.deliver_chunk(chunk).await?;
                reply.send(flow);
                #[cfg(unix)]
                if flow.is_continue() && self.pipes() {
                    self.pipe().await?;
                }
                Ok(())
            }
        }
    }

    async fn deliver_chunk(&mut self, chunk: ChunkOf<H>) -> PyResult<ControlFlow<()>> {
        let observed = !self
            .unobserved_tail
            .as_ref()
            .is_some_and(UnobservedTail::has_begun);
        let chunk = {
            let mut parts = self.parts();
            let Parts { binding, hooks, .. } = &mut *parts;
            Python::attach(|py| {
                let chunk = binding.encode_chunk(py, chunk)?;
                if observed {
                    hooks.on_stream_chunk(py, &chunk)?;
                }
                Ok::<_, PyErr>(chunk)
            })?
        };
        if self.detached {
            return Ok(ControlFlow::Break(()));
        }
        let flow = self.caller.yield_chunk(chunk).await;
        self.detached = flow.is_break();
        Ok(flow)
    }

    #[cfg(unix)]
    fn pipes(&self) -> bool {
        self.rust.asynchronous() && !self.detached && self.parts().binding.chunk_bytes().is_some()
    }

    #[cfg(unix)]
    /// Lets the Rust runtime write the chunks that follow to a socket the caller reads, so the
    /// call resumes once per stretch of chunks instead of once per chunk. The stream hooks see
    /// the written chunks when the caller resumes the call at the stretch's end.
    async fn pipe(&mut self) -> Result<(), InvokeError<ErrorOf<H>>> {
        let chunk_bytes = self
            .parts()
            .binding
            .chunk_bytes()
            .ok_or_else(|| PyErr::from(Error::MissingState))?;
        let (reader, writer) = UnixStream::pair().map_err(PyErr::from)?;
        reader.set_nonblocking(true).map_err(PyErr::from)?;
        writer.set_nonblocking(true).map_err(PyErr::from)?;
        let tail = self.unobserved_tail.clone();
        let (pumped, output) = Python::attach(|py| self.rust.pipe(py, writer, chunk_bytes, tail))?;
        let piped = PipedChunks {
            parts: Arc::clone(&self.parts),
            output,
        };
        let socket = Python::attach(|py| {
            let options = PyDict::new(py);
            options.set_item("fileno", reader.into_raw_fd())?;
            py.import("socket")?
                .getattr("socket")?
                .call((), Some(&options))
                .map(Bound::unbind)
        })?;
        let interrupted = match self.caller.pipe_stream(socket).await {
            Ok(_) => None,
            Err(error) => self.end_pipe_early(error),
        };
        if interrupted.is_none()
            && let Err(error) = self.caller.await_python(pumped).await
        {
            self.rust.abort_pending();
            return Err(InvokeError::Python(error));
        }
        self.detached |= piped.observe()?;
        interrupted.map_or(Ok(()), |error| Err(InvokeError::Python(error)))
    }

    #[cfg(unix)]
    /// The caller stopped reading the socket. A cancellation of a stream with no detached drain
    /// interrupts the call; anything else detaches it and lets the machine finish.
    fn end_pipe_early(&mut self, error: PyErr) -> Option<PyErr> {
        let cancelled = Python::attach(|py| is_cancellation(py, &error));
        if cancelled && !self.drains {
            self.rust.abort_pending();
            return Some(error);
        }
        self.detached = true;
        if cancelled && self.parts().interrupted.is_none() {
            Python::attach(|py| self.parts().interrupted = Some(error.into_value(py)));
        }
        None
    }

    async fn host_call(
        &self,
        call: <ProtocolOf<H> as Protocol>::HostCall,
    ) -> Result<(), InvokeError<ErrorOf<H>>> {
        let mut pending = {
            let mut parts = self.parts();
            Python::attach(|py| parts.binding.begin_host_call(py, call))?
        };
        while let Some(awaitable) = pending {
            let result = self.caller.await_python(awaitable).await;
            pending = {
                let mut parts = self.parts();
                Python::attach(|py| parts.binding.resume_host_call(py, result))?
            };
        }
        Ok(())
    }

    async fn notify(&self, event: PythonCallEvent<'_>) -> PyResult<()> {
        let step = {
            let mut parts = self.parts();
            parts.observation.emit(&event);
            Python::attach(|py| parts.hooks.on_event(py, event))?
        };
        self.settle(step).await
    }

    async fn finish_completion(
        &mut self,
        completion: HostedCompletion<ResponseOf<H>>,
    ) -> PyResult<Py<PyAny>> {
        self.parts().observation.ended_at = Some(epoch_seconds());
        let response = match completion {
            HostedCompletion::Complete(response) => response,
            HostedCompletion::StreamEnded
            | HostedCompletion::Detached
            | HostedCompletion::HandedOver => {
                let none = Python::attach(|py| py.None());
                let succeeded = self.finish_success(none).await;
                let cancelled = self.parts().interrupted.take();
                return match cancelled {
                    Some(cancelled) => Err(Python::attach(|py| {
                        PyErr::from_value(cancelled.into_bound(py).into_any())
                    })),
                    None => succeeded,
                };
            }
        };
        let encoded = {
            let mut parts = self.parts();
            Python::attach(|py| parts.binding.encode_response(py, response))
        };
        let public = match encoded {
            Ok(public) => public,
            Err(error) => return self.failure(error, FailureOrigin::Call).await,
        };
        if self.streaming {
            return self.finish_success(public).await;
        }
        let transform = {
            let mut parts = self.parts();
            let timing = parts.observation.timing();
            Python::attach(|py| parts.hooks.transform_response(py, public, timing))
        };
        let step = match transform {
            Ok(step) => step,
            Err(error) => return self.failure(error, FailureOrigin::Host).await,
        };
        let response = match self.settle(step).await {
            Ok(response) => response,
            Err(error) => return self.failure(error, FailureOrigin::Host).await,
        };
        let delivered = {
            let mut parts = self.parts();
            Python::attach(|py| parts.binding.deliver_response(py, response))
        };
        match delivered {
            Ok(response) => self.finish_success(response).await,
            Err(error) => self.failure(error, FailureOrigin::Host).await,
        }
    }

    async fn machine_failed(&mut self, error: ErrorOf<H>) -> PyResult<Py<PyAny>> {
        let origin = if self.detached {
            FailureOrigin::DetachedStream
        } else {
            FailureOrigin::Call
        };
        let error = {
            let mut parts = self.parts();
            parts.observation.ended_at.get_or_insert_with(epoch_seconds);
            Python::attach(|py| {
                if !self.detached
                    && let Some(retained) = parts.interrupted.take()
                {
                    return PyErr::from_value(retained.into_bound(py).into_any());
                }
                to_public_error(py, &parts.binding, error)
            })
        };
        self.failure(error, origin).await
    }

    /// The terminal hooks may suspend. Until they finish, the selected response is held
    /// only in the traversed parts, so a cycle through it stays collectable.
    async fn finish_success(&mut self, response: Py<PyAny>) -> PyResult<Py<PyAny>> {
        let step = {
            let mut parts = self.parts();
            let timing = parts.observation.timing();
            let event = PythonCallEvent::Succeeded {
                timing,
                response: &response,
            };
            parts.observation.retain_terminal(&event);
            let step = Python::attach(|py| parts.hooks.on_event(py, event))?;
            parts.selected = Some(response);
            step
        };
        self.settle(step).await?;
        let mut parts = self.parts();
        parts.observation.finish();
        parts
            .selected
            .take()
            .ok_or_else(|| Error::MissingState.into())
    }

    /// Notify hooks with the selected exception, then raise it or restore the
    /// caller's interruption if the upstream failed during a detached drain.
    async fn failure(&mut self, error: PyErr, origin: FailureOrigin) -> PyResult<Py<PyAny>> {
        let step = {
            let mut parts = self.parts();
            parts.observation.ended_at.get_or_insert_with(epoch_seconds);
            let timing = parts.observation.timing();
            Python::attach(|py| {
                if is_cancellation(py, &error) {
                    return Err(error);
                }
                let event = PythonCallEvent::Failed {
                    timing,
                    origin,
                    error: &error,
                };
                parts.observation.retain_terminal(&event);
                let step = parts.hooks.on_event(py, event)?;
                parts.selected = Some(error.into_value(py).into_any());
                Ok(step)
            })?
        };
        self.settle(step).await?;
        let (selected, interrupted) = {
            let mut parts = self.parts();
            parts.observation.finish();
            (
                parts.selected.take().ok_or(Error::MissingState)?,
                parts.interrupted.take(),
            )
        };
        if origin == FailureOrigin::DetachedStream {
            return Python::attach(|py| match interrupted {
                Some(cancelled) => Err(PyErr::from_value(cancelled.into_bound(py).into_any())),
                None => Ok(py.None()),
            });
        }
        Err(Python::attach(|py| {
            PyErr::from_value(selected.into_bound(py))
        }))
    }
}

struct CallDriver<H, L>
where
    H: PythonBinding,
    L: PythonCallHooks,
{
    body: Mutex<Body>,
    reply: Option<Reply<PythonResult>>,
    parts: SharedParts<H, L>,
}

impl<H, L> CallDriver<H, L>
where
    H: PythonBinding + 'static,
    L: PythonCallHooks + 'static,
{
    /// A failure the body raised past its terminal hooks, or a cancellation, is the last
    /// thing the observers hear about the call.
    fn observe_host_failure(&self, error: &PyErr) {
        let mut parts = self.parts.lock();
        if !parts.observation.observing {
            return;
        }
        let timing = parts.observation.timing();
        Python::attach(|py| {
            let event = if is_cancellation(py, error) {
                PythonCallEvent::Cancelled { timing }
            } else {
                PythonCallEvent::Failed {
                    timing,
                    origin: FailureOrigin::Host,
                    error,
                }
            };
            parts.observation.emit(&event);
        });
        parts.observation.observing = false;
        parts.observation.terminal = None;
    }
}

impl<H, L> ExecutionBody for CallDriver<H, L>
where
    H: PythonBinding + 'static,
    L: PythonCallHooks + 'static,
{
    fn resume(&mut self, result: Option<PythonResult>) -> PyResult<ExecutionStep> {
        match (self.reply.take(), result) {
            (Some(reply), Some(result)) => reply.send(result),
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => return Err(Error::MissingState.into()),
        }
        let step = {
            let body = self.body.get_mut();
            let mut resume = pin!(body.resume());
            match resume
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            {
                Poll::Ready(step) => step,
                Poll::Pending => return Err(Error::MissingState.into()),
            }
        };
        match step {
            Ok(CoroutineState::Yielded(Yielded { suspension, reply })) => {
                self.reply = Some(reply);
                Ok(ExecutionStep::Suspended(suspension))
            }
            Ok(CoroutineState::Complete(Ok(value))) => Ok(ExecutionStep::Return(value)),
            Ok(CoroutineState::Complete(Err(error))) => {
                self.observe_host_failure(&error);
                Err(error)
            }
            Err(_) => Err(Error::MissingState.into()),
        }
    }

    fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        let Some(parts) = self.parts.try_lock() else {
            return Ok(());
        };
        parts.binding.traverse(visit)?;
        parts.hooks.traverse(visit)?;
        visit.call(&parts.arguments)?;
        visit.call(&parts.interrupted)?;
        visit.call(&parts.selected)
    }
}

impl<H, L> Drop for CallDriver<H, L>
where
    H: PythonBinding,
    L: PythonCallHooks,
{
    fn drop(&mut self) {
        self.body.get_mut().cancel();
        self.reply = None;
        let mut parts = self.parts.lock();
        Python::attach(|py| {
            if parts.observation.observing {
                let timing = parts.observation.timing();
                parts
                    .observation
                    .emit(&PythonCallEvent::Cancelled { timing });
                parts.observation.observing = false;
            }
            parts.hooks.close(py);
            parts.binding.close(py);
        });
    }
}

pub fn run_call<H, M, L>(
    py: Python<'_>,
    start: impl FnOnce(Python<'_>, &Bound<'_, PyDict>, H::Decoded) -> PyResult<M>
    + Send
    + Sync
    + 'static,
    binding: H,
    hooks: L,
    arguments: Py<PyDict>,
    options: CallOptions,
) -> PyResult<Py<PyAny>>
where
    L: PythonCallHooks + 'static,
    H: PythonBinding + PythonHostCalls<H::Protocol> + 'static,
    M: Machine<Protocol = H::Protocol> + 'static,
    M::Complete: Into<HostedCompletion<ResponseOf<H>>>,
{
    let parts = Arc::new(Mutex::new(Parts {
        binding,
        hooks,
        arguments: Some(arguments),
        interrupted: None,
        selected: None,
        observation: Observation {
            observers: options.observers,
            observing: false,
            started_at: 0.0,
            ended_at: None,
            terminal: None,
        },
    }));
    let body = Coroutine::new({
        let parts = Arc::clone(&parts);
        let asynchronous = options.asynchronous;
        move |co| {
            CallBody {
                caller: PythonCaller::new(co),
                parts,
                rust: RustMachine::new(asynchronous),
                start: Some(Box::new(start)),
                streaming: false,
                detached: false,
                drains: false,
                unobserved_tail: None,
            }
            .run()
        }
    });
    let driver = CallDriver {
        body: Mutex::new(body),
        reply: None,
        parts,
    };
    Py::new(py, Execution::new(driver, options.steps)).map(Py::into_any)
}
