use std::ops::ControlFlow;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, OnceLock};
use std::task::Poll;

use bytes::Bytes;
use futures_util::future::{AbortHandle, Abortable};
use litellm_host::call::HostedCompletion;
use litellm_host::machine::{HostFailure, Machine, MachineStep};
use litellm_host::protocol::{HostRequest, Protocol, StreamDelivery, UnobservedTail};
use pyo3::prelude::*;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

use crate::Error;
use crate::runtime::{poll_async_value, run_async_value, run_sync_value};

type RustResult<M> = Result<
    MachineStep<
        <M as Machine>::Protocol,
        HostedCompletion<<<M as Machine>::Protocol as Protocol>::Response>,
    >,
    <<M as Machine>::Protocol as Protocol>::Error,
>;

type MachineResult<M> = Result<
    MachineStep<<M as Machine>::Protocol, <M as Machine>::Complete>,
    <<M as Machine>::Protocol as Protocol>::Error,
>;

struct MachineState<M: Machine> {
    machine: M,
    result: Option<MachineResult<M>>,
}

type ChunkOf<M> = <<M as Machine>::Protocol as Protocol>::Chunk;

/// The chunks a piped stretch of the stream wrote that the stream hooks still observe, and
/// whether the reader went away before the machine stopped streaming.
pub(super) struct Piped<C> {
    pub(super) observed: Vec<C>,
    pub(super) detached: bool,
}

impl<C> Piped<C> {
    pub(super) fn take(&mut self) -> Self {
        std::mem::replace(
            self,
            Self {
                observed: Vec::new(),
                detached: false,
            },
        )
    }
}

pub(super) type PipeOutput<C> = Arc<parking_lot::Mutex<Piped<C>>>;

pub(super) fn pipe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LITELLM_RUST_STREAM_PIPE").map_or(true, |value| value != "0")
    })
}

pub(super) enum RustPoll<T> {
    Ready(T),
    Suspend(Py<PyAny>),
}

pub(super) struct RustMachine<M: Machine> {
    state: Option<Arc<Mutex<MachineState<M>>>>,
    abort: Option<AbortHandle>,
    asynchronous: bool,
}

impl<M: Machine + 'static> RustMachine<M>
where
    M::Complete: Into<HostedCompletion<<M::Protocol as Protocol>::Response>>,
{
    pub(super) fn new(asynchronous: bool) -> Self {
        Self {
            state: None,
            abort: None,
            asynchronous,
        }
    }

    pub(super) fn start(&mut self, machine: M) {
        self.state = Some(Arc::new(Mutex::new(MachineState {
            machine,
            result: None,
        })));
    }

    pub(super) fn resume(
        &mut self,
        py: Python<'_>,
        interruption: Option<HostFailure<<M::Protocol as Protocol>::Error>>,
    ) -> PyResult<RustPoll<RustResult<M>>> {
        let state = Arc::clone(self.state.as_ref().ok_or(Error::MissingState)?);
        let future = async move {
            let mut state = state.lock().await;
            let result = match (interruption, state.result.take()) {
                (Some(failure), _) => state
                    .machine
                    .interrupt(failure)
                    .await
                    .map(MachineStep::Complete),
                (None, Some(settled)) => settled,
                (None, None) => state.machine.resume().await,
            };
            state.result = Some(result);
            Ok(())
        };
        if self.asynchronous {
            let mut future = Box::pin(future);
            if let Poll::Ready(()) = poll_async_value(py, future.as_mut())? {
                return Ok(RustPoll::Ready(self.take_result()?));
            }
            let (abort, registration) = AbortHandle::new_pair();
            self.abort = Some(abort);
            Ok(RustPoll::Suspend(
                run_async_value(py, async move {
                    Abortable::new(future, registration)
                        .await
                        .map_err(|_| Error::RustExecutionClosed)?
                })?
                .unbind(),
            ))
        } else {
            run_sync_value(py, future)?;
            Ok(RustPoll::Ready(self.take_result()?))
        }
    }

    pub(super) fn asynchronous(&self) -> bool {
        self.asynchronous
    }

    /// Runs the machine on the Rust runtime while it only yields chunks, writing each chunk's
    /// bytes to `writer`. The first other step is kept for the next `resume`, and dropping the
    /// writer then tells the reader the piped stretch is over.
    pub(super) fn pipe(
        &mut self,
        py: Python<'_>,
        writer: UnixStream,
        chunk_bytes: fn(&ChunkOf<M>) -> Bytes,
        tail: Option<UnobservedTail>,
    ) -> PyResult<(Py<PyAny>, PipeOutput<ChunkOf<M>>)> {
        let state = Arc::clone(self.state.as_ref().ok_or(Error::MissingState)?);
        let output = Arc::new(parking_lot::Mutex::new(Piped {
            observed: Vec::new(),
            detached: false,
        }));
        let piped = Arc::clone(&output);
        let future = async move {
            let mut writer = tokio::net::UnixStream::from_std(writer).ok();
            piped.lock().detached = writer.is_none();
            let mut state = state.lock().await;
            loop {
                let (chunk, reply) = match state.machine.resume().await {
                    Ok(MachineStep::Suspended(HostRequest::Stream(StreamDelivery::Chunk(
                        chunk,
                        reply,
                    )))) => (chunk, reply),
                    result => {
                        state.result = Some(result);
                        break;
                    }
                };
                let written = match writer.as_mut() {
                    Some(writer) => writer.write_all(&chunk_bytes(&chunk)).await.is_ok(),
                    None => false,
                };
                {
                    let mut piped = piped.lock();
                    if !tail.as_ref().is_some_and(UnobservedTail::has_begun) {
                        piped.observed.push(chunk);
                    }
                    piped.detached |= !written;
                }
                if written {
                    reply.send(ControlFlow::Continue(()));
                } else {
                    writer = None;
                    reply.send(ControlFlow::Break(()));
                }
            }
            drop(writer);
            Ok(())
        };
        let (abort, registration) = AbortHandle::new_pair();
        self.abort = Some(abort);
        let awaitable = run_async_value(py, async move {
            Abortable::new(future, registration)
                .await
                .map_err(|_| Error::RustExecutionClosed)?
        })?;
        Ok((awaitable.unbind(), output))
    }

    pub(super) fn abort_pending(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }

    pub(super) fn take_result(&self) -> PyResult<RustResult<M>> {
        self.state
            .as_ref()
            .ok_or(Error::MissingState)?
            .try_lock()
            .map_err(|_| Error::MissingState)?
            .result
            .take()
            .ok_or_else(|| Error::MissingState.into())
            .map(|result| {
                result.map(|step| match step {
                    MachineStep::Suspended(op) => MachineStep::Suspended(op),
                    MachineStep::Complete(response) => MachineStep::Complete(response.into()),
                })
            })
    }
}

impl<M: Machine> RustMachine<M> {
    pub(super) fn close(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
        self.state = None;
    }
}

impl<M: Machine> Drop for RustMachine<M> {
    fn drop(&mut self) {
        self.close();
    }
}
