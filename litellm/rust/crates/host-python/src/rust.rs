use std::sync::Arc;
use std::task::Poll;

use futures_util::future::{AbortHandle, Abortable};
use litellm_host::call::HostedCompletion;
use litellm_host::machine::{HostFailure, Machine, MachineStep};
use litellm_host::protocol::Protocol;
use pyo3::prelude::*;
use tokio::sync::Mutex;

use crate::Error;
use crate::runtime::{poll_async_value, run_async_value, run_sync_value};

#[cfg(unix)]
mod pipe;
#[cfg(unix)]
pub(super) use pipe::PipeOutput;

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
            if let Some(previous) = self.abort.replace(abort) {
                previous.abort();
            }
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

    #[cfg(unix)]
    pub(super) fn asynchronous(&self) -> bool {
        self.asynchronous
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
