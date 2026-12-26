//! Streams a machine's chunks to a Unix socket the caller reads, so the caller resumes the
//! call once per stretch of chunks instead of once per chunk.

use std::ops::ControlFlow;
use std::os::unix::net::UnixStream;
use std::sync::Arc;

use bytes::{Buf, Bytes};
use futures_util::future::{AbortHandle, Abortable};
use litellm_host::call::HostedCompletion;
use litellm_host::machine::{Machine, MachineStep};
use litellm_host::protocol::{HostRequest, Protocol, StreamDelivery, UnobservedTail};
use pyo3::prelude::*;
use tokio::io::AsyncWriteExt;

use super::RustMachine;
use crate::Error;
use crate::runtime::run_async_value;

type ChunkOf<M> = <<M as Machine>::Protocol as Protocol>::Chunk;

/// The chunks a piped stretch of the stream wrote that the stream hooks still observe, and
/// whether the reader went away before the machine stopped streaming.
pub(crate) struct Piped<C> {
    pub(crate) observed: Vec<C>,
    pub(crate) detached: bool,
}

impl<C> Piped<C> {
    pub(crate) fn take(&mut self) -> Self {
        std::mem::replace(
            self,
            Self {
                observed: Vec::new(),
                detached: false,
            },
        )
    }
}

pub(crate) type PipeOutput<C> = Arc<parking_lot::Mutex<Piped<C>>>;

/// A chunk behind its little-endian `u32` length, so the reader yields exactly the chunks written.
fn framed(chunk: Bytes) -> impl Buf {
    let length = u32::try_from(chunk.len()).unwrap_or(u32::MAX);
    Bytes::copy_from_slice(&length.to_le_bytes()).chain(chunk)
}

impl<M: Machine + 'static> RustMachine<M>
where
    M::Complete: Into<HostedCompletion<<M::Protocol as Protocol>::Response>>,
{
    /// Runs the machine on the Rust runtime while it only yields chunks, writing each chunk's
    /// bytes to `writer`. The first other step is kept for the next `resume`, and dropping the
    /// writer then tells the reader the piped stretch is over.
    pub(crate) fn pipe(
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
                    Some(writer) => writer
                        .write_all_buf(&mut framed(chunk_bytes(&chunk)))
                        .await
                        .is_ok(),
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
        if let Some(previous) = self.abort.replace(abort) {
            previous.abort();
        }
        let awaitable = run_async_value(py, async move {
            // The driver abandons the pump on abort, so nobody will retrieve an exception.
            Abortable::new(future, registration).await.unwrap_or(Ok(()))
        })?;
        Ok((awaitable.unbind(), output))
    }

    pub(crate) fn abort_pending(&mut self) {
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
    }
}
