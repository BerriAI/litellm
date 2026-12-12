use crate::{InvokeError, PythonOwned};
use litellm_host::protocol::Protocol;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Converts requests, responses, stream values and errors at the Python boundary.
pub type ChunkBytes<P> = fn(&<P as Protocol>::Chunk) -> bytes::Bytes;

pub trait PythonBinding: PythonOwned {
    type Protocol: Protocol<Error: std::error::Error>;

    /// The public exception a Rust failure maps to, kept as a value until the driver
    /// raises it.
    type Failure: Into<PyErr>;

    /// What decoding hands the call's start: the request, and any per-call setup the binding
    /// chose with it.
    type Decoded: Send + 'static;

    /// Decodes the keyword view returned by `prepare_arguments`, including preflight rewrites.
    fn decode_request(
        &mut self,
        py: Python<'_>,
        arguments: &Bound<'_, PyDict>,
    ) -> Result<Self::Decoded, InvokeError<<Self::Protocol as Protocol>::Error>>;

    fn encode_response(
        &mut self,
        py: Python<'_>,
        response: <Self::Protocol as Protocol>::Response,
    ) -> PyResult<Py<PyAny>>;

    /// What the stream carries at hand-off, as the caller's stream receives it.
    /// The unary response after the deployment transform, before success hooks run.
    fn deliver_response(&mut self, _py: Python<'_>, response: Py<PyAny>) -> PyResult<Py<PyAny>> {
        Ok(response)
    }

    fn encode_stream_head(
        &mut self,
        py: Python<'_>,
        head: <Self::Protocol as Protocol>::StreamHead,
    ) -> PyResult<Py<PyAny>>;

    /// One streamed chunk as the caller receives it.
    fn encode_chunk(
        &mut self,
        py: Python<'_>,
        chunk: <Self::Protocol as Protocol>::Chunk,
    ) -> PyResult<Py<PyAny>>;

    /// The bytes of each chunk when the caller receives them unchanged, which lets the driver
    /// write the stream to a socket instead of stepping the call once per chunk.
    fn chunk_bytes(&self) -> Option<ChunkBytes<Self::Protocol>> {
        None
    }

    fn map_error(
        &self,
        py: Python<'_>,
        error: <Self::Protocol as Protocol>::Error,
    ) -> PyResult<Self::Failure>;

    fn host_error(error: &PyErr) -> <Self::Protocol as Protocol>::Error;
}
