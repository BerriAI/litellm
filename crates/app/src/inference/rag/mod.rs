//! RAG over managed vector stores (design §8.23.8). The query composes a vector store search, an
//! optional rerank and a completion; the retrieved text is untrusted data that reaches the model
//! only as a fenced user message. The ingest stores a document as a managed file and attaches it
//! to a managed vector store.

pub mod ingest;
pub mod query;

pub use ingest::{
    IngestCall, IngestLimits, IngestReply, IngestRequest, IngestSource, RagIngest, Refusal,
    UploadedBytes, inspected, options_of, request_of,
};
pub use query::{RagAttached, RagQueryLimits, StoresFactory};
