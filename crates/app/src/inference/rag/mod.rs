//! RAG over managed vector stores (design §8.23.8). The query composes a vector store search, an
//! optional rerank and a completion; the retrieved text is untrusted data that reaches the model
//! only as a fenced user message.

pub mod query;

pub use query::{RagAttached, RagQueryLimits, StoresFactory};
