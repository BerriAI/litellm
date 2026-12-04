//! Request compression (design §8.23.10): relevance scoring and the choice of what to keep. The
//! plugin that applies it, and the store of the originals, live in `litellm-app`.

pub mod bm25;
pub mod select;
