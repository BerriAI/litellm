#![deny(warnings)]
#![forbid(unsafe_code)]
//! Semantic cache backends (design §8.5, plan Task 36): `RedisSemanticStore` (Redis and Valkey,
//! no search module needed: a bounded `(id, vector)` set per namespace compared in process) and
//! `QdrantSemanticStore` (Qdrant REST, namespace filtered by payload).

pub mod qdrant;
pub mod redis;

pub use self::redis::{FlushScan, RedisSemanticStore};
pub use qdrant::{QdrantConfig, QdrantSemanticStore};
