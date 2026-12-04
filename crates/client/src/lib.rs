#![deny(warnings)]
#![forbid(unsafe_code)]
//! Typed Rust client of the gateway (design 8.27.1): the management API as JSON values with
//! the request pipeline (bearer auth, `If-Match`, `Idempotency-Key`, paging, bounded retries) and
//! the data plane as `litellm-protocol` types. TLS verification cannot be switched off.

pub mod admin;
mod auth;
mod builder;
pub mod data;
mod error;
mod page;
mod request;
mod write;

pub use admin::AdminClient;
pub use auth::Auth;
pub use builder::{Client, ClientBuilder, check_base_url, is_loopback};
pub use error::{ApiError, ClientError};
pub use litellm_protocol as protocol;
pub use page::{Page, paginate};
pub use request::{ResponseMeta, encode_path};
pub use write::{IdempotencyKey, WriteOptions};
