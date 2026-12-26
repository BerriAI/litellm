//! Everything that reads the operator's database url. A client that takes fields reads the parsed `DatabaseUrl`.

mod database_url;
mod query;
mod setting;
mod tls;
mod written;

pub(crate) use database_url::{DEFAULT_PORT, DatabaseUrl, Target};
pub(crate) use query::{Key, Query, SslModeText, encode};
pub use setting::Setting;
pub(crate) use written::{HostPort, WrittenUrl};
