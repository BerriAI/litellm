mod connect_options;
mod deadline;
mod error;
mod failure;
mod health;
mod observe;
mod pools;
mod statements;
#[cfg(test)]
mod test_support;

pub use connect_options::{ClientIdentity, ConnectOptions, PoolLimits, Schema, SslMode};
pub use deadline::within;
pub use error::{Error, ErrorKind};
pub use failure::DbFailure;
pub use health::{Reachability, health_check};
pub use observe::{Call, Observer, Outcome, QueryEvent, observe};
pub use pools::{Checkout, Pools};
pub use statements::Statements;
