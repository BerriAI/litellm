#![deny(warnings)]
#![forbid(unsafe_code)]
//! Pure domain rules and models; depends on no I/O crates.

/// Persisted-name pair for a unit-variant enum: `$method()` and `FromStr` share one table (SSOT).
macro_rules! persisted_names {
    ($ty:ident, $method:ident, { $($variant:ident => $name:literal),+ $(,)? }) => {
        impl $ty {
            pub fn $method(&self) -> &'static str {
                match self {
                    $($ty::$variant => $name,)+
                }
            }
        }

        impl ::std::str::FromStr for $ty {
            type Err = $crate::UnknownVariant;

            fn from_str(s: &str) -> Result<$ty, $crate::UnknownVariant> {
                match s {
                    $($name => Ok($ty::$variant),)+
                    _ => Err($crate::UnknownVariant(s.to_owned())),
                }
            }
        }
    };
}

pub mod admin;
pub mod admission;
pub mod alerting;
pub mod authz;
pub mod billing;
pub mod cache;
pub mod catalog;
pub mod continuity;
pub mod controls;
pub mod cost;
pub mod credential;
pub mod decisions;
pub mod detect;
pub mod error;
pub mod guardrails;
pub mod identity;
pub mod ids;
pub mod integrations;
pub mod jobs;
pub mod key_storage;
pub mod keys;
pub mod license;
pub mod limits;
pub mod managed;
pub mod mcp;
pub mod money;
pub mod net;
pub mod oauth;
pub mod passthrough;
pub mod permissions;
pub mod platform;
pub mod rag;
pub mod ratelimit;
pub mod request_log;
pub mod resilience;
pub mod resource;
pub mod responses;
pub mod router;
pub mod sandbox;
pub mod scope;
pub mod secret_ref;
mod serde_pairs;
pub mod session;
pub mod smart_routing;
pub mod state;
pub mod usage;

/// A persisted name that matches no variant of the target enum.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown variant `{0}`")]
pub struct UnknownVariant(pub String);
