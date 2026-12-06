//! Each check reads the config the Rust app was built from and one part of a request, and names
//! why the Rust app would not answer that request as Python does, or `None`. The checks run in
//! three stages, each named for what its checks read and each in order, cheapest first. `mod.rs`
//! authenticates the caller before `CALLER` and reads the body before `BODY`, so neither happens
//! for a request an earlier stage sent to Python. A JWT's body is read before it is authenticated,
//! which changes no stage's order. A request goes to Python only over a check's reason.

#[macro_use]
mod fields;

mod body;
mod caller;
mod config;
mod head;
mod model;
mod realtime;
mod router;

use axum::http::request::Parts;
use litellm_gateway_auth::Authenticated;
use serde_json::{Map, Value};

use super::{Admit, Refused};
use crate::host::RustRows;

pub(super) use body::{end_user_id, fields as body_fields};
pub(super) use model::model;

/// Why one request goes to Python: the reason the client is told, and the setting or trait behind
/// it, which only the log names.
#[derive(Debug, PartialEq, Eq)]
pub struct Reason {
    pub why: Refused,
    pub over: Box<str>,
}

impl Reason {
    pub fn new(why: Refused, over: impl Into<Box<str>>) -> Self {
        Self {
            why,
            over: over.into(),
        }
    }
}

pub(super) type Authentication = Result<Authenticated<RustRows>, litellm_gateway_auth::Error>;
pub(super) type Fields = Map<String, Value>;

type CallerCheck = fn(&Admit, &Parts, &Authentication) -> Option<Reason>;

pub(super) const HEAD: &[fn(&Admit, &Parts) -> Option<Reason>] = &[
    config::settings,
    head::route,
    head::forwarded_for,
    head::headers,
    head::unsendable_forwarded_header,
];
/// A scrape of `/metrics` reads no caller and no body here, since the metrics app checks its
/// allowlists and credential itself: in front of Python it goes to Python, and standalone it is
/// put to the config and to the address its allowlist reads.
pub(super) const SCRAPE: &[fn(&Admit, &Parts) -> Option<Reason>] =
    &[head::scrape, config::settings, head::scrape_forwarded_for];
/// A realtime session has no body and its route reads no proxy header, so it is put to the config,
/// to the address an allowlist reads and to whether the gateway holds the provider's key, then to
/// its caller.
pub(super) const REALTIME: &[fn(&Admit, &Parts) -> Option<Reason>] = &[
    config::settings,
    head::forwarded_for,
    realtime::provider_key,
];
pub(super) const CALLER: &[CallerCheck] = &[caller::caller, |admit, _, authentication| {
    caller::budgets(admit, authentication)
}];
