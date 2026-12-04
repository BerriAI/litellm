//! Callback integration domain model (§8.19): events, scopes, delivery errors and the logging
//! policy that bounds what content leaves the gateway.

pub mod binding;
pub mod consent;
pub mod delivery;
pub mod event;
pub mod export;
pub mod kind_gen;
pub mod policy;
pub mod scope;
pub mod template;

pub use delivery::{
    BACKOFF_BASE, BACKOFF_CAP, BatchPolicy, DeliveryError, RETRY_AFTER_CAP, backoff,
};
pub use event::{EventBody, EventContent, EventError, EventKind, IntegrationEvent};
pub use kind_gen::{
    DeliveryMode, IntegrationFamily, IntegrationKind, LegacyTarget, ScopeLevel, legacy_target,
};
pub use scope::{IntegrationScope, delivers_to};
pub use template::{Template, TemplateError, is_secret_name};
