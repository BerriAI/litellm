//! The one place that decides whether a held credential is used, refreshed, or refused.
//!
//! A provider declares a [`Policy`] and implements [`Source`]. The [`Holder`] owns every
//! comparison of an expiry with the clock.

mod error;
mod expires;
mod holder;
mod policy;

pub use error::Error;
pub use expires::Expires;
pub use holder::{Clock, Holder, Source};
pub use policy::{Policy, Standing};
