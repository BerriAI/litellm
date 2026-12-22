//! The legacy `@client` wrapper as the native call sees it: litellm's `Logging` object, the
//! sync and async callback registries it fans out to, the deployment hooks and the deferred
//! proxy release. All of it sits behind one
//! [`PythonCallHooks`](litellm_host_python::PythonCallHooks), so the driver, the routes and
//! core never learn which Python object is on the other end.
//!
//! Legacy callbacks receive the caller's own objects and may mutate them. [`PublicCall`]
//! is where those objects live.

mod adapter;
mod call;
mod callbacks;
mod deferred;
mod error;
mod logger;
mod mapping;
mod messages_input;
mod python;
mod receipt;
pub use adapter::LegacyLogging;
pub use call::{LoggedCallParam, PublicCall};
pub(crate) use callbacks::{LegacyCallbacks, SentRequest, is_internal_call};
pub(crate) use logger::{DeploymentHooks, PythonLogger, finalize, setup};
pub use mapping::{CallBoundary, CallbackMapping, Dispatch, callback_mappings};
pub use receipt::{PyBilledRates, RustReceipt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoggingOperation {
    Completion,
    Responses,
    Messages,
    Ocr,
    Decisions,
    SystemOne,
}

impl LoggingOperation {
    /// Both Decisions formats log alike: Python records the provider body as the input and passes
    /// no optional params, and never records the reply
    pub(crate) fn is_decision(self) -> bool {
        matches!(self, Self::Decisions | Self::SystemOne)
    }
}

#[cfg(test)]
mod test_support;
