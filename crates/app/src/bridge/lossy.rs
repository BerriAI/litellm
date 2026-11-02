//! R5 (§7.5.1): every source field a bridge does not carry over unchanged is classified, and
//! `Unsupported` fields follow the deployment's `unsupported_params` policy.

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_protocol::Extra;

/// How one source field crossed a bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fidelity {
    Exact,
    Mapped,
    Lossy,
    /// Recorded only under `drop`: the field was removed from the target request.
    Unsupported,
}

/// The non-`Exact` fields of one bridged request, each named once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LossyReport {
    pub fields: Vec<(String, Fidelity)>,
}

impl LossyReport {
    /// No field lost information or was dropped: what a mid-conversation fallback and a
    /// continuation prefill through this bridge require (§7.1, D46).
    pub fn lossless(&self) -> bool {
        self.fields
            .iter()
            .all(|(_, fidelity)| matches!(fidelity, Fidelity::Exact | Fidelity::Mapped))
    }

    /// Names for trace and `litellm_bridge_lossy_total{bridge, field}`.
    pub fn lossy(&self) -> impl Iterator<Item = &str> {
        self.with(Fidelity::Lossy)
    }

    /// Names for `x-litellm-dropped-params`.
    pub fn dropped(&self) -> impl Iterator<Item = &str> {
        self.with(Fidelity::Unsupported)
    }

    fn with(&self, wanted: Fidelity) -> impl Iterator<Item = &str> {
        self.fields
            .iter()
            .filter(move |(_, fidelity)| *fidelity == wanted)
            .map(|(name, _)| name.as_str())
    }
}

/// Why a request cannot be bridged; every variant is a client error (400).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BridgeError {
    #[error("parameter `{field}` is not supported by the target protocol")]
    Unsupported { field: String },
    /// `n > 1` is refused under every policy: dropping it would silently return one choice.
    #[error("`n` greater than 1 is not supported by the target protocol")]
    NGreaterThanOne,
    /// The target requires an output cap and neither the client nor the catalog gives one.
    #[error("`max_tokens` is required by the target protocol and no default is known")]
    OutputCapRequired,
    #[error("field `{field}` could not be read")]
    Malformed { field: String },
}

pub(crate) struct Recorder {
    policy: UnsupportedPolicy,
    fields: Vec<(String, Fidelity)>,
}

impl Recorder {
    pub(crate) fn new(policy: UnsupportedPolicy) -> Recorder {
        Recorder {
            policy,
            fields: Vec::new(),
        }
    }

    pub(crate) fn mapped(&mut self, field: &str) {
        self.record(field, Fidelity::Mapped);
    }

    pub(crate) fn lossy(&mut self, field: &str) {
        self.record(field, Fidelity::Lossy);
    }

    /// `Err` under `reject`; under `drop` the caller leaves the field out of the target.
    pub(crate) fn unsupported(&mut self, field: &str) -> Result<(), BridgeError> {
        match self.policy {
            UnsupportedPolicy::Reject => Err(BridgeError::Unsupported {
                field: field.to_owned(),
            }),
            UnsupportedPolicy::Drop => {
                self.record(field, Fidelity::Unsupported);
                Ok(())
            }
        }
    }

    pub(crate) fn unsupported_if(&mut self, present: bool, field: &str) -> Result<(), BridgeError> {
        if present {
            self.unsupported(field)?;
        }
        Ok(())
    }

    /// Fields the source type does not name have no known mapping.
    pub(crate) fn unknown(&mut self, extra: &Extra, allowed: &[&str]) -> Result<(), BridgeError> {
        extra
            .keys()
            .filter(|key| !allowed.contains(&key.as_str()))
            .try_for_each(|key| self.unsupported(key))
    }

    pub(crate) fn finish(self) -> LossyReport {
        LossyReport {
            fields: self.fields,
        }
    }

    fn record(&mut self, field: &str, fidelity: Fidelity) {
        if !self
            .fields
            .iter()
            .any(|(name, seen)| name == field && *seen == fidelity)
        {
            self.fields.push((field.to_owned(), fidelity));
        }
    }
}
