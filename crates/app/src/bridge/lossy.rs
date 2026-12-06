//! R5 (§7.5.1): every source field a bridge does not carry over unchanged is classified, and
//! `Unsupported` fields follow the deployment's `unsupported_params` policy.

use std::collections::HashSet;

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_ports::telemetry::Metrics;
use litellm_protocol::Extra;

use super::Bridge;

/// Field names are client-controlled (unknown keys), so the report is bounded (E-T12-1 ⑥).
const MAX_RECORDED_FIELDS: usize = 64;
const MAX_FIELD_NAME_LEN: usize = 64;
const OVERFLOW_FIELD: &str = "extra.*";
const INVALID_FIELD: &str = "extra.invalid_name";

/// How one source field crossed a bridge, from best to worst.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fidelity {
    Exact,
    Mapped,
    Lossy,
    /// Recorded only under `drop`: the field was removed from the target request.
    Unsupported,
}

/// The non-`Exact` fields of one bridged request, each named once. Past the first 64 names the
/// rest are counted in `omitted` and summarized by one `extra.*` entry with the worst fidelity.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LossyReport {
    pub fields: Vec<(String, Fidelity)>,
    pub omitted: usize,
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

    /// Counts each lossy field on `litellm_bridge_lossy_total{bridge, field}`.
    pub fn record(&self, bridge: Bridge, metrics: &dyn Metrics) {
        self.lossy()
            .for_each(|field| metrics.bridge_lossy(bridge.name(), field));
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
    /// A thinking budget the client states is never lowered to fit under the output cap
    /// (ruling 125); the target refuses a budget that is not below `max_tokens`.
    #[error("`{field}` ({budget}) must be below max_tokens ({max_tokens})")]
    ThinkingBudgetNotBelowOutputCap {
        field: String,
        budget: u64,
        max_tokens: u64,
    },
}

/// The name as reported in headers, metrics and errors: short ASCII or a fixed placeholder.
pub(crate) fn reportable(field: &str) -> &str {
    let valid = !field.is_empty()
        && field.len() <= MAX_FIELD_NAME_LEN
        && field
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if valid { field } else { INVALID_FIELD }
}

pub(crate) struct Recorder {
    policy: UnsupportedPolicy,
    fields: Vec<(String, Fidelity)>,
    seen: HashSet<(String, Fidelity)>,
    omitted: usize,
    omitted_worst: Option<Fidelity>,
}

impl Recorder {
    pub(crate) fn new(policy: UnsupportedPolicy) -> Recorder {
        Recorder {
            policy,
            fields: Vec::new(),
            seen: HashSet::new(),
            omitted: 0,
            omitted_worst: None,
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
                field: reportable(field).to_owned(),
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

    /// Fields the source type does not name have no known mapping; each is reported under
    /// `prefix` so a nested key is told apart from a top-level one.
    pub(crate) fn unknown(
        &mut self,
        prefix: &str,
        extra: &Extra,
        allowed: &[&str],
    ) -> Result<(), BridgeError> {
        extra
            .keys()
            .filter(|key| !allowed.contains(&key.as_str()))
            .try_for_each(|key| match prefix {
                "" => self.unsupported(key),
                _ => self.unsupported(&format!("{prefix}.{key}")),
            })
    }

    pub(crate) fn finish(mut self) -> LossyReport {
        if let Some(worst) = self.omitted_worst {
            self.fields.push((OVERFLOW_FIELD.to_owned(), worst));
        }
        LossyReport {
            fields: self.fields,
            omitted: self.omitted,
        }
    }

    fn record(&mut self, field: &str, fidelity: Fidelity) {
        let key = (reportable(field).to_owned(), fidelity);
        if self.seen.contains(&key) {
            return;
        }
        if self.fields.len() >= MAX_RECORDED_FIELDS {
            self.omitted += 1;
            self.omitted_worst = self.omitted_worst.max(Some(fidelity));
            return;
        }
        self.seen.insert(key.clone());
        self.fields.push(key);
    }
}
