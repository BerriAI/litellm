//! Evaluation of the stored licenses into a [`LicenseEvaluation`] (§8.17.6–§8.17.10, L-1, L-2).
//!
//! Every evaluation re-verifies each stored envelope itself and never changes the database:
//! a license that does not verify only costs its holder the controlled features.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use jiff::Timestamp;
use litellm_domain::ids::LicenseId;
use litellm_domain::license::document::{
    ParsedLicense, ParsedSrl, parse_envelope, parse_license_payload,
};
use litellm_domain::license::feature::FeatureSet;
use litellm_domain::license::gate::LicenseEvaluation;
use litellm_domain::license::limits::Limits;
use litellm_domain::license::select::{
    Candidate, CandidateStatus, license_input, select_effective,
};
use litellm_domain::state::license::{LicenseState, evaluate_state, grace_end};
use litellm_ports::license::{LicenseInputs, LicenseRepo, LicenseVerifier};
use tokio::sync::watch;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::LicenseError;
use crate::config::{InvalidationScope, SnapshotHandle};

const EVALUATION_PERIOD: Duration = Duration::from_secs(60);

/// A stored license as shown by the administration API: never the envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseSummary {
    pub id: LicenseId,
    pub licensee_name: String,
    pub issued_at: Timestamp,
    pub not_before: Timestamp,
    pub expires_at: Timestamp,
    pub features: Vec<&'static str>,
    pub status: CandidateStatus,
}

/// One published evaluation with what was read together with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    pub evaluation: Arc<LicenseEvaluation>,
    /// The `license_state` row of the same read, the `from` of a state record (E-T12-1).
    pub recorded_state: LicenseState,
    pub usage: BTreeMap<String, u64>,
    pub licenses: Vec<LicenseSummary>,
}

impl Published {
    fn community() -> Published {
        Published {
            evaluation: Arc::new(LicenseEvaluation::community(Timestamp::UNIX_EPOCH)),
            recorded_state: LicenseState::Community,
            usage: BTreeMap::new(),
            licenses: Vec::new(),
        }
    }
}

struct Shared {
    current: ArcSwap<Published>,
    generation: watch::Sender<u64>,
}

/// Cheap read access to the latest evaluation; community until the first one is published.
#[derive(Clone)]
pub struct LicenseHandle {
    shared: Arc<Shared>,
}

/// The only way to publish into a [`LicenseHandle`].
pub struct LicenseWriter {
    shared: Arc<Shared>,
}

impl LicenseHandle {
    pub fn new() -> (LicenseHandle, LicenseWriter) {
        let (generation, _) = watch::channel(0);
        let shared = Arc::new(Shared {
            current: ArcSwap::from_pointee(Published::community()),
            generation,
        });
        (
            LicenseHandle {
                shared: Arc::clone(&shared),
            },
            LicenseWriter { shared },
        )
    }

    pub fn load(&self) -> Arc<LicenseEvaluation> {
        Arc::clone(&self.shared.current.load().evaluation)
    }

    /// The evaluation with the rest of the read it came from.
    pub fn published(&self) -> Arc<Published> {
        self.shared.current.load_full()
    }

    /// The evaluation generation, which grows by one with every publish.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.shared.generation.subscribe()
    }
}

impl LicenseWriter {
    fn publish(&self, published: Published) {
        self.shared.current.store(Arc::new(published));
        self.shared
            .generation
            .send_modify(|generation| *generation += 1);
    }
}

pub struct LicenseEvaluator<R, V> {
    repo: R,
    verifier: V,
    writer: LicenseWriter,
}

impl<R: LicenseRepo, V: LicenseVerifier> LicenseEvaluator<R, V> {
    pub fn new(repo: R, verifier: V, writer: LicenseWriter) -> Self {
        Self {
            repo,
            verifier,
            writer,
        }
    }

    /// One evaluation of one `load_inputs` snapshot, published on success.
    pub async fn evaluate_once(&self) -> Result<Arc<LicenseEvaluation>, LicenseError> {
        let inputs = self.repo.load_inputs().await?;
        let published = evaluate(&self.verifier, &inputs)?;
        let evaluation = Arc::clone(&published.evaluation);
        self.writer.publish(published);
        Ok(evaluation)
    }

    /// Re-evaluates every 60 s and at once on a global invalidation. A failure is a warning:
    /// the previous evaluation stays published (L-1).
    pub async fn run(&self, snapshot: SnapshotHandle, shutdown: CancellationToken) {
        let mut invalidations = snapshot.subscribe_invalidations();
        let mut listening = true;
        let mut tick = tokio::time::interval(EVALUATION_PERIOD);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = tick.tick() => {}
                changed = invalidations.changed(), if listening => {
                    if changed.is_err() {
                        tracing::warn!("the invalidation feed closed; license evaluation continues on its period");
                        listening = false;
                        continue;
                    }
                    if invalidations.borrow_and_update().scope != InvalidationScope::All {
                        continue;
                    }
                }
            }
            if let Err(error) = self.evaluate_once().await {
                tracing::warn!(%error, "license evaluation failed; the previous evaluation stays in force");
            }
        }
    }
}

fn evaluate<V: LicenseVerifier>(
    verifier: &V,
    inputs: &LicenseInputs,
) -> Result<Published, LicenseError> {
    let candidates: Vec<Candidate> = inputs
        .licenses
        .iter()
        .filter_map(|stored| candidate(verifier, &stored.envelope))
        .collect();
    let srl = inputs
        .srl
        .as_deref()
        .and_then(|envelope| verified_srl(verifier, envelope));
    let t_eval = inputs.clock.t_eval();
    let selection = select_effective(&candidates, srl.as_ref(), inputs.install_id, t_eval);
    let input = license_input(&selection, inputs.over_limit_since);
    let state = evaluate_state(&input, t_eval);
    let effective = selection.effective.as_ref();
    if let Some(parsed) = effective {
        warn_unknown(parsed);
    }
    let expires_at = effective.map(|p| p.expires_at);
    let grace_until = effective.map(grace_until).transpose()?;
    let evaluation = LicenseEvaluation {
        state,
        features: effective.map_or_else(FeatureSet::empty, |p| p.features),
        limits: effective.map_or_else(Limits::default, |p| p.limits),
        effective_license: effective.map(|p| p.license_id),
        t_eval,
        expires_at,
        grace_until,
        over_limit_since: inputs.over_limit_since,
        rollback_detected_at: inputs.clock.rollback_detected_at,
    };
    let licenses = candidates
        .iter()
        .map(|c| summary(c, &selection.statuses))
        .collect();
    Ok(Published {
        evaluation: Arc::new(evaluation),
        recorded_state: inputs.recorded_state,
        usage: inputs.usage.clone(),
        licenses,
    })
}

/// A verified license, or a parsed but unverified one that is kept for display only: an
/// unverified candidate never takes part in the effective selection.
fn candidate<V: LicenseVerifier>(verifier: &V, envelope: &[u8]) -> Option<Candidate> {
    match verifier.verify_license(envelope) {
        Ok(verified) => Some(Candidate {
            parsed: verified.parsed,
            signature_ok: true,
        }),
        Err(rejection) => {
            let parsed = parse_envelope(envelope)
                .ok()
                .and_then(|e| parse_license_payload(&e.payload).ok());
            tracing::warn!(%rejection, license_id = ?parsed.as_ref().map(|p| p.license_id.to_string()), "a stored license does not verify");
            parsed.map(|parsed| Candidate {
                parsed,
                signature_ok: false,
            })
        }
    }
}

fn verified_srl<V: LicenseVerifier>(verifier: &V, envelope: &[u8]) -> Option<ParsedSrl> {
    match verifier.verify_srl(envelope) {
        Ok(verified) => Some(verified.parsed),
        Err(rejection) => {
            tracing::warn!(%rejection, "the stored revocation list does not verify and is ignored");
            None
        }
    }
}

fn warn_unknown(parsed: &ParsedLicense) {
    if parsed.unknown_features.is_empty() && parsed.unknown_limits.is_empty() {
        return;
    }
    tracing::warn!(
        license_id = %parsed.license_id,
        unknown_features = ?parsed.unknown_features,
        unknown_limits = ?parsed.unknown_limits,
        "the effective license names features or limits this binary does not know"
    );
}

fn grace_until(parsed: &ParsedLicense) -> Result<Timestamp, LicenseError> {
    grace_end(parsed.expires_at, parsed.grace_days).map_err(|e| {
        LicenseError::Persistence(format!(
            "the grace period of license {} ends beyond the time range: {e}",
            parsed.license_id
        ))
    })
}

fn summary(c: &Candidate, statuses: &BTreeMap<LicenseId, CandidateStatus>) -> LicenseSummary {
    let status = if c.signature_ok {
        statuses
            .get(&c.id())
            .copied()
            .unwrap_or(CandidateStatus::Invalid)
    } else {
        CandidateStatus::Invalid
    };
    LicenseSummary {
        id: c.id(),
        licensee_name: c.parsed.licensee_name.clone(),
        issued_at: c.parsed.issued_at,
        not_before: c.parsed.not_before,
        expires_at: c.parsed.expires_at,
        features: c.parsed.features.iter().map(|f| f.id()).collect(),
        status,
    }
}
