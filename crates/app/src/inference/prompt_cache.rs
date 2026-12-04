//! Prompt-cache prefix observations (design §8.3 affinity slot, §8.23 cost optimisation): the
//! after-settlement step that records what Anthropic reported about a request's cache prefix, and
//! the read that the cost estimate predicts from.
//!
//! Observations never steer routing (ADR-017 keeps its order; affinity is step 5). They are
//! written by a task that outlives the request, so a slow or failing store costs the request
//! nothing: a failed write is a missing observation. The fingerprint is a keyed digest and the
//! key space is the owner team's, so no prompt text is stored and another team never reads it.

use std::sync::Arc;

use litellm_domain::cache::BreakpointDialect;
use litellm_domain::cache::prefix::{
    CacheObservation, ObservedUsage, cache_plan, live_observation, observation_to_record,
    prompt_prefix,
};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::usage::Usage;
use litellm_ports::config::DeploymentRow;
use litellm_ports::prompt_cache::{ObservationScope, PromptCacheError, PromptCacheStore};
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use serde_json::Value;
use zeroize::Zeroizing;

use super::CallEndpoint;
use super::pipeline::{CallPipeline, Frozen};
use crate::identity::api_auth::ApiAuthentication;
use crate::router::group_cache_policy;

/// The provider whose cache usage is observed.
const ANTHROPIC_PROVIDER: &str = "anthropic";

/// The observation store with the keys its fingerprints are made under: the newest key writes,
/// every key reads, so a rotation of the key does not blind the prediction at once.
pub struct PromptCacheObservations {
    store: Arc<dyn PromptCacheStore>,
    keys: Vec<Zeroizing<[u8; 32]>>,
}

impl PromptCacheObservations {
    pub fn new(
        store: Arc<dyn PromptCacheStore>,
        source: &dyn SubkeySource,
    ) -> Result<PromptCacheObservations, EnvelopeError> {
        Ok(PromptCacheObservations::with_keys(
            store,
            source.subkeys(SubkeyPurpose::PromptCacheFingerprint)?,
        ))
    }

    pub fn with_keys(
        store: Arc<dyn PromptCacheStore>,
        keys: Vec<Zeroizing<[u8; 32]>>,
    ) -> PromptCacheObservations {
        PromptCacheObservations { store, keys }
    }

    /// Records what a successful call proved about the prefix of `body` (the request as sent):
    /// nothing when the request has no single modelled breakpoint or the usage proves nothing.
    /// `times` is `(started_ms, now_ms)`.
    pub async fn record(
        &self,
        scope: &ObservationScope,
        body: &Value,
        usage: ObservedUsage,
        times: (i64, i64),
    ) -> Result<(), PromptCacheError> {
        let Some(prefix) = self.keys.first().and_then(|key| prompt_prefix(body, key)) else {
            return Ok(());
        };
        let reads_only = usage.cache_write_5m == 0 && usage.cache_write_1h == 0;
        let previous = if reads_only {
            let found = self
                .store
                .read(scope, std::slice::from_ref(&prefix.fingerprint))
                .await?;
            found.into_iter().next().flatten()
        } else {
            None
        };
        match observation_to_record(&prefix, usage, times, previous.as_ref()) {
            Some(observation) => self.store.record(scope, &observation).await,
            None => Ok(()),
        }
    }

    /// The lifetime of the single breakpoint of `body` and the request that ends there (the blocks
    /// up to the breakpoint), for a token count of the prefix; `None` when `body` has not exactly
    /// one breakpoint or cannot be planned.
    pub fn prefix_request(&self, body: &Value) -> Option<(u32, Value)> {
        let key = self.keys.first()?;
        let plan = cache_plan(body, key).ok()?;
        match plan.breakpoints.as_slice() {
            [only] => Some((only.ttl_seconds, only.prefix_body.clone())),
            _ => None,
        }
    }

    /// The unexpired observation of the prefix of `body` for `scope`, if there is one. A store
    /// that cannot answer is an error the caller treats as "no prediction".
    pub async fn predict(
        &self,
        scope: &ObservationScope,
        body: &Value,
        now_ms: i64,
    ) -> Result<Option<CacheObservation>, PromptCacheError> {
        for key in &self.keys {
            let Some(prefix) = prompt_prefix(body, key) else {
                continue;
            };
            let found = self.store.read(scope, &prefix.lookup).await?;
            if let Some(live) = live_observation(&found, now_ms) {
                return Ok(Some(live.clone()));
            }
        }
        Ok(None)
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Hands a completed call on `deployment` to the observation writer. Runs after the
    /// settlement committed and returns at once: the write is a task of its own, and a failure
    /// of it is logged, never seen by the caller.
    pub(super) fn observe_prompt_cache(
        &self,
        f: &Frozen<E>,
        served: ModelGroupId,
        deployment: &DeploymentRow,
        usage: &Usage,
    ) {
        let Some(observations) = self.svc.prompt_cache.clone() else {
            return;
        };
        if deployment.provider != ANTHROPIC_PROVIDER {
            return;
        }
        let mut sent = f.req.clone();
        if let Some(policy) = group_cache_policy(&f.snapshot, &f.principal, served)
            && E::inject_cache_control(&mut sent, policy, BreakpointDialect::Anthropic).is_err()
        {
            return;
        }
        let Some(body) = E::prompt_cache_body(&sent) else {
            return;
        };
        let observed = ObservedUsage {
            input_total: usage
                .input_uncached
                .saturating_add(usage.cache_read)
                .saturating_add(usage.cache_write_5m)
                .saturating_add(usage.cache_write_1h),
            cache_read: usage.cache_read,
            cache_write_5m: usage.cache_write_5m,
            cache_write_1h: usage.cache_write_1h,
        };
        let now_ms = self.svc.clock.now().as_millisecond();
        let elapsed = i64::try_from(f.started.elapsed().as_millis()).unwrap_or(i64::MAX);
        let times = (now_ms.saturating_sub(elapsed), now_ms);
        let scope = ObservationScope {
            org: f.principal.org,
            team: f.principal.team,
            deployment: deployment.id,
        };
        self.svc.tasks.spawn(async move {
            if let Err(error) = observations.record(&scope, &body, observed, times).await {
                tracing::warn!(event = "prompt_cache_observation_failed", %error);
            }
        });
    }
}
