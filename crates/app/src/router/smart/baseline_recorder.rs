//! The recorder of the autorouter baseline comparison (design §8.24.7). It is a hook the pipeline
//! owns, like the adaptive feedback, not a plugin of the chain: what it needs (the routing decision,
//! the session, the request id, the deployment that served the call) is not in the view a plugin
//! gets, and a plugin must not see more.
//!
//! For a Messages call a complexity router routed, it projects the request the baseline deployment
//! would have received, fixes the comparison scope, and, when the call finished with a complete
//! 200 answer from an Anthropic deployment, counts the baseline request's input tokens through the
//! provider's `count_tokens` (never billed). What is stored is the outcome, digests and counts,
//! never message content. Nothing here can fail the call it observes.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::future::{BoxFuture, join_all};
use litellm_domain::cache::prefix::{CountedCachePlan, PlanRefusal, cache_plan};
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::router::Timeouts;
use litellm_domain::smart_routing::baseline::{
    self, COUNT_CONCURRENCY, COUNT_TIMEOUT_MILLIS, CountCache, Observation, ObservedUsage, Outcome,
    reason,
};
use litellm_domain::smart_routing::rollup::bounded_session_id;
use litellm_ports::autorouter_baseline::{AutorouterBaselineStore, NewObservation, RecordOutcome};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ClientHeaders, DeploymentView, Protocol, ProviderId, ProviderRegistry, upstream_model_of,
};
use litellm_protocol::messages::CountTokensRequest;
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use super::hook::{SmartFeedback, SmartTurn};
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::inference::CredentialResolver;
use crate::inference::deployment_url;

/// Why a token count gave no number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountFailure {
    /// The deployment cannot count tokens natively.
    Unsupported,
    /// The provider did not answer a number.
    Unavailable,
}

/// How the input tokens of the baseline request are counted: by the deployment's own provider.
pub trait BaselineCounter: Send + Sync {
    fn input_tokens<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request: CountTokensRequest,
    ) -> BoxFuture<'a, Result<u64, CountFailure>>;
}

/// Counts through the `count_tokens` port of the deployment's provider, under the deployment's
/// own credential.
pub struct ProviderCounter {
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
}

impl ProviderCounter {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
    ) -> ProviderCounter {
        ProviderCounter {
            providers,
            credentials,
        }
    }
}

impl BaselineCounter for ProviderCounter {
    fn input_tokens<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request: CountTokensRequest,
    ) -> BoxFuture<'a, Result<u64, CountFailure>> {
        Box::pin(async move {
            let base = deployment_url(deployment).ok_or(CountFailure::Unsupported)?;
            let port = self
                .providers
                .get(&ProviderId(deployment.provider.clone()))
                .and_then(|ports| ports.count_tokens.as_ref())
                .ok_or(CountFailure::Unsupported)?;
            let credentials = self
                .credentials
                .resolve(deployment, None)
                .await
                .map_err(|_| CountFailure::Unavailable)?;
            let view = DeploymentView {
                row: deployment,
                captured_model: None,
                base_url: &base,
                provider_params: &deployment.params.provider,
                flags: None,
            };
            let span = tracing::info_span!(
                "provider.count_tokens",
                model = %upstream_model_of(deployment, None)
            );
            let answer = port
                .count_tokens(Call {
                    request,
                    deployment: &view,
                    credentials: &credentials,
                    timeouts: Timeouts::default(),
                    request_budget: Instant::now() + Duration::from_millis(COUNT_TIMEOUT_MILLIS),
                    cancel: CancellationToken::new(),
                    span: &span,
                    attempt_index: 0,
                    session_id: None,
                    client_headers: ClientHeaders::default(),
                })
                .await
                .map_err(|_| CountFailure::Unavailable)?;
            Ok(answer.input_tokens)
        })
    }
}

/// Observes the calls complexity routers routed and stores their baseline comparison.
pub struct AutorouterBaselineRecorder<S> {
    store: S,
    snapshot: SnapshotHandle,
    counter: Arc<dyn BaselineCounter>,
    slots: Semaphore,
    counts: Mutex<CountCache>,
    fingerprint_key: Option<Zeroizing<[u8; 32]>>,
    epoch: Instant,
}

impl<S: AutorouterBaselineStore> AutorouterBaselineRecorder<S> {
    pub fn new(
        store: S,
        snapshot: SnapshotHandle,
        counter: Arc<dyn BaselineCounter>,
        fingerprint_key: Option<Zeroizing<[u8; 32]>>,
    ) -> AutorouterBaselineRecorder<S> {
        AutorouterBaselineRecorder {
            store,
            snapshot,
            counter,
            slots: Semaphore::new(COUNT_CONCURRENCY),
            counts: Mutex::new(CountCache::default()),
            fingerprint_key,
            epoch: Instant::now(),
        }
    }

    async fn record(&self, turn: SmartTurn) {
        let Some(observation) = self.observation_of(&turn).await else {
            return;
        };
        match self.store.record_observation(&observation).await {
            Ok(RecordOutcome::Recorded { revision }) => {
                tracing::debug!(request = %turn.request_id, revision, "autorouter baseline observation recorded");
            }
            Ok(RecordOutcome::Duplicate | RecordOutcome::Retired) => {}
            Err(error) => {
                tracing::warn!(request = %turn.request_id, %error, "autorouter baseline observation not stored");
            }
        }
    }

    /// The observation of a call, or `None` when the call is not one the comparison covers: not a
    /// Messages call, no baseline deployment, no usable session, no key, or a baseline deployment
    /// the snapshot no longer has.
    async fn observation_of(&self, turn: &SmartTurn) -> Option<NewObservation> {
        if turn.protocol != Protocol::Messages {
            return None;
        }
        let baseline_id = turn.decision.savings_baseline_deployment_id?;
        let session = turn.session_id.as_deref()?;
        let key = turn.principal.key?;
        let snapshot = self.snapshot.load();
        let owner = turn.router.owner_org;
        let baseline = deployment_of(&snapshot, owner, baseline_id)?;
        let scope = baseline::scope(
            &key.to_string(),
            session,
            &turn.router.name,
            &baseline_id.to_string(),
            &serde_json::to_value(&baseline.params).ok()?,
            &price_identity(&snapshot)?,
        )?;
        let observation = self.finalize(turn, &snapshot, &baseline).await;
        Some(NewObservation {
            request_id: turn.request_id.ulid(),
            scope,
            team: turn.principal.team,
            key: Some(key),
            router_group: turn.router.id,
            session_hash: bounded_session_id(session),
            initial_equivalent: observation.baseline_equivalent,
            started_at: turn.started_at,
            data: observation.data(),
        })
    }

    async fn finalize(
        &self,
        turn: &SmartTurn,
        snapshot: &Snapshot,
        baseline: &DeploymentRow,
    ) -> Observation {
        let started = turn.started_at.as_microsecond();
        let available = jiff::Timestamp::now().as_microsecond();
        let uncertain = |why: &'static str| Observation::uncertain(started, available, why);
        let served = turn
            .served_deployment
            .and_then(|id| deployment_of(snapshot, turn.router.owner_org, id));
        let provider = served.as_ref().map_or("", |row| row.provider.as_str());
        if !baseline::finalizes(provider, turn.status, turn.response.is_some()) {
            return uncertain(reason::INCOMPLETE_RESPONSE);
        }
        if baseline.provider != "anthropic" {
            return uncertain(reason::UNSUPPORTED_PROVIDER);
        }
        let usage = turn.response.as_ref().and_then(ObservedUsage::of_response);
        let (Some(selected), Some(caller)) = (turn.body.as_object(), &turn.caller_parameters)
        else {
            return Observation {
                usage,
                ..uncertain(reason::UNSUPPORTED_SETTINGS)
            };
        };
        let Some(projected) = baseline::baseline_request(selected, caller, &Map::new(), false)
        else {
            return Observation {
                usage,
                ..uncertain(reason::UNSUPPORTED_SETTINGS)
            };
        };
        let selected_digest = baseline::native_body_digest(selected);
        let baseline_digest = baseline::native_body_digest(&projected);
        let same = served.as_ref().is_some_and(|row| row.id == baseline.id)
            && selected_digest == baseline_digest;
        let plan = match self.count_plan(snapshot, baseline, &projected).await {
            Ok(plan) => plan,
            Err(why) => {
                return Observation {
                    usage,
                    ..uncertain(why)
                };
            }
        };
        Observation {
            version: Observation::VERSION,
            outcome: Outcome::Complete,
            baseline_equivalent: same,
            reason: None,
            started_at_micros: started,
            available_at_micros: available,
            selected_digest: Some(selected_digest),
            baseline_digest: Some(baseline_digest),
            usage,
            baseline_input_tokens: Some(plan.total_tokens),
            cache_plan: Some(plan),
        }
    }

    /// The cache plan of `projected` on the baseline deployment with the input tokens of the whole
    /// request and of every breakpoint prefix (the port of `count_cache_plan`): the thinking
    /// check against the catalog, then one count of the total and one per prefix, all in parallel
    /// under the recorder's slots and within one deadline. A refusal or a count that is missing is
    /// the reason the comparison is uncertain, never a zero.
    async fn count_plan(
        &self,
        snapshot: &Snapshot,
        baseline: &DeploymentRow,
        projected: &Map<String, Value>,
    ) -> Result<CountedCachePlan, &'static str> {
        let key = self
            .fingerprint_key
            .as_deref()
            .ok_or(reason::FINGERPRINT_KEY_UNAVAILABLE)?;
        let model = upstream_model_of(baseline, None);
        let body = Value::Object(baseline::count_body(projected, &model));
        let plan = cache_plan(&body, key).map_err(PlanRefusal::as_str)?;
        if plan.has_thinking() && !preserves_thinking_cache(snapshot, baseline, &model) {
            return Err(PlanRefusal::UnsupportedThinkingCacheSemantics.as_str());
        }
        let counting = async {
            let total = self.count(baseline, plan.full_body.clone());
            let prefixes =
                join_all(plan.breakpoints.iter().map(|boundary| {
                    self.count(baseline, with_model(&boundary.prefix_body, &model))
                }));
            futures_util::future::join(total, prefixes).await
        };
        let (total, prefixes) =
            tokio::time::timeout(Duration::from_millis(COUNT_TIMEOUT_MILLIS), counting)
                .await
                .map_err(|_| reason::TOKEN_COUNT_TIMEOUT)?;
        if let Some(why) = total
            .err()
            .or_else(|| prefixes.iter().find_map(|count| count.err()))
        {
            return Err(why);
        }
        let prefixes: Vec<Option<u64>> = prefixes.iter().map(|count| count.ok()).collect();
        plan.counted(total.ok(), &prefixes)
            .map_err(PlanRefusal::as_str)
    }

    /// The input tokens of the count request `body`: remembered for an hour by the digest of what
    /// is counted, at most eight counts at a time (the total and the prefixes of every comparison
    /// share the slots).
    async fn count(&self, baseline: &DeploymentRow, body: Value) -> Result<u64, &'static str> {
        let model = upstream_model_of(baseline, None);
        let key = baseline::digest(&json!([model, baseline.id.to_string(), body]));
        if let Some(tokens) = self.remembered(&key) {
            return Ok(tokens);
        }
        let request: CountTokensRequest =
            serde_json::from_value(body).map_err(|_| reason::UNSUPPORTED_SETTINGS)?;
        let _slot = self
            .slots
            .acquire()
            .await
            .map_err(|_| reason::TOKEN_COUNT_UNAVAILABLE)?;
        let tokens =
            self.counter.input_tokens(baseline, request).await.map_err(
                |failure| match failure {
                    CountFailure::Unsupported => reason::UNSUPPORTED_PROVIDER,
                    CountFailure::Unavailable => reason::TOKEN_COUNT_UNAVAILABLE,
                },
            )?;
        self.counts.lock().unwrap_or_else(|e| e.into_inner()).put(
            key,
            tokens,
            self.epoch.elapsed().as_secs(),
        );
        Ok(tokens)
    }

    fn remembered(&self, key: &str) -> Option<u64> {
        self.counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key, self.epoch.elapsed().as_secs())
    }
}

impl<S: AutorouterBaselineStore + 'static> SmartFeedback for AutorouterBaselineRecorder<S> {
    fn learn<'a>(&'a self, turn: SmartTurn) -> BoxFuture<'a, ()> {
        Box::pin(self.record(turn))
    }
}

/// A deployment of the router's own scope (its organization's, else the gateway's).
fn deployment_of(
    snapshot: &Snapshot,
    owner: Option<OrgId>,
    id: DeploymentId,
) -> Option<DeploymentRow> {
    owner
        .and_then(|org| snapshot.orgs.get(&org))
        .map(|config| config.deployments.as_slice())
        .unwrap_or_default()
        .iter()
        .chain(snapshot.global.deployments.iter())
        .find(|row| row.id == id)
        .cloned()
}

/// What the prices the baseline is priced at are a function of: the active catalog and the
/// overrides revision. `None` without an active catalog.
fn price_identity(snapshot: &Snapshot) -> Option<Value> {
    let catalog = snapshot.global.active_catalog.as_ref()?;
    Some(json!({
        "catalog": catalog.id.to_string(),
        "overrides": snapshot.global.overrides_revision,
    }))
}

/// `model` set on a prefix body, which a count asks for beside the blocks.
fn with_model(prefix_body: &Value, model: &str) -> Value {
    let mut body = prefix_body.clone();
    if let Some(object) = body.as_object_mut() {
        object.insert("model".to_owned(), Value::String(model.to_owned()));
    }
    body
}

/// Whether the catalog says `model` keeps thinking blocks in its prompt cache.
fn preserves_thinking_cache(snapshot: &Snapshot, deployment: &DeploymentRow, model: &str) -> bool {
    snapshot.catalog.as_deref().is_some_and(|catalog| {
        lookup(catalog, &deployment.provider, model).is_some_and(|entry| {
            entry
                .capabilities
                .supports
                .contains("thinking_cache_preservation")
        })
    })
}
