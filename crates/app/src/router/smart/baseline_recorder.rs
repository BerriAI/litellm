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

use futures_util::future::BoxFuture;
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

use super::hook::{SmartFeedback, SmartTurn};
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
    epoch: Instant,
}

impl<S: AutorouterBaselineStore> AutorouterBaselineRecorder<S> {
    pub fn new(
        store: S,
        snapshot: SnapshotHandle,
        counter: Arc<dyn BaselineCounter>,
    ) -> AutorouterBaselineRecorder<S> {
        AutorouterBaselineRecorder {
            store,
            snapshot,
            counter,
            slots: Semaphore::new(COUNT_CONCURRENCY),
            counts: Mutex::new(CountCache::default()),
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
        let (baseline_input_tokens, why) = match self.count(baseline, &projected).await {
            Ok(tokens) => (Some(tokens), None),
            Err(why) => (None, Some(why)),
        };
        Observation {
            version: Observation::VERSION,
            outcome: Outcome::Complete,
            baseline_equivalent: same,
            reason: why,
            started_at_micros: started,
            available_at_micros: available,
            selected_digest: Some(selected_digest),
            baseline_digest: Some(baseline_digest),
            usage,
            baseline_input_tokens,
        }
    }

    /// The input tokens of `projected` on the baseline deployment: remembered for an hour by the
    /// digest of what is counted, at most eight counts at a time, all within the count deadline.
    async fn count(
        &self,
        baseline: &DeploymentRow,
        projected: &Map<String, Value>,
    ) -> Result<u64, &'static str> {
        let model = upstream_model_of(baseline, None);
        let body = Value::Object(baseline::count_body(projected, &model));
        let key = baseline::digest(&json!([model, baseline.id.to_string(), body]));
        if let Some(tokens) = self.remembered(&key) {
            return Ok(tokens);
        }
        let request: CountTokensRequest =
            serde_json::from_value(body).map_err(|_| reason::UNSUPPORTED_SETTINGS)?;
        let counting = async {
            let _slot = self
                .slots
                .acquire()
                .await
                .map_err(|_| reason::TOKEN_COUNT_UNAVAILABLE)?;
            self.counter
                .input_tokens(baseline, request)
                .await
                .map_err(|failure| match failure {
                    CountFailure::Unsupported => reason::UNSUPPORTED_PROVIDER,
                    CountFailure::Unavailable => reason::TOKEN_COUNT_UNAVAILABLE,
                })
        };
        let tokens = tokio::time::timeout(Duration::from_millis(COUNT_TIMEOUT_MILLIS), counting)
            .await
            .map_err(|_| reason::TOKEN_COUNT_TIMEOUT)??;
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
