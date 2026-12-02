//! Routing for LiteLLM: decide which deployment serves a request, and drive retries, fallbacks
//! and cooldowns around the attempts.
//!
//! This crate defines the boundary `litellm.Router` is moving behind. Today the Python router in
//! `litellm/router.py` implements all of it; this crate is where the Rust core will implement the
//! same interface. Until then it holds this overview and nothing else, so the interface is written
//! down in code before either side changes.
//!
//! # The public surface
//! Code outside the router uses `litellm.Router` through two kinds of members and nothing else:
//! - The endpoint methods (`acompletion`, `aembedding`, `aresponses`, `aanthropic_messages`, the
//!   files, batches, assistants and vector store wrappers, 37 in all). Each is a thin wrapper over
//!   `call(op, request)`.
//! - Eight entry points: `registry()`, `settings()`, `health()`, `select()`, `apply()`,
//!   `observe()`, `register_plugin()` and `retire()`.
//!
//! Every other member that outside code uses today has a named replacement among those. The old
//! names stay available for about a month through a `DeprecatedRouterMembers` mixin, which
//! implements them over the entry points and warns on use. A CI check
//! (`tests/code_coverage_tests/router_surface_check.py`) keeps an allowlist of the members outside
//! code touches; the list may only shrink.
//!
//! # Structure
//! - `Registry`: the configured deployments, indexed by id, model group, alias, wildcard pattern
//!   and team. Immutable and versioned. Seven queries: `deployment(id)`, `deployments(filter)`,
//!   `names(filter)`, `resolve(name, scope)`, `group(name)`, `access_groups()` and
//!   `credentials(id)`. "Registry" is the router's view of what is configured; per-model pricing
//!   and capabilities are the model catalog (`litellm-model-catalog`), which the router reads
//!   through its dynamic config.
//! - `RouterConfig` / `RouterDynamicConfig`: everything the router needs to know, passed in. The
//!   router never reads process globals. Static config (model list, strategy, retry, timeout and
//!   cooldown policy, Redis settings, plugins) is fixed for the router's life. Dynamic config
//!   (pricing, model aliases, fallbacks, retry counts, callbacks) is a versioned snapshot read
//!   once per call.
//! - `Settings`: one typed, frozen view of the configuration a caller may read.
//! - `Health`: cooldowns, blocked deployments and usage, kept in shared cache keys so Python and
//!   Rust workers see the same state. `report(id, outcome)` records outcomes the router did not
//!   see itself (a health check, an interceptor that marks a deployment failed).
//! - `select(model, request)`: resolve a name, filter eligible deployments, pick one with the
//!   configured strategy, without calling it.
//! - `apply(changes)`: one `ChangeSet` (upserts, deletes, settings), applied atomically, producing
//!   a new registry version.
//! - `call(op, request)`: select, run the attempt, and retry or fall back until it succeeds or the
//!   policy is exhausted.
//!
//! # Hosts: the only boundary
//! The core reaches outside itself only through its hosts. A routing call runs on a
//! [`RouterHost`], and every attempt runs through `RouterHost::attempt`: the core picks the deployment, the host runs the call, the core records
//! the outcome. There is no second, "native" attempt path in the core. Which code runs an attempt
//! is the host's business:
//! - `PythonHost` (inside a Python process) builds the request for the picked deployment and calls
//!   `litellm.<op>`. It never calls back into a Python router.
//! - The gateway's host (`litellm-gateway-inference`) runs the request's own inference route
//!   against the picked deployment.
//!
//! A host is handed to each call, never kept by the router, so it may hold what one request owns:
//! the caller, the typed request. Its response and its own error are associated types the core
//! carries and hands back unread ([`RouterResponse`], [`CallError`]).
//!
//! The core trusts its config: it asks the host for whatever a setting needs, and a host that
//! does not answer a step fails the request that reached it. Whoever builds the router decides
//! which settings its host serves.
//!
//! The core builds its deployments and answers model-info queries through a [`RegistryHost`],
//! which has no request behind it ([`build`]): for each configured entry it finds the secret
//! references and asks `secrets`, then `validate`, `provider` and `added`. Outcomes recorded
//! outside a call (`health`, `report*`) need only the [`RouterCache`].
//!
//! Besides `attempt`, a host provides `select` for strategies and plugins not yet
//! ported, `allow_fallback` for access and budget checks, `refuses_fallbacks` for a chain's dict
//! targets, `sleep`, `observe` for routing events, and `cache`, a DualCache-style store that
//! holds all routing state under the same keys, encodings and TTLs the Python router uses. The
//! core writes cooldowns, allowed-fails counters and usage itself, through that cache.
//!
//! # Plugins
//! Routing strategies, pre-call checks and sub-routers (auto, complexity, quality, adaptive)
//! register through `register_plugin` and see a `RoutingContext` (registry, settings, health and
//! the current request), never the router itself.
//!
//! # Modules
//! - [`registry`]: deployments and their indices, `deployment_id`, `ChangeSet`.
//! - [`config`] / [`settings`]: static and dynamic config, and the frozen `Settings` view.
//! - [`cache`] / [`health`]: the shared routing cache, cooldowns and usage.
//! - [`select`]: resolve, filter chain, simple-shuffle.
//! - [`call`]: retries and fallbacks.
//! - [`reach`]: the groups a name can be served by and the host steps each one asks for.
//! - [`eligibility`]: the endpoints a deployment refuses to serve.
//! - [`precall`]: the `enable_pre_call_checks` filter.
//! - [`pre_call_checks`]: the `optional_pre_call_checks` the config has the core run itself.
//! - [`model_info`]: model info merged from the cost map, asked of the host at query time.
//! - [`host`]: the `RouterHost` and `RegistryHost` boundaries.

pub mod access;
pub mod build;
pub mod cache;
pub mod call;
pub mod config;
pub mod eligibility;
pub mod error;
pub mod fallback;
pub mod group_info;
pub mod health;
pub mod health_routing;
pub mod host;
pub mod host_index;
pub mod lookup;
pub mod mock;
pub mod model_info;
pub mod outcome;
pub mod pre_call_checks;
pub mod precall;
pub mod prerouting;
pub mod ptu;
pub mod reach;
pub mod registry;
pub mod resolve;
pub mod retry;
pub mod routing_groups;
pub mod routing_plugins;
pub mod select;
pub mod settings;
pub mod shape;
pub mod strategy;
pub mod weights;

use std::{
    ops::Deref,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;

pub use crate::{
    cache::{
        HealthState, InMemoryRouterCache, LimitCounter, LimitKind, Outcomes, RouterCache,
        UsageCounts, UsageWindow,
    },
    call::RouterResponse,
    config::{Op, RouterConfig, RouterDynamicConfig},
    error::{
        AttemptError, BilledResponse, ConfigError, Error, FailureKind, RaisedAt, RaisedBy, Refused,
    },
    health::{Clock, Health, Outcome, SystemClock},
    host::{
        Attempt, AttemptFailure, Blocked, BuildPath, Built, CacheReads, CallError,
        CallbackFiltered, DeploymentBuildCall, Modalities, Provided, Raised, RegistryHost,
        RetryCause, RouterEvent, RouterHost, RouterRequest, RoutingContext, SecretAt, SecretRef,
        SelectStage, Served, TokenUsage, TokensUsed,
    },
    outcome::{OutcomeCallbacks, OutcomeWrite},
    prerouting::{PreRoute, PreRouted},
    reach::{HostStep, Reached},
    registry::{
        ChangeSet, Deployment, DeploymentSpec, Registry, RegistryVersion, ServedModel,
        parse_model_name,
    },
    select::{Randomness, SeededRandomness, ThreadRandomness},
    settings::Settings,
};
use crate::{
    health::{GroupShape, routing_group_has_alternatives, team_model_has_alternatives},
    select::SelectInputs,
};

/// The registry and settings one call reads, swapped atomically by `apply`.
pub(crate) struct RouterStateSnapshot {
    pub registry: Arc<Registry>,
    pub settings: Arc<Settings>,
}

impl RouterStateSnapshot {
    /// `_get_routing_context` for a pick of `name`: unless the request overrides the strategy,
    /// a stale member map naming a group no longer configured raises `KeyError(group)`.
    pub(crate) fn missing_routing_group(
        &self,
        request: &RouterRequest,
        name: &str,
    ) -> Result<(), Error> {
        if strategy::request_override(request.routing_strategy.as_ref()).is_some() {
            return Ok(());
        }
        match self.registry.missing_member_group(name) {
            Some(group) => Err(Error::MissingRoutingGroup {
                group: group.to_owned(),
            }),
            None => Ok(()),
        }
    }
}

pub(crate) struct Core {
    rng: Arc<dyn Randomness>,
    clock: Arc<dyn Clock>,
    config: RouterConfig,
    snapshot: ArcSwap<RouterStateSnapshot>,
    writer: Mutex<()>,
    retired: AtomicBool,
}

/// One call into the router: the core's state, the host this call runs on, and the host's own
/// errors behind the attempts that failed so far.
pub(crate) struct Call<'a, H: RouterHost> {
    core: &'a Core,
    pub(crate) host: &'a H,
    raised: Mutex<Vec<Option<Raised<H::Failure>>>>,
}

impl<'a, H: RouterHost> Call<'a, H> {
    pub(crate) fn new(core: &'a Core, host: &'a H) -> Self {
        Self {
            core,
            host,
            raised: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn health(&self) -> Health<'a, H::Cache> {
        Health::new(self.host.cache(), self.core.clock.clone())
    }

    /// The error a failed attempt stands for, naming the slot its host error is kept in with the
    /// deployment the attempt ran on.
    pub(crate) fn record_attempt_failure(
        &self,
        failure: AttemptFailure<H::Failure>,
        deployment_id: Option<&str>,
    ) -> Error {
        let mut raised = self.raised.lock();
        let slot = RaisedAt(raised.len());
        let (failure, error) = match failure {
            AttemptFailure::Failed { facts, raised: own } => (
                own,
                Error::Attempt {
                    failure: facts,
                    raised_by: RaisedBy::Host(slot),
                },
            ),
            AttemptFailure::Refused(own) => (own, Error::Refused(slot)),
        };
        raised.push(Some(Raised {
            failure,
            deployment_id: deployment_id.map(str::to_owned),
        }));
        error
    }

    /// The error the call ends on, with the host error behind it when an attempt raised it.
    pub(crate) fn take_call_error(&self, error: Error) -> Box<CallError<H::Failure>> {
        let slot = match &error {
            Error::Attempt {
                raised_by: RaisedBy::Host(slot),
                ..
            }
            | Error::Refused(slot) => Some(*slot),
            _ => None,
        };
        let raised =
            slot.and_then(|RaisedAt(slot)| self.raised.lock().get_mut(slot).and_then(Option::take));
        Box::new(CallError { error, raised })
    }
}

impl<H: RouterHost> Deref for Call<'_, H> {
    type Target = Core;

    fn deref(&self) -> &Core {
        self.core
    }
}

/// How a reported failure is recorded.
#[derive(Clone, Debug, Default)]
pub struct FailureReport {
    /// Cool down for the deployment's own `cooldown_time` (then the provider's retry-after),
    /// as the failure callback does, rather than the router default.
    pub deployment_cooldown: bool,
    /// The `cooldown_time` the failed call's own params carried (`model_info`, then
    /// `litellm_params`), which wins over the provider's retry-after for a callback report.
    pub cooldown_time: Option<f64>,
    /// Count the failure only: its status is one no cooldown rule reads (an empty status).
    pub count_only: bool,
    /// The model group the request was for, whose fallbacks keep a lone deployment cooling.
    pub requested_group: Option<String>,
    /// The failed call was a batch, file, fine-tuning, vector store, or container call
    /// ([`RouterRequest::batch_api`]), which the group's deployments serving only batches could
    /// also have taken.
    pub batch_api: bool,
    /// Cool down without counting the failure (`set_cooldown_deployments` alone).
    pub uncounted: bool,
    /// Also count the failed request against the deployment's per-minute requests
    /// (`async_deployment_callback_on_failure`).
    pub counts_request: bool,
    /// The model the request's usage is keyed by (metadata's `deployment`, which a wildcard route
    /// fills), when it is not the deployment's own.
    pub usage_model: Option<String>,
    /// The failure callbacks of a logged failure; a report no callback makes keeps the default.
    pub callbacks: OutcomeCallbacks,
}

/// How a reported success is recorded.
#[derive(Clone, Debug, Default)]
pub struct SuccessReport {
    /// See [`host::Served::tracks_usage`].
    pub tracks_usage: Option<bool>,
    /// See [`FailureReport::usage_model`].
    pub usage_model: Option<String>,
    /// See [`FailureReport::callbacks`].
    pub callbacks: OutcomeCallbacks,
}

impl Core {
    /// A failure reported against `id`: counted, then cooled down by the rules. Returns the
    /// cooldown applied, if any.
    pub(crate) async fn reported_failure<C: RouterCache>(
        &self,
        snapshot: &RouterStateSnapshot,
        cache: &C,
        id: &str,
        failure: &AttemptError,
        report: &FailureReport,
    ) -> Result<Option<std::time::Duration>, Error> {
        let health = Health::new(cache, self.clock.clone());
        if !report.uncounted && !failure.outside_deployment {
            health.count_failure(id).await?;
        }
        let Some(deployment) = snapshot.registry.deployment(id) else {
            return Ok(None);
        };
        if report.counts_request {
            health
                .count_failed_request(&deployment, report.usage_model.as_deref())
                .await?;
        }
        if failure.outside_deployment {
            return Ok(None);
        }
        // An empty status is no cooldown (`_is_cooldown_required`), unless the deployment's
        // own policy names the error.
        if report.count_only
            && crate::health::deployment_allowed_fails(
                deployment.model_info.allowed_fails_policy.as_ref(),
                failure,
            )
            .is_none()
        {
            return Ok(None);
        }
        let cooldown = if report.deployment_cooldown {
            report
                .cooldown_time
                .filter(|seconds| *seconds >= 0.0)
                .and_then(|seconds| std::time::Duration::try_from_secs_f64(seconds).ok())
                .or(failure.retry_after)
                .unwrap_or(snapshot.settings.cooldown_time)
        } else {
            snapshot.settings.cooldown_time
        };
        let has_fallback_group = snapshot
            .settings
            .dynamic
            .fallback_targets(&[report
                .requested_group
                .as_deref()
                .unwrap_or(&deployment.model_name)])
            .is_some();
        let shape = GroupShape::of_failure(report.batch_api, has_fallback_group, |batch_call| {
            snapshot
                .registry
                .group(&deployment.model_name)
                .is_some_and(|group| deployment.peers_in(&group, batch_call) == 1)
                && !report.requested_group.as_deref().is_some_and(|group| {
                    routing_group_has_alternatives(
                        &snapshot.registry,
                        group,
                        &deployment,
                        batch_call,
                    )
                })
                && !team_model_has_alternatives(&snapshot.registry, &deployment, batch_call)
        });
        health
            .cool_down_after(&snapshot.settings, &deployment, shape, failure, cooldown)
            .await
    }
}

/// Builds a [`Router`], with test seams.
pub struct RouterBuilder {
    config: RouterConfig,
    dynamic: RouterDynamicConfig,
    rng: Arc<dyn Randomness>,
    clock: Arc<dyn Clock>,
}

impl RouterBuilder {
    #[must_use]
    pub fn randomness(self, rng: Arc<dyn Randomness>) -> Self {
        Self { rng, ..self }
    }

    #[must_use]
    pub fn clock(self, clock: Arc<dyn Clock>) -> Self {
        Self { clock, ..self }
    }

    pub fn build(self) -> Result<Router, ConfigError> {
        let registry = Registry::build(
            self.config.model_list.clone(),
            self.dynamic.model_alias_map.clone(),
            self.config.routing_groups.clone(),
        )?
        .with_member_groups(self.config.routing_group_members.clone());
        let settings = Settings::new(&self.config, Arc::new(self.dynamic));
        let core = Core {
            clock: self.clock,
            rng: self.rng,
            config: self.config,
            snapshot: ArcSwap::from_pointee(RouterStateSnapshot {
                registry: Arc::new(Registry::default()),
                settings: Arc::new(settings.clone()),
            }),
            writer: Mutex::new(()),
            retired: AtomicBool::new(false),
        };
        core.snapshot.store(Arc::new(RouterStateSnapshot {
            registry: Arc::new(registry),
            settings: Arc::new(settings),
        }));
        Ok(Router {
            core: Arc::new(core),
        })
    }
}

/// The router: the entry points `litellm.Router` delegates to.
#[derive(Clone)]
pub struct Router {
    core: Arc<Core>,
}

impl Router {
    pub fn new(config: RouterConfig, dynamic: RouterDynamicConfig) -> Result<Self, ConfigError> {
        Self::builder(config, dynamic).build()
    }

    pub fn builder(config: RouterConfig, dynamic: RouterDynamicConfig) -> RouterBuilder {
        RouterBuilder {
            config,
            dynamic,
            rng: Arc::new(ThreadRandomness),
            clock: Arc::new(SystemClock),
        }
    }

    fn live(&self) -> Result<(), Error> {
        if self.core.retired.load(Ordering::Acquire) {
            return Err(Error::Retired);
        }
        Ok(())
    }

    /// Select, run the attempt, and retry or fall back until it succeeds or the policy is
    /// exhausted.
    pub async fn call<H: RouterHost>(
        &self,
        host: &H,
        op: Op,
        request: RouterRequest,
    ) -> Result<RouterResponse<H::Response>, Box<CallError<H::Failure>>> {
        self.live()?;
        let call = Call::new(&self.core, host);
        call.call(op, Arc::new(request))
            .await
            .map_err(|error| call.take_call_error(error))
    }

    /// Resolve, filter and pick a deployment without calling it.
    pub async fn select<H: RouterHost>(
        &self,
        host: &H,
        op: &Op,
        request: &RouterRequest,
    ) -> Result<Arc<Deployment>, Error> {
        self.live()?;
        let call = Call::new(&self.core, host);
        let snapshot = self.core.snapshot.load_full();
        routing_plugins::refuse_sync_pick(
            snapshot.settings.routing_plugins,
            &snapshot.settings.routing_strategy,
            request,
        )?;
        let routed = call
            .pre_routed(PreRoute {
                op,
                request,
                name: &request.model,
                fallback_depth: 0,
                retry: 0,
            })
            .await?;
        let name = match routed {
            PreRouted::Model(name) | PreRouted::Bound { model: name, .. } => name,
            PreRouted::Deployment(deployment) => return Ok(deployment),
        };
        snapshot.missing_routing_group(request, &name)?;
        let candidates = call
            .select_candidates(&snapshot, op, request, &name, &SelectInputs::default())
            .await?;
        // An empty candidate list names what the request could route to before the cooldown filter.
        if candidates.healthy.is_empty() && !candidates.kind.is_single() {
            return Err(candidates.none_healthy(&snapshot.registry));
        }
        call.pick(&snapshot, op, request, &candidates).await
    }

    /// The deployments a pick for `request` would choose among: resolved, team- and
    /// cooldown-filtered, through the plugins and the lowest `order`.
    pub async fn healthy<H: RouterHost>(
        &self,
        host: &H,
        op: &Op,
        request: &RouterRequest,
    ) -> Result<select::Candidates, Error> {
        self.live()?;
        let snapshot = self.core.snapshot.load_full();
        let candidates = Call::new(&self.core, host)
            .select_candidates(
                &snapshot,
                op,
                request,
                &request.model,
                &SelectInputs::default(),
            )
            .await?;
        // `_core_async_get_healthy_deployments` raises when nothing is left.
        if candidates.healthy.is_empty() {
            return Err(candidates.none_healthy(&snapshot.registry));
        }
        Ok(candidates)
    }

    pub fn registry(&self) -> Arc<Registry> {
        self.core.snapshot.load().registry.clone()
    }

    pub fn settings(&self) -> Arc<Settings> {
        self.core.snapshot.load().settings.clone()
    }

    /// The routing state `cache` holds, read and written by this router's clock.
    pub fn health<'a, C: RouterCache>(&self, cache: &'a C) -> Health<'a, C> {
        Health::new(cache, self.core.clock.clone())
    }

    /// Record an outcome the router did not see itself, such as a health check. Returns whether
    /// the deployment was cooled down.
    pub async fn report<C: RouterCache>(
        &self,
        cache: &C,
        id: &str,
        outcome: Outcome,
    ) -> Result<bool, Error> {
        match outcome {
            Outcome::Success { used } => self
                .report_success(cache, id, used, None, SuccessReport::default())
                .await
                .map(|_| false),
            Outcome::Failure(failure) => self
                .report_failure(cache, id, &failure, FailureReport::default())
                .await
                .map(|cooldown| cooldown.is_some()),
        }
    }

    /// `async_admit_deployment_turn`'s checks: a later turn of a Responses websocket open on
    /// `deployment_id` is admitted on `input_tokens`, as an attempt on it is. The reservation (of nothing) names the
    /// windows its usage is charged to when the turn finishes; `None` without io token limits.
    pub async fn admit_io_turn<C: RouterCache>(
        &self,
        cache: &C,
        deployment_id: &str,
        input_tokens: u64,
    ) -> Result<Option<pre_call_checks::IoReservation>, Error> {
        let snapshot = self.core.snapshot.load_full();
        let Some(deployment) = snapshot.registry.deployment(deployment_id) else {
            return Err(Error::UnknownModel {
                model: deployment_id.to_owned(),
            });
        };
        let admitted = self
            .core
            .config
            .pre_call_checks
            .admit(
                cache,
                &deployment,
                pre_call_checks::Admission::Turn { input_tokens },
                self.core.clock.now(),
            )
            .await?;
        Ok(admitted.io_reservation().cloned())
    }

    /// Settles an io token reservation a deferred stream's host held until the stream ended: on the
    /// split of the tokens it `used`, kept when they have none, and handed back when the stream
    /// `failed` having used none. The stream's tokens are logged apart from it (`report_success`).
    pub async fn settle_io<C: RouterCache>(
        &self,
        cache: &C,
        reservation: &pre_call_checks::IoReservation,
        used: Option<TokensUsed>,
        failed: bool,
    ) {
        let admitted = pre_call_checks::Admitted::reserved(reservation.clone());
        let settled = match (used, failed) {
            (Some(used), _) => pre_call_checks::Settled::StreamEnded {
                admitted: &admitted,
                used,
            },
            (None, true) => pre_call_checks::Settled::Unbilled(&admitted),
            (None, false) => return,
        };
        self.core
            .config
            .pre_call_checks
            .settle(cache, settled, self.core.clock.now())
            .await;
    }

    /// A success a logging callback saw (`deployment_callback_on_success`), or a stream's that
    /// ended: counted for a configured deployment, with its tokens and request when it tracks
    /// usage. `counted` is the part of `used` its attempt already counted along with its request,
    /// so only the rest is added; the checks' token windows settle on all of `used`, since an
    /// attempt that reports its success later settles nothing itself. Returns the window it added
    /// usage to (`_increment_deployment_usage`), else `None`.
    pub async fn report_success<C: RouterCache>(
        &self,
        cache: &C,
        id: &str,
        used: Option<TokensUsed>,
        counted: Option<u64>,
        report: SuccessReport,
    ) -> Result<Option<UsageWindow>, Error> {
        report
            .callbacks
            .record(
                OutcomeWrite::Success,
                self.reported_success(cache, id, used, counted, &report),
            )
            .await
    }

    async fn reported_success<C: RouterCache>(
        &self,
        cache: &C,
        id: &str,
        used: Option<TokensUsed>,
        counted: Option<u64>,
        report: &SuccessReport,
    ) -> Result<Option<UsageWindow>, Error> {
        let snapshot = self.core.snapshot.load_full();
        let Some(deployment) = snapshot.registry.deployment(id) else {
            return Ok(None);
        };
        self.settle_used(cache, &deployment, used).await;
        let health = self.health(cache);
        health.count_success(id).await?;
        if !report
            .tracks_usage
            .unwrap_or_else(|| deployment.tracks_usage())
        {
            return Ok(None);
        }
        let total = used.map_or(0, |used| used.total);
        let (tokens, requests) = match counted {
            Some(counted) => (total.saturating_sub(counted), 0.0),
            None => (total, 1.0),
        };
        health
            .add_usage(
                &deployment,
                report.usage_model.as_deref(),
                tokens as f64,
                requests,
            )
            .await
    }

    /// `sync_deployment_callback_on_success`: count a success against `id`, configured or not,
    /// and settle the checks' token windows on what a sync stream that ended `used`. Returns
    /// whether it counted one.
    pub async fn count_success<C: RouterCache>(
        &self,
        cache: &C,
        id: &str,
        used: Option<TokensUsed>,
        callbacks: OutcomeCallbacks,
    ) -> Result<bool, Error> {
        if let Some(deployment) = self.core.snapshot.load().registry.deployment(id) {
            self.settle_used(cache, &deployment, used).await;
        }
        callbacks
            .record(OutcomeWrite::Success, async {
                self.health(cache).count_success(id).await.map(|()| true)
            })
            .await
    }

    /// Settle total tokens from a finished Responses websocket turn on its opened deployment.
    pub async fn settle_turn_usage<C: RouterCache>(
        &self,
        cache: &C,
        deployment_id: &str,
        total_tokens: u64,
    ) {
        let Some(deployment) = self.core.snapshot.load().registry.deployment(deployment_id) else {
            return;
        };
        let used = TokensUsed {
            total: total_tokens,
            split: None,
        };
        self.settle_used(cache, &deployment, Some(used)).await;
    }

    /// The `settle` stage of the checks the core runs, for tokens an attempt did not settle itself.
    async fn settle_used<C: RouterCache>(
        &self,
        cache: &C,
        deployment: &Deployment,
        used: Option<TokensUsed>,
    ) {
        let Some(used) = used else {
            return;
        };
        self.core
            .config
            .pre_call_checks
            .settle(
                cache,
                pre_call_checks::Settled::LoggedUsage {
                    deployment,
                    admitted: None,
                    used,
                },
                self.core.clock.now(),
            )
            .await;
    }

    /// A failure the router did not see itself: counted against `id` (known or not), then
    /// cooled down by the rules (`record_failure`, `deployment_callback_on_failure`). Returns the
    /// cooldown applied, if any.
    pub async fn report_failure<C: RouterCache>(
        &self,
        cache: &C,
        id: &str,
        failure: &AttemptError,
        report: FailureReport,
    ) -> Result<Option<std::time::Duration>, Error> {
        report
            .callbacks
            .record(
                OutcomeWrite::Failure,
                self.core.reported_failure(
                    &self.core.snapshot.load_full(),
                    cache,
                    id,
                    failure,
                    &report,
                ),
            )
            .await
    }

    /// Apply one change set atomically and return the new registry version.
    pub fn apply(&self, changes: ChangeSet) -> Result<RegistryVersion, ConfigError> {
        let _writer = self.core.writer.lock();
        let current = self.core.snapshot.load_full();
        let aliases = changes
            .settings
            .as_ref()
            .map(|dynamic| dynamic.model_alias_map.clone());
        let registry = current.registry.apply(&changes, aliases)?;
        let settings = match changes.settings {
            Some(dynamic) => Settings::new(&self.core.config, Arc::new(dynamic)),
            None => Settings::clone(&current.settings),
        };
        let version = registry.version();
        self.core.snapshot.store(Arc::new(RouterStateSnapshot {
            registry: Arc::new(registry),
            settings: Arc::new(settings),
        }));
        Ok(version)
    }

    /// `get_router_model_info` for one deployment, its cost-map reads asked of the host now
    /// ([`model_info::router_model_info`]).
    pub async fn router_model_info<H: RegistryHost>(
        &self,
        host: &H,
        query: &model_info::RouterModelInfoQuery,
    ) -> Result<Option<model_info::MergedModelInfo>, Error> {
        model_info::router_model_info(host, query).await
    }

    /// `_set_model_group_info` for the deployments `query` names ([`group_info::model_group_info`]).
    pub async fn model_group_info<H: RegistryHost>(
        &self,
        host: &H,
        query: &group_info::GroupInfoQuery,
    ) -> Result<Option<group_info::GroupInfo>, Error> {
        group_info::model_group_info(host, query).await
    }

    /// `get_configured_token_limits` for deployment `id` ([`group_info::configured_token_limits`]).
    pub async fn configured_token_limits<H: RegistryHost>(
        &self,
        host: &H,
        id: serde_json::Value,
        configured: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(Option<i64>, Option<i64>), Error> {
        group_info::configured_token_limits(host, id, configured).await
    }

    /// `get_model_listing_info` over a listed name's deployments ([`group_info::model_listing_info`]).
    pub async fn model_listing_info<H: RegistryHost>(
        &self,
        host: &H,
        deployments: &[serde_json::Value],
    ) -> Result<group_info::ListingInfo, Error> {
        group_info::model_listing_info(host, deployments).await
    }

    /// `get_deployment_model_info` for deployment `model_id` serving `model_name`
    /// ([`model_info::deployment_model_info`]).
    pub async fn deployment_model_info<H: RegistryHost>(
        &self,
        host: &H,
        model_id: &str,
        model_name: &serde_json::Value,
    ) -> Result<Option<serde_json::Map<String, serde_json::Value>>, Error> {
        model_info::deployment_model_info(host, model_id, model_name).await
    }

    /// Build `entries` through the host ([`build::build`]), installing each deployment it
    /// accepts as soon as it does, as `install` says: a replace empties the registry first (and
    /// takes `set_model_list`'s `model_names` once every entry is built), an append or upsert
    /// adds at the end. When a step fails, what was installed before it stays, as the Python
    /// router keeps the deployments it added before the one that raised.
    ///
    /// The build installs into a registry of its own, indexed in place, and serves it once it
    /// ends (or fails), so n deployments build in O(n). A write that lands while it runs (a step
    /// answer that applies a changeset) is kept: what the build installed is added over it.
    pub async fn build<H: RegistryHost>(
        &self,
        host: &H,
        path: BuildPath,
        entries: Vec<serde_json::Map<String, serde_json::Value>>,
        resolve_secrets: bool,
        install: build::Install,
    ) -> Result<Vec<build::BuiltDeployment>, Error> {
        let model_names: Vec<String> = entries
            .iter()
            .map(|entry| match entry.get("model_name") {
                Some(serde_json::Value::String(name)) => name.clone(),
                None | Some(serde_json::Value::Null) => "None".to_owned(),
                Some(other) => other.to_string(),
            })
            .collect();
        let replace = install == build::Install::Replace;
        let base = self.core.snapshot.load_full().registry.clone();
        let mut working = if replace {
            base.to_empty()
        } else {
            Registry::clone(&base)
        };
        let mut installed: Vec<DeploymentSpec> = Vec::new();
        let add = path == BuildPath::Add;
        let built = build::build(host, path, entries, resolve_secrets, |deployment| {
            working.install_built(deployment.spec.clone(), add, install)?;
            installed.push(deployment.spec.clone());
            Ok(())
        })
        .await;
        if built.is_ok() && replace && path == BuildPath::Create {
            working.set_model_names(model_names);
        }
        self.serve_built(&base, working, installed, add, install)?;
        built
    }

    /// Serve the registry a build made from `base`. When another write replaced `base` while
    /// the build ran, the build's deployments are added over that write instead.
    fn serve_built(
        &self,
        base: &Arc<Registry>,
        built: Registry,
        installed: Vec<DeploymentSpec>,
        add: bool,
        install: build::Install,
    ) -> Result<(), ConfigError> {
        let _writer = self.core.writer.lock();
        let current = self.core.snapshot.load_full();
        let registry = if Arc::ptr_eq(&current.registry, base) {
            built
        } else {
            let mut next = Registry::clone(&current.registry);
            for spec in installed {
                next.install_built(spec, add, install)?;
            }
            next
        };
        self.core.snapshot.store(Arc::new(RouterStateSnapshot {
            registry: Arc::new(registry),
            settings: current.settings.clone(),
        }));
        Ok(())
    }

    /// Keep the providers `from`'s host resolved for the deployments this router serves too (a
    /// router rebuilt over the same deployments for new static settings).
    pub fn adopt_providers(&self, from: &Self) {
        let _writer = self.core.writer.lock();
        let current = self.core.snapshot.load_full();
        let registry = current
            .registry
            .with_providers_of(&from.core.snapshot.load().registry);
        self.core.snapshot.store(Arc::new(RouterStateSnapshot {
            registry: Arc::new(registry),
            settings: current.settings.clone(),
        }));
    }

    /// Stop serving: every later call and selection fails with [`Error::Retired`].
    pub fn retire(&self) {
        self.core.retired.store(true, Ordering::Release);
    }
}
