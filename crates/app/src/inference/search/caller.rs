//! Serving a search request (design §8.23.9): the tool a name means for the caller, its price,
//! the admission of the billed queries and the call to the provider that serves the tool. The
//! call is judged by the tool, not by a model group, so it never enters the model pipeline.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{PRICE_MISSING, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::money::Quantity;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::router::error_class::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::router::retry::{RetryPolicy, next_delay};
use litellm_domain::router::timeouts::Timeouts;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::billing::OperationKey;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::platform::{AgentScope, SearchToolRepo, StoredSearchTool};
use litellm_ports::provider::{
    Call, ClientHeaders, DeploymentView, PriceLookup, ProviderId, ProviderRegistry,
    ResolvedCredentials, UpstreamError, within_request,
};
use litellm_ports::search::SearchProvider;
use litellm_ports::telemetry::ShapeLabel;
use litellm_protocol::search::{Request, Response};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use url::Url;

use super::SearchToolError;
use super::service::SearchToolService;
use crate::admission::{AdmissionShape, CallPlan, PlannedOp};
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::media::refuse_references;
use crate::inference::settle::{OwnedPricing, completed, failed_item, settle_with_retries};
use crate::inference::{CallAdmission, CredentialResolver};

/// The catalog model a search provider's per-query price is filed under.
pub const SEARCH_PRICE_MODEL: &str = "search";
/// The most queries one request may carry; a request above it is refused, never trimmed.
pub const MAX_QUERIES: u64 = 5;
/// The most results one request may ask for; a request above it is refused, never trimmed.
pub const MAX_RESULTS: u32 = 20;

const TOOL_NAME_FIELD: &str = "search_tool_name";
const OVERRIDE_FIELDS: [&str; 3] = ["search_provider", "api_key", "api_base"];
const PROSE_FIELDS: [&str; 2] = ["query", "search_domain_filter"];
const API_BASE: &str = "api_base";

/// The jitter factor of a retry delay (1.0): the backoff as the policy states it.
const NO_JITTER_PERMILLE: u16 = 1000;

pub const SEARCH_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::Search,
    counts_rpm: true,
    counts_tpm: false,
    counts_concurrency: true,
    billable: true,
    checks_model_access: false,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchCallConfig {
    pub settle_retries: u32,
    pub timeout: Duration,
}

impl Default for SearchCallConfig {
    fn default() -> SearchCallConfig {
        SearchCallConfig {
            settle_retries: 3,
            timeout: Duration::from_secs(30),
        }
    }
}

pub struct SearchCallParts<R, G> {
    pub tools: Arc<SearchToolService<R, G>>,
    pub providers: Arc<ProviderRegistry>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub prices: Arc<dyn PriceLookup>,
    pub admission: Arc<dyn CallAdmission>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
    pub tasks: TaskTracker,
    pub cfg: SearchCallConfig,
    /// The retry counts and backoff the router uses; a search retries within them (§8.23.9).
    pub retry: RetryPolicy,
}

pub struct SearchRequest {
    pub name: Option<String>,
    pub request: Request,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
}

pub struct SearchReply {
    pub ratelimit: Option<RateLimitHeaders>,
    pub response: Response,
}

impl std::fmt::Debug for SearchReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchReply").finish_non_exhaustive()
    }
}

/// How one tool's attempt failed: the error the caller gets if no fallback follows, and whether
/// the failure was an upstream one the provider provably did not bill.
struct Failed {
    error: AppError,
    unbilled_upstream: bool,
}

impl From<AppError> for Failed {
    fn from(error: AppError) -> Failed {
        Failed {
            error,
            unbilled_upstream: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolListing {
    pub name: String,
    pub provider: String,
    pub info: serde_json::Map<String, serde_json::Value>,
}

/// What the HTTP edge of the search routes calls, behind one trait so that a route group holds
/// one service type.
pub trait SearchCalls: Send + Sync + 'static {
    fn search(
        &self,
        principal: &Principal,
        request: SearchRequest,
    ) -> impl Future<Output = Result<SearchReply, AppError>> + Send;

    fn tools(
        &self,
        principal: &Principal,
    ) -> impl Future<Output = Result<Vec<ToolListing>, AppError>> + Send;
}

pub struct SearchCaller<R, G> {
    p: Arc<SearchCallParts<R, G>>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn unavailable(event: &'static str) -> AppError {
    tracing::error!(event);
    AppError::Internal("search is unavailable")
}

fn scope_of(principal: &Principal) -> AgentScope {
    AgentScope {
        org: principal.org,
        team: Some(principal.team),
        project: principal.project,
    }
}

fn tool_error(error: SearchToolError) -> AppError {
    match error {
        SearchToolError::NotFound => AppError::NotFound,
        other => {
            tracing::error!(event = "search_tool_lookup_failed", %other);
            AppError::Internal("search is unavailable")
        }
    }
}

fn units_of(queries: u64) -> Usage {
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    usage.service.insert(
        ServiceUnit::SearchQueries { tier: None },
        Quantity::from_u64(queries),
    );
    usage
}

pub(super) fn price_version(snapshot: &SnapshotHandle) -> Result<PriceVersion, AppError> {
    let snapshot = snapshot.load();
    let catalog = snapshot
        .global
        .active_catalog
        .as_ref()
        .ok_or(AppError::Admission(
            crate::admission::AdmissionFailure::NotReady,
        ))?;
    Ok(PriceVersion {
        catalog: catalog.id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    })
}

/// The upper bound of `queries` under the tool's catalog price. A provider the catalog does not
/// price, or prices in bands the request cannot select, is refused before any reservation: the
/// data plane is never reachable unpriced.
pub(super) fn priced(
    prices: &dyn PriceLookup,
    tool: &StoredSearchTool,
    version: &PriceVersion,
    queries: u64,
    at: jiff::Timestamp,
) -> Result<(UpperBound, OwnedPricing), AppError> {
    let unpriced = |reason: &'static str| {
        AppError::Admission(crate::admission::AdmissionFailure::Unboundable(
            Unboundable {
                unit: "search_queries",
                reason,
            },
        ))
    };
    let entry = prices
        .model_at(
            version,
            &ProviderId(tool.provider.clone()),
            SEARCH_PRICE_MODEL,
            at,
        )
        .ok_or_else(|| unpriced(PRICE_MISSING))?;
    let ctx = PricingContext {
        at,
        explicit_cache: false,
        price_version: *version,
    };
    let bound = price_upper_bound(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &units_of(queries),
        &ctx,
    )
    .map_err(|error| unpriced(error.reason))?;
    Ok((bound, OwnedPricing::new(Some(entry.as_ref()), at, *version)))
}

pub(super) fn api_base(tool: &StoredSearchTool) -> Option<Url> {
    tool.params
        .get(API_BASE)
        .and_then(serde_json::Value::as_str)
        .and_then(|text| Url::parse(text).ok())
}

/// The one deployment a tool stands for: never stored, built for the call from the tool, so a
/// tool cannot be reached as a model and carries no host identity of an organization.
pub(super) fn deployment_of(tool: &StoredSearchTool, base_url: Url) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(tool.id.ulid()),
        model_group_id: ModelGroupId::new(tool.id.ulid()),
        owner_org: tool.owner_org,
        provider: tool.provider.clone(),
        endpoint: Endpoint::Url { base_url },
        upstream_model: SEARCH_PRICE_MODEL.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: tool.credential,
        enabled: true,
        version: tool.version,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

/// Why `request` may not be sent: a caller never chooses the provider, key or base, a count above
/// the caps is refused, and nothing but the query and the domain filter may point at something
/// the upstream would fetch under the tool's credential.
fn check(request: &Request) -> Result<(), AppError> {
    if request
        .extra
        .keys()
        .any(|key| OVERRIDE_FIELDS.contains(&key.as_str()))
    {
        return Err(invalid(
            "the provider, key and base of a search tool cannot be set by the caller",
        ));
    }
    let queries = request.query_count();
    if queries == 0 || queries > MAX_QUERIES {
        return Err(invalid("a search carries from 1 to 5 queries"));
    }
    if request
        .max_results
        .is_some_and(|results| results > MAX_RESULTS)
    {
        return Err(invalid("`max_results` is above the limit"));
    }
    refuse_references(request, &PROSE_FIELDS).map_err(|reason| AppError::InvalidRequest { reason })
}

impl<R: SearchToolRepo + 'static, G: IdGen + 'static> SearchCaller<R, G> {
    pub fn new(p: SearchCallParts<R, G>) -> SearchCaller<R, G> {
        SearchCaller { p: Arc::new(p) }
    }

    async fn tool_for(
        &self,
        principal: &Principal,
        name: &str,
    ) -> Result<StoredSearchTool, AppError> {
        self.p
            .tools
            .resolve_for_caller(scope_of(principal), &principal.search_tools, name)
            .await
            .map_err(tool_error)
    }

    fn plan(
        &self,
        tool: &StoredSearchTool,
        key: OperationKey,
        (bound, priced_at): (UpperBound, jiff::Timestamp),
    ) -> CallPlan {
        CallPlan {
            captured_model: None,
            admit_effects: Vec::new(),
            served_group: ModelGroupId::new(tool.id.ulid()),
            deployment: None,
            provider: Some(tool.provider.clone()),
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            input: InputTokens {
                uncached: 0,
                cache_read: 0,
            },
            max_output: 0,
            unboundable: None,
            n: 1,
            ops: vec![PlannedOp {
                key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::User,
                resource: ResourceRef::SearchTool(tool.id),
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound,
                priced_at,
            }],
        }
    }

    async fn run(
        &self,
        principal: &Principal,
        call: SearchRequest,
    ) -> Result<SearchReply, AppError> {
        let SearchRequest {
            name,
            mut request,
            request_id,
            cancel,
        } = call;
        let named = request.extra.remove(TOOL_NAME_FIELD);
        let name = match (name, named) {
            (Some(name), None) => name,
            (None, Some(serde_json::Value::String(name))) => name,
            (None, _) => return Err(invalid("`search_tool_name` is required")),
            (Some(_), Some(_)) => {
                return Err(invalid(
                    "the tool is named once, in the path or in the body",
                ));
            }
        };
        check(&request)?;
        let primary = self.tool_for(principal, &name).await?;
        let mut tried = vec![primary.id];
        let mut fallbacks = self.fallbacks_of(&primary).iter();
        let mut tool = primary.clone();
        let mut attempt_index = 0_u16;
        loop {
            let failed = match self
                .serve(
                    principal,
                    &tool,
                    (request.clone(), request_id, attempt_index),
                    cancel.clone(),
                )
                .await
            {
                Ok(reply) => return Ok(reply),
                Err(failed) => failed,
            };
            if !failed.unbilled_upstream || cancel.is_cancelled() {
                return Err(failed.error);
            }
            let Some(next) = self
                .next_fallback(principal, &primary, &mut fallbacks, &tried)
                .await?
            else {
                return Err(failed.error);
            };
            tracing::warn!(
                event = "search_tool_fallback",
                from = %tool.id,
                to = %next.id,
                attempt = attempt_index,
            );
            tried.push(next.id);
            tool = next;
            attempt_index = attempt_index.saturating_add(1);
        }
    }

    /// The fallback names of `primary` when the list is within `[search] max_fallbacks`. A stored
    /// list over the limit (the limit was lowered after the write) is not followed at all, so a
    /// search never makes more upstream calls than the configuration allows.
    fn fallbacks_of<'t>(&self, primary: &'t StoredSearchTool) -> &'t [String] {
        if primary.fallbacks.len() > self.p.tools.max_fallbacks() {
            tracing::error!(
                event = "search_tool_fallbacks_over_limit",
                tool = %primary.id,
                listed = primary.fallbacks.len(),
            );
            return &[];
        }
        &primary.fallbacks
    }

    /// The next fallback the caller may use: a name the caller cannot see or is not allowed to
    /// use, a tool of another owner than `primary` and a tool already tried are skipped, so the
    /// caller learns nothing it would not learn by naming the tool itself.
    async fn next_fallback(
        &self,
        principal: &Principal,
        primary: &StoredSearchTool,
        names: &mut std::slice::Iter<'_, String>,
        tried: &[litellm_domain::ids::SearchToolId],
    ) -> Result<Option<StoredSearchTool>, AppError> {
        for name in names.by_ref() {
            let found = match self.tool_for(principal, name).await {
                Ok(found) => found,
                Err(AppError::NotFound) => continue,
                Err(error) => return Err(error),
            };
            if found.owner_org == primary.owner_org && !tried.contains(&found.id) {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// One tool's attempt: admitted, called and settled on its own. A failure says whether the
    /// upstream provably did not bill it (the request never left, or the provider's contract
    /// declares the status unbilled), the only failure after which a fallback is tried.
    async fn serve(
        &self,
        principal: &Principal,
        tool: &StoredSearchTool,
        (request, request_id, attempt_index): (Request, RequestId, u16),
        cancel: CancellationToken,
    ) -> Result<SearchReply, Failed> {
        let port = self
            .p
            .providers
            .get(&ProviderId(tool.provider.clone()))
            .and_then(|ports| ports.families.search.clone())
            .ok_or_else(|| unavailable("search_tool_provider_not_serving"))?;
        // Every key the request type does not name must be one this tool's provider takes (user
        // ruling 122); the refusal is the client's and no fallback is tried.
        crate::inference::extra_gate::screen(
            &crate::inference::extra_gate::top_level(&request.extra),
            &port.accepted_search_extra(),
            litellm_domain::router::policy::UnsupportedPolicy::Reject,
        )?;
        let Some(base_url) = api_base(tool).or_else(|| port.default_base_url()) else {
            return Err(unavailable("search_tool_without_base_url").into());
        };
        let row = deployment_of(tool, base_url.clone());
        if row.endpoint.validate(tool.owner_org.is_none()).is_err() {
            return Err(unavailable("search_tool_base_refused").into());
        }
        let version = price_version(&self.p.snapshot)?;
        let queries = request.query_count();
        let priced_at = self.p.clock.now();
        let (bound, pricing) = priced(&*self.p.prices, tool, &version, queries, priced_at)?;
        let key = OperationKey {
            request_id,
            attempt_index,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let mut ticket = self
            .p
            .admission
            .admit(
                principal,
                SEARCH_SHAPE,
                self.plan(tool, key, (bound, priced_at)),
            )
            .await
            .map_err(AppError::from)?;
        let op = ticket
            .operations()
            .iter()
            .find(|op| op.key == key)
            .cloned()
            .ok_or(AppError::Internal("the search operation was not admitted"))?;
        if cancel.is_cancelled() {
            self.p.admission.abandon(ticket).await;
            return Err(AppError::Cancelled.into());
        }
        if let Err(error) = self.p.admission.dispatch(&mut ticket, &[key]).await {
            self.p.admission.abandon(ticket).await;
            return Err(AppError::from(error).into());
        }
        let headers = ticket.headers().clone();
        let credentials = match self.p.credentials.resolve(&row, None).await {
            Ok(credentials) => credentials,
            Err(error) => {
                self.settle_unsent(ticket, tool, op.id, &pricing).await;
                return Err(error.into());
            }
        };
        let p = Arc::clone(&self.p);
        let tool_id = tool.id;
        let provider = tool.provider.clone();
        let settled = self.p.tasks.spawn(async move {
            let view = DeploymentView {
                row: &row,
                captured_model: None,
                base_url: &base_url,
                provider_params: &row.params.provider,
                flags: None,
            };
            let proven_zero: BTreeSet<u16> = port.proven_zero_statuses(&view);
            let span = tracing::Span::current();
            let started = std::time::Instant::now();
            let answer = search_with_retries(
                &*port,
                &*p,
                SearchAttempt {
                    request,
                    request_id,
                    view: &view,
                    credentials: &credentials,
                    span: &span,
                    cancel: &cancel,
                    started,
                    proven_zero: &proven_zero,
                    attempt_index,
                },
            )
            .await;
            let detail = |usage: Usage| UsageDetail::Service {
                family: EndpointFamily::Search,
                target: TargetRef::SearchTool(tool_id),
                deployment: None,
                provider: provider.clone(),
                usage,
            };
            let (item, response) = match answer {
                Ok((response, usage)) => {
                    let usage = billed(usage, queries);
                    let end = completed(&usage);
                    let item = crate::billing::settle_item_for_end(
                        op.id,
                        end,
                        detail(usage),
                        &pricing.view(),
                    );
                    (
                        item.map_err(|_| AppError::Internal("the search cannot be settled")),
                        Ok(response),
                    )
                }
                Err(error) => {
                    let item = failed_item(
                        op.id,
                        &error,
                        &proven_zero,
                        detail(units_of(queries)),
                        &pricing.view(),
                    );
                    let unbilled = !error.sent
                        || error
                            .status
                            .is_some_and(|status| proven_zero.contains(&status));
                    (
                        item,
                        Err(Failed {
                            error: AppError::Upstream(error),
                            unbilled_upstream: unbilled,
                        }),
                    )
                }
            };
            let settle = match item {
                Ok(item) => {
                    settle_with_retries(&*p.admission, p.cfg.settle_retries, ticket, vec![item], 0)
                        .await
                        .map(|_| ())
                }
                Err(error) => {
                    tracing::error!(event = "search_item_failed", %error);
                    p.admission.abandon(ticket).await;
                    Err(error)
                }
            };
            (response, settle)
        });
        let (response, settle) = settled
            .await
            .map_err(|_| AppError::Internal("the search task ended"))?;
        settle?;
        Ok(SearchReply {
            ratelimit: Some(headers),
            response: response?,
        })
    }

    async fn settle_unsent(
        &self,
        ticket: crate::admission::Ticket,
        tool: &StoredSearchTool,
        op: litellm_domain::ids::OperationId,
        pricing: &OwnedPricing,
    ) {
        let detail = UsageDetail::Service {
            family: EndpointFamily::Search,
            target: TargetRef::SearchTool(tool.id),
            deployment: None,
            provider: tool.provider.clone(),
            usage: Usage::default(),
        };
        match crate::billing::settle_item_for_end(op, CallEnd::NotInvoked, detail, &pricing.view())
        {
            Ok(item) => {
                if let Err(error) = settle_with_retries(
                    &*self.p.admission,
                    self.p.cfg.settle_retries,
                    ticket,
                    vec![item],
                    0,
                )
                .await
                {
                    tracing::error!(event = "search_settlement_failed", %error);
                }
            }
            Err(error) => {
                tracing::error!(event = "search_item_failed", %error);
                self.p.admission.abandon(ticket).await;
            }
        }
    }
}

/// What one search call needs besides the provider and the policy.
struct SearchAttempt<'a> {
    request: Request,
    request_id: RequestId,
    view: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    span: &'a tracing::Span,
    cancel: &'a CancellationToken,
    started: std::time::Instant,
    proven_zero: &'a BTreeSet<u16>,
    /// The index of the first call: the fallback's own, so its retries follow it.
    attempt_index: u16,
}

/// Calls the search provider, and calls it again after a failure that cost nothing: the request
/// never left (`sent = false`) or the status is one the provider's contract declares as not
/// billed. The class must have a retry left in the policy and the backoff must fit the call's
/// timeout; `Auth` is not retried because the same tool and credential would fail again (the
/// router retries it on another deployment, and a tool name has one). A failure that may have been
/// charged ends the call, so one operation never pays for two upstream calls.
async fn search_with_retries<R, G>(
    port: &dyn SearchProvider,
    p: &SearchCallParts<R, G>,
    attempt: SearchAttempt<'_>,
) -> Result<(Response, Usage), UpstreamError> {
    let mut used: BTreeMap<UpstreamErrorClass, u32> = BTreeMap::new();
    let mut attempt_index = attempt.attempt_index;
    loop {
        let call = Call {
            request: attempt.request.clone(),
            deployment: attempt.view,
            credentials: attempt.credentials,
            timeouts: Timeouts {
                total_non_stream: p.cfg.timeout,
                ..Timeouts::default()
            },
            request_budget: attempt.started + p.cfg.timeout,
            cancel: attempt.cancel.clone(),
            span: attempt.span,
            attempt_index,
            session_id: None,
            client_headers: ClientHeaders::default(),
        };
        let error = match within_request(attempt.request_id, port.search(call)).await {
            Ok(answer) => return Ok(answer),
            Err(error) => error,
        };
        let free = !error.sent
            || error
                .status
                .is_some_and(|s| attempt.proven_zero.contains(&s));
        let delay = (free && error.class != UpstreamErrorClass::Auth)
            .then(|| {
                let class_used = used.entry(error.class).or_default();
                next_delay(
                    &p.retry,
                    error.class,
                    *class_used,
                    error.retry_after,
                    NO_JITTER_PERMILLE,
                )
                .inspect(|_| *class_used += 1)
            })
            .flatten()
            .filter(|delay| attempt.started.elapsed() + *delay < p.cfg.timeout);
        let Some(delay) = delay else {
            return Err(error);
        };
        tracing::warn!(
            event = "search_retry",
            class = error.class.name(),
            attempt = attempt_index,
            delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX)
        );
        tokio::select! {
            () = tokio::time::sleep(delay) => {}
            () = attempt.cancel.cancelled() => return Err(error),
        }
        attempt_index = attempt_index.saturating_add(1);
    }
}

/// The usage a completed search settles at: the adapter's figures, and the queries the request
/// carried when the adapter reported none, so an answer never settles free.
fn billed(usage: Usage, queries: u64) -> Usage {
    if usage
        .service
        .contains_key(&ServiceUnit::SearchQueries { tier: None })
    {
        return usage;
    }
    let mut estimated = units_of(queries);
    estimated.service.extend(usage.service);
    estimated
}

impl<R: SearchToolRepo + 'static, G: IdGen + 'static> SearchCalls for SearchCaller<R, G> {
    async fn search(
        &self,
        principal: &Principal,
        request: SearchRequest,
    ) -> Result<SearchReply, AppError> {
        self.run(principal, request).await
    }

    async fn tools(&self, principal: &Principal) -> Result<Vec<ToolListing>, AppError> {
        let tools = self
            .p
            .tools
            .list_for_caller(scope_of(principal), &principal.search_tools)
            .await
            .map_err(tool_error)?;
        Ok(tools
            .into_iter()
            .map(|tool| ToolListing {
                name: tool.name,
                provider: tool.provider,
                info: tool.info,
            })
            .collect())
    }
}
