//! The semantic tool filter (design §8.10.11): when a request carries more MCP tools than the
//! `min_tools` setting, the tools most similar to the last user message are kept and the rest are
//! left out of the request. It is an attached operation of the request
//! (`AttachedRole::ToolFilterEmbedding`, design §8.18.8): the embedding of the query, and of the
//! tool descriptions the index does not hold yet, is billed to the embedding model group of the
//! settings, reserved with the main call at its upper bound, so a group with no price refuses
//! the request.
//!
//! The filter only ever narrows what the request sends. It fails open: a request the filter
//! cannot decide on (no query, nothing reaches the threshold, the embedding or the index fails,
//! the embedding input overflows the model's context) is sent with all its tools, the overflow
//! with an alert. A client header never widens: `x-litellm-semantic-filter: off` is honoured
//! here only because step 1 admitted it under the `semantic_filter_opt_out` capability.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use futures_util::future::BoxFuture;
use litellm_domain::admission::models::Resolution;
use litellm_domain::billing::{AttachedRole, CallEnd, ChargePolicy};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{PRICE_MISSING, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::mcp::semantic::SemanticFilterSettings;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::mcp::{EmbeddingIndex, McpPermissionRepo};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::McpPrincipal;
use super::authz::{McpAuthorizer, McpRequest};
use super::bridge::function_name_of;
use super::catalog::CatalogTool;
use super::features::ToolCatalog;
use super::settings::{SettingsError, SettingsService};
use crate::admission::AdmissionFailure;
use crate::auth::resolve_requested_model;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    AttachedCall, AttachedDraft, AttachedItem, AttachedPlan, AttachedRun, AttachedRuntime, Phase,
    PipelineServices, PricedAs,
};
use crate::plugins::SettlementLog;
use crate::router::group_deployments;
use crate::subcall::{SubCallError, SubCallRunner, UnbookedEmbed};
use litellm_ports::clock::IdGen;
use litellm_ports::mcp::McpSettingsRepo;

const UNPRICED: Unboundable = Unboundable {
    unit: "embedding",
    reason: PRICE_MISSING,
};
const NO_DEPLOYMENT: Unboundable = Unboundable {
    unit: "embedding",
    reason: "no_deployment",
};

/// An MCP tool among the `tools` of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCandidate {
    /// Its position in the request's `tools`.
    pub index: usize,
    pub name: String,
    pub description: String,
}

impl ToolCandidate {
    fn text(&self) -> String {
        if self.description.trim().is_empty() {
            self.name.clone()
        } else {
            format!("{}: {}", self.name, self.description)
        }
    }

    /// The index id of the tool: the hash of what is embedded, so a changed description is a new
    /// vector and an unchanged one is shared by every tool that carries it.
    fn id(&self) -> String {
        hex::encode(Sha256::digest(self.text().as_bytes()))
    }
}

/// Which entries of a request's `tools` are MCP tools the caller can see. A tool the caller may not
/// see is never a candidate.
pub trait McpToolSource: Send + Sync {
    fn candidates<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        tools: &'a [Value],
    ) -> BoxFuture<'a, Vec<ToolCandidate>>;
}

/// What an embedding call returned and which deployment served it, so it is priced as served.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedded {
    pub vectors: Vec<Vec<f32>>,
    pub tokens: u64,
    pub deployment: DeploymentId,
    pub priced_as: PricedAs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedFailure {
    /// The input is longer than the embedding model's context.
    ContextOverflow,
    Unavailable,
}

/// Embeds `texts` with the model group `group`. It makes the call itself and books nothing: the
/// operation of the request settles what [`Embedded`] reports.
pub trait ToolEmbedder: Send + Sync {
    fn embed<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        group: ModelGroupId,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Embedded, EmbedFailure>>;
}

/// What the organization's requests run under (the platform setting narrowed by its override).
pub trait FilterSettings: Send + Sync {
    fn effective(&self, org: OrgId)
    -> BoxFuture<'_, Result<SemanticFilterSettings, SettingsError>>;
}

impl<R: McpSettingsRepo, G: IdGen> FilterSettings for SettingsService<R, G> {
    fn effective(
        &self,
        org: OrgId,
    ) -> BoxFuture<'_, Result<SemanticFilterSettings, SettingsError>> {
        Box::pin(SettingsService::effective(self, org))
    }
}

/// Where the alerts of the filter go.
pub trait FilterAlerts: Send + Sync {
    /// The embedding input did not fit the context of the embedding group; the request went
    /// out unfiltered.
    fn context_overflow(&self, org: OrgId, group: ModelGroupId);
}

/// The alerts as a structured warning log.
pub struct LogAlerts;

impl FilterAlerts for LogAlerts {
    fn context_overflow(&self, org: OrgId, group: ModelGroupId) {
        tracing::warn!(
            event = "mcp_semantic_filter_context_overflow",
            %org,
            %group,
            "the tool descriptions overflow the embedding context, the request is not filtered"
        );
    }
}

/// The collaborators of the filter, in the order its fields name them.
type FilterParts = (
    Arc<dyn AttachedRuntime>,
    Arc<dyn FilterSettings>,
    Arc<dyn McpToolSource>,
    Arc<dyn ToolEmbedder>,
    Arc<dyn FilterAlerts>,
);

/// The filter, mounted in front of the attached runtime `inner` it delegates every other
/// operation to.
pub struct SemanticFilterAttached<I> {
    inner: Arc<dyn AttachedRuntime>,
    settings: Arc<dyn FilterSettings>,
    tools: Arc<dyn McpToolSource>,
    embedder: Arc<dyn ToolEmbedder>,
    alerts: Arc<dyn FilterAlerts>,
    index: I,
    limits: FilterLimits,
}

/// The bounds the filter works within.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterLimits {
    /// How many vectors of one scope a query reads back from the index.
    pub fetch_limit: usize,
    /// The longest `x-litellm-semantic-filter-tools` value; a tool name that does not fit whole
    /// is left out.
    pub tools_header_max: usize,
}

/// What the filter spent: the calls it made and the deployment that served the first.
#[derive(Default)]
struct Spent {
    tokens: u64,
    calls: u64,
    served: Option<(DeploymentId, PricedAs)>,
}

impl Spent {
    fn add(&mut self, embedded: &Embedded) {
        self.tokens = self.tokens.saturating_add(embedded.tokens);
        self.calls += 1;
        self.served
            .get_or_insert_with(|| (embedded.deployment, embedded.priced_as.clone()));
    }
}

enum Decision {
    /// Send the tools at these positions of the request's `tools`, among the MCP ones.
    Keep(BTreeSet<usize>),
    /// Send everything.
    Unfiltered,
}

impl<I: EmbeddingIndex> SemanticFilterAttached<I> {
    pub fn new(parts: FilterParts, index: I, limits: FilterLimits) -> SemanticFilterAttached<I> {
        let (inner, settings, tools, embedder, alerts) = parts;
        SemanticFilterAttached {
            inner,
            settings,
            tools,
            embedder,
            alerts,
            index,
            limits,
        }
    }

    /// The settings the request is filtered under and the MCP tools it carries, when it is to be
    /// filtered at all: the filter is on, the client did not switch it off, the embedding group
    /// resolves, the request has a query and more MCP tools than `min_tools`.
    async fn target(
        &self,
        call: &AttachedCall<'_>,
    ) -> Option<(
        SemanticFilterSettings,
        ModelGroupId,
        Vec<ToolCandidate>,
        String,
    )> {
        if call.controls.headers.semantic_filter_off() {
            return None;
        }
        let settings = match self.settings.effective(call.principal.org).await {
            Ok(settings) => settings,
            Err(error) => {
                tracing::warn!(event = "mcp_semantic_filter_settings_unreadable", %error);
                return None;
            }
        };
        if !settings.enabled {
            return None;
        }
        let name = settings.embedding_model_group.as_deref()?;
        let Resolution::Resolved(resolved) =
            resolve_requested_model(call.snapshot, call.principal, name)
        else {
            tracing::warn!(
                event = "mcp_semantic_filter_group_unavailable",
                group = name,
                "the embedding group of the semantic filter does not resolve"
            );
            return None;
        };
        let tools = call.request.get("tools")?.as_array()?;
        let candidates = self.tools.candidates(call, tools).await;
        let over = usize::try_from(settings.min_tools).unwrap_or(usize::MAX);
        if candidates.len() <= over {
            return None;
        }
        let query = last_user_query(call.request)?;
        Some((settings, resolved.group, candidates, query))
    }

    async fn draft(&self, call: &AttachedCall<'_>) -> Result<Option<AttachedDraft>, AppError> {
        let Some((_, group, candidates, query)) = self.target(call).await else {
            return Ok(None);
        };
        let bytes = candidates
            .iter()
            .map(|candidate| candidate.text().len())
            .chain([query.len()])
            .fold(0u64, |sum, len| {
                sum.saturating_add(u64::try_from(len).unwrap_or(u64::MAX))
            });
        let bound = embedding_bound(call, group, bytes)
            .map_err(|reason| AppError::Admission(AdmissionFailure::Unboundable(reason)))?;
        Ok(Some(AttachedDraft {
            role: AttachedRole::ToolFilterEmbedding,
            resource: ResourceRef::ModelGroup(group),
            bound,
            charge: ChargePolicy::Billable,
            phase: Phase::Pre,
        }))
    }

    async fn decide(
        &self,
        call: &AttachedCall<'_>,
        group: ModelGroupId,
        (settings, candidates, query): (&SemanticFilterSettings, &[ToolCandidate], String),
        spent: &mut Spent,
    ) -> Result<Decision, EmbedFailure> {
        let scope = format!("tool_filter:{}:{group}", call.principal.org);
        let embedded = self.embedder.embed(call, group, vec![query]).await?;
        spent.add(&embedded);
        let [query_vector] = embedded.vectors.as_slice() else {
            return Err(EmbedFailure::Unavailable);
        };
        let indexed = self
            .index
            .top_k(query_vector, self.limits.fetch_limit, &scope)
            .await
            .map_err(|error| {
                tracing::warn!(event = "mcp_semantic_filter_index_failed", %error);
                EmbedFailure::Unavailable
            })?;
        let mut scores: BTreeMap<String, f32> = indexed
            .into_iter()
            .filter_map(|(key, score)| {
                Some((key.strip_prefix(&format!("{scope}/"))?.to_owned(), score))
            })
            .collect();
        let missing = missing_tools(candidates, &scores);
        if !missing.is_empty() {
            let texts = missing.iter().map(|tool| tool.text()).collect();
            let embedded = self.embedder.embed(call, group, texts).await?;
            spent.add(&embedded);
            if embedded.vectors.len() != missing.len() {
                return Err(EmbedFailure::Unavailable);
            }
            for (tool, vector) in missing.iter().zip(&embedded.vectors) {
                let id = tool.id();
                if let Err(error) = self.index.upsert(&format!("{scope}/{id}"), vector).await {
                    tracing::warn!(event = "mcp_semantic_filter_index_failed", %error);
                }
                if let Some(score) = litellm_domain::mcp::semantic::cosine(query_vector, vector) {
                    scores.insert(id, score);
                }
            }
        }
        Ok(select(candidates, &scores, settings))
    }

    async fn filter(&self, call: &AttachedCall<'_>, item: &AttachedItem) -> AttachedRun {
        let ResourceRef::ModelGroup(group) = item.resource else {
            return AttachedRun::not_invoked(item.resource);
        };
        let Some((settings, _, candidates, query)) = self.target(call).await else {
            return AttachedRun::not_invoked(item.resource);
        };
        let mut spent = Spent::default();
        let decision = self
            .decide(call, group, (&settings, &candidates, query), &mut spent)
            .await;
        if matches!(decision, Err(EmbedFailure::ContextOverflow)) {
            self.alerts.context_overflow(call.principal.org, group);
        }
        let (rewrite, headers) = match &decision {
            Ok(Decision::Keep(kept)) => (
                narrowed(call.request, &candidates, kept),
                filter_headers(&candidates, kept, self.limits.tools_header_max),
            ),
            Ok(Decision::Unfiltered) | Err(_) => (None, Vec::new()),
        };
        let mut run = run_of(item.resource, group, spent, decision.err(), rewrite);
        run.response_headers = headers;
        run
    }
}

/// How the operation ended: what the embedding calls that were made cost, or, when none was,
/// why there is nothing to bill.
fn run_of(
    resource: ResourceRef,
    group: ModelGroupId,
    spent: Spent,
    failure: Option<EmbedFailure>,
    rewrite: Option<Value>,
) -> AttachedRun {
    let Some((deployment, priced_as)) = spent.served else {
        return AttachedRun {
            end: match failure {
                Some(EmbedFailure::ContextOverflow) => CallEnd::ErrorBeforeCommit {
                    no_charge_declared: true,
                },
                _ => CallEnd::NoEvidence,
            },
            ..AttachedRun::not_invoked(resource)
        };
    };
    AttachedRun {
        end: CallEnd::CompletedWithUsage,
        detail: UsageDetail::Llm {
            requested_group: group,
            served_group: group,
            deployment,
            provider: priced_as.provider.clone(),
            captured_model: None,
            usage: Usage {
                input_uncached: spent.tokens,
                requests: spent.calls,
                ..Usage::default()
            },
            cache_hit: false,
        },
        priced_as: Some(priced_as),
        rewrite,
        reject: None,
        response_headers: Vec::new(),
        carry: None,
    }
}

impl<I: EmbeddingIndex + 'static> AttachedRuntime for SemanticFilterAttached<I> {
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        Box::pin(async move {
            let plan = self.inner.plan(call).await?;
            match self.draft(call).await? {
                Some(draft) => plan
                    .with(vec![draft])
                    .map_err(|_| AppError::Internal("the semantic filter cannot be planned")),
                None => Ok(plan),
            }
        })
    }

    fn run<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun> {
        if item.role == AttachedRole::ToolFilterEmbedding {
            Box::pin(self.filter(call, item))
        } else {
            self.inner.run(call, item)
        }
    }

    fn settle(
        &self,
        call: &AttachedCall<'_>,
        item: &AttachedItem,
        log: &SettlementLog,
    ) -> AttachedRun {
        if item.role == AttachedRole::ToolFilterEmbedding {
            AttachedRun::not_invoked(item.resource)
        } else {
            self.inner.settle(call, item, log)
        }
    }
}

/// The most the embedding of `bytes` bytes of text can cost on any deployment of `group` (one
/// token is never more than one byte). A deployment the catalog does not price, or no
/// deployment, makes it unboundable.
fn embedding_bound(
    call: &AttachedCall<'_>,
    group: ModelGroupId,
    bytes: u64,
) -> Result<UpperBound, Unboundable> {
    let rows = group_deployments(call.snapshot, call.principal, group);
    let usage = Usage {
        input_uncached: bytes,
        requests: 1,
        ..Usage::default()
    };
    let bounds = rows
        .iter()
        .map(|row| {
            let entry = call
                .snapshot
                .priced_entry(row, &row.upstream_model, call.priced_at)
                .ok_or(UNPRICED)?;
            price_upper_bound(
                &entry.lowered.prices,
                &entry.lowered.adjustments,
                &usage,
                &PricingContext {
                    at: call.priced_at,
                    explicit_cache: false,
                    price_version: call.price,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    bounds
        .into_iter()
        .max_by(|a, b| a.amount.cmp(&b.amount))
        .ok_or(NO_DEPLOYMENT)
}

/// The candidates whose vector the index did not return, one per distinct description.
fn missing_tools<'a>(
    candidates: &'a [ToolCandidate],
    scores: &BTreeMap<String, f32>,
) -> Vec<&'a ToolCandidate> {
    let mut seen = BTreeSet::new();
    candidates
        .iter()
        .filter(|tool| {
            let id = tool.id();
            !scores.contains_key(&id) && seen.insert(id)
        })
        .collect()
}

/// The candidates that reach the threshold, best `top_k` first, ties by name. When none reaches
/// it the request is not narrowed.
fn select(
    candidates: &[ToolCandidate],
    scores: &BTreeMap<String, f32>,
    settings: &SemanticFilterSettings,
) -> Decision {
    let mut scored: Vec<(&ToolCandidate, f32)> = candidates
        .iter()
        .filter_map(|tool| Some((tool, *scores.get(&tool.id())?)))
        .filter(|(_, score)| *score >= settings.similarity_threshold)
        .collect();
    if scored.is_empty() {
        return Decision::Unfiltered;
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.name.cmp(&b.0.name)));
    let top = usize::try_from(settings.top_k).unwrap_or(usize::MAX);
    Decision::Keep(
        scored
            .into_iter()
            .take(top)
            .map(|(tool, _)| tool.index)
            .collect(),
    )
}

/// The request without the MCP tools that were not kept; `None` when that leaves it as it was.
fn narrowed(
    request: &Value,
    candidates: &[ToolCandidate],
    kept: &BTreeSet<usize>,
) -> Option<Value> {
    let mcp: BTreeSet<usize> = candidates.iter().map(|tool| tool.index).collect();
    if mcp.is_subset(kept) {
        return None;
    }
    let tools = request.get("tools")?.as_array()?;
    let remaining: Vec<Value> = tools
        .iter()
        .enumerate()
        .filter(|(index, _)| !mcp.contains(index) || kept.contains(index))
        .map(|(_, tool)| tool.clone())
        .collect();
    let mut changed = request.clone();
    *changed.get_mut("tools")? = Value::Array(remaining);
    Some(changed)
}

/// The text of the last user message of a chat (`messages`) or responses (`input`) request.
pub fn last_user_query(request: &Value) -> Option<String> {
    let items = match request.get("messages").or_else(|| request.get("input"))? {
        Value::String(text) => return Some(text.clone()).filter(|text| !text.trim().is_empty()),
        Value::Array(items) => items,
        _ => return None,
    };
    items
        .iter()
        .rev()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .find_map(|item| text_of(item.get("content")?))
}

fn text_of(content: &Value) -> Option<String> {
    let text = match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|part| {
                matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("text" | "input_text")
                )
            })
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => return None,
    };
    (!text.trim().is_empty()).then_some(text)
}

/// The response headers of a request the filter narrowed (design appendix A.3.3, hook table row `mcp_semantic_filter`):
/// `x-litellm-semantic-filter` carries `<MCP tools before>-><MCP tools kept>` and
/// `x-litellm-semantic-filter-tools` the kept names, cut at a name boundary to `max_len`.
pub fn filter_headers(
    candidates: &[ToolCandidate],
    kept: &BTreeSet<usize>,
    max_len: usize,
) -> Vec<(String, String)> {
    let names: Vec<&str> = candidates
        .iter()
        .filter(|tool| kept.contains(&tool.index))
        .map(|tool| tool.name.as_str())
        .collect();
    let mut headers = vec![(
        "x-litellm-semantic-filter".to_owned(),
        format!("{}->{}", candidates.len(), names.len()),
    )];
    let mut csv = String::new();
    for name in names {
        let extra = if csv.is_empty() { 0 } else { 1 };
        if csv.len() + extra + name.len() > max_len {
            break;
        }
        if extra == 1 {
            csv.push(',');
        }
        csv.push_str(name);
    }
    if !csv.is_empty() {
        headers.push(("x-litellm-semantic-filter-tools".to_owned(), csv));
    }
    headers
}

/// A collaborator that does not exist yet when the filter is built and is set once it does (the
/// services the filter embeds through are built after the filter that sits inside them). Until it
/// is set the filter finds no MCP tools and embeds nothing, so it does not run.
pub struct Late<T: ?Sized>(OnceLock<Arc<T>>);

impl<T: ?Sized> Default for Late<T> {
    fn default() -> Late<T> {
        Late(OnceLock::new())
    }
}

impl<T: ?Sized> Late<T> {
    pub fn set(&self, value: Arc<T>) {
        if self.0.set(value).is_err() {
            tracing::error!(event = "mcp_semantic_filter_late_set_twice");
        }
    }
}

impl McpToolSource for Late<dyn McpToolSource> {
    fn candidates<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        tools: &'a [Value],
    ) -> BoxFuture<'a, Vec<ToolCandidate>> {
        match self.0.get() {
            Some(source) => source.candidates(call, tools),
            None => Box::pin(std::future::ready(Vec::new())),
        }
    }
}

impl ToolEmbedder for Late<dyn ToolEmbedder> {
    fn embed<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        group: ModelGroupId,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Embedded, EmbedFailure>> {
        match self.0.get() {
            Some(embedder) => embedder.embed(call, group, texts),
            None => Box::pin(std::future::ready(Err(EmbedFailure::Unavailable))),
        }
    }
}

/// The tool embedder over the provider adapters of the pipeline: it runs the embedding call and
/// books nothing ([`SubCallRunner::embed_unbooked`]), because the attached operation of the
/// request was admitted with it and settles it.
pub struct UnbookedEmbedder<A: ApiAuthentication + 'static> {
    runner: SubCallRunner<A>,
}

impl<A: ApiAuthentication + 'static> UnbookedEmbedder<A> {
    pub fn new(services: Arc<PipelineServices<A>>) -> UnbookedEmbedder<A> {
        UnbookedEmbedder {
            runner: SubCallRunner::new(services),
        }
    }
}

impl<A: ApiAuthentication + 'static> ToolEmbedder for UnbookedEmbedder<A> {
    fn embed<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        group: ModelGroupId,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Embedded, EmbedFailure>> {
        Box::pin(async move {
            let embedded = self
                .runner
                .embed_unbooked(UnbookedEmbed {
                    principal: call.principal,
                    group,
                    texts,
                    deadline: call.deadline,
                    cancel: call.cancel.clone(),
                })
                .await
                .map_err(failure_of)?;
            Ok(Embedded {
                vectors: embedded.reply.vectors,
                tokens: embedded.reply.tokens_in,
                deployment: embedded.deployment,
                priced_as: PricedAs {
                    provider: embedded.provider,
                    model: embedded.model,
                    unit_prices: Default::default(),
                },
            })
        })
    }
}

fn failure_of(error: SubCallError) -> EmbedFailure {
    match error {
        SubCallError::Upstream(upstream) if upstream.class == UpstreamErrorClass::ContextWindow => {
            EmbedFailure::ContextOverflow
        }
        other => {
            tracing::warn!(event = "mcp_semantic_filter_embedding_failed", error = %other);
            EmbedFailure::Unavailable
        }
    }
}

/// The MCP tools of a request as the caller sees them: the function tools whose name is the
/// function name of a tool of the gateway catalog that the caller's access reaches. Access is the
/// caller's own, computed as the tool bridge computes it for a loop (`McpAuthorizer::effective`
/// over the whole gateway), so a tool the caller may not see is never a candidate and a tool of
/// the caller's own that merely shares a name with someone else's is left alone. A name two
/// visible tools map to is ambiguous and is not a candidate either: the filter never decides on
/// a guess.
pub struct CatalogToolSource<C, R> {
    catalog: Arc<C>,
    authorizer: Arc<McpAuthorizer<R>>,
}

impl<C, R> CatalogToolSource<C, R> {
    pub fn new(catalog: Arc<C>, authorizer: Arc<McpAuthorizer<R>>) -> CatalogToolSource<C, R> {
        CatalogToolSource {
            catalog,
            authorizer,
        }
    }
}

/// The request headers as the MCP side reads them; one that is not a valid header is left out.
fn header_map(headers: &[(String, String)]) -> http::HeaderMap {
    headers
        .iter()
        .filter_map(|(name, value)| {
            Some((
                http::HeaderName::from_bytes(name.as_bytes()).ok()?,
                http::HeaderValue::from_str(value).ok()?,
            ))
        })
        .collect()
}

impl<C, R> McpToolSource for CatalogToolSource<C, R>
where
    C: ToolCatalog + 'static,
    R: McpPermissionRepo + Send + Sync + 'static,
{
    fn candidates<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        tools: &'a [Value],
    ) -> BoxFuture<'a, Vec<ToolCandidate>> {
        Box::pin(async move {
            let Some(edge) = call.edge else {
                return Vec::new();
            };
            let headers = header_map(&edge.headers);
            let scope = RouteScope::Aggregate;
            let request = McpRequest {
                ctx: &edge.ctx,
                scope: &scope,
                headers: &headers,
                agent: None,
                end_user: None,
                jwt_client_id: None,
            };
            let Ok(access) = self.authorizer.effective(call.principal, &request).await else {
                return Vec::new();
            };
            let principal = McpPrincipal {
                principal: Arc::new(call.principal.clone()),
                access,
                upstream_credential: None,
                consumed: Default::default(),
                headers,
                client_ip: None,
                agent: None,
            };
            let visible = match self.catalog.all_tools(&principal, &scope).await {
                Ok(visible) => visible,
                Err(error) => {
                    tracing::warn!(event = "mcp_semantic_filter_catalog_unavailable", %error);
                    return Vec::new();
                }
            };
            classify(tools, visible)
        })
    }
}

/// The entries of `tools` that are function tools named as a tool of `visible`, with the
/// description of that tool. A name two visible tools map to is ambiguous and matches none.
pub fn classify(tools: &[Value], visible: Vec<CatalogTool>) -> Vec<ToolCandidate> {
    let mut by_function: BTreeMap<String, Option<String>> = BTreeMap::new();
    for tool in visible {
        let description = tool.description.unwrap_or_default();
        by_function
            .entry(function_name_of(&tool.name))
            .and_modify(|seen| *seen = None)
            .or_insert(Some(description));
    }
    tools
        .iter()
        .enumerate()
        .filter_map(|(index, tool)| {
            let name = tool.pointer("/function/name")?.as_str()?;
            let description = by_function.get(name)?.clone()?;
            Some(ToolCandidate {
                index,
                name: name.to_owned(),
                description,
            })
        })
        .collect()
}
