//! The per-request context of the request log (design §8.26.3). The edge creates one when a
//! request arrives and the pipeline adds what it learns along the way; when the response has been
//! sent, `finish` turns it into a record, decides whether and how much of it is kept, and hands it
//! to the sink. Nothing here waits, and nothing here can fail a request.

use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use jiff::Timestamp;
use litellm_domain::ids::{
    AgentId, DeploymentId, EndUserId, McpServerId, ModelGroupId, ProjectId, RequestId,
};
use litellm_domain::money::Money;
use litellm_domain::request_log::record::{
    GuardrailDecision, KEY_PREFIX_CHARS, MAX_REQUESTED_MODEL_BYTES, MAX_USER_AGENT_BYTES,
};
use litellm_domain::request_log::redaction::BodyRedactor;
use litellm_domain::request_log::{
    AuthFailureDetailLimiter, BodyDecision, GuardrailEffect, Outcome, OutcomeInput,
    RequestLogRecord, RetentionPolicy, RouteFamily, SampleDecision, Stage, Surface, body_decision,
    classify_outcome, decide_sample, redact_error_message, truncate_body, truncate_text,
};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::SettleItem;
use litellm_ports::clock::Clock;
use litellm_ports::clock::RandomDraw;
use litellm_ports::request_log::{BodyPayload, RequestLogPolicySource, RequestLogSink};
use litellm_util::redaction::SecretRedactor;

use crate::auth::Principal;

/// Facts about a response that only the gateway's own handlers set (a typed response extension,
/// never read from headers: a passthrough upstream controls its response headers).
#[derive(Debug, Clone, Copy, Default)]
pub struct ResponseFacts {
    pub deployment: Option<DeploymentId>,
    pub fallback: bool,
    pub cost: Option<Money>,
}

/// How a response ended.
#[derive(Debug, Clone)]
pub struct ResponseEnd {
    /// The id the service stamped on the response (`x-request-id`); `None` when no handler ran.
    pub request_id: Option<RequestId>,
    pub http_status: u16,
    pub ended_at: Timestamp,
    /// The client went away before the response was complete.
    pub cancelled_by_client: bool,
    /// Time to the first body byte of a streamed response.
    pub ttft_ms: Option<u32>,
}

/// Whether the guardrails that apply to a request are known. A body is kept only once they are:
/// `Free` is the explicit result of a resolution that completed with nothing to run.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum GuardrailKnowledge {
    #[default]
    Unknown,
    Free,
    Bound,
}

#[derive(Default)]
struct Facts {
    principal: Option<PrincipalFacts>,
    key_prefix: Option<String>,
    end_user: Option<EndUserId>,
    agent: Option<AgentId>,
    session_id: Option<String>,
    tags: Vec<String>,
    trace_id: Option<String>,
    requested_model: Option<String>,
    requested_group: Option<ModelGroupId>,
    served_group: Option<ModelGroupId>,
    deployment: Option<DeploymentId>,
    provider: Option<String>,
    attempts: u16,
    fallback_used: bool,
    cache_hit: bool,
    stream: bool,
    upstream_status: Option<u16>,
    usage: Option<Usage>,
    cost: Option<Money>,
    guardrails: Vec<GuardrailDecision>,
    /// Guardrail edits applied to the request so far, and how many of them the body handed over with
    /// `set_bodies` carries: the body is the edited version only while the two are equal.
    edits_applied: u32,
    edits_in_body: u32,
    /// What is known of the guardrails of this request: nothing until resolution completed.
    guardrail_state: GuardrailKnowledge,
    error: Option<(String, String)>,
    /// The request as it was parsed, before any plugin or guardrail saw it; used only when no
    /// guardrail was bound.
    early_request_body: Option<Bytes>,
    request_body: Option<Bytes>,
    response_body: Option<Bytes>,
    upstream_request: Option<Bytes>,
    /// The request asked for redaction (`litellm.logging.redact = true`): no body of it is kept.
    redact_bodies: bool,
    mcp_server: Option<McpServerId>,
    tool: Option<String>,
    project: Option<ProjectId>,
    class: Option<(Surface, RouteFamily)>,
}

#[derive(Clone, Copy)]
struct PrincipalFacts {
    key: Option<litellm_domain::ids::ApiKeyId>,
    org: litellm_domain::ids::OrgId,
    team: litellm_domain::ids::TeamId,
    user: Option<litellm_domain::ids::UserId>,
    service_account: Option<litellm_domain::ids::ServiceAccountId>,
}

/// What every context shares: where records go, the policy, the sampling state and the clocks.
pub struct RequestLogHook {
    sink: Arc<dyn RequestLogSink>,
    policies: Arc<dyn RequestLogPolicySource>,
    redactor: SecretRedactor,
    limiter: Mutex<AuthFailureDetailLimiter>,
    draw: Arc<dyn RandomDraw>,
    clock: Arc<dyn Clock>,
    instance_id: uuid::Uuid,
}

impl RequestLogHook {
    pub fn new(
        sink: Arc<dyn RequestLogSink>,
        policies: Arc<dyn RequestLogPolicySource>,
        redactor: SecretRedactor,
        limiter: AuthFailureDetailLimiter,
        draw: Arc<dyn RandomDraw>,
        clock: Arc<dyn Clock>,
        instance_id: uuid::Uuid,
    ) -> Arc<RequestLogHook> {
        Arc::new(RequestLogHook {
            sink,
            policies,
            redactor,
            limiter: Mutex::new(limiter),
            draw,
            clock,
            instance_id,
        })
    }

    /// Opens the context of a request that arrived now.
    pub fn begin(
        self: &Arc<Self>,
        client_ip: impl Into<Option<IpAddr>>,
        user_agent: Option<&str>,
        surface: Surface,
        route_family: RouteFamily,
    ) -> Arc<RequestLogContext> {
        Arc::new(RequestLogContext {
            hook: Arc::clone(self),
            started_at: self.clock.now(),
            client_ip: client_ip.into(),
            user_agent: user_agent.map(|ua| truncate_text(ua, MAX_USER_AGENT_BYTES)),
            surface,
            route_family,
            facts: Mutex::new(Facts::default()),
            deferral: Mutex::new(Deferral::default()),
        })
    }
}

/// One request's facts. Shared behind an `Arc` in the request's extensions; every setter takes
/// `&self` and holds the lock only to store a value.
pub struct RequestLogContext {
    hook: Arc<RequestLogHook>,
    started_at: Timestamp,
    /// `None` when the caller has no address (a tool call that arrived without one).
    client_ip: Option<IpAddr>,
    user_agent: Option<String>,
    surface: Surface,
    route_family: RouteFamily,
    facts: Mutex<Facts>,
    deferral: Mutex<Deferral>,
}

/// Holds on the end of the record: a response whose work goes on after its last byte (a stream
/// settling, a socket that stays open) is recorded when the last hold is released.
#[derive(Default)]
struct Deferral {
    holds: u32,
    ended: Option<ResponseEnd>,
    client_gone: bool,
    /// The status the work under a hold ended with, when it differs from the response's own (a
    /// socket accepted with 101 and later closed by a limit).
    status: Option<u16>,
}

/// A hold on the end of a request's record, released on drop (see [`RequestLogContext::hold_end`]).
pub struct EndHold {
    ctx: Arc<RequestLogContext>,
}

impl EndHold {
    /// The client went away while the work under this hold was still going.
    pub fn client_gone(&self) {
        self.ctx.with_deferral(|d| d.client_gone = true);
    }

    /// The work under this hold failed with `status` and `code`; this is what the record shows.
    pub fn ended_with(&self, status: u16, code: &str, message: &str) {
        self.ctx.set_error(code, message);
        self.ctx.with_deferral(|d| d.status = Some(status));
    }
}

impl Drop for EndHold {
    fn drop(&mut self) {
        let ready = self.ctx.with_deferral(|d| {
            d.holds = d.holds.saturating_sub(1);
            if d.holds == 0 {
                d.ended.take().map(|end| (end, d.client_gone, d.status))
            } else {
                None
            }
        });
        if let Some((mut end, gone, status)) = ready {
            end.ended_at = self.ctx.hook.clock.now();
            end.cancelled_by_client |= gone;
            end.http_status = status.unwrap_or(end.http_status);
            self.ctx.finish(end);
        }
    }
}

impl RequestLogContext {
    fn with<T>(&self, f: impl FnOnce(&mut Facts) -> T) -> T {
        let mut facts = self.facts.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut facts)
    }

    fn with_deferral<T>(&self, f: impl FnOnce(&mut Deferral) -> T) -> T {
        let mut d = self.deferral.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut d)
    }

    /// Names the surface and family of what actually served the request, when the edge could not
    /// tell from the path (a registered passthrough endpoint, an MCP call).
    pub fn set_class(&self, surface: Surface, family: RouteFamily) {
        self.with(|f| f.class = Some((surface, family)));
    }

    /// Keeps the record open until the returned hold is dropped: the work of a stream settling or a
    /// socket that stays open after the response was handed over is part of the record.
    pub fn hold_end(self: &Arc<Self>) -> EndHold {
        self.with_deferral(|d| d.holds = d.holds.saturating_add(1));
        EndHold {
            ctx: Arc::clone(self),
        }
    }

    /// The response has ended: records now, or when the last hold is released.
    pub fn end_response(&self, mut end: ResponseEnd) {
        let ready = self.with_deferral(|d| {
            end.cancelled_by_client |= d.client_gone;
            if d.holds == 0 {
                end.http_status = d.status.unwrap_or(end.http_status);
            }
            if d.holds > 0 {
                d.ended = Some(end);
                None
            } else {
                Some(end)
            }
        });
        if let Some(end) = ready {
            self.finish(end);
        }
    }

    pub fn set_principal(&self, p: &Principal) {
        self.with(|f| {
            f.principal = Some(PrincipalFacts {
                key: p.key,
                org: p.org,
                team: p.team,
                user: p.user,
                service_account: p.service_account,
            });
            f.project = p.project;
        });
    }

    /// A failed authentication keeps only the caller-supplied prefix (`sk-<prefix8>`), never the
    /// credential: the first 8 characters after the `sk-` marker.
    pub fn set_presented_key(&self, credential: &str) {
        let Some(rest) = credential.strip_prefix("sk-") else {
            return;
        };
        let prefix: String = rest.chars().take(KEY_PREFIX_CHARS).collect();
        if prefix.chars().count() == KEY_PREFIX_CHARS {
            self.with(|f| f.key_prefix = Some(prefix));
        }
    }

    /// The route of the call: what the client asked for (always set, so a refused call still says
    /// what it asked for) and, when known, what served it. A `None` of the serving side never
    /// erases what an earlier round of the same request or a settlement already recorded.
    pub fn set_route(
        &self,
        requested_model: &str,
        requested: Option<ModelGroupId>,
        served: Option<ModelGroupId>,
        deployment: Option<DeploymentId>,
        provider: Option<&str>,
    ) {
        self.with(|f| {
            f.requested_model = Some(truncate_text(requested_model, MAX_REQUESTED_MODEL_BYTES));
            f.requested_group = requested;
            f.served_group = served.or(f.served_group);
            f.deployment = deployment.or(f.deployment);
            f.provider = provider.map(str::to_owned).or_else(|| f.provider.take());
        });
    }

    pub fn add_attempt(&self, upstream_status: Option<u16>, fallback: bool) {
        self.with(|f| {
            f.attempts = f.attempts.saturating_add(1);
            f.upstream_status = upstream_status.or(f.upstream_status);
            f.fallback_used |= fallback;
        });
    }

    /// The session and the W3C trace the client attached to the call.
    pub fn set_session(&self, session_id: Option<&str>, trace_id: Option<&str>) {
        self.with(|f| {
            f.session_id = session_id.map(|s| truncate_text(s, 256));
            f.trace_id = trace_id.map(str::to_owned);
        });
    }

    /// The agent an A2A call or an `a2a/<agent>` chat resolved to.
    pub fn set_agent(&self, agent: AgentId) {
        self.with(|f| f.agent = Some(agent));
    }

    /// What admission attributed the call to: the end user the request resolved to and the
    /// effective tags (the checked ones, never the raw request values). Calls the gateway makes
    /// for the request (a judge, an embedding) are admitted under the same context, so what they
    /// add is merged: nothing the request's own admission recorded is ever taken away.
    pub fn set_attribution(&self, end_user: Option<EndUserId>, tags: Vec<String>) {
        self.with(|f| {
            f.end_user = end_user.or(f.end_user);
            for tag in tags {
                if !f.tags.contains(&tag) {
                    f.tags.push(tag);
                }
            }
        });
    }

    pub fn set_tool(&self, server: McpServerId, tool: &str) {
        self.with(|f| {
            f.mcp_server = Some(server);
            f.tool = Some(truncate_text(tool, 256));
        });
    }

    /// Adds the decisions of one guardrail run. A block takes every body out at once: the early
    /// copy, the handed-over ones and the masked flag.
    pub fn add_guardrails(&self, decisions: Vec<GuardrailDecision>) {
        self.with(|f| {
            let blocked = decisions
                .iter()
                .any(|decision| decision.decision == "block");
            f.guardrails.extend(decisions);
            if blocked {
                f.early_request_body = None;
                f.request_body = None;
                f.response_body = None;
                f.upstream_request = None;
                f.edits_applied = 0;
                f.edits_in_body = 0;
            }
        });
    }

    /// A guardrail edit was applied to the request: the body handed over next is the edited version.
    pub fn note_guardrail_edit(&self) {
        self.with(|f| f.edits_applied = f.edits_applied.saturating_add(1));
    }

    /// A guardrail is bound for this request: its body is kept only in the version the plugin stage
    /// hands over, never the one read before it.
    pub fn set_guardrails_bound(&self) {
        self.with(|f| f.guardrail_state = GuardrailKnowledge::Bound);
    }

    /// Resolution completed and no guardrail applies, so the body read before the plugin stage may be
    /// kept. A request already known to be bound stays bound.
    pub fn set_guardrails_free(&self) {
        self.with(|f| {
            if f.guardrail_state != GuardrailKnowledge::Bound {
                f.guardrail_state = GuardrailKnowledge::Free;
            }
        });
    }

    /// The request as parsed, before the plugin stage; see `early_request_body`.
    pub fn set_early_request(&self, request: Bytes) {
        self.with(|f| f.early_request_body = Some(request));
    }

    pub fn set_usage(&self, usage: Usage, cache_hit: bool, stream: bool) {
        self.with(|f| {
            f.usage = Some(usage);
            f.cache_hit = cache_hit;
            f.stream = stream;
        });
    }

    /// The settled cost, for display only; absent until the call has settled.
    pub fn set_settlement(&self, cost_display: Money) {
        self.with(|f| f.cost = Some(cost_display));
    }

    pub fn set_stream(&self, stream: bool) {
        self.with(|f| f.stream = stream);
    }

    pub fn set_error(&self, code: &str, message: &str) {
        self.with(|f| f.error = Some((code.to_owned(), message.to_owned())));
    }

    /// Whether the policy of this request's team keeps any body, so the edge need not hold
    /// the bytes of requests whose bodies are never stored.
    pub fn wants_bodies(&self) -> bool {
        self.body_budget().is_some()
    }

    /// The largest body the policy of this request keeps, `None` when it keeps none.
    pub fn body_budget(&self) -> Option<usize> {
        let p = self.with(|f| f.principal)?;
        let policy = self.hook.policies.resolve(p.org, p.team);
        (policy.body_mode != litellm_domain::request_log::retention::BodyMode::None)
            .then_some(policy.max_body_bytes as usize)
    }

    /// The request asked for redaction (`litellm.logging.redact = true`, A.3.13.8, which only
    /// tightens): the record keeps no body of it, whatever the retention policy allows.
    pub fn set_redact_bodies(&self) {
        self.with(|f| f.redact_bodies = true);
    }

    pub fn set_bodies(&self, request: Option<Bytes>, response: Option<Bytes>) {
        self.with(|f| {
            if request.is_some() {
                f.edits_in_body = f.edits_applied;
            }
            f.request_body = request.or(f.request_body.take());
            f.response_body = response.or(f.response_body.take());
        });
    }

    /// A streamed response body outgrew the policy's bound and was not kept.
    pub fn note_stream_body_over_bound(&self) {
        self.hook.sink.stream_body_over_bound();
    }

    pub fn set_upstream_request(&self, upstream_request: Bytes) {
        self.with(|f| f.upstream_request = Some(upstream_request));
    }

    /// Builds the record and enqueues it, after the response has been sent. Returns the
    /// rollup-only decision as `false` (nothing written in detail) so tests can observe it.
    pub fn finish(&self, end: ResponseEnd) -> bool {
        let facts = self.with(std::mem::take);
        let Some(request_id) = end.request_id else {
            return false;
        };
        let outcome = classify_outcome(&OutcomeInput {
            http_status: end.http_status,
            error_code: facts.error.as_ref().map(|(code, _)| code.as_str()),
            cancelled_by_client: end.cancelled_by_client,
            stage: stage_of(&facts, end.http_status),
        });
        let policy = match facts.principal {
            Some(p) => self.hook.policies.resolve(p.org, p.team),
            None => self.hook.policies.platform(),
        };
        let draw = self.hook.draw.draw();
        let decision = {
            let mut limiter = self
                .hook
                .limiter
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            decide_sample(
                outcome,
                policy.success_sample_rate,
                draw,
                &mut limiter,
                // Only the per-address limit of failed authentications reads it; a call without an
                // address shares the unspecified one.
                self.client_ip
                    .unwrap_or(IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)),
                end.ended_at,
            )
        };
        let SampleDecision::Keep { weight } = decision else {
            // The rollup still counts it: the writer folds every record, kept or not, so the
            // record goes on with a zero weight and the writer skips its detail row.
            let record = self.record(request_id, &end, outcome, &facts, 0, false);
            self.hook.sink.try_record(record, None);
            return false;
        };
        let (stored, payload) = self.body_of(&facts, &policy, outcome);
        let record = self.record(request_id, &end, outcome, &facts, weight, stored);
        self.hook.sink.try_record(record, payload);
        true
    }

    fn body_of(
        &self,
        facts: &Facts,
        policy: &RetentionPolicy,
        outcome: Outcome,
    ) -> (bool, Option<BodyPayload>) {
        let Some(principal) = facts.principal else {
            return (false, None);
        };
        if facts.redact_bodies {
            return (false, None);
        }
        let effect = guardrail_effect(&facts.guardrails);
        let BodyDecision::Store {
            masked_only,
            include_upstream,
        } = body_decision(policy, outcome, true, effect)
        else {
            return (false, None);
        };
        // A body a guardrail masked is kept only in the version the guardrail produced; when the
        // pipeline did not hand that version over, nothing is kept (fail closed).
        // The body carries every edit applied so far, and one kept as masked carries at least one.
        let current = facts.edits_in_body == facts.edits_applied;
        if !current || (masked_only && facts.edits_applied == 0) {
            return (false, None);
        }
        let Ok(redactor) = BodyRedactor::new(&self.hook.redactor, policy) else {
            tracing::warn!(event = "request_log_policy_pattern_invalid");
            return (false, None);
        };
        let max = policy.max_body_bytes as usize;
        let mut hits = 0u32;
        let mut truncated = false;
        let mut part = |bytes: Option<&Bytes>| -> Vec<u8> {
            let (cut, was_cut) = truncate_body(bytes.map_or(&[][..], |b| &b[..]), max);
            truncated |= was_cut;
            let text = String::from_utf8_lossy(&cut);
            let (redacted, n) = redactor.redact(&text);
            hits = hits.saturating_add(n);
            redacted.into_bytes()
        };
        // Unknown guardrails keep nothing; bound ones keep only the version the plugin stage handed
        // over; the copy read before it is for requests whose resolution completed with none.
        let request_source = match facts.guardrail_state {
            GuardrailKnowledge::Unknown => return (false, None),
            GuardrailKnowledge::Bound => facts.request_body.as_ref(),
            GuardrailKnowledge::Free => facts
                .request_body
                .as_ref()
                .or(facts.early_request_body.as_ref()),
        };
        let request = part(request_source);
        let response = part(facts.response_body.as_ref());
        let upstream = include_upstream
            .then_some(facts.upstream_request.as_ref())
            .flatten()
            .map(|b| part(Some(b)));
        if request.is_empty() && response.is_empty() {
            return (false, None);
        }
        (
            true,
            Some(BodyPayload {
                team_id: principal.team,
                request,
                response,
                upstream_request: upstream,
                truncated,
                redactions: serde_json::json!({ "hits": hits }),
            }),
        )
    }

    fn record(
        &self,
        request_id: RequestId,
        end: &ResponseEnd,
        outcome: Outcome,
        facts: &Facts,
        weight: u32,
        body_stored: bool,
    ) -> RequestLogRecord {
        let auth_failed = outcome == Outcome::RejectedAuth;
        let p = facts.principal.filter(|_| !auth_failed);
        let (surface, route_family) = facts
            .class
            .clone()
            .unwrap_or_else(|| (self.surface, self.route_family.clone()));
        RequestLogRecord {
            request_id,
            started_at: self.started_at,
            ended_at: end.ended_at,
            ttft_ms: end.ttft_ms,
            instance_id: Some(self.hook.instance_id),
            surface,
            route_family,
            http_status: end.http_status,
            outcome,
            error_code: facts.error.as_ref().map(|(code, _)| code.clone()),
            error_message: facts
                .error
                .as_ref()
                .map(|(_, message)| redact_error_message(&self.hook.redactor, message)),
            upstream_status: facts.upstream_status,
            key_id: p.and_then(|p| p.key),
            key_prefix: auth_failed.then(|| facts.key_prefix.clone()).flatten(),
            org_id: p.map(|p| p.org),
            team_id: p.map(|p| p.team),
            project_id: facts.project.filter(|_| p.is_some()),
            user_id: p.and_then(|p| p.user),
            service_account_id: p.and_then(|p| p.service_account),
            end_user_id: facts.end_user.filter(|_| p.is_some()),
            agent_id: facts.agent.filter(|_| p.is_some()),
            client_ip: self.client_ip,
            user_agent: self.user_agent.clone(),
            session_id: facts.session_id.clone().filter(|_| p.is_some()),
            tags: facts.tags.clone(),
            requested_model: facts.requested_model.clone(),
            requested_group_id: facts.requested_group,
            served_group_id: facts.served_group,
            deployment_id: facts.deployment,
            provider: facts.provider.clone(),
            attempts: facts.attempts,
            fallback_used: facts.fallback_used,
            cache_hit: facts.cache_hit,
            stream: facts.stream,
            usage_summary: facts.usage.clone(),
            cost_display: facts.cost,
            trace_id: facts.trace_id.clone(),
            mcp_server_id: facts.mcp_server,
            tool_name: facts.tool.clone(),
            guardrails: facts.guardrails.clone(),
            body_stored,
            sample_weight: weight,
        }
    }
}

fn guardrail_effect(decisions: &[GuardrailDecision]) -> GuardrailEffect {
    if decisions.iter().any(|d| d.decision == "block") {
        GuardrailEffect::Blocked
    } else if decisions.iter().any(|d| d.decision == "mask") {
        GuardrailEffect::Masked
    } else {
        GuardrailEffect::None
    }
}

/// Where the request ended, from what was learned: without a principal it never got past
/// authentication, without a served deployment it never reached dispatch.
fn stage_of(facts: &Facts, status: u16) -> Stage {
    if facts.principal.is_none() {
        Stage::Auth
    } else if facts.attempts == 0 {
        Stage::Admission
    } else if status < 400 {
        Stage::Settlement
    } else {
        Stage::Dispatch
    }
}

tokio::task_local! {
    /// The context of the request the current task serves, set around the pipeline's run so the
    /// pipeline can add facts without every function carrying the context.
    static CURRENT: Arc<RequestLogContext>;
}

impl RequestLogContext {
    /// Runs `work` with this context as the current one.
    pub async fn scope<F: std::future::Future>(self: &Arc<Self>, work: F) -> F::Output {
        CURRENT.scope(Arc::clone(self), work).await
    }

    /// The current context, for work that is moved to a task of its own.
    pub fn current() -> Option<Arc<RequestLogContext>> {
        CURRENT.try_with(Arc::clone).ok()
    }

    /// Calls `f` with the current context; nothing happens outside a request that is logged.
    pub fn with_current(f: impl FnOnce(&RequestLogContext)) {
        CURRENT.try_with(|current| f(current)).ok();
    }

    /// What a settlement says about the call: the groups, the deployment and provider, the
    /// metered usage, one attempt per model operation, and the cost the operations were priced at
    /// (for display; the ledger holds the authoritative figure).
    pub fn note_settlement(&self, items: &[SettleItem]) {
        self.with(|f| {
            let mut total: Option<Money> = None;
            for item in items {
                total = match total {
                    Some(sum) => sum.checked_add(item.cost.total).ok().or(Some(sum)),
                    None => Some(item.cost.total),
                };
                if let UsageDetail::Llm {
                    requested_group,
                    served_group,
                    deployment,
                    provider,
                    usage,
                    cache_hit,
                    ..
                } = &item.usage_detail
                {
                    f.attempts = f.attempts.saturating_add(1);
                    f.requested_group = Some(*requested_group);
                    f.served_group = Some(*served_group);
                    f.deployment = Some(*deployment);
                    f.provider = Some(provider.clone());
                    f.usage = Some(usage.clone());
                    f.cache_hit |= *cache_hit;
                }
            }
            f.cost = total;
        });
    }

    /// What the gateway's own handler says of the response: the deployment that served the call,
    /// whether a fallback did, and the cost of a call that was not streamed. What the settlement
    /// already recorded wins: the ledger's figures are never replaced by these.
    pub fn note_response(&self, facts: ResponseFacts) {
        self.with(|f| {
            f.deployment = f.deployment.or(facts.deployment);
            f.fallback_used |= facts.fallback;
            f.cost = f.cost.or(facts.cost);
        });
    }
}
