//! The HTTP helpers of the realtime API (design §8.18.3, B table): `client_secrets` and
//! `transcription_sessions` count one request and bill nothing, and `calls` (the WebRTC SDP
//! exchange) is admitted once per call on the deployment's declared longest call and settled on
//! that bound, because the media never passes the gateway.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::models::{Resolution, ResolvedModel};
use litellm_domain::billing::{
    CallEnd, OperationRole, SafetyFactor, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::ids::RequestId;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::timeouts::RequestBudget;
use litellm_domain::session::turn_bound::{TurnCtx, bound};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_ports::billing::OperationKey;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{DeploymentView, Protocol, ProviderId, upstream_model_of};
use litellm_ports::session::{HelperReply, HelperRequest, RealtimeHelper};
use rust_decimal::prelude::ToPrimitive;
use serde_json::Value;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::realtime::helper_body_refusal;
use crate::admission::{AdmissionFailure, AdmissionShape, CallPlan, PlannedOp};
use crate::auth::{Credentials, Principal, RequestContext, resolve_requested_model};
use crate::billing::{Pricing, settle_item_for_end};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    PipelineServices, charge_of, deployment_url, price_version, settle_with_retries, unique_keys,
    zero_bound,
};
use crate::router::{
    AttemptFailure, AttemptOutcome, DeploymentNeeds, RouteDecision, RouteRequest, RoutingControls,
    group_row,
};

/// The longest SDP offer or helper body the gateway forwards.
pub const MAX_HELPER_BODY_BYTES: usize = 65_536;

/// Settings of the helpers.
#[derive(Debug, Clone, Copy)]
pub struct HelperConfig {
    /// The most audio tokens one second of a call amounts to (§8.18.5.3).
    pub audio_tokens_per_second: u64,
    /// A call is settled on its bound times this factor (§8.18.3).
    pub safety_factor: SafetyFactor,
    /// How long routing and the upstream exchange may take.
    pub budget: Duration,
}

impl Default for HelperConfig {
    fn default() -> HelperConfig {
        HelperConfig {
            audio_tokens_per_second: 20,
            safety_factor: SafetyFactor::DEFAULT,
            budget: Duration::from_secs(30),
        }
    }
}

/// What the edge hands a helper: the client's credentials, the helper asked for, its query and
/// body.
pub struct HelperInbound {
    pub creds: Option<Credentials>,
    pub ctx: RequestContext,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
    pub helper: RealtimeHelper,
    pub content_type: String,
    pub query: Vec<(String, String)>,
    pub body: Bytes,
}

pub struct HelperOutcome {
    pub reply: HelperReply,
    pub ratelimit: RateLimitHeaders,
}

pub struct RealtimeHelpers<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    cfg: HelperConfig,
}

/// The shortest key lifetime the realtime API accepts.
const MIN_KEY_SECONDS: u64 = 10;

impl<A: ApiAuthentication + 'static> RealtimeHelpers<A> {
    pub fn new(svc: Arc<PipelineServices<A>>, cfg: HelperConfig) -> RealtimeHelpers<A> {
        RealtimeHelpers { svc, cfg }
    }

    pub async fn run(&self, inbound: HelperInbound) -> Result<HelperOutcome, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::WEBRTC_CALL)
            .await?;
        let (name, body) = self.named(&inbound)?;
        let requested = self.resolve(&principal, &name)?;
        self.call(&principal, &inbound, requested, body).await
    }

    /// The model the request names and the body to forward. A JSON body is judged and forwarded
    /// as one document: a repeated key is refused, so that the model the gateway authorizes is
    /// the one the upstream reads, and a field outside the helper's allowlist is refused (user
    /// ruling 2026-12-06, ruling 123).
    fn named(&self, inbound: &HelperInbound) -> Result<(String, Bytes), AppError> {
        if inbound.body.len() > MAX_HELPER_BODY_BYTES {
            return Err(AppError::PayloadTooLarge {
                limit_bytes: MAX_HELPER_BODY_BYTES,
            });
        }
        let query = inbound
            .query
            .iter()
            .find(|(name, _)| name == "model")
            .map(|(_, value)| value.clone());
        if inbound.helper == RealtimeHelper::Call {
            return query
                .map(|name| (name, inbound.body.clone()))
                .ok_or_else(|| AppError::InvalidRequest {
                    reason: "the call needs a model".to_owned(),
                });
        }
        let invalid = |reason: &str| AppError::InvalidRequest {
            reason: reason.to_owned(),
        };
        if !inbound.body.is_empty() {
            unique_keys(&inbound.body).map_err(|reason| AppError::InvalidRequest { reason })?;
        }
        let document: Value = if inbound.body.is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_slice(&inbound.body).map_err(|_| invalid("the body is not JSON"))?
        };
        if !document.is_object() {
            return Err(invalid("the body must be a JSON object"));
        }
        if let Some(reason) = helper_body_refusal(inbound.helper, &document) {
            return Err(AppError::InvalidRequest { reason });
        }
        let mut names =
            models_in(&document).ok_or_else(|| invalid("a model field is not a string"))?;
        names.extend(query);
        let name = names
            .first()
            .cloned()
            .ok_or_else(|| invalid("the request needs a model"))?;
        if names.iter().any(|other| *other != name) {
            return Err(invalid("the request names more than one model"));
        }
        Ok((name, inbound.body.clone()))
    }

    fn resolve(&self, principal: &Principal, name: &str) -> Result<ResolvedModel, AppError> {
        let snapshot = self.svc.snapshot.load();
        let requested = match resolve_requested_model(&snapshot, principal, name) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        group_row(&snapshot, principal, requested.group)
            .and_then(|row| row.settings.as_ref())
            .ok_or(AppError::ModelNotFound)?;
        Ok(requested)
    }

    async fn route(
        &self,
        principal: &Principal,
        requested: &ResolvedModel,
    ) -> Result<RouteDecision, AppError> {
        let svc = &*self.svc;
        let now_ms = u64::try_from(svc.clock.now().as_millisecond()).unwrap_or(0);
        let budget_ms = u64::try_from(self.cfg.budget.as_millis()).unwrap_or(u64::MAX);
        let controls = RoutingControls {
            deployment_id: None,
            needs: DeploymentNeeds {
                family: Some(EndpointFamily::Realtime),
                webrtc: true,
                ..DeploymentNeeds::default()
            },
        };
        let excluded = BTreeSet::new();
        let resources = crate::resources::ResourceRefSet::default();
        let request = RouteRequest {
            principal,
            group: requested.clone(),
            protocol: Protocol::Chat,
            controls: &controls,
            continuity: None,
            origin: None,
            affinity: None,
            estimated_tokens: 0,
            budget: RequestBudget {
                deadline_ms: now_ms.saturating_add(budget_ms),
            },
            tags: Vec::new(),
            user_agent: None,
            region: None,
            excluded: &excluded,
            resources: &resources,
            lar1: None,
        };
        Ok(svc.router.route(&request).await?)
    }

    /// One exchange with the upstream of the routed deployment. The model the client named is
    /// replaced by the deployment's own model before the body leaves; nothing but the allowlisted
    /// body is forwarded.
    async fn exchange(
        &self,
        principal: &Principal,
        inbound: &HelperInbound,
        requested: ResolvedModel,
        body: Bytes,
        decision: RouteDecision,
        limits: KeyLimits,
    ) -> Result<HelperReply, AppError> {
        let svc = &*self.svc;
        let started = Instant::now();
        let outcome = self
            .forward(inbound, &decision.deployment, &requested, body, limits)
            .await;
        svc.router.observe(
            decision.in_flight,
            AttemptOutcome {
                group: requested.group,
                captured: requested.captured.clone(),
                org: principal.org,
                probe: decision.probe,
                latency: started.elapsed(),
                tokens: 0,
                failure: outcome.as_ref().err().and_then(|error| match error {
                    AppError::Upstream(failure) => Some(AttemptFailure {
                        status: failure.status,
                        class: failure.class,
                    }),
                    _ => None,
                }),
            },
        );
        outcome
    }

    async fn forward(
        &self,
        inbound: &HelperInbound,
        deployment: &DeploymentRow,
        requested: &ResolvedModel,
        body: Bytes,
        limits: KeyLimits,
    ) -> Result<HelperReply, AppError> {
        let svc = &*self.svc;
        let ports = svc
            .providers
            .get(&ProviderId(deployment.provider.clone()))
            .ok_or(AppError::Internal(
                "the realtime provider is not registered",
            ))?;
        let provider = ports
            .families
            .realtime
            .clone()
            .ok_or(AppError::Internal("the deployment has no realtime port"))?;
        let base = deployment_url(deployment)
            .ok_or(AppError::Internal("the deployment has no base url"))?;
        let credentials = svc.credentials.resolve(deployment, None).await?;
        let view = DeploymentView {
            row: deployment,
            captured_model: requested.captured.as_deref(),
            base_url: &base,
            provider_params: &deployment.params.provider,
            flags: None,
        };
        let upstream_model = upstream_model_of(deployment, requested.captured.as_deref());
        let request = HelperRequest {
            helper: inbound.helper,
            content_type: inbound.content_type.clone(),
            body: constrain(inbound.helper, body, &upstream_model, limits)?,
            query: inbound
                .query
                .iter()
                .filter(|(name, _)| name == "model")
                .map(|(name, _)| (name.clone(), upstream_model.to_string()))
                .collect(),
        };
        tokio::select! {
            biased;
            () = inbound.cancel.cancelled() => Err(AppError::Cancelled),
            reply = provider.helper(&view, &credentials, request) => reply.map_err(AppError::Upstream),
        }
    }

    /// One WebRTC call: admitted on its longest length, exchanged, and settled on that bound.
    async fn call(
        &self,
        principal: &Principal,
        inbound: &HelperInbound,
        requested: ResolvedModel,
        body: Bytes,
    ) -> Result<HelperOutcome, AppError> {
        let svc = &*self.svc;
        let decision = self.route(principal, &requested).await?;
        let deployment = decision.deployment.clone();
        let snapshot = svc.snapshot.load();
        let price = price_version(&snapshot)?;
        let priced_at = svc.clock.now();
        let entry = snapshot.priced_entry(
            &deployment,
            &upstream_model_of(&deployment, requested.captured.as_deref()),
            priced_at,
        );
        let prices = entry
            .as_ref()
            .map(|e| e.lowered.prices.clone())
            .unwrap_or_default();
        let adjustments = entry
            .as_ref()
            .map(|e| e.lowered.adjustments.clone())
            .unwrap_or_default();
        let seconds = deployment
            .params
            .max_call_seconds
            .map(|s| u64::from(s.get()));
        let secs = seconds.ok_or(AdmissionFailure::Unboundable(Unboundable {
            unit: "audio_seconds",
            reason: "call_not_capped",
        }))?;
        let ctx = TurnCtx {
            prices: &prices,
            adjustments: &adjustments,
            at: priced_at,
            context_tokens: Some(0),
            max_turn_window: Duration::from_secs(secs),
            audio_tokens_per_second: self.cfg.audio_tokens_per_second,
            max_output_tokens: deployment
                .params
                .max_response_output_tokens
                .map(|cap| u64::from(cap.get())),
            transcription: false,
            // A call carries only the caller's media: no provider here injects audio.
            injected_audio_seconds: 0,
        };
        let (call_bound, unboundable) = match bound(&ctx, &price) {
            Ok(bound) => (bound, None),
            Err(reason) => (zero_bound(price), Some(reason)),
        };
        let limits = KeyLimits {
            seconds: secs,
            output_cap: deployment
                .params
                .max_response_output_tokens
                .map(|cap| u64::from(cap.get())),
        };
        check_key_lifetime(inbound.helper, &body, limits.seconds)?;
        check_session_caps(inbound.helper, &body, limits.output_cap)?;
        let key = OperationKey {
            request_id: inbound.request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let plan = call_plan(
            &requested,
            &deployment,
            key,
            (call_bound, priced_at),
            unboundable,
        );
        let mut ticket = match svc
            .admission
            .admit(principal, AdmissionShape::WEBRTC_CALL, plan)
            .await
        {
            Ok(ticket) => ticket,
            Err(failure) => return Err(failure.into()),
        };
        let ratelimit = ticket.headers().clone();
        if let Err(failure) = svc.admission.dispatch(&mut ticket, &[key]).await {
            svc.admission.abandon(ticket).await;
            return Err(failure.into());
        }
        let outcome = self
            .exchange(
                principal,
                inbound,
                requested.clone(),
                body,
                decision,
                limits,
            )
            .await;
        let end = match &outcome {
            Ok(_) => CallEnd::CompletedEstimated,
            Err(AppError::Upstream(failure)) if !failure.sent => CallEnd::NotInvoked,
            Err(_) => CallEnd::NoEvidence,
        };
        let usage = match end {
            CallEnd::CompletedEstimated => self.call_usage(secs, &deployment),
            _ => Usage::estimated(),
        };
        let item = ticket.operations().first().and_then(|admitted| {
            let pricing = Pricing {
                prices: &prices,
                adjustments: &adjustments,
                ctx: PricingContext {
                    at: admitted.event_at,
                    explicit_cache: false,
                    price_version: price,
                },
            };
            let detail = UsageDetail::Llm {
                requested_group: requested.group,
                served_group: requested.group,
                deployment: deployment.id,
                provider: deployment.provider.clone(),
                captured_model: requested.captured.clone(),
                usage,
                cache_hit: false,
            };
            match settle_item_for_end(admitted.id, end, detail, &pricing) {
                Ok(mut item) => {
                    item.evidence = Some(serde_json::json!({
                        "webrtc_call": {
                            "max_call_seconds": seconds,
                            "safety_factor": rust_decimal::Decimal::from(self.cfg.safety_factor).to_string(),
                        },
                    }));
                    Some(item)
                }
                Err(error) => {
                    tracing::error!(event = "webrtc_call_unpriceable", %error);
                    None
                }
            }
        });
        if let Err(error) = settle_with_retries(
            &*svc.admission,
            svc.cfg.settle_retries,
            ticket,
            item.into_iter().collect(),
            0,
        )
        .await
        {
            tracing::error!(event = "webrtc_call_settlement_failed", %error);
        }
        outcome.map(|reply| HelperOutcome { reply, ratelimit })
    }

    /// The usage a call is settled on: its longest length of audio and the capped output, each
    /// times the safety factor.
    fn call_usage(&self, secs: u64, deployment: &DeploymentRow) -> Usage {
        let factor = rust_decimal::Decimal::from(self.cfg.safety_factor);
        let scaled = |tokens: u64| {
            (rust_decimal::Decimal::from(tokens) * factor)
                .ceil()
                .to_u64()
                .unwrap_or(u64::MAX)
        };
        let mut usage = Usage::estimated();
        usage.audio_in = scaled(secs.saturating_mul(self.cfg.audio_tokens_per_second));
        usage.audio_out = deployment
            .params
            .max_response_output_tokens
            .map_or(0, |cap| scaled(u64::from(cap.get())));
        usage
    }
}

fn call_plan(
    requested: &ResolvedModel,
    deployment: &DeploymentRow,
    key: OperationKey,
    (bound, priced_at): (UpperBound, jiff::Timestamp),
    unboundable: Option<Unboundable>,
) -> CallPlan {
    CallPlan {
        captured_model: None,
        served_group: requested.group,
        deployment: Some(deployment.id),
        provider: Some(deployment.provider.clone()),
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
        unboundable,
        n: 1,
        ops: vec![PlannedOp {
            key,
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(requested.group),
            contract: SettlementContract::Metered,
            charge: charge_of(Some(deployment)),
            bound,
            priced_at,
        }],
        admit_effects: Vec::new(),
    }
}

/// What the gateway lets a short-lived key it issues amount to: it lives at most `seconds` and
/// its sessions are capped to `output_cap`, the figures the call's bound is computed from.
#[derive(Debug, Clone, Copy)]
struct KeyLimits {
    seconds: u64,
    output_cap: Option<u64>,
}

/// Every `model` string of a JSON document, at any depth: the upstream may read any of them.
/// `None` when a `model` field is not a string.
fn models_in(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::Object(object) => object
            .iter()
            .try_fold(Vec::new(), |mut found, (key, inner)| {
                if key == "model" {
                    found.push(inner.as_str()?.to_owned());
                } else {
                    found.extend(models_in(inner)?);
                }
                Some(found)
            }),
        Value::Array(items) => items.iter().try_fold(Vec::new(), |mut found, inner| {
            found.extend(models_in(inner)?);
            Some(found)
        }),
        _ => Some(Vec::new()),
    }
}

fn set_models(value: &mut Value, model: &str) {
    match value {
        Value::Object(object) => {
            for (key, inner) in object.iter_mut() {
                if key == "model" {
                    *inner = Value::String(model.to_owned());
                } else {
                    set_models(inner, model);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|inner| set_models(inner, model)),
        _ => {}
    }
}

/// The session fields a realtime client secret caps a response's output tokens with.
const SESSION_CAP_FIELDS: [&str; 2] = ["max_output_tokens", "max_response_output_tokens"];

/// User ruling 2026-12-06 (ruling 97): a client secret whose session asks for an output cap above
/// the deployment's (`max_response_output_tokens`, the most a response may produce) is refused
/// with 400 naming the limit before anything is admitted, never lowered. A missing or null cap is
/// filled with the deployment's when the body goes upstream (`constrain`).
fn check_session_caps(
    helper: RealtimeHelper,
    body: &[u8],
    cap: Option<u64>,
) -> Result<(), AppError> {
    let Some(cap) = cap.filter(|_| helper == RealtimeHelper::ClientSecret) else {
        return Ok(());
    };
    let Ok(document) = serde_json::from_slice::<Value>(body) else {
        return Ok(());
    };
    let Some(session) = document.get("session").and_then(Value::as_object) else {
        return Ok(());
    };
    for name in SESSION_CAP_FIELDS {
        match session.get(name) {
            None | Some(Value::Null) => {}
            Some(asked) if asked.as_u64().is_some_and(|asked| asked <= cap) => {}
            Some(_) => {
                return Err(AppError::InvalidRequest {
                    reason: format!(
                        "session.{name} must be a number of tokens at most the model's limit of {cap}"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// The longest a short-lived key lives: the deployment's longest call, and never less than the
/// realtime API accepts.
fn key_seconds(longest_call: u64) -> u64 {
    longest_call.max(MIN_KEY_SECONDS)
}

/// User ruling 2026-12-06 (ruling 125): a short-lived key the client asks to live longer than the
/// deployment's longest call (`max_call_seconds`, the figure the call's bound is computed from) or
/// shorter than the realtime API accepts is refused with 400 naming the range before anything is
/// admitted, never shortened or lengthened. A missing or null lifetime (of a client secret, and of a
/// transcription session per ruling 132) is filled with the longest when the body goes upstream
/// (`constrain`).
fn check_key_lifetime(
    helper: RealtimeHelper,
    body: &[u8],
    longest_call: u64,
) -> Result<(), AppError> {
    let pointer = match helper {
        RealtimeHelper::ClientSecret => "/expires_after/seconds",
        RealtimeHelper::TranscriptionSession => "/client_secret/expires_at/seconds",
        RealtimeHelper::Call => return Ok(()),
    };
    let Ok(document) = serde_json::from_slice::<Value>(body) else {
        return Ok(());
    };
    let longest = key_seconds(longest_call);
    match document.pointer(pointer) {
        None | Some(Value::Null) => Ok(()),
        Some(asked)
            if asked
                .as_u64()
                .is_some_and(|asked| (MIN_KEY_SECONDS..=longest).contains(&asked)) =>
        {
            Ok(())
        }
        Some(_) => Err(AppError::InvalidRequest {
            reason: format!(
                "{} must be a number of seconds from {MIN_KEY_SECONDS} to {longest}, the deployment's longest call",
                pointer.trim_start_matches('/').replace('/', ".")
            ),
        }),
    }
}

/// `holder[key]` as a key expiry whose missing or null parts are filled: the anchor `created_at`
/// and `seconds`. A lifetime the client asked for was checked before admission
/// (`check_key_lifetime`, user ruling 2026-12-06, ruling 125) and goes as asked.
fn fill_expiry(holder: &mut serde_json::Map<String, Value>, key: &str, seconds: u64) {
    let expiry = holder.entry(key).or_insert(Value::Null);
    if !expiry.is_object() {
        *expiry = serde_json::json!({});
    }
    if let Some(expiry) = expiry.as_object_mut() {
        let anchor = expiry.entry("anchor").or_insert(Value::Null);
        if anchor.is_null() {
            *anchor = Value::String("created_at".to_owned());
        }
        let slot = expiry.entry("seconds").or_insert(Value::Null);
        if slot.is_null() {
            *slot = Value::from(seconds);
        }
    }
}

/// The body that goes upstream: every model the client named replaced by the deployment's own,
/// a key's missing lifetime (client secret and transcription session) and a client secret's missing
/// session output cap filled from `limits` (a value the client stated was checked before
/// admission). An SDP offer carries none of these and goes as it is.
fn constrain(
    helper: RealtimeHelper,
    body: Bytes,
    upstream_model: &str,
    limits: KeyLimits,
) -> Result<Bytes, AppError> {
    if helper == RealtimeHelper::Call {
        return Ok(body);
    }
    let mut document: Value = if body.is_empty() {
        Value::Object(serde_json::Map::new())
    } else {
        serde_json::from_slice(&body).map_err(|_| AppError::InvalidRequest {
            reason: "the body is not JSON".to_owned(),
        })?
    };
    set_models(&mut document, upstream_model);
    if helper == RealtimeHelper::TranscriptionSession
        && let Some(root) = document.as_object_mut()
    {
        // Ruling 132: a transcription session's key lives the longest call when the client
        // states no lifetime, as a client secret's does.
        let secret = root
            .entry("client_secret")
            .or_insert_with(|| serde_json::json!({}));
        if !secret.is_object() {
            *secret = serde_json::json!({});
        }
        if let Some(secret) = secret.as_object_mut() {
            fill_expiry(secret, "expires_at", key_seconds(limits.seconds));
        }
    }
    if helper == RealtimeHelper::ClientSecret
        && let Some(root) = document.as_object_mut()
    {
        fill_expiry(root, "expires_after", key_seconds(limits.seconds));
        if let Some(cap) = limits.output_cap
            && let Some(session) = root.get_mut("session").and_then(Value::as_object_mut)
        {
            // A cap the client asked for was checked before admission (`check_session_caps`, user
            // ruling 2026-12-06, ruling 97) and goes as asked; one it left out is the model's.
            for name in SESSION_CAP_FIELDS {
                if session.get(name).is_some_and(Value::is_null) {
                    session.insert(name.to_owned(), Value::from(cap));
                }
            }
            if !SESSION_CAP_FIELDS
                .iter()
                .any(|name| session.contains_key(*name))
            {
                session.insert("max_output_tokens".to_owned(), Value::from(cap));
            }
        }
    }
    serde_json::to_vec(&document)
        .map(Bytes::from)
        .map_err(|_| AppError::Internal("request encoding"))
}
