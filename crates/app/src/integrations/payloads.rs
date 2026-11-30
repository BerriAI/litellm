//! Retention and redaction of event bodies (design §8.19.4, §8.19.8, D28): what of a call's
//! request and response may be kept, in what form, sealed under which key, and who may read it.
//!
//! Redaction happens before anything is sealed or stored, so an unredacted body never reaches
//! the database. A body is written only when the effective logging policy allows content, and
//! the sealed bytes ride the settlement transaction as one extra statement.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::detect::pii::{self, PiiEntity};
use litellm_domain::detect::{Finding, mask, secrets};
use litellm_domain::controls::RequestControls;
use litellm_domain::ids::TeamId;
use litellm_domain::integrations::EventContent;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::usage::event::EventControls;
use litellm_domain::integrations::policy::{
    ContentMode, LoggingPolicy, RedactionRule, RequestOverride, effective_content,
    header_permitted, merge,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::event_payloads::{PayloadRef, PayloadRepo, PayloadRepoError, SealedPayload};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::license::{RuntimeDecision, RuntimeGate};
use crate::secrets::TeamSealer;

/// Written into `event_payloads.redaction_version`: bumped when the redaction output changes.
pub const REDACTION_VERSION: u32 = 1;

const AAD_PREFIX: &[u8] = b"litellm/event_payload/v1";
const ROOTS: [&str; 2] = ["messages", "response"];
const IDENTITY_FIELDS: [&str; 10] = [
    "user",
    "user_id",
    "end_user",
    "user_email",
    "key_alias",
    "team_alias",
    "user_api_key_alias",
    "user_api_key_user_id",
    "user_api_key_user_email",
    "user_api_key_team_alias",
];

/// Prepares the body of one event from a call's request and response.
pub struct ContentCapture;

/// What a policy's redaction rules amount to for one content mode.
struct Rules {
    pii: Vec<PiiEntity>,
}

impl ContentCapture {
    /// The body to keep, or `None` when nothing may be kept. `mode` is the effective content
    /// mode. Secret detection runs in every mode, the other configured rules only in
    /// `Redacted`. A rule that cannot be applied (an unknown PII entity, a CEL rule, which has
    /// no evaluator yet) keeps the whole body out instead of weakening the redaction.
    pub fn prepare(
        policy: &LoggingPolicy,
        request: &Value,
        response: &Value,
        mode: ContentMode,
    ) -> Option<EventContent> {
        if mode == ContentMode::None || policy.max_content_bytes == 0 {
            return None;
        }
        let rules = Self::rules(policy, mode)?;
        let mut root = json!({ "messages": request.clone(), "response": response.clone() });
        for path in &policy.exclude_fields {
            exclude(&mut root, path);
        }
        if let Some(messages) = root.get_mut("messages") {
            filter_headers(messages, policy);
            if policy.redact_identity {
                strip_identity(messages);
            }
        }
        redact(&mut root, &rules);
        let messages = root
            .get_mut("messages")
            .map(Value::take)
            .unwrap_or_default();
        let response = root
            .get_mut("response")
            .map(Value::take)
            .unwrap_or_default();
        let (messages, response) = truncate(
            messages,
            response,
            usize::try_from(policy.max_content_bytes).unwrap_or(usize::MAX),
        );
        Some(EventContent {
            messages,
            response,
            redaction_version: REDACTION_VERSION,
        })
    }

    fn rules(policy: &LoggingPolicy, mode: ContentMode) -> Option<Rules> {
        let mut entities = Vec::new();
        if mode == ContentMode::Redacted {
            for rule in &policy.redaction {
                match rule {
                    RedactionRule::Secrets => {}
                    RedactionRule::Pii { entities: named } => {
                        let parsed = if named.is_empty() {
                            PiiEntity::ALL.to_vec()
                        } else {
                            named
                                .iter()
                                .map(|name| name.parse::<PiiEntity>())
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(|_| {
                                    tracing::warn!(
                                        event = "event_content_dropped",
                                        reason = "unknown_pii_entity"
                                    );
                                })
                                .ok()?
                        };
                        entities.extend(parsed);
                    }
                    RedactionRule::Cel { .. } => {
                        tracing::warn!(event = "event_content_dropped", reason = "cel_rule");
                        return None;
                    }
                }
            }
        }
        entities.sort();
        entities.dedup();
        Some(Rules { pii: entities })
    }
}

fn exclude(root: &mut Value, path: &str) {
    let segments: Vec<&str> = path.split('.').collect();
    if segments.iter().any(|s| s.is_empty()) {
        return;
    }
    match segments[..] {
        [only] if ROOTS.contains(&only) => root[only] = Value::Null,
        [first, ..] if ROOTS.contains(&first) => remove_at(root, &segments),
        _ => {}
    }
}

fn remove_at(node: &mut Value, segments: &[&str]) {
    let Some((head, rest)) = segments.split_first() else {
        return;
    };
    if rest.is_empty() {
        match node {
            Value::Object(map) => {
                map.remove(*head);
            }
            Value::Array(items) => {
                if let Some(item) = head.parse::<usize>().ok().and_then(|i| items.get_mut(i)) {
                    *item = Value::Null;
                }
            }
            _ => {}
        }
        return;
    }
    let child = match node {
        Value::Object(map) => map.get_mut(*head),
        Value::Array(items) => head.parse::<usize>().ok().and_then(|i| items.get_mut(i)),
        _ => None,
    };
    if let Some(child) = child {
        remove_at(child, rest);
    }
}

fn filter_headers(request: &mut Value, policy: &LoggingPolicy) {
    let Some(object) = request.as_object_mut() else {
        return;
    };
    match object.get_mut("headers") {
        Some(Value::Object(headers)) => {
            headers.retain(|name, _| header_permitted(&policy.header_allowlist, name));
        }
        Some(_) => {
            object.remove("headers");
        }
        None => {}
    }
}

fn strip_identity(request: &mut Value) {
    let Some(object) = request.as_object_mut() else {
        return;
    };
    for field in IDENTITY_FIELDS {
        object.remove(field);
    }
    if let Some(Value::Object(metadata)) = object.get_mut("metadata") {
        for field in IDENTITY_FIELDS {
            metadata.remove(field);
        }
    }
}

fn redact(node: &mut Value, rules: &Rules) {
    match node {
        Value::String(text) => {
            if let Some(masked) = redact_text(text, rules) {
                *text = masked;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| redact(item, rules)),
        Value::Object(map) => map.values_mut().for_each(|value| redact(value, rules)),
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn redact_text(text: &str, rules: &Rules) -> Option<String> {
    let mut findings: Vec<Finding<()>> = secrets::scan(text)
        .into_iter()
        .map(|f| Finding {
            kind: (),
            range: f.range,
        })
        .collect();
    if !rules.pii.is_empty() {
        findings.extend(pii::scan(text, &rules.pii).into_iter().map(|f| Finding {
            kind: (),
            range: f.range,
        }));
    }
    (!findings.is_empty()).then(|| mask(text, &findings))
}

/// Keeps at most `max` bytes of serialized body between the two halves: the request gets what
/// the response does not need of its half, and a half that does not fit becomes a
/// `{"_truncated": true, "text": ...}` prefix of its serialization.
fn truncate(messages: Value, response: Value, max: usize) -> (Value, Value) {
    let (Ok(m), Ok(r)) = (
        serde_json::to_string(&messages),
        serde_json::to_string(&response),
    ) else {
        return (Value::Null, Value::Null);
    };
    if m.len().saturating_add(r.len()) <= max {
        return (messages, response);
    }
    let messages_budget = m.len().min(max - r.len().min(max / 2));
    let response_budget = r.len().min(max - messages_budget);
    (
        cut(&m, messages_budget, messages),
        cut(&r, response_budget, response),
    )
}

fn cut(text: &str, budget: usize, whole: Value) -> Value {
    if text.len() <= budget {
        return whole;
    }
    let end = (0..=budget)
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0);
    json!({ "_truncated": true, "text": &text[..end] })
}

#[derive(Debug, thiserror::Error)]
pub enum PayloadError {
    #[error("the event body cannot be encoded")]
    Encode,
    #[error("the event body cannot be sealed")]
    Seal,
    #[error("the event body cannot be opened")]
    Open,
    #[error("the stored event body has an unknown format")]
    Format,
    #[error(transparent)]
    Repo(#[from] PayloadRepoError),
}

#[derive(Serialize, Deserialize)]
struct Stored<C> {
    mode: ContentMode,
    content: C,
}

/// Seals bodies under their team's data key and reads them back for destinations that may see
/// content.
pub struct PayloadStore<E: Envelope, R: TeamDekRepo, P: PayloadRepo> {
    sealer: Arc<TeamSealer<E, R>>,
    repo: P,
    ids: Arc<dyn IdGen>,
    clock: Arc<dyn Clock>,
}

fn aad(payload_ref: PayloadRef, team: TeamId) -> Vec<u8> {
    let mut out = AAD_PREFIX.to_vec();
    out.extend_from_slice(&payload_ref.ulid().to_bytes());
    out.extend_from_slice(&team.ulid().to_bytes());
    out
}

impl<E: Envelope, R: TeamDekRepo, P: PayloadRepo> PayloadStore<E, R, P> {
    pub fn new(
        sealer: Arc<TeamSealer<E, R>>,
        repo: P,
        ids: Arc<dyn IdGen>,
        clock: Arc<dyn Clock>,
    ) -> PayloadStore<E, R, P> {
        PayloadStore {
            sealer,
            repo,
            ids,
            clock,
        }
    }

    /// `content` sealed under the data key of `team` with a fresh reference. The ciphertext is
    /// bound to the reference and the team, so a row moved under another reference cannot be
    /// opened. Nothing is stored here: the settlement transaction writes the returned payload.
    pub async fn write(
        &self,
        team: TeamId,
        content: &EventContent,
        mode: ContentMode,
        expires_at: Timestamp,
    ) -> Result<SealedPayload, PayloadError> {
        let payload_ref = PayloadRef::new(self.ids.ulid());
        let plain =
            serde_json::to_vec(&Stored { mode, content }).map_err(|_| PayloadError::Encode)?;
        let sealed = self
            .sealer
            .seal(team, &aad(payload_ref, team), &plain)
            .await
            .map_err(|_| PayloadError::Seal)?;
        Ok(SealedPayload {
            payload_ref,
            team,
            sealed,
            redaction_version: content.redaction_version,
            expires_at,
        })
    }

    /// The body of `payload_ref` for a destination whose own content setting is `destination`:
    /// nothing is read for `None`, and a body written under a looser mode than the destination
    /// allows is withheld. Expired bodies read as absent whether or not retention has deleted
    /// them yet. Only destinations that declare `requires_content` and the guardrail logging
    /// consumers call this.
    pub async fn read(
        &self,
        team: TeamId,
        payload_ref: PayloadRef,
        destination: ContentMode,
    ) -> Result<Option<EventContent>, PayloadError> {
        if destination == ContentMode::None {
            return Ok(None);
        }
        let Some(stored) = self.repo.get(team, payload_ref).await? else {
            return Ok(None);
        };
        if stored.expires_at <= self.clock.now() {
            return Ok(None);
        }
        let plain = self
            .sealer
            .open(team, &aad(payload_ref, team), &stored.sealed)
            .await
            .map_err(|_| PayloadError::Open)?;
        let body: Stored<EventContent> =
            serde_json::from_slice(&plain).map_err(|_| PayloadError::Format)?;
        if destination < body.mode {
            tracing::warn!(
                event = "event_content_withheld",
                reason = "destination_stricter"
            );
            return Ok(None);
        }
        Ok(Some(body.content))
    }
}

/// The logging policy in force for a call: the strictest of its org, team and key policies.
pub trait LoggingPolicySource: Send + Sync {
    fn policy(&self, principal: &Principal) -> Arc<LoggingPolicy>;
}

/// Reads the policies from the configuration snapshot (organization, team) and from the
/// principal (key). The organization's policy is the root, a team or key policy can only tighten
/// what is above it, and a scope with no policy of its own inherits the defaults, which keep no
/// content.
pub struct SnapshotPolicies {
    snapshot: SnapshotHandle,
    defaults: Arc<LoggingPolicy>,
}

impl SnapshotPolicies {
    pub fn new(snapshot: SnapshotHandle) -> SnapshotPolicies {
        SnapshotPolicies {
            snapshot,
            defaults: Arc::new(LoggingPolicy::default()),
        }
    }
}

impl LoggingPolicySource for SnapshotPolicies {
    fn policy(&self, principal: &Principal) -> Arc<LoggingPolicy> {
        let snapshot = self.snapshot.load();
        let org = snapshot.orgs.get(&principal.org);
        let from_org = org.and_then(|config| config.org.logging_policy.as_ref());
        let from_team = org
            .and_then(|config| config.teams.iter().find(|team| team.id == principal.team))
            .and_then(|team| team.logging_policy.as_ref());
        let from_key = principal.key_admission.logging_policy.as_ref();
        if from_org.is_none() && from_team.is_none() && from_key.is_none() {
            return Arc::clone(&self.defaults);
        }
        let root = from_org.unwrap_or(&self.defaults);
        let merged = [from_team, from_key]
            .into_iter()
            .flatten()
            .fold(root.clone(), |parent, child| merge(&parent, child));
        Arc::new(merged)
    }
}

/// A call's decision to keep content: the policy and the content mode it allows.
#[derive(Debug, Clone)]
pub struct ContentPlan {
    pub team: TeamId,
    pub policy: Arc<LoggingPolicy>,
    pub mode: ContentMode,
}

/// What the call pipeline asks of the content store: whether a call keeps content at all, and
/// the sealed body of one that does. Sealing never fails a call, it only leaves the body out.
pub trait CallContent: Send + Sync {
    fn plan(&self, principal: &Principal, request: Option<RequestOverride>) -> Option<ContentPlan>;

    fn seal<'a>(
        &'a self,
        plan: &'a ContentPlan,
        request: &'a Value,
        response: &'a Value,
    ) -> BoxFuture<'a, Option<SealedPayload>>;
}

/// Keeps no content (the default policy of every scope).
pub struct NoContent;

impl CallContent for NoContent {
    fn plan(&self, _: &Principal, _: Option<RequestOverride>) -> Option<ContentPlan> {
        None
    }

    fn seal<'a>(
        &'a self,
        _: &'a ContentPlan,
        _: &'a Value,
        _: &'a Value,
    ) -> BoxFuture<'a, Option<SealedPayload>> {
        Box::pin(async { None })
    }
}

pub struct ContentRecorder<E: Envelope, R: TeamDekRepo, P: PayloadRepo> {
    policies: Arc<dyn LoggingPolicySource>,
    store: PayloadStore<E, R, P>,
    clock: Arc<dyn Clock>,
}

impl<E: Envelope, R: TeamDekRepo, P: PayloadRepo> ContentRecorder<E, R, P> {
    pub fn new(
        policies: Arc<dyn LoggingPolicySource>,
        store: PayloadStore<E, R, P>,
        clock: Arc<dyn Clock>,
    ) -> ContentRecorder<E, R, P> {
        ContentRecorder {
            policies,
            store,
            clock,
        }
    }
}

impl<E: Envelope, R: TeamDekRepo, P: PayloadRepo> CallContent for ContentRecorder<E, R, P> {
    fn plan(&self, principal: &Principal, request: Option<RequestOverride>) -> Option<ContentPlan> {
        let policy = self.policies.policy(principal);
        let mode = effective_content(&policy, None, request);
        (mode != ContentMode::None && policy.retention_days > 0).then_some(ContentPlan {
            team: principal.team,
            policy,
            mode,
        })
    }

    fn seal<'a>(
        &'a self,
        plan: &'a ContentPlan,
        request: &'a Value,
        response: &'a Value,
    ) -> BoxFuture<'a, Option<SealedPayload>> {
        Box::pin(async move {
            let content = ContentCapture::prepare(&plan.policy, request, response, plan.mode)?;
            let expires_at = self
                .clock
                .now()
                .checked_add(SignedDuration::from_hours(
                    24 * i64::from(plan.policy.retention_days),
                ))
                .ok()?;
            match self
                .store
                .write(plan.team, &content, plan.mode, expires_at)
                .await
            {
                Ok(payload) => Some(payload),
                Err(error) => {
                    tracing::warn!(event = "event_content_not_kept", %error);
                    None
                }
            }
        })
    }
}

/// What a request asks of the destinations that receive its events, once the policy and the
/// licence allow it (§8.19.5, §8.19.8).
pub trait RequestEventControls: Send + Sync {
    fn resolve(&self, principal: &Principal, controls: &RequestControls) -> EventControls;
}

fn masks_of(controls: &RequestControls) -> EventControls {
    EventControls {
        mask_input: controls.trace.mask_input == Some(true),
        mask_output: controls.trace.mask_output == Some(true),
        ..EventControls::default()
    }
}

/// Honors no request to leave destinations out (the masks still apply).
pub struct NoEventControls;

impl RequestEventControls for NoEventControls {
    fn resolve(&self, _: &Principal, controls: &RequestControls) -> EventControls {
        masks_of(controls)
    }
}

/// A request may leave destinations out only when the key or team policy allows it
/// (`allow_request_disable`) and the licence covers `request_callback_override`; without the
/// licence the request is ignored and the gate alerts. `no-log` is ignored altogether when
/// `[logging] global_disable_no_log_param` is set.
pub struct PolicyEventControls {
    policies: Arc<dyn LoggingPolicySource>,
    gate: Arc<dyn RuntimeGate>,
    ignore_no_log: bool,
}

/// `[logging]` (design §8.19.5): `global_disable_no_log_param` makes the gateway ignore the client
/// `no-log` shorthand of `x-litellm-disable-integrations`.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LoggingSettings {
    pub global_disable_no_log_param: bool,
}

impl PolicyEventControls {
    pub fn from_logging(
        policies: Arc<dyn LoggingPolicySource>,
        gate: Arc<dyn RuntimeGate>,
        logging: &LoggingSettings,
    ) -> PolicyEventControls {
        PolicyEventControls {
            policies,
            gate,
            ignore_no_log: logging.global_disable_no_log_param,
        }
    }
}

impl RequestEventControls for PolicyEventControls {
    fn resolve(&self, principal: &Principal, controls: &RequestControls) -> EventControls {
        let masks = masks_of(controls);
        let requested = &controls.disable_integrations;
        if requested.is_empty() || !self.policies.policy(principal).allow_request_disable {
            return masks;
        }
        let scope = format!("request_callback_override:{}", principal.org);
        if self
            .gate
            .runtime(FeatureId::RequestCallbackOverride, &scope)
            != RuntimeDecision::Allowed
        {
            return masks;
        }
        EventControls {
            no_log: requested.no_log && !self.ignore_no_log,
            disabled: requested.ids.clone(),
            ..masks
        }
    }
}
