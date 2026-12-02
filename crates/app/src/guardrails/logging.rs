//! The `logging_only` consumer (design §8.20.2, §8.20.5): after a request has settled, the
//! guardrails mounted in `logging_only` mode check the content its logging policy kept, and the
//! outcome is recorded as a verdict like any other check. The check never blocks anything.
//!
//! Content is read only through the payload store, so every rule that governs logged content
//! applies here: nothing is read when the policy kept none, a body written under a looser mode
//! than the guardrail may see is withheld, and the request's own masks are applied before a
//! driver sees the text. A guardrail may read content only when it declares the `content` data
//! category and, if it is gateway-wide, the organization consented to it (the resolver admits a
//! gateway-wide guardrail only with every declared category consented); anything less fails
//! closed to a `not_run` result.
//!
//! A guardrail whose driver costs money is not run: its check would be an attached operation
//! that no request admitted, and a check that cannot be priced and settled must not run.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::billing::{OperationRole, UsageOrigin};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::guardrails::input::{Direction, RequestFacts};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, FrozenMember, RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId, TeamId};
use litellm_domain::integrations::consent::{DataCategory, declared_categories};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventContent, EventKind, IntegrationEvent,
};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::event_payloads::{PayloadRefs, PayloadRepo};
use litellm_ports::guardrail::{
    GuardrailVerdict, GuardrailVerdictWriter, PiiVault, PolicyFacts, ResolveCtx,
};
use litellm_ports::provider::Protocol;
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use serde_json::Value;

use super::binder::{RefusingModels, instance_of, params_of};
use super::resolver::{
    DriverFacts, GuardrailResolver, ResolveRequest, ResolveStage, ResolvedGuardrails,
};
use super::runner::{GuardrailResult, GuardrailRunner, RequestModels, RunCtx};
use super::view::{GuardrailView, view_for};
use crate::integrations::{InternalConsumer, PayloadError, PayloadStore};

pub const LOGGING_ONLY_CONSUMER: &str = "guardrail_logging_only";

const CONSUMED: &[EventKind] = &[EventKind::Usage];

/// What the log holds of the content of one event.
pub enum LoggedBody {
    /// The event kept no content.
    Absent,
    /// Content was kept but may not be shown to this reader (a looser mode than it may see, or
    /// expired).
    Withheld,
    Content(EventContent),
}

/// Reads the content a call kept, for a reader whose own content setting is `destination`.
pub trait LoggedContent: Send + Sync {
    fn read<'a>(
        &'a self,
        seq: u64,
        team: TeamId,
        destination: ContentMode,
    ) -> BoxFuture<'a, Result<LoggedBody, PayloadError>>;
}

/// [`LoggedContent`] over the payload store: the reference of the event comes from the log and the
/// body is opened under the team's key.
pub struct StoredContent<E: Envelope, R: TeamDekRepo, P: PayloadRepo> {
    store: PayloadStore<E, R, P>,
    refs: Arc<dyn PayloadRefs>,
}

impl<E: Envelope, R: TeamDekRepo, P: PayloadRepo> StoredContent<E, R, P> {
    pub fn new(store: PayloadStore<E, R, P>, refs: Arc<dyn PayloadRefs>) -> StoredContent<E, R, P> {
        StoredContent { store, refs }
    }
}

impl<E: Envelope, R: TeamDekRepo, P: PayloadRepo> LoggedContent for StoredContent<E, R, P> {
    fn read<'a>(
        &'a self,
        seq: u64,
        team: TeamId,
        destination: ContentMode,
    ) -> BoxFuture<'a, Result<LoggedBody, PayloadError>> {
        Box::pin(async move {
            let Some(payload_ref) = self.refs.payload_ref(seq).await? else {
                return Ok(LoggedBody::Absent);
            };
            Ok(
                match self.store.read(team, payload_ref, destination).await? {
                    Some(content) => LoggedBody::Content(content),
                    None => LoggedBody::Withheld,
                },
            )
        })
    }
}

pub struct LoggingOnlyServices {
    pub resolver: Arc<GuardrailResolver>,
    pub runner: Arc<GuardrailRunner>,
    pub drivers: Arc<dyn DriverFacts>,
    pub content: Arc<dyn LoggedContent>,
    pub writer: Arc<dyn GuardrailVerdictWriter>,
    pub default_timeout: Duration,
}

/// The internal consumer that runs `logging_only` guardrails on settled requests.
pub struct LoggingOnlyChecks {
    svc: LoggingOnlyServices,
}

/// The members of the resolved set that run after the request: the instances flagged
/// `logging_only` or mounted in the `logging_only` mode.
fn logging_only_members(resolved: &ResolvedGuardrails) -> Vec<FrozenMember> {
    resolved
        .set
        .members()
        .iter()
        .filter(|member| {
            resolved
                .instances
                .get(&member.guardrail)
                .is_some_and(|row| row.logging_only || row.modes.contains(&Mode::LoggingOnly))
        })
        .cloned()
        .collect()
}

/// Only the primary call a user made is checked: the calls a guardrail or the router made on the
/// request's behalf are not the user's content, and one check per request is enough.
fn is_checked(usage: &UsageEvent) -> bool {
    usage.role == OperationRole::Primary
        && usage.origin == UsageOrigin::User
        && usage.part_index == 0
        && usage.status == UsageEventStatus::Settled
}

/// The protocol a logged body is shaped as, read from the body itself (the log keeps no
/// protocol). `None` for a body no view can read, which is then not checked. The request
/// shapes `input` (Responses) and `messages` with a top-level `system` (Messages) are inferred.
pub fn protocol_of(body: &Value, direction: Direction) -> Option<Protocol> {
    let object = body.as_object()?;
    let has = |key: &str| object.contains_key(key);
    match direction {
        Direction::Request if has("contents") => Some(Protocol::GenerateContent),
        Direction::Request if has("messages") && has("system") => Some(Protocol::Messages),
        Direction::Request if has("messages") => Some(Protocol::Chat),
        Direction::Request if has("input") => Some(Protocol::Responses),
        Direction::Request if has("prompt") => Some(Protocol::TextCompletion),
        Direction::Response if has("candidates") => Some(Protocol::GenerateContent),
        Direction::Response if has("choices") => {
            if object.get("object").and_then(Value::as_str) == Some("text_completion") {
                Some(Protocol::TextCompletion)
            } else {
                Some(Protocol::Chat)
            }
        }
        Direction::Response if has("output") => Some(Protocol::Responses),
        Direction::Response if object.get("type").and_then(Value::as_str) == Some("message") => {
            Some(Protocol::Messages)
        }
        Direction::Request | Direction::Response => None,
    }
}

fn rank(status: GuardrailStatus) -> u8 {
    match status {
        GuardrailStatus::FailedClosed => 5,
        GuardrailStatus::FailedOpen => 4,
        GuardrailStatus::Intervened => 3,
        GuardrailStatus::Flagged => 2,
        GuardrailStatus::Success => 1,
        GuardrailStatus::NotRun => 0,
    }
}

/// What the checks of the request side and the response side ended with, as one outcome: the
/// worst status, the time and units of both, and the highest detection score.
fn fold(results: &[GuardrailResult]) -> (GuardrailStatus, u64, BTreeMap<String, u64>, Option<f64>) {
    let status = results
        .iter()
        .map(|result| result.status)
        .max_by_key(|status| rank(*status))
        .unwrap_or(GuardrailStatus::NotRun);
    let took = results.iter().map(|result| result.took).sum::<Duration>();
    let mut units: BTreeMap<String, u64> = BTreeMap::new();
    for (unit, count) in results.iter().flat_map(|result| result.units.iter()) {
        let slot = units.entry(unit.as_str().to_owned()).or_insert(0);
        *slot = slot.saturating_add(*count);
    }
    let score = results
        .iter()
        .filter_map(|result| result.detection.as_ref()?.score)
        .map(|score| f64::from(score.get()))
        .fold(None, |best: Option<f64>, score| {
            Some(best.map_or(score, |best| best.max(score)))
        });
    (
        status,
        u64::try_from(took.as_millis()).unwrap_or(u64::MAX),
        units,
        score,
    )
}

/// `content` with the masks the request of `event` asked for (§8.19.8).
fn masked(event: &IntegrationEvent, content: EventContent) -> Option<EventContent> {
    let mut carrier = event.clone();
    carrier.content = Some(content);
    carrier.masked().content
}

fn verdict(
    usage: &UsageEvent,
    member: &FrozenMember,
    (status, took_ms, units, score): (GuardrailStatus, u64, BTreeMap<String, u64>, Option<f64>),
) -> GuardrailVerdict {
    GuardrailVerdict {
        request: usage.request_id,
        guardrail: member.guardrail,
        mode: Mode::LoggingOnly,
        status,
        took_ms,
        units,
        sources: member.sources.clone(),
        score,
        org: usage.org,
        team: usage.team,
    }
}

fn outcome_of(
    status: GuardrailStatus,
) -> (GuardrailStatus, u64, BTreeMap<String, u64>, Option<f64>) {
    (status, 0, BTreeMap::new(), None)
}

impl LoggingOnlyChecks {
    pub fn new(svc: LoggingOnlyServices) -> LoggingOnlyChecks {
        LoggingOnlyChecks { svc }
    }

    /// The guardrails of the request of `usage`. A request whose guardrails cannot be resolved
    /// (for example an enforced guardrail the organization has not consented to) gets no check.
    async fn resolve(&self, usage: &UsageEvent) -> Option<ResolvedGuardrails> {
        let ctx = ResolveCtx {
            org: Some(usage.org),
            team: Some(usage.team),
            project: usage.project,
            key: usage.key,
            model_group: requested_group(usage),
            tags: usage.tags.clone(),
            policy: PolicyFacts::default(),
        };
        self.svc
            .resolver
            .resolve(&ResolveRequest {
                ctx: &ctx,
                stage: ResolveStage::PreCall,
                team: TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                opts: ResolveOptions::default(),
                fields: RequestGuardrailFields::default(),
                requested: &[],
            })
            .await
            .map_err(|error| {
                tracing::warn!(
                    event = "logging_only_unresolved",
                    request = %usage.request_id,
                    %error,
                    "the logging_only guardrails of a request could not be resolved"
                );
            })
            .ok()
    }

    /// Whether the guardrail may be shown logged content: it declares the `content` category.
    fn declares_content(&self, resolved: &ResolvedGuardrails, id: GuardrailId) -> bool {
        let Some(row) = resolved.instances.get(&id) else {
            return false;
        };
        let Some(rule) = self.svc.drivers.rule(&row.driver) else {
            return false;
        };
        declared_categories(rule.data_categories, &row.params)
            .is_ok_and(|declared| declared.contains(&DataCategory::Content))
    }

    async fn check_event(
        &self,
        event: &IntegrationEvent,
        usage: &UsageEvent,
    ) -> Result<Vec<GuardrailVerdict>, DeliveryError> {
        let Some(resolved) = self.resolve(usage).await else {
            return Ok(Vec::new());
        };
        let mut verdicts = Vec::new();
        for member in logging_only_members(&resolved) {
            if let Some(found) = self.check_one(event, usage, &resolved, &member).await? {
                verdicts.push(found);
            }
        }
        Ok(verdicts)
    }

    /// One guardrail on one request. `None` when the request kept no content (nothing to check
    /// and nothing to record); a verdict otherwise, `not_run` when the guardrail may not read
    /// the content or could not be run.
    async fn check_one(
        &self,
        event: &IntegrationEvent,
        usage: &UsageEvent,
        resolved: &ResolvedGuardrails,
        member: &FrozenMember,
    ) -> Result<Option<GuardrailVerdict>, DeliveryError> {
        let id = member.guardrail;
        let Some(row) = resolved.instances.get(&id) else {
            return Ok(None);
        };
        let record = |status| Ok(Some(verdict(usage, member, outcome_of(status))));
        if !self.declares_content(resolved, id) {
            tracing::warn!(
                event = "logging_only_content_not_declared",
                guardrail = %id,
                "a logging_only guardrail that does not declare the content category is not run"
            );
            return record(GuardrailStatus::NotRun);
        }
        let facts = RequestFacts {
            key: usage.key,
            org: Some(usage.org),
            team: Some(usage.team),
            user: usage.user,
            tags: usage.tags.clone(),
            ..RequestFacts::default()
        };
        let instance = match instance_of(
            row,
            params_of(row, None),
            (
                RequestModels(Arc::new(RefusingModels)),
                facts,
                PiiVault::default(),
            ),
            self.svc.default_timeout,
        ) {
            Ok(instance) => instance,
            Err(error) => {
                tracing::error!(event = "logging_only_instance_invalid", guardrail = %id, %error);
                return record(GuardrailStatus::FailedClosed);
            }
        };
        if self.svc.runner.metering(&instance).is_some() {
            tracing::warn!(
                event = "logging_only_metered_refused",
                guardrail = %id,
                "a guardrail that costs money is not run after the request"
            );
            return record(GuardrailStatus::NotRun);
        }
        let destination = if row.owner_org == Some(usage.org) {
            ContentMode::Full
        } else {
            ContentMode::Redacted
        };
        let content = match self
            .svc
            .content
            .read(event.seq, usage.team, destination)
            .await
        {
            Ok(LoggedBody::Absent) => return Ok(None),
            Ok(LoggedBody::Withheld) => return record(GuardrailStatus::NotRun),
            Ok(LoggedBody::Content(content)) => content,
            Err(PayloadError::Repo(error)) => {
                tracing::warn!(event = "logging_only_content_unavailable", %error);
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            Err(error) => {
                tracing::error!(event = "logging_only_content_unreadable", guardrail = %id, %error);
                return record(GuardrailStatus::FailedClosed);
            }
        };
        let Some(content) = masked(event, content) else {
            return record(GuardrailStatus::NotRun);
        };
        let group = requested_group(usage).unwrap_or_else(|| ModelGroupId::new(id.ulid()));
        let results = self.run(member, instance, &content, group).await;
        Ok(Some(verdict(usage, member, fold(&results))))
    }

    /// Runs the guardrail on the request side and the response side of `content`, each through
    /// the view of the protocol it is shaped as; a side no view reads is not checked.
    async fn run(
        &self,
        member: &FrozenMember,
        instance: super::runner::GuardrailInstance,
        content: &EventContent,
        group: ModelGroupId,
    ) -> Vec<GuardrailResult> {
        let scan = instance.scan.clone();
        let instances = BTreeMap::from([(member.guardrail, instance)]);
        let set = FrozenGuardrailSet::single(member.clone());
        let mut results = Vec::new();
        for (direction, body) in [
            (Direction::Request, &content.messages),
            (Direction::Response, &content.response),
        ] {
            let Some(view) = protocol_of(body, direction).and_then(view_for) else {
                continue;
            };
            let input = view.extract(body, direction, &scan, group);
            let outcome = self
                .svc
                .runner
                .run(
                    &set,
                    Mode::LoggingOnly,
                    &input,
                    &RunCtx {
                        instances: &instances,
                        streaming: false,
                    },
                )
                .await;
            results.extend(outcome.results);
        }
        results
    }
}

fn requested_group(usage: &UsageEvent) -> Option<ModelGroupId> {
    match &usage.detail {
        UsageDetail::Llm {
            requested_group, ..
        } => Some(*requested_group),
        UsageDetail::Service { .. }
        | UsageDetail::Tool { .. }
        | UsageDetail::Storage { .. }
        | UsageDetail::Operation { .. } => None,
    }
}

impl InternalConsumer for LoggingOnlyChecks {
    fn name(&self) -> &'static str {
        LOGGING_ONLY_CONSUMER
    }

    fn consumes(&self) -> &'static [EventKind] {
        CONSUMED
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            for event in batch {
                let EventBody::Usage(usage) = &event.body else {
                    continue;
                };
                if !is_checked(usage) {
                    continue;
                }
                for found in self.check_event(event, usage).await? {
                    self.svc.writer.write(&found).await.map_err(|error| {
                        tracing::warn!(
                            guardrail = %found.guardrail,
                            request = %found.request,
                            %error,
                            "a logging_only verdict was not recorded"
                        );
                        DeliveryError::Retryable { retry_after: None }
                    })?;
                }
            }
            Ok(())
        })
    }
}
