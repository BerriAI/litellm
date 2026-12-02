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
//! The protocol a logged body is read as is the route family the request log recorded for the
//! request; only a request the log has no row for falls back to the shape of the body.
//!
//! A guardrail whose driver costs money is billed as an attached operation of the original
//! request (`Attached(GuardrailLogging)`, the request's id and part numbering, the original
//! principal's budget scopes), admitted after the fact through the normal admission and settled
//! on the units the check reported. A check that cannot be priced, that would exceed a hard
//! budget (which also raises a budget alert) or that has no principal to be billed to is not
//! run and is recorded as `not_run` at no cost.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::{
    AttachedRole, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::guardrails::input::{Direction, GuardrailInput, RequestFacts, ScanScope};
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
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::billing::{BillingScopes, OperationKey, SettleItem};
use litellm_ports::clock::Clock;
use litellm_ports::event_payloads::{PayloadRefs, PayloadRepo};
use litellm_ports::guardrail::{
    GuardrailVerdict, GuardrailVerdictWriter, Metering, PiiVault, PolicyFacts, ResolveCtx,
    UnitBasis,
};
use litellm_ports::provider::Protocol;
use litellm_ports::request_log::RequestRoutes;
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use serde_json::Value;

use super::apply::plan_of;
use super::billing::{Reserved, priced_bound, settle_reserved};
use super::binder::{RefusingModels, effective_in_spend, instance_of, params_of};
use super::resolver::{
    DriverFacts, GuardrailResolver, ResolveRequest, ResolveStage, ResolvedGuardrails,
};
use super::runner::{GuardrailResult, GuardrailRunner, RequestModels, RunCtx};
use super::view::{GuardrailView, view_for};
use crate::admission::{AdmissionFailure, AdmissionShape, PlannedOp, Ticket};
use crate::auth::{Principal, billed_principal};
use crate::config::SnapshotHandle;
use crate::inference::{CallAdmission, price_version, settle_with_retries};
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
    pub routes: Arc<dyn RequestRoutes>,
    pub default_timeout: Duration,
}

/// The internal consumer that runs `logging_only` guardrails on settled requests.
pub struct LoggingOnlyChecks {
    svc: LoggingOnlyServices,
    /// Bills the checks of guardrails that cost money; without it those checks are not run. It
    /// is set once the admission it needs exists.
    billing: OnceLock<LoggingBilling>,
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

/// The protocol of the route family the request log recorded (`chat`, `messages`, ...). A family
/// no guardrail view reads is not checked.
pub fn protocol_of_family(family: &str) -> Option<Protocol> {
    match family {
        "chat" => Some(Protocol::Chat),
        "messages" => Some(Protocol::Messages),
        "responses" => Some(Protocol::Responses),
        "completions" => Some(Protocol::TextCompletion),
        "gemini" => Some(Protocol::GenerateContent),
        "embeddings" => Some(Protocol::Embeddings),
        _ => None,
    }
}

/// The protocol a logged body is read as: the recorded route family when the log has one, and
/// only without a record the shape of the body (see [`shaped_as`]). `None` for a body no view can
/// read, which is then not checked.
pub fn protocol_of(body: &Value, direction: Direction, recorded: Option<&str>) -> Option<Protocol> {
    if !body.is_object() {
        return None;
    }
    match recorded {
        Some(family) => protocol_of_family(family),
        None => shaped_as(body, direction),
    }
}

/// The fallback for a request the log has no row for: the shapes `input` (Responses) and
/// `messages` with a top-level `system` (Messages) are inferred, and an inference can be wrong.
fn shaped_as(body: &Value, direction: Direction) -> Option<Protocol> {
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
        LoggingOnlyChecks {
            svc,
            billing: OnceLock::new(),
        }
    }

    /// Starts billing the checks of guardrails that cost money. The first call wins.
    pub fn enable_billing(&self, billing: LoggingBilling) {
        if self.billing.set(billing).is_err() {
            tracing::warn!(event = "logging_only_billing_already_enabled");
        }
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
        let members = logging_only_members(&resolved);
        if members.is_empty() {
            return Ok(Vec::new());
        }
        let family = self
            .svc
            .routes
            .route_family(usage.request_id)
            .await
            .map_err(|error| {
                tracing::warn!(event = "logging_only_route_unavailable", %error);
                DeliveryError::Retryable { retry_after: None }
            })?;
        let mut verdicts = Vec::new();
        for (index, member) in members.iter().enumerate() {
            let at = Checked {
                event,
                usage,
                resolved: &resolved,
                family: family.as_deref(),
                index,
            };
            if let Some(found) = self.check_one(&at, member).await? {
                verdicts.push(found);
            }
        }
        Ok(verdicts)
    }

    /// One guardrail on one request. `None` when the request kept no content (nothing to check
    /// and nothing to record); a verdict otherwise, `not_run` when the guardrail may not read
    /// the content, could not be billed or could not be run.
    async fn check_one(
        &self,
        at: &Checked<'_>,
        member: &FrozenMember,
    ) -> Result<Option<GuardrailVerdict>, DeliveryError> {
        let (event, usage) = (at.event, at.usage);
        let id = member.guardrail;
        let Some(row) = at.resolved.instances.get(&id) else {
            return Ok(None);
        };
        let record = |status| Ok(Some(verdict(usage, member, outcome_of(status))));
        if !self.declares_content(at.resolved, id) {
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
        let params = params_of(row, None);
        let instance = match instance_of(
            row,
            params.clone(),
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
        let metering = self.svc.runner.metering(&instance);
        if metering
            .as_ref()
            .is_some_and(|m| self.billing.get().is_none() || m.units.is_empty())
        {
            tracing::warn!(
                event = "logging_only_metered_refused",
                guardrail = %id,
                "a guardrail whose cost cannot be billed to the request is not run"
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
        let inputs = inputs_of(&content, &instance.scan, (group, at.family));
        if inputs.is_empty() {
            return record(GuardrailStatus::NotRun);
        }
        let reservation = match (&metering, self.billing.get()) {
            (Some(metering), Some(billing)) => {
                let bill = Bill {
                    usage,
                    id,
                    index: at.index,
                    metering,
                    charge: charge_of(effective_in_spend(row, &params, metering.in_spend)),
                };
                match billing
                    .reserve(&bill, billed_size(&inputs, &instance.scan, metering))
                    .await
                {
                    Ok(reservation) => Some(reservation),
                    Err(declined) => {
                        tracing::warn!(
                            event = "logging_only_check_declined",
                            guardrail = %id,
                            reason = declined.as_str(),
                            "the check of a guardrail that costs money was not run"
                        );
                        return record(GuardrailStatus::NotRun);
                    }
                }
            }
            _ => None,
        };
        let results = self.run(member, instance, &inputs).await;
        if let (Some(reservation), Some(billing)) = (reservation, self.billing.get()) {
            billing.settle(reservation, &results).await;
        }
        Ok(Some(verdict(usage, member, fold(&results))))
    }

    /// Runs the guardrail on each side of the logged call that has text to check.
    async fn run(
        &self,
        member: &FrozenMember,
        instance: super::runner::GuardrailInstance,
        inputs: &[(Direction, GuardrailInput)],
    ) -> Vec<GuardrailResult> {
        let instances = BTreeMap::from([(member.guardrail, instance)]);
        let set = FrozenGuardrailSet::single(member.clone());
        let mut results = Vec::new();
        for (_, input) in inputs {
            let outcome = self
                .svc
                .runner
                .run(
                    &set,
                    Mode::LoggingOnly,
                    input,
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

/// What one check is made of: the event it reads, the resolved guardrails, the recorded route
/// family of the request and the check's place among the checks of the request.
struct Checked<'a> {
    event: &'a IntegrationEvent,
    usage: &'a UsageEvent,
    resolved: &'a ResolvedGuardrails,
    family: Option<&'a str>,
    index: usize,
}

/// The request side and the response side of `content`, each extracted through the view of the
/// protocol it is read as; a side no view reads is left out.
fn inputs_of(
    content: &EventContent,
    scan: &ScanScope,
    (group, family): (ModelGroupId, Option<&str>),
) -> Vec<(Direction, GuardrailInput)> {
    [
        (Direction::Request, &content.messages),
        (Direction::Response, &content.response),
    ]
    .into_iter()
    .filter_map(|(direction, body)| {
        let view = protocol_of(body, direction, family).and_then(view_for)?;
        Some((direction, view.extract(body, direction, scan, group)))
    })
    .collect()
}

fn charge_of(in_spend: bool) -> ChargePolicy {
    if in_spend {
        ChargePolicy::Billable
    } else {
        ChargePolicy::MeteredOnly
    }
}

/// The most characters and images the checks of `inputs` can bill: each side up to the
/// instance's `max_input_chars`, and one more unit of the largest unit size for every side after
/// the first, because each side is a check of its own that rounds up on its own.
fn billed_size(
    inputs: &[(Direction, GuardrailInput)],
    scan: &ScanScope,
    metering: &Metering,
) -> (u64, u64) {
    let cap = scan.max_input_chars;
    let chars: u64 = inputs
        .iter()
        .map(|(_, input)| {
            let chars = input.text_chars();
            u64::try_from(cap.map_or(chars, |cap| chars.min(cap))).unwrap_or(u64::MAX)
        })
        .fold(0, u64::saturating_add);
    let unit = metering
        .units
        .iter()
        .filter_map(|rule| match rule.basis {
            UnitBasis::Chars { per_unit } => Some(per_unit.get()),
            UnitBasis::Images => None,
        })
        .max()
        .unwrap_or(0);
    let sides = u64::try_from(inputs.len().saturating_sub(1)).unwrap_or(u64::MAX);
    let images = inputs
        .iter()
        .map(|(_, input)| u64::try_from(input.images.len()).unwrap_or(u64::MAX))
        .fold(0, u64::saturating_add);
    (chars.saturating_add(unit.saturating_mul(sides)), images)
}

/// Who a logged call is billed to: the principal of the request's billing scope and the end user
/// it was attributed to, if any.
pub struct Billee {
    pub principal: Arc<Principal>,
    /// The external id of the end user, which the admission resolves the end user's limits by.
    pub end_user: Option<String>,
}

/// The billee of a logged call. `None` when there is none.
pub trait LoggedPrincipals: Send + Sync {
    fn principal<'a>(&'a self, usage: &'a UsageEvent) -> BoxFuture<'a, Option<Billee>>;
}

/// [`LoggedPrincipals`] from the ledger: the billing scope the request's main operation recorded
/// (organization, team, project, key lineage root, user), with the limits of the organization,
/// team and project from the configuration snapshot. This reads stored billing facts only: no key
/// is looked up and nothing is authenticated. A request with no main operation in the ledger, or
/// one that recorded another organization or team than its usage event, has no principal.
pub struct LedgerPrincipals {
    scopes: Arc<dyn BillingScopes>,
    snapshot: SnapshotHandle,
}

impl LedgerPrincipals {
    pub fn new(scopes: Arc<dyn BillingScopes>, snapshot: SnapshotHandle) -> LedgerPrincipals {
        LedgerPrincipals { scopes, snapshot }
    }
}

impl LoggedPrincipals for LedgerPrincipals {
    fn principal<'a>(&'a self, usage: &'a UsageEvent) -> BoxFuture<'a, Option<Billee>> {
        Box::pin(async move {
            let scope = match self.scopes.scope_of(usage.request_id).await {
                Ok(Some(scope)) => scope,
                Ok(None) => {
                    tracing::warn!(
                        event = "logging_only_no_main_operation",
                        request = %usage.request_id
                    );
                    return None;
                }
                Err(error) => {
                    tracing::warn!(event = "logging_only_scope_unreadable", %error);
                    return None;
                }
            };
            if scope.org != usage.org || scope.team != usage.team {
                tracing::error!(
                    event = "logging_only_scope_mismatch",
                    request = %usage.request_id,
                    "the ledger and the usage event name different owners of a request"
                );
                return None;
            }
            billed_principal(&self.snapshot.load(), &scope)
                .map(|principal| Billee {
                    principal: Arc::new(principal),
                    end_user: scope.end_user_external.clone(),
                })
                .map_err(|error| {
                    tracing::warn!(event = "logging_only_scope_not_servable", %error);
                })
                .ok()
        })
    }
}

/// Bills the checks of `logging_only` guardrails that cost money. A check is an attached
/// operation of the original request, admitted after the fact against the original principal's
/// scopes by the normal admission, and settled with the units the check reported.
pub struct LoggingBilling {
    pub admission: Arc<dyn CallAdmission>,
    pub principals: Arc<dyn LoggedPrincipals>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
    pub ops: Arc<dyn OpsAlertWriter>,
    pub settle_retries: u32,
}

/// What one billed check needs to be admitted.
struct Bill<'a> {
    usage: &'a UsageEvent,
    id: GuardrailId,
    index: usize,
    metering: &'a Metering,
    charge: ChargePolicy,
}

/// Why a check was not admitted. None of them runs the check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Declined {
    /// The check has no price, so its cost cannot be bounded.
    Unpriced,
    /// A hard budget of the original request's scopes would be exceeded.
    OverBudget,
    /// No principal to bill, or the admission refused or failed.
    Unavailable,
}

impl Declined {
    fn as_str(self) -> &'static str {
        match self {
            Declined::Unpriced => "unpriced",
            Declined::OverBudget => "over_budget",
            Declined::Unavailable => "unavailable",
        }
    }
}

/// An admitted and dispatched check, until it settles.
struct Reservation {
    ticket: Ticket,
    key: OperationKey,
    bound: UpperBound,
    metering: Metering,
    price: PriceVersion,
    id: GuardrailId,
}

/// The identities of a request made by the end user `external`, in every place a source can read.
fn identities_of(external: Option<String>) -> RequestIdentities {
    RequestIdentities {
        header: external.clone(),
        body_user: external.clone(),
        anthropic_user_id: external.clone(),
        safety_identifier: external,
    }
}

/// The slot of the `index`th check of a request. The operations of the request itself are
/// numbered up from 1 when it is admitted, so the checks count down from the highest slot and
/// never meet them.
fn logging_slot(index: usize) -> Slot {
    Slot(u16::MAX.saturating_sub(u16::try_from(index).unwrap_or(u16::MAX)))
}

impl LoggingBilling {
    /// Admits and dispatches the operation of one check at the most `size` (characters, images)
    /// can cost.
    async fn reserve(&self, bill: &Bill<'_>, size: (u64, u64)) -> Result<Reservation, Declined> {
        let usage = bill.usage;
        let Billee {
            principal,
            end_user,
        } = self
            .principals
            .principal(usage)
            .await
            .ok_or(Declined::Unavailable)?;
        let snapshot = self.snapshot.load();
        let price = price_version(&snapshot).map_err(|_| Declined::Unpriced)?;
        let priced_at = self.clock.now();
        let bound =
            priced_bound(&snapshot, (price, priced_at), bill.metering, size).map_err(|reason| {
                tracing::warn!(event = "logging_only_unpriced", guardrail = %bill.id, ?reason);
                Declined::Unpriced
            })?;
        let key = OperationKey {
            request_id: usage.request_id,
            attempt_index: usage.attempt_index,
            part_index: usage.part_index,
            slot: logging_slot(bill.index),
        };
        let op = PlannedOp {
            key,
            role: OperationRole::Attached(AttachedRole::GuardrailLogging),
            parent: Some(OperationKey {
                slot: usage.slot,
                ..key
            }),
            origin: UsageOrigin::System,
            resource: litellm_domain::resource::ResourceRef::Guardrail(bill.id),
            contract: SettlementContract::Metered,
            charge: bill.charge,
            bound: bound.clone(),
            priced_at,
        };
        let group = requested_group(usage).unwrap_or_else(|| ModelGroupId::new(bill.id.ulid()));
        let mut plan = plan_of(group, vec![op], None);
        // The end user is resolved by the admission as for any call, so its limits apply; every
        // identity names the same end user, whichever source the organization picks.
        plan.end_user = identities_of(end_user);
        let mut ticket = match self
            .admission
            .admit(&principal, AdmissionShape::LOGGING_CHECK, plan)
            .await
        {
            Ok(ticket) => ticket,
            Err(failure) => return Err(self.declined(usage, failure).await),
        };
        if let Err(failure) = self.admission.dispatch(&mut ticket, &[key]).await {
            self.admission.abandon(ticket).await;
            return Err(self.declined_after(failure));
        }
        Ok(Reservation {
            ticket,
            key,
            bound,
            metering: bill.metering.clone(),
            price,
            id: bill.id,
        })
    }

    /// An admission refusal: a hard budget raises a budget alert, which is the existing alert
    /// path of the budget, and the scope's new admissions are then refused by the normal budget
    /// rule.
    async fn declined(&self, usage: &UsageEvent, failure: AdmissionFailure) -> Declined {
        match failure {
            AdmissionFailure::BudgetExceeded { scope } => {
                self.alert_over_budget(usage, &scope.to_string()).await;
                Declined::OverBudget
            }
            other => {
                tracing::warn!(event = "logging_only_admission_refused", failure = %other);
                Declined::Unavailable
            }
        }
    }

    fn declined_after(&self, failure: AdmissionFailure) -> Declined {
        tracing::warn!(event = "logging_only_dispatch_refused", failure = %failure);
        Declined::Unavailable
    }

    async fn alert_over_budget(&self, usage: &UsageEvent, scope: &str) {
        let alert = OpsAlert {
            alert_type: litellm_domain::alerting::AlertType::BudgetAlerts,
            level: litellm_domain::alerting::AlertType::BudgetAlerts.default_level(),
            org: Some(usage.org),
            summary: format!(
                "a logging_only guardrail check was not run: budget exceeded for {scope}"
            ),
            detail: serde_json::json!({
                "request_id": usage.request_id.to_string(),
                "scope": scope,
                "reason": "logging_only_check_over_budget",
            }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::warn!(%error, "the budget alert of a logging_only check was not written");
        }
    }

    /// Settles the operation on what the check reported. A failure is logged: the verdict stands,
    /// and recovery settles what was left reserved.
    async fn settle(&self, reservation: Reservation, results: &[GuardrailResult]) {
        let item: Option<SettleItem> = settle_reserved(
            &self.snapshot.load(),
            &reservation.ticket,
            &Reserved {
                id: reservation.id,
                key: &reservation.key,
                bound: &reservation.bound,
                metering: &reservation.metering,
                price: reservation.price,
            },
            results,
        );
        if let Err(error) = settle_with_retries(
            &*self.admission,
            self.settle_retries,
            reservation.ticket,
            item.into_iter().collect(),
            0,
        )
        .await
        {
            tracing::error!(event = "logging_only_settlement_failed", %error);
        }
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
