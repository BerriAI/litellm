//! `POST /v1/guardrails/{name}/apply` (§8.20.7): one named guardrail checks the texts a caller
//! sends, outside any model call. The caller's key must carry `guardrails:apply`, the instance is
//! found among the ones the caller's organization can see, the call counts in the request rate
//! and a guardrail that costs money is billed as an operation of its own. Credentials and the
//! vendor endpoint come from the stored instance, never from the request.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::authz::KeyScope;
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailStatus, GuardrailUnavailable};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpCall, McpPayload, Message, Role, TextPath, TextRef,
};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, FrozenMember, MountSource};
use litellm_domain::guardrails::verdict::{Detection, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId, RequestId};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_ports::billing::{OperationKey, SettleItem};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::guardrail::{Metering, PiiVault};

use super::billing::{priced_bound, settled};
use super::binder::{CallerFacts, RequestModelsFactory, facts_of, instance_of, params_of};
use super::plugin::settlement_of;
use super::resolver::{GuardrailResolver, NamedGuardrail};
use super::runner::{GuardrailInstance, GuardrailRunner, RunCtx, RunOutcome};
use crate::admission::{AdmissionShape, CallPlan, PlannedOp, Ticket};
use crate::auth::{AuthError, Principal};
use crate::billing::{Pricing, settle_item_for_end};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::{CallAdmission, price_version, settle_with_retries, zero_bound};

const MAX_TEXTS: usize = 1_000;
const MAX_TOTAL_BYTES: usize = 1_048_576;
const MCP_SERVER: &str = "guardrail_apply";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputType {
    Request,
    Response,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyMessage {
    pub role: String,
    pub content: String,
}

/// What a caller sends. `language` and `entities` are accepted only to be refused: they are
/// settings of the instance in this system, and a request cannot change a driver's configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyRequest {
    pub guardrail_name: Option<String>,
    pub texts: Vec<String>,
    pub messages: Vec<ApplyMessage>,
    pub input_type: InputType,
    pub language: Option<String>,
    pub entities: Option<Vec<String>>,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyVerdict {
    Allow,
    Modify,
    Flag,
}

impl ApplyVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ApplyVerdict::Allow => "allow",
            ApplyVerdict::Modify => "modify",
            ApplyVerdict::Flag => "flag",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApplyOutcome {
    pub verdict: ApplyVerdict,
    pub texts: Vec<String>,
    pub guardrail: GuardrailRef,
    pub detection: Option<Detection>,
    pub ratelimit: RateLimitHeaders,
}

/// The use case as the HTTP edge calls it.
pub trait GuardrailApply: Send + Sync {
    fn apply<'a>(
        &'a self,
        principal: &'a Principal,
        name: &'a str,
        request: ApplyRequest,
    ) -> BoxFuture<'a, Result<ApplyOutcome, AppError>>;
}

pub struct ApplyParts {
    pub resolver: Arc<GuardrailResolver>,
    pub runner: Arc<GuardrailRunner>,
    pub models: Arc<dyn RequestModelsFactory>,
    pub admission: Arc<dyn CallAdmission>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub default_timeout: Duration,
    pub settle_retries: u32,
}

pub struct GuardrailApplier {
    p: ApplyParts,
}

/// The reserved operation of a guardrail that costs money.
struct Metered {
    key: OperationKey,
    bound: UpperBound,
    metering: Metering,
    price: PriceVersion,
}

struct Books {
    ticket: Ticket,
    metered: Option<Metered>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn role_of(name: &str) -> Role {
    match name {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => Role::Other,
    }
}

fn validate(request: &ApplyRequest, name: &str) -> Result<(), AppError> {
    if request
        .guardrail_name
        .as_deref()
        .is_some_and(|body| body != name)
    {
        return Err(invalid("guardrail_name does not match the path"));
    }
    if request.language.is_some() || request.entities.is_some() {
        return Err(invalid(
            "language and entities are settings of the guardrail, not of a request",
        ));
    }
    let items = request.texts.len() + request.messages.len();
    if items == 0 {
        return Err(invalid("send text, texts or messages"));
    }
    let bytes: usize = request
        .texts
        .iter()
        .map(String::len)
        .chain(request.messages.iter().map(|m| m.content.len()))
        .sum();
    if items > MAX_TEXTS || bytes > MAX_TOTAL_BYTES {
        return Err(AppError::PayloadTooLarge {
            limit_bytes: MAX_TOTAL_BYTES,
        });
    }
    Ok(())
}

/// The mode a check of `input_type` runs in. A guardrail that only checks responses upgrades a
/// request to a response check; one that has no mode for the direction cannot serve the call.
fn mode_for(modes: &[Mode], input_type: InputType) -> Result<(Mode, Direction), AppError> {
    let first = |wanted: [Mode; 2]| wanted.into_iter().find(|mode| modes.contains(mode));
    let request = first([Mode::PreCall, Mode::PreMcpCall])
        .or_else(|| first([Mode::DuringCall, Mode::DuringMcpCall]));
    let response = first([Mode::PostCall, Mode::PostMcpCall]);
    match (input_type, request, response) {
        (InputType::Request, Some(mode), _) => Ok((mode, Direction::Request)),
        (InputType::Request | InputType::Response, _, Some(mode)) => {
            Ok((mode, Direction::Response))
        }
        (InputType::Request | InputType::Response, _, None) => {
            Err(invalid("the guardrail has no mode that checks this input"))
        }
    }
}

fn is_mcp(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::PreMcpCall | Mode::DuringMcpCall | Mode::PostMcpCall
    )
}

fn texts_of(request: &ApplyRequest) -> Vec<TextRef> {
    let plain = request
        .texts
        .iter()
        .enumerate()
        .map(|(index, text)| TextRef {
            path: TextPath::new(format!("/texts/{index}")),
            text: text.clone(),
        });
    let messages = request
        .messages
        .iter()
        .enumerate()
        .map(|(index, message)| TextRef {
            path: TextPath::new(format!("/messages/{index}/content")),
            text: message.content.clone(),
        });
    plain.chain(messages).collect()
}

fn input_of(
    request: &ApplyRequest,
    (mode, direction): (Mode, Direction),
    (model, name): (ModelGroupId, &str),
) -> GuardrailInput {
    let texts = texts_of(request);
    let mcp = is_mcp(mode).then(|| {
        let payload =
            serde_json::json!({ "texts": texts.iter().map(|t| &t.text).collect::<Vec<_>>() });
        McpCall {
            server: MCP_SERVER.to_owned(),
            tool: name.to_owned(),
            payload: match direction {
                Direction::Request => McpPayload::Arguments(payload),
                Direction::Response => McpPayload::Result(payload),
            },
        }
    });
    GuardrailInput {
        direction,
        texts,
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: (!request.messages.is_empty()).then(|| {
            request
                .messages
                .iter()
                .map(|message| Message {
                    role: role_of(&message.role),
                    text: message.content.clone(),
                })
                .collect()
        }),
        mcp,
        model,
        stream_holdback_chars: None,
    }
}

fn plan_of(group: ModelGroupId, ops: Vec<PlannedOp>, unboundable: Option<Unboundable>) -> CallPlan {
    CallPlan {
        captured_model: None,
        served_group: group,
        deployment: None,
        provider: None,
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
        ops,
        admit_effects: Vec::new(),
    }
}

fn unavailable() -> AppError {
    AppError::GuardrailUnavailable {
        cause: GuardrailUnavailable {
            cause: DriverFailure::ForcedClosed,
        },
        retry_after: None,
    }
}

impl GuardrailApplier {
    pub fn new(parts: ApplyParts) -> GuardrailApplier {
        GuardrailApplier { p: parts }
    }

    fn instance(
        &self,
        principal: &Principal,
        named: &NamedGuardrail,
        (request_id, request): (RequestId, &ApplyRequest),
    ) -> Result<GuardrailInstance, AppError> {
        let params = params_of(&named.row, None);
        let mut facts = facts_of(principal, (CallerFacts::default(), &[]), named.disclosure);
        facts.metadata = request.metadata.clone();
        let models = self.p.models.for_request(principal, request_id);
        Ok(instance_of(
            &named.row,
            params,
            (models, facts, PiiVault::default()),
            self.p.default_timeout,
        )?)
    }

    /// Reserves the call: the request in the rate of the caller's scopes, and for a guardrail that
    /// costs money its operation at the most the input can cost.
    async fn admit(
        &self,
        principal: &Principal,
        named: &NamedGuardrail,
        (request_id, instance, input): (RequestId, &GuardrailInstance, &GuardrailInput),
    ) -> Result<Books, AppError> {
        let group = ModelGroupId::new(named.row.id.ulid());
        let Some(metering) = self.p.runner.metering(instance) else {
            let ticket = self
                .p
                .admission
                .admit(
                    principal,
                    AdmissionShape::OWNED_READ,
                    plan_of(group, Vec::new(), None),
                )
                .await?;
            return Ok(Books {
                ticket,
                metered: None,
            });
        };
        let snapshot = self.p.snapshot.load();
        let price = price_version(&snapshot)?;
        let chars = u64::try_from(input.text_chars()).unwrap_or(u64::MAX);
        let chars = instance.scan.max_input_chars.map_or(chars, |max| {
            chars.min(u64::try_from(max).unwrap_or(u64::MAX))
        });
        let priced_at = self.p.clock.now();
        let (bound, unboundable) =
            match priced_bound(&snapshot, (price, priced_at), &metering, (chars, 0)) {
                Ok(bound) => (bound, None),
                Err(reason) => (zero_bound(price), Some(reason)),
            };
        let in_spend = named
            .row
            .in_spend
            .or_else(|| {
                named
                    .row
                    .params
                    .get("in_spend")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(metering.in_spend);
        let key = OperationKey {
            request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let op = PlannedOp {
            key,
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::Guardrail(named.row.id),
            contract: SettlementContract::Metered,
            charge: if in_spend {
                ChargePolicy::Billable
            } else {
                ChargePolicy::MeteredOnly
            },
            bound: bound.clone(),
            priced_at,
        };
        let mut ticket = self
            .p
            .admission
            .admit(
                principal,
                AdmissionShape::GUARDRAIL_APPLY,
                plan_of(group, vec![op], unboundable),
            )
            .await?;
        if let Err(failure) = self.p.admission.dispatch(&mut ticket, &[key]).await {
            self.p.admission.abandon(ticket).await;
            return Err(failure.into());
        }
        Ok(Books {
            ticket,
            metered: Some(Metered {
                key,
                bound,
                metering,
                price,
            }),
        })
    }

    fn settle_item(
        &self,
        books: &Books,
        id: GuardrailId,
        outcome: &RunOutcome,
    ) -> Option<SettleItem> {
        let metered = books.metered.as_ref()?;
        let op = books.ticket.operation(&metered.key)?;
        let admitted = books
            .ticket
            .operations()
            .iter()
            .find(|admitted| admitted.key == metered.key)?;
        let event_at = admitted.event_at;
        let run = settled(
            (ResourceRef::Guardrail(id), &metered.bound),
            id,
            &metered.metering,
            &settlement_of(&outcome.results),
        );
        let snapshot = self.p.snapshot.load();
        let entry = run.priced_as.as_ref().and_then(|priced| {
            let markup =
                snapshot.adjustment_for(&priced.provider, None, admitted.pricing_instant());
            snapshot.entry_for(None, &priced.provider, &priced.model, markup)
        });
        let prices = entry
            .as_ref()
            .map(|e| e.lowered.prices.clone())
            .unwrap_or_default();
        let adjustments = entry
            .as_ref()
            .map(|e| e.lowered.adjustments.clone())
            .unwrap_or_default();
        let pricing = Pricing {
            prices: &prices,
            adjustments: &adjustments,
            ctx: PricingContext {
                at: event_at,
                explicit_cache: false,
                price_version: metered.price,
            },
        };
        settle_item_for_end(op, run.end, run.detail.clone(), &pricing)
            .or_else(|_| settle_item_for_end(op, CallEnd::NoEvidence, run.detail, &pricing))
            .map_err(|error| {
                tracing::error!(event = "guardrail_apply_unpriceable", %error);
            })
            .ok()
    }

    async fn close(&self, books: Books, id: GuardrailId, outcome: &RunOutcome) -> RateLimitHeaders {
        let ratelimit = books.ticket.headers().clone();
        let items: Vec<SettleItem> = self.settle_item(&books, id, outcome).into_iter().collect();
        if let Err(error) = settle_with_retries(
            &*self.p.admission,
            self.p.settle_retries,
            books.ticket,
            items,
            0,
        )
        .await
        {
            tracing::error!(event = "guardrail_apply_settlement_failed", %error);
        }
        ratelimit
    }

    async fn run(
        &self,
        principal: &Principal,
        name: &str,
        request: ApplyRequest,
    ) -> Result<ApplyOutcome, AppError> {
        if !principal.scopes.contains(&KeyScope::GuardrailsApply) {
            return Err(AppError::Auth(AuthError::Forbidden));
        }
        validate(&request, name)?;
        let named = self
            .p
            .resolver
            .resolve_named(principal.org, name)?
            .ok_or(AppError::NotFound)?;
        let (mode, direction) = mode_for(&named.row.modes, request.input_type)?;
        let request_id = RequestId::from_ulid(self.p.ids.ulid());
        let id = named.row.id;
        let instance = self.instance(principal, &named, (request_id, &request))?;
        let input = input_of(
            &request,
            (mode, direction),
            (ModelGroupId::new(id.ulid()), &named.row.name),
        );
        let books = self
            .admit(principal, &named, (request_id, &instance, &input))
            .await?;
        let set = FrozenGuardrailSet::single(FrozenMember {
            guardrail: id,
            sources: vec![MountSource::Request],
            priority: named.row.priority,
            run_in_parallel: false,
            scan_raw_request: false,
        });
        let instances = BTreeMap::from([(id, instance)]);
        let outcome = self
            .p
            .runner
            .run(
                &set,
                mode,
                &input,
                &RunCtx {
                    instances: &instances,
                    streaming: false,
                },
            )
            .await;
        let ratelimit = self.close(books, id, &outcome).await;
        present(
            outcome,
            &input,
            GuardrailRef {
                id,
                name: named.row.name,
                mode,
            },
            ratelimit,
        )
    }
}

fn present(
    outcome: RunOutcome,
    input: &GuardrailInput,
    guardrail: GuardrailRef,
    ratelimit: RateLimitHeaders,
) -> Result<ApplyOutcome, AppError> {
    match outcome.verdict {
        Err(refusal) => Err(AppError::GuardrailUnavailable {
            cause: refusal.error,
            retry_after: refusal.retry_after,
        }),
        Ok(Verdict::Block(blocked)) => Err(AppError::GuardrailBlocked(Box::new(
            GuardrailBlocked::new(guardrail, blocked),
        ))),
        Ok(Verdict::Route(_)) => Err(unavailable()),
        Ok(Verdict::Allow | Verdict::Modify(_) | Verdict::Flag(_)) => {
            let edits = outcome.edits.as_ref();
            let texts = input
                .texts
                .iter()
                .map(|original| {
                    edits
                        .and_then(|edits| edits.texts.iter().find(|t| t.path == original.path))
                        .map_or_else(|| original.text.clone(), |edited| edited.text.clone())
                })
                .collect();
            let modified = edits.is_some_and(|edits| !edits.texts.is_empty());
            let flagged = outcome
                .results
                .iter()
                .any(|result| result.status == GuardrailStatus::Flagged);
            Ok(ApplyOutcome {
                verdict: if modified {
                    ApplyVerdict::Modify
                } else if flagged {
                    ApplyVerdict::Flag
                } else {
                    ApplyVerdict::Allow
                },
                texts,
                guardrail,
                detection: outcome
                    .results
                    .iter()
                    .find_map(|result| result.detection.clone()),
                ratelimit,
            })
        }
    }
}

impl GuardrailApply for GuardrailApplier {
    fn apply<'a>(
        &'a self,
        principal: &'a Principal,
        name: &'a str,
        request: ApplyRequest,
    ) -> BoxFuture<'a, Result<ApplyOutcome, AppError>> {
        Box::pin(self.run(principal, name, request))
    }
}
