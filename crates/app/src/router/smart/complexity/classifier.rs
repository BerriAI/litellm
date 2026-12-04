//! The model calls of the complexity router's classifiers (design §8.24.3): a classifier is a
//! sub call of the request, booked under `router_classifier`, with one attempt, no fallback and
//! the profile's `timeout_ms`, behind a circuit breaker per organization, profile and classifier
//! group. Its answer is data to the strategy: any failure of the call, an open breaker included,
//! is a [`ClassifierFailure`] the profile's fallback rule answers, never an error of the request.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;
use litellm_domain::money::Money;
use litellm_domain::smart_routing::decision::ClassifierFailureReason;
use litellm_domain::smart_routing::profile::ComplexityCfg;
use litellm_ports::smart_state::{BreakerKey, ClassifierBreakers};
use litellm_protocol::Extra;
use litellm_protocol::chat;
use litellm_protocol::decisions::SystemOneRequest;
use serde_json::{Value, json};

use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::runtime::Late;
use crate::router::smart::hook::SmartCtx;
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::smart_routing::complexity::post::{
    human_text, message_text, strip_reminder_blocks, system_prompt_of,
};

/// What a classifier is asked: the system role (operator configuration only), the caller's text as
/// the user content, and the output constraints of the call.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifierRequest {
    /// The model group that serves the classifier.
    pub group: String,
    pub system: String,
    /// The user message content: a string, or content parts when images go along.
    pub user: Value,
    pub response_format: Option<Value>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<Value>,
    pub timeout: Duration,
}

/// What an `oss_classifier` is asked: one SystemOne question to the group that serves it.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRequest {
    /// The model group of the profile's `deployment_name`.
    pub group: String,
    /// The SystemOne body without `model`.
    pub body: Extra,
    pub timeout: Duration,
}

/// The provider's answer in the SystemOne form, and what the call cost.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionReply {
    pub response: Value,
    pub cost: Option<Money>,
}

/// What a router-level compaction asks: the native compaction request (a Messages body without
/// the operation fields) to the group that serves it.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryRequest {
    pub group: String,
    /// The Messages body (`messages`, `max_tokens`, optional `system` and `tools`).
    pub body: Extra,
    pub timeout: Duration,
}

/// The provider's whole answer to a native compaction request, and what the call cost.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryReply {
    pub response: Value,
    pub cost: Option<Money>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClassifierReply {
    pub text: String,
    /// What the call cost, when the call reports it.
    pub cost: Option<Money>,
}

/// How a classifier call failed. A refused admission (a budget) is a classifier failure like any
/// other: the request itself is served by the profile's fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassifierFailure {
    Timeout,
    /// The call failed, was refused, or its answer did not parse to a tier.
    Error,
    /// The request was cancelled while the classifier ran.
    Cancelled,
    /// The call was refused admission (a budget).
    BudgetDenied,
    /// The breaker is open: the call was not made.
    BreakerOpen,
}

impl ClassifierFailure {
    pub fn reason(self) -> ClassifierFailureReason {
        match self {
            ClassifierFailure::Timeout => ClassifierFailureReason::Timeout,
            ClassifierFailure::Error => ClassifierFailureReason::ClassifierError,
            ClassifierFailure::Cancelled => ClassifierFailureReason::Cancelled,
            ClassifierFailure::BudgetDenied => ClassifierFailureReason::BudgetDenied,
            ClassifierFailure::BreakerOpen => ClassifierFailureReason::BreakerOpen,
        }
    }
}

impl From<SubCallError> for ClassifierFailure {
    fn from(error: SubCallError) -> ClassifierFailure {
        match error {
            SubCallError::Timeout => ClassifierFailure::Timeout,
            SubCallError::Cancelled => ClassifierFailure::Cancelled,
            SubCallError::BudgetDenied(_) => ClassifierFailure::BudgetDenied,
            SubCallError::Upstream(_) | SubCallError::Internal(_) => ClassifierFailure::Error,
        }
    }
}

/// How the router asks a classifier model: as a child of `parent`, so the call is admitted,
/// limited and billed like any other.
pub trait ClassifierCaller: Send + Sync {
    fn call<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>>;

    /// A SystemOne question as a child of `parent`. A caller that cannot ask one fails the call.
    fn decide<'a>(
        &'a self,
        _parent: &'a SubCallParent,
        _request: &'a DecisionRequest,
    ) -> BoxFuture<'a, Result<DecisionReply, SubCallError>> {
        Box::pin(std::future::ready(Err(SubCallError::Internal(
            "decisions_unsupported",
        ))))
    }
    /// A native compaction request as a child of `parent`. A caller that cannot make one fails
    /// the call.
    fn summarize<'a>(
        &'a self,
        _parent: &'a SubCallParent,
        _request: &'a SummaryRequest,
    ) -> BoxFuture<'a, Result<SummaryReply, SubCallError>> {
        Box::pin(std::future::ready(Err(SubCallError::Internal(
            "compaction_unsupported",
        ))))
    }
}

impl<A: ApiAuthentication + 'static> ClassifierCaller for SubCallRunner<A> {
    fn summarize<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a SummaryRequest,
    ) -> BoxFuture<'a, Result<SummaryReply, SubCallError>> {
        Box::pin(async move {
            let mut body = request.body.clone();
            body.insert("model".to_owned(), Value::String(request.group.clone()));
            body.insert("stream".to_owned(), Value::Bool(false));
            body.insert("compaction".to_owned(), json!({ "type": "summarize" }));
            let messages = serde_json::from_value(Value::Object(body.into_iter().collect()))
                .map_err(|_| SubCallError::Internal("unreadable_request"))?;
            let (response, cost) = self
                .summarize(
                    parent,
                    messages,
                    SubCallOpts {
                        timeout: request.timeout,
                        shape: SubCallShape::Independent,
                    },
                )
                .await?;
            Ok(SummaryReply {
                response: serde_json::to_value(response)
                    .map_err(|_| SubCallError::Internal("unreadable_reply"))?,
                cost,
            })
        })
    }

    fn decide<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a DecisionRequest,
    ) -> BoxFuture<'a, Result<DecisionReply, SubCallError>> {
        Box::pin(async move {
            let (response, cost) = self
                .system_one(
                    parent,
                    SystemOneRequest {
                        model: request.group.clone(),
                        body: request.body.clone(),
                    },
                    SubCallOpts {
                        timeout: request.timeout,
                        shape: SubCallShape::Independent,
                    },
                )
                .await?;
            Ok(DecisionReply {
                response: response.0,
                cost,
            })
        })
    }

    fn call<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        Box::pin(async move {
            let mut body = json!({
                "model": request.group,
                "messages": [
                    { "role": "system", "content": request.system },
                    { "role": "user", "content": request.user },
                ],
                "temperature": 0,
                "stream": false,
            });
            if let Some(object) = body.as_object_mut() {
                if let Some(format) = &request.response_format {
                    object.insert("response_format".to_owned(), format.clone());
                }
                if let Some(limit) = request.max_tokens {
                    object.insert("max_tokens".to_owned(), json!(limit));
                }
                if let Some(effort) = &request.reasoning_effort {
                    object.insert("reasoning_effort".to_owned(), effort.clone());
                }
            }
            let chat_request: chat::Request =
                serde_json::from_value(body).map_err(|_| SubCallError::Internal("rejected"))?;
            let reply = SubCallRunner::chat(
                self,
                parent,
                chat_request,
                SubCallOpts {
                    timeout: request.timeout,
                    shape: SubCallShape::Independent,
                },
            )
            .await?;
            Ok(ClassifierReply {
                text: reply.text,
                cost: reply.cost,
            })
        })
    }
}

fn wall_clock_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// The classifier calls of a gateway: the caller of the model and the breakers around it.
#[derive(Clone)]
pub struct Classifiers {
    caller: Arc<dyn ClassifierCaller>,
    breakers: Arc<dyn ClassifierBreakers>,
    now_ms: fn() -> u64,
}

/// The breaker of a classifier call, or none when the profile switched it off.
#[derive(Debug, Clone, PartialEq)]
pub struct BreakerSetting {
    pub key: BreakerKey,
    pub cooldown_ms: u64,
}

impl Classifiers {
    pub fn new(
        caller: Arc<dyn ClassifierCaller>,
        breakers: Arc<dyn ClassifierBreakers>,
    ) -> Classifiers {
        Classifiers {
            caller,
            breakers,
            now_ms: wall_clock_ms,
        }
    }

    pub fn with_clock(mut self, now_ms: fn() -> u64) -> Classifiers {
        self.now_ms = now_ms;
        self
    }

    /// One classifier call under its breaker. A breaker store that cannot be read counts the
    /// breaker closed, with a warning: a store outage never takes the classifier away. A cancelled
    /// request says nothing about the classifier: its permit is released, which hands a probe back
    /// without closing or reopening the breaker.
    pub async fn call(
        &self,
        breaker: Option<&BreakerSetting>,
        parent: &SubCallParent,
        request: &ClassifierRequest,
    ) -> Result<ClassifierReply, ClassifierFailure> {
        self.guarded(breaker, || self.caller.call(parent, request))
            .await
    }

    /// [`Classifiers::call`] for a SystemOne question, under the same breaker rules.
    pub async fn decide(
        &self,
        breaker: Option<&BreakerSetting>,
        parent: &SubCallParent,
        request: &DecisionRequest,
    ) -> Result<DecisionReply, ClassifierFailure> {
        self.guarded(breaker, || self.caller.decide(parent, request))
            .await
    }

    /// A native compaction request, under no breaker: a failed summary is a request that is not
    /// compacted, never a classifier that is down.
    pub async fn summarize(
        &self,
        parent: &SubCallParent,
        request: &SummaryRequest,
    ) -> Result<SummaryReply, SubCallError> {
        self.caller.summarize(parent, request).await
    }

    /// `call` is started only once the breaker let it through: an open breaker never makes it.
    async fn guarded<'c, T>(
        &self,
        breaker: Option<&BreakerSetting>,
        call: impl FnOnce() -> BoxFuture<'c, Result<T, SubCallError>>,
    ) -> Result<T, ClassifierFailure> {
        let Some(setting) = breaker else {
            return call().await.map_err(Into::into);
        };
        let permit = match self.breakers.acquire(&setting.key, (self.now_ms)()).await {
            Ok(Some(permit)) => Some(permit),
            Ok(None) => {
                tracing::debug!(
                    event = "classifier_breaker_open",
                    profile = %setting.key.profile,
                    classifier_group = %setting.key.classifier_group,
                );
                return Err(ClassifierFailure::BreakerOpen);
            }
            Err(error) => {
                tracing::warn!(
                    event = "classifier_breaker_state_unavailable",
                    profile = %setting.key.profile,
                    error = %error,
                );
                None
            }
        };
        let result = call().await;
        if let Some(permit) = permit {
            let recorded = match &result {
                Ok(_) => self.breakers.record_success(&setting.key, permit).await,
                Err(SubCallError::Cancelled) => self.breakers.release(&setting.key, permit).await,
                Err(error) => {
                    let is_timeout = matches!(error, SubCallError::Timeout);
                    self.breakers
                        .record_failure(
                            &setting.key,
                            permit,
                            is_timeout,
                            (self.now_ms)(),
                            setting.cooldown_ms,
                        )
                        .await
                }
            };
            if let Err(error) = recorded {
                tracing::warn!(
                    event = "classifier_breaker_record_failed",
                    profile = %setting.key.profile,
                    error = %error,
                );
            }
        }
        result.map_err(Into::into)
    }
}

/// The user payload of a classifier: the caller's own text only, in sections the system role
/// declares as material to judge. The current ask comes first in the budget, then the earlier
/// human turns newest first (assistant turns only when the profile asks for them), then the
/// caller's system prompt. Reminder blocks are removed everywhere; tool calls and tool results are
/// never included, because only text parts are read. Each section is cut to the per-turn limit,
/// and nothing exceeds `classifier_context_budget_chars` in total.
pub fn context_payload(
    cfg: &ComplexityCfg,
    messages: &[Value],
    markers: &[(String, String)],
) -> String {
    let budget = usize::try_from(cfg.classifier_context_budget_chars).unwrap_or(usize::MAX);
    let per_turn = cfg
        .classifier_context_per_turn_chars
        .and_then(|limit| usize::try_from(limit).ok())
        .unwrap_or(usize::MAX);
    let turns_wanted = usize::try_from(cfg.classifier_context_window_size).unwrap_or(usize::MAX);
    let mut left = budget;
    let mut take = |text: &str| -> Option<String> {
        let cut: String = text.chars().take(per_turn.min(left)).collect();
        left -= cut.chars().count();
        (!cut.is_empty()).then_some(cut)
    };
    let newest = messages.iter().rposition(|message| {
        message.get("role").and_then(Value::as_str) == Some("user")
            && !human_text(message.get("content"), markers).is_empty()
    });
    let current = newest
        .and_then(|index| messages.get(index))
        .and_then(|message| take(&human_text(message.get("content"), markers)))
        .unwrap_or_default();
    let mut earlier: Vec<String> = Vec::new();
    if turns_wanted > 1 {
        for message in messages.iter().take(newest.unwrap_or(0)).rev() {
            if earlier.len() + 1 >= turns_wanted {
                break;
            }
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let human = role == "user"
                || (role == "assistant" && cfg.classifier_context_include_assistant_turns);
            if !human {
                continue;
            }
            let text = strip_reminder_blocks(&message_text(message.get("content")), markers);
            if let Some(cut) = take(&text) {
                earlier.push(format!("{role}: {cut}"));
            }
        }
        earlier.reverse();
    }
    let system =
        system_prompt_of(messages).and_then(|text| take(&strip_reminder_blocks(&text, markers)));
    let mut sections = Vec::new();
    if let Some(text) = system {
        sections.push(format!("Caller system prompt:\n{text}"));
    }
    if !earlier.is_empty() {
        sections.push(format!("Earlier turns:\n{}", earlier.join("\n")));
    }
    sections.push(format!("Current message:\n{current}"));
    sections.join("\n\n")
}

/// The breaker of a classifier call for this request, keyed by the caller's organization, the
/// profile and the group the classifier model is served by.
pub fn breaker_of(
    cx: &SmartCtx<'_>,
    classifier_group: &str,
    enabled: bool,
    cooldown_seconds: f64,
) -> Option<BreakerSetting> {
    enabled.then(|| BreakerSetting {
        key: BreakerKey {
            org: cx.principal.org.to_string(),
            profile: cx.profile.id.to_string(),
            classifier_group: classifier_group.to_owned(),
        },
        cooldown_ms: (cooldown_seconds * 1000.0).trunc() as u64,
    })
}

/// The parent of a classifier call.
pub fn classifier_parent(cx: &SmartCtx<'_>) -> SubCallParent {
    cx.parent(UsageOrigin::RouterClassifier)
}

impl ClassifierCaller for Late<dyn ClassifierCaller> {
    fn summarize<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a SummaryRequest,
    ) -> BoxFuture<'a, Result<SummaryReply, SubCallError>> {
        match self.get() {
            Some(inner) => inner.summarize(parent, request),
            None => Box::pin(std::future::ready(Err(SubCallError::Internal("not_ready")))),
        }
    }

    fn decide<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a DecisionRequest,
    ) -> BoxFuture<'a, Result<DecisionReply, SubCallError>> {
        match self.get() {
            Some(inner) => inner.decide(parent, request),
            None => Box::pin(std::future::ready(Err(SubCallError::Internal("not_ready")))),
        }
    }

    fn call<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        match self.get() {
            Some(inner) => inner.call(parent, request),
            None => Box::pin(std::future::ready(Err(SubCallError::Internal("not_ready")))),
        }
    }
}
