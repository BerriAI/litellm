//! The retrieve tool of a compressing guardrail (§8.20.10): the originals of the texts the
//! guardrail shortened are kept sealed under the call's id for the caller's team, the request
//! offers the model the tool that reads them back, and the gateway answers the model's calls of
//! it by running the model again, so the client never sees the tool.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::cache::cache_ttl;
use litellm_domain::guardrails::retrieve::{RetrieveTool, is_hash, retrieval_id_of};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::RetentionSource;
use litellm_ports::clock::IdGen;
use litellm_ports::compression::OriginalsStore;
use litellm_ports::plugin::{CallContextView, PluginOutcome, PrincipalSummary, ResponseView};
use litellm_ports::provider::Protocol;
use serde_json::{Value, json};

use super::view::tool_name_of;
use crate::inference::CallScope;
use crate::platform::compression::{OriginalsUnreadable, OriginalsVault};
use crate::plugins::rerun::{RerunFailure, RerunModel, Shape};

/// How many times the model may ask for compressed content within one request: the reference
/// implementation's bound on retrievals per loop.
pub const DEFAULT_MAX_RERUNS: u32 = 8;

/// What the retrieval of every guardrail instance runs on, shared by all of them.
pub struct RetrievalBackend {
    vault: OriginalsVault,
    retention: Arc<dyn RetentionSource>,
    ids: Arc<dyn IdGen>,
    rerun: Arc<dyn RerunModel>,
    settings: RetrievalSettings,
}

/// How long originals are kept, how many times the model may ask within one request, and how long
/// the plugin may hold a call for those reruns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetrievalSettings {
    pub ttl: Duration,
    pub max_reruns: u32,
    pub timeout: Duration,
}

impl RetrievalBackend {
    pub fn new(
        (store, sealer): (Arc<dyn OriginalsStore>, Arc<dyn ChunkSealer>),
        retention: Arc<dyn RetentionSource>,
        (ids, rerun): (Arc<dyn IdGen>, Arc<dyn RerunModel>),
        settings: RetrievalSettings,
    ) -> RetrievalBackend {
        RetrievalBackend {
            vault: OriginalsVault::new(store, sealer, "gr"),
            retention,
            ids,
            rerun,
            settings,
        }
    }

    pub fn timeout(&self) -> Duration {
        self.settings.timeout
    }
}

/// The retrieval of one bound guardrail instance, for the caller of the request it is bound to.
pub struct Retrieval {
    backend: Arc<RetrievalBackend>,
    who: PrincipalSummary,
    tool: RetrieveTool,
    shape: Shape,
}

const GONE: &str = "gone: the original content expired and can no longer be retrieved";
const UNKNOWN_HASH: &str = "error: this hash names no compressed content of this request";

impl Retrieval {
    /// `None` for a protocol the gateway cannot answer the tool on.
    pub fn new(
        backend: Arc<RetrievalBackend>,
        who: PrincipalSummary,
        (tool, protocol): (RetrieveTool, Protocol),
    ) -> Option<Retrieval> {
        let shape = if protocol == Protocol::Chat {
            Shape::Chat
        } else if protocol == Protocol::Messages {
            Shape::Messages
        } else {
            return None;
        };
        Some(Retrieval {
            backend,
            who,
            tool,
            shape,
        })
    }

    pub fn tool(&self) -> RetrieveTool {
        self.tool
    }

    pub fn timeout(&self) -> Duration {
        self.backend.timeout()
    }

    /// The id of the call whose originals `request` offers the tool for: the request is the
    /// gateway's own continuation of one a guardrail already shortened.
    pub fn continues(&self, request: &Value) -> bool {
        retrieval_call(request, self.tool).is_some()
    }

    /// Seals the originals under a new call id and returns it; `None` when they cannot be kept,
    /// so the request goes out as it came.
    pub async fn keep(&self, originals: &BTreeMap<String, String>) -> Option<String> {
        let (team, org) = (self.who.team_id?, self.who.org_id?);
        let limits = match self.backend.retention.limits(org, team).await {
            Ok(limits) => limits,
            Err(error) => {
                tracing::warn!(event = "guardrail_retention_unreadable", %error);
                return None;
            }
        };
        let ttl = cache_ttl(self.backend.settings.ttl, &limits)?;
        let call = self.backend.ids.ulid().to_string();
        self.backend
            .vault
            .put(&self.who, team, &call, originals, ttl)
            .await
            .then_some(call)
    }

    /// Notes on the usage event that the tool list the client's request carried grew by the tool.
    pub fn note_added(&self, guardrail: &str) {
        if let Some(scope) = CallScope::current() {
            tracing::info!(
                event = "guardrail_retrieve_tool_added",
                tool = self.tool.name(),
                guardrail
            );
            scope.note_control(json!({
                "control": "guardrail_retrieve_tool",
                "guardrail": guardrail,
                "tool": self.tool.name(),
            }));
        }
    }

    /// Answers the model's calls of the tool in `out` from the kept originals, running the model
    /// again after each answer, until its response asks for nothing of ours.
    pub async fn answer(&self, ctx: &CallContextView, out: &mut ResponseView) -> PluginOutcome {
        let Some(call) = retrieval_call(&ctx.request, self.tool) else {
            return PluginOutcome::CONTINUE;
        };
        let Some(team) = self.who.team_id else {
            return PluginOutcome::CONTINUE;
        };
        let mut request = ctx.request.clone();
        let mut originals: Option<Option<BTreeMap<String, String>>> = None;
        let mut changed = false;
        for part in 1..=self.backend.settings.max_reruns {
            let Some(asked) = self.asked(&out.body) else {
                return if changed {
                    PluginOutcome::MODIFY
                } else {
                    PluginOutcome::CONTINUE
                };
            };
            if originals.is_none() {
                match self.backend.vault.get(&self.who, team, &call).await {
                    Ok(loaded) => originals = Some(loaded),
                    Err(OriginalsUnreadable) => {
                        return PluginOutcome::reject(
                            503,
                            "guardrail_retrieval_unavailable".to_owned(),
                            "compressed content cannot be retrieved right now".to_owned(),
                            None,
                        );
                    }
                }
            }
            let kept = originals.as_ref().and_then(Option::as_ref);
            self.push_exchange(&mut request, &out.body, &asked, kept);
            match self.backend.rerun.rerun(ctx, request.clone(), part).await {
                Ok(body) => {
                    out.body = body;
                    changed = true;
                }
                Err(failure) => return rerun_rejection(failure),
            }
        }
        if self.asked(&out.body).is_some() {
            return PluginOutcome::reject(
                502,
                "guardrail_retrieval_limit".to_owned(),
                "the model kept asking for compressed content".to_owned(),
                None,
            );
        }
        PluginOutcome::MODIFY
    }

    /// The `(call id, hash)` of every call in `body`, `None` when it has none or asks for any
    /// other tool as well (the client cannot answer ours, nor we its).
    fn asked(&self, body: &Value) -> Option<Vec<(String, String)>> {
        let name = self.tool.name();
        match self.shape {
            Shape::Chat => {
                let calls = body.pointer("/choices/0/message/tool_calls")?.as_array()?;
                fn named(call: &Value) -> Option<&str> {
                    call.pointer("/function/name").and_then(Value::as_str)
                }
                if calls.is_empty() || calls.iter().any(|call| named(call) != Some(name)) {
                    return None;
                }
                Some(
                    calls
                        .iter()
                        .map(|call| {
                            let arguments = call
                                .pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .and_then(|text| serde_json::from_str::<Value>(text).ok());
                            (
                                string_at(call, "/id"),
                                arguments
                                    .as_ref()
                                    .map_or_else(String::new, |args| string_at(args, "/hash")),
                            )
                        })
                        .collect(),
                )
            }
            Shape::Messages => {
                let uses: Vec<&Value> = body
                    .get("content")?
                    .as_array()?
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                    .collect();
                if uses.is_empty()
                    || uses
                        .iter()
                        .any(|b| b.get("name").and_then(Value::as_str) != Some(name))
                {
                    return None;
                }
                Some(
                    uses.iter()
                        .map(|b| (string_at(b, "/id"), string_at(b, "/input/hash")))
                        .collect(),
                )
            }
        }
    }

    /// Appends the model's answer and our results to the conversation of the next round.
    fn push_exchange(
        &self,
        request: &mut Value,
        response: &Value,
        asked: &[(String, String)],
        originals: Option<&BTreeMap<String, String>>,
    ) {
        let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
            return;
        };
        let result = |hash: &str| match originals {
            None => (GONE.to_owned(), true),
            Some(map) => match map.get(hash).filter(|_| is_hash(hash)) {
                Some(text) => (text.clone(), false),
                None => (UNKNOWN_HASH.to_owned(), true),
            },
        };
        match self.shape {
            Shape::Chat => {
                messages.push(
                    response
                        .pointer("/choices/0/message")
                        .cloned()
                        .unwrap_or(Value::Null),
                );
                for (id, hash) in asked {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": id,
                        "content": result(hash).0,
                    }));
                }
            }
            Shape::Messages => {
                let blocks: Vec<Value> = asked
                    .iter()
                    .map(|(id, hash)| {
                        let (content, is_error) = result(hash);
                        json!({
                            "type": "tool_result",
                            "tool_use_id": id,
                            "content": content,
                            "is_error": is_error,
                        })
                    })
                    .collect();
                messages.push(json!({
                    "role": "assistant",
                    "content": response.get("content").cloned().unwrap_or(Value::Null),
                }));
                messages.push(json!({ "role": "user", "content": blocks }));
            }
        }
    }
}

fn string_at(value: &Value, pointer: &str) -> String {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// The retrieval id of the `tool` a request offers, `None` when it offers none of the gateway's.
fn retrieval_call(request: &Value, tool: RetrieveTool) -> Option<String> {
    request
        .get("tools")?
        .as_array()?
        .iter()
        .filter(|entry| tool_name_of(entry) == Some(tool.name()))
        .find_map(|entry| {
            let description = entry
                .pointer("/function/description")
                .or_else(|| entry.get("description"))?
                .as_str()?;
            retrieval_id_of(description).map(str::to_owned)
        })
}

fn rerun_rejection(failure: RerunFailure) -> PluginOutcome {
    let (status, code) = match failure {
        RerunFailure::BudgetDenied => (402, "budget_exceeded"),
        RerunFailure::Cancelled => (499, "cancelled"),
        RerunFailure::Failed => (502, "guardrail_retrieval_rerun_failed"),
    };
    PluginOutcome::reject(status, code.to_owned(), failure.to_string(), None)
}
