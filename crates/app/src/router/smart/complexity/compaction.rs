//! Router-level context compaction of the complexity router (design §8.24.3, §8.23.10 (2)): when
//! the history of a Messages request does not fit the chosen group's input budget, the older
//! closed part of it is summarised once by a model that compacts natively and replaced by the
//! summary. The rules (budget, which part, which requests are never compacted, what a valid answer
//! is) are `domain::smart_routing::complexity::compaction`; this is the part that counts the
//! request, picks the compactor the caller may use and asks it.
//!
//! A request that cannot be compacted for any reason goes on as it came in: the upstream is then
//! the judge of whether it fits. The summary call is a child of the request booked as `compaction`
//! with its own cost; the rewritten request is only ever smaller than the one admitted.

use std::time::Duration;

use litellm_domain::billing::UsageOrigin;
use litellm_domain::smart_routing::complexity::compaction::{
    DEFAULT_TRIGGER_RATIO, Plan, compacted_history, extract_summary, input_budget, plan,
    split_history,
};
use litellm_domain::smart_routing::profile::ContextCompactionCfg;
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value};

use super::classifier::{Classifiers, SummaryRequest};
use super::facts::{RouteEnv, count_tokens, native_compaction_window, prompt_text};
use crate::router::smart::hook::{SmartCtx, resolve_target};

/// What decides whether and how the request is compacted: the input window and the output the
/// request may produce at the group it was placed on, and the groups a compactor may be taken
/// from when the profile names none.
pub struct Placement<'a> {
    pub window: Option<u64>,
    pub output: Option<u64>,
    pub candidates: &'a [String],
}

/// The request with its older history summarised, or `None` when it is not compacted.
pub async fn compacted_body(
    cx: &SmartCtx<'_>,
    env: Option<&RouteEnv>,
    classifiers: &Classifiers,
    cfg: &ContextCompactionCfg,
    placement: &Placement<'_>,
) -> Option<Value> {
    if cx.dry_run || cx.protocol != Protocol::Messages {
        return None;
    }
    let items = cx.body.get("messages")?.as_array()?;
    let budget = input_budget(placement.window, cfg.trigger_ratio, placement.output);
    let needed = count_tokens(env, prompt_text(cx.body, items)).await?;
    match plan(cx.body, items, needed, budget) {
        Plan::Summarise { .. } => {}
        Plan::NotNeeded | Plan::ClientManaged => return None,
        Plan::Refused(refusal) => {
            tracing::warn!(event = "compaction_refused", ?refusal);
            return None;
        }
    }
    let budget = budget?;
    let split = split_history(items).ok()?;
    let retained: Vec<Value> = split
        .instructions
        .iter()
        .chain(split.tail)
        .cloned()
        .collect();
    let retained_tokens = count_tokens(env, prompt_text(cx.body, &retained)).await?;
    if i64::try_from(retained_tokens).map_or(true, |tokens| tokens >= budget) {
        tracing::warn!(event = "compaction_no_room", retained_tokens, budget);
        return None;
    }
    let older: Vec<Value> = split
        .instructions
        .iter()
        .chain(split.prefix)
        .cloned()
        .collect();
    let mut asked = Map::new();
    asked.insert("messages".to_owned(), Value::Array(older.clone()));
    asked.insert("max_tokens".to_owned(), Value::from(cfg.max_tokens));
    for key in ["system", "tools"] {
        if let Some(value) = cx.body.get(key) {
            asked.insert(key.to_owned(), value.clone());
        }
    }
    let older_tokens =
        count_tokens(env, prompt_text(&Value::Object(asked.clone()), &older)).await?;
    let group = compactor_of(cx, cfg, placement.candidates, older_tokens)?;
    let timeout = Duration::try_from_secs_f64(cfg.timeout_seconds).ok()?;
    let request = SummaryRequest {
        group,
        body: asked.into_iter().collect(),
        timeout,
    };
    let reply = match classifiers
        .summarize(&cx.parent(UsageOrigin::Compaction), &request)
        .await
    {
        Ok(reply) => reply,
        Err(error) => {
            tracing::warn!(event = "compaction_failed", %error, group = %request.group);
            return None;
        }
    };
    let Some(summary) = extract_summary(&reply.response) else {
        tracing::warn!(event = "compaction_no_summary", group = %request.group);
        return None;
    };
    let compacted = compacted_history(split.instructions, &summary, split.tail);
    let compacted_tokens = count_tokens(env, prompt_text(cx.body, &compacted)).await?;
    if i64::try_from(compacted_tokens).map_or(true, |tokens| tokens > budget) {
        tracing::warn!(
            event = "compaction_still_over_budget",
            compacted_tokens,
            budget
        );
        return None;
    }
    let mut body = cx.body.clone();
    body.as_object_mut()?
        .insert("messages".to_owned(), Value::Array(compacted));
    Some(body)
}

/// The group that compacts: the profile's `model`, else the first candidate whose deployments all
/// compact natively, with a window that holds `needed` input tokens (`DEFAULT_TRIGGER_RATIO` of it,
/// less what the summary may take). Only a group the caller may use is a compactor.
fn compactor_of(
    cx: &SmartCtx<'_>,
    cfg: &ContextCompactionCfg,
    candidates: &[String],
    needed: u64,
) -> Option<String> {
    let named: Vec<String>;
    let names: &[String] = match &cfg.model {
        Some(model) => {
            named = vec![model.clone()];
            &named
        }
        None => candidates,
    };
    names
        .iter()
        .find(|name| {
            let Some(resolved) = resolve_target(cx.snapshot, cx.principal, name) else {
                return false;
            };
            let window = native_compaction_window(cx.snapshot, cx.principal, &resolved);
            input_budget(
                window,
                DEFAULT_TRIGGER_RATIO,
                Some(u64::from(cfg.max_tokens)),
            )
            .is_some_and(|budget| i64::try_from(needed).is_ok_and(|needed| needed <= budget))
        })
        .cloned()
}
