//! Cache-aware routing of the complexity router (design §8.24.3, `cache_aware_routing.py`): after
//! a classifier placed the request, a model of an equal or higher tier whose prompt cache is already
//! warm for this caller's prefix replaces the placed model when the request is strictly cheaper
//! there. The cost rules (cold, warm and partly warm input, which profiles and causes take part)
//! are `domain::smart_routing::complexity::cache_cost`; this is the part that reads the
//! observations, counts the request, prices it at the catalog and picks.
//!
//! The whole selection is bounded by `cache_aware_routing_timeout_ms`. Whatever cannot be known (no
//! tokenizer, a store that does not answer, a model without a price for a meter the request uses, a
//! group that is not one healthy Anthropic deployment) keeps the placement: the router never gives
//! up the classifier's choice on a guess, and never prices what it cannot price at zero.

use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::money::Money;
use litellm_domain::smart_routing::complexity::cache_cost::{
    Bucket, InputSplit, classifier_cause, output_assumed, priced_cost, profile_takes_part,
    replaces, split_input,
};
use litellm_domain::smart_routing::complexity::post::{Ladder, Placed, can_hold};
use litellm_domain::smart_routing::profile::ComplexityCfg;
use litellm_ports::config::DeploymentRow;
use litellm_ports::prompt_cache::ObservationScope;
use litellm_ports::provider::{Protocol, upstream_model_of};
use serde_json::Value;

use super::facts::{Facts, RouteEnv, count_tokens, prompt_text};
use crate::inference::PromptCacheObservations;
use crate::router::group_deployments;
use crate::router::smart::hook::{SmartCtx, resolve_target};
use crate::router::smart::savings::version_of;

/// The provider whose deployments keep the observed prompt cache.
const ANTHROPIC_PROVIDER: &str = "anthropic";

/// What the selection reads of the placement it may replace.
pub struct Selection<'a> {
    pub cx: &'a SmartCtx<'a>,
    pub env: Option<&'a RouteEnv>,
    pub observations: &'a PromptCacheObservations,
    pub cfg: &'a ComplexityCfg,
    pub ladder: &'a Ladder,
    /// The groups of each tier the caller may use.
    pub pools: &'a BTreeMap<String, Vec<String>>,
    pub facts: &'a BTreeMap<String, Facts>,
    pub has_images: bool,
}

/// The model that replaces the placed one, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Switch {
    pub group: String,
    pub tier: String,
}

/// What one candidate costs and how warm its cache is.
struct Quote {
    cost: Money,
    bucket: Bucket,
}

/// What every candidate is priced on: the request counted, once.
struct Request {
    total: u64,
    prefix: u64,
    ttl_seconds: u32,
    output: u64,
    at: jiff::Timestamp,
}

/// The cheaper model for `placed`, when there is one and the profile, the cause and the request
/// take part; `None` keeps the placement.
pub async fn cheaper_model(sel: &Selection<'_>, placed: &Placed) -> Option<Switch> {
    if sel.cx.protocol != Protocol::Messages
        || !profile_takes_part(sel.cfg)
        || !classifier_cause(placed.cause)
    {
        return None;
    }
    let bound = Duration::from_millis(sel.cfg.cache_aware_routing_timeout_ms);
    match tokio::time::timeout(bound, select(sel, placed)).await {
        Ok(found) => found,
        Err(_) => {
            tracing::warn!(
                event = "cache_aware_routing_timeout",
                timeout_ms = sel.cfg.cache_aware_routing_timeout_ms
            );
            None
        }
    }
}

async fn select(sel: &Selection<'_>, placed: &Placed) -> Option<Switch> {
    let placed_tier = placed.tier.as_deref()?;
    let from = sel.ladder.severity(placed_tier)?;
    let body = sel.cx.body;
    let items = body.get("messages")?.as_array()?;
    let (ttl_seconds, prefix_request) = sel.observations.prefix_request(body)?;
    let total = count_tokens(sel.env, prompt_text(body, items)).await?;
    let prefix_items = prefix_request
        .get("messages")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let prefix = count_tokens(sel.env, prompt_text(&prefix_request, prefix_items)).await?;
    let request = Request {
        total,
        prefix,
        ttl_seconds,
        output: output_assumed(
            sel.cfg.cache_aware_routing_output_tokens,
            sel.cx.caller_max_tokens,
        )?,
        at: jiff::Timestamp::now(),
    };
    let original = quote(sel, &placed.group, &request).await?;
    let mut best: Option<(Switch, Quote)> = None;
    let mut seen: Vec<&str> = vec![placed.group.as_str()];
    for tier in sel
        .ladder
        .names()
        .iter()
        .filter(|name| sel.ladder.severity(name).is_some_and(|rank| rank >= from))
    {
        for group in sel.pools.get(tier).into_iter().flatten() {
            if seen.contains(&group.as_str()) {
                continue;
            }
            seen.push(group.as_str());
            if !can_serve(sel, group, total) {
                continue;
            }
            let Some(offer) = quote(sel, group, &request).await else {
                continue;
            };
            let cheaper = replaces(original.cost, offer.cost, offer.bucket)
                && best
                    .as_ref()
                    .is_none_or(|(_, held)| offer.cost.amount() < held.cost.amount());
            if cheaper {
                let switch = Switch {
                    group: group.clone(),
                    tier: tier.clone(),
                };
                best = Some((switch, offer));
            }
        }
    }
    let (switch, offer) = best?;
    tracing::info!(
        event = "cache_aware_routing_selected",
        from = %placed.group,
        to = %switch.group,
        original_cost = %original.cost.amount(),
        selected_cost = %offer.cost.amount(),
        selected_cache = ?offer.bucket,
    );
    Some(switch)
}

/// Whether `group` can take the request now: healthy, a window that is known and holds it, and
/// vision when the request carries an image.
fn can_serve(sel: &Selection<'_>, group: &str, needed: u64) -> bool {
    sel.facts.get(group).is_some_and(|found| {
        found.group.healthy
            && !found.group.window_unknown
            && can_hold(
                found.group,
                needed,
                sel.cfg.context_window_escalation_buffer,
            )
            && (!sel.has_images || found.group.accepts_images)
    })
}

/// The request priced on `group`: its one Anthropic deployment, the cache that deployment holds
/// for the caller's prefix, and the catalog's prices. `None` when any of that is not so.
async fn quote(sel: &Selection<'_>, group: &str, request: &Request) -> Option<Quote> {
    let cx = sel.cx;
    let resolved = resolve_target(cx.snapshot, cx.principal, group)?;
    let rows = group_deployments(cx.snapshot, cx.principal, resolved.group);
    let [row] = rows.as_slice() else {
        return None;
    };
    if row.provider != ANTHROPIC_PROVIDER {
        return None;
    }
    let scope = ObservationScope {
        org: cx.principal.org,
        team: cx.principal.team,
        deployment: row.id,
    };
    let observed = sel
        .observations
        .predict(&scope, cx.body, request.at.as_millisecond())
        .await
        .inspect_err(|error| tracing::warn!(event = "cache_aware_observation_failed", %error))
        .ok()?;
    let split = split_input(
        request.total,
        request.prefix,
        observed.map(|found| found.cached_tokens),
    );
    let cost = price(cx, row, split, request)?;
    Some(Quote {
        cost,
        bucket: split.bucket,
    })
}

fn price(
    cx: &SmartCtx<'_>,
    row: &DeploymentRow,
    split: InputSplit,
    request: &Request,
) -> Option<Money> {
    let entry = cx
        .snapshot
        .priced_entry(row, &upstream_model_of(row, None), request.at)?;
    let ctx = PricingContext {
        at: request.at,
        explicit_cache: false,
        price_version: version_of(cx.snapshot)?,
    };
    priced_cost(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        split,
        request.ttl_seconds,
        request.output,
        &ctx,
    )
}
