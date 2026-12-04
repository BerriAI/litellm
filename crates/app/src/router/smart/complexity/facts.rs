//! What the placement rules of the complexity router need to know of a model group that the
//! profile does not say (design §8.24.3): its context window, whether it takes images, whether it
//! can serve now, its output ceiling, and the token count of the request. Every fact comes from
//! the snapshot's catalog and the shared health state, for the deployments the caller may use.
//! What the catalog does not state is unknown, and the placement rules treat unknown as "may not
//! be relied on": a window that is unknown never receives a request moved for its size, and a group
//! that does not declare vision on every deployment is never given an image.

use std::sync::Arc;

use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::cost::catalog::Support;
use litellm_domain::router::health::HealthState;
use litellm_domain::smart_routing::complexity::post::{GroupFacts, message_text};
use litellm_ports::health::HealthKey;
use litellm_ports::provider::upstream_model_of;
use litellm_ports::tokenizer::Tokenizer;
use serde_json::Value;

use crate::auth::Principal;
use crate::config::Snapshot;
use crate::router::group_deployments;
use crate::router::health::HealthView;
use crate::router::smart::hook::SmartCtx;

/// The catalog capability flag that declares image input.
const VISION: &str = "vision";

/// The shared services the placement rules read: the health of deployments and the tokenizer that
/// counts a request. Without them every group's facts are unknown and the request is not counted.
#[derive(Clone)]
pub struct RouteEnv {
    pub health: Arc<HealthView>,
    pub tokenizer: Option<Arc<dyn Tokenizer>>,
}

/// The facts of one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Facts {
    pub group: GroupFacts,
    /// The smallest output ceiling of the group's deployments; `None` when any declares none.
    pub output_ceiling: Option<u64>,
}

/// The smallest output ceiling of the deployments the caller may use in `resolved`; `None` when the
/// group has no deployment or any of them declares none.
pub fn output_ceiling(
    snapshot: &Snapshot,
    principal: &Principal,
    resolved: &ResolvedModel,
) -> Option<u64> {
    let rows = group_deployments(snapshot, principal, resolved.group);
    let mut ceiling: Option<u64> = None;
    for row in &rows {
        let model = upstream_model_of(row, resolved.captured.as_deref());
        let tokens = snapshot
            .catalog_for(row.owner_org)
            .and_then(|catalog| catalog.entry(&model))
            .and_then(|entry| entry.capabilities.max_output_tokens)?;
        ceiling = Some(ceiling.map_or(tokens, |known| known.min(tokens)));
    }
    ceiling
}

/// The provider whose deployments compact natively (Messages, the `compaction` operation).
const NATIVE_COMPACTION_PROVIDER: &str = "anthropic";
/// The catalog capability flag that declares native compaction.
const NATIVE_COMPACTION: &str = "anthropic_compaction";

/// The input window of `resolved` as a compactor: the smallest window of its deployments, when
/// every one of them is a native Messages deployment whose model the catalog declares able to
/// compact natively and states a window for. `None` for any other group.
pub fn native_compaction_window(
    snapshot: &Snapshot,
    principal: &Principal,
    resolved: &ResolvedModel,
) -> Option<u64> {
    let rows = group_deployments(snapshot, principal, resolved.group);
    let mut window: Option<u64> = None;
    for row in &rows {
        if row.provider != NATIVE_COMPACTION_PROVIDER {
            return None;
        }
        let model = upstream_model_of(row, resolved.captured.as_deref());
        let entry = snapshot
            .catalog_for(row.owner_org)
            .and_then(|catalog| catalog.entry(&model))?;
        if !entry.capabilities.supports.contains(NATIVE_COMPACTION) {
            return None;
        }
        let tokens = entry.capabilities.max_input_tokens?;
        window = Some(window.map_or(tokens, |known| known.min(tokens)));
    }
    window
}

/// The facts of the group `name` for the caller, or `None` when the caller may not be routed to it.
pub async fn group_facts(env: Option<&RouteEnv>, cx: &SmartCtx<'_>, name: &str) -> Option<Facts> {
    let resolved = cx.resolve(name)?;
    let rows = group_deployments(cx.snapshot, cx.principal, resolved.group);
    let mut window: Option<u64> = None;
    let mut window_unknown = rows.is_empty();
    let mut images = !rows.is_empty();
    let mut healthy = env.is_none();
    for row in &rows {
        let model = upstream_model_of(row, resolved.captured.as_deref());
        let entry = cx
            .snapshot
            .catalog_for(row.owner_org)
            .and_then(|catalog| catalog.entry(&model));
        match entry.and_then(|entry| entry.capabilities.max_input_tokens) {
            Some(tokens) => window = Some(window.map_or(tokens, |known| known.min(tokens))),
            None => window_unknown = true,
        }
        images &=
            entry.is_some_and(|entry| entry.capabilities.support(VISION) == Support::Supported);
        if let Some(env) = env {
            let key = HealthKey {
                deployment: row.id,
                captured: resolved.captured.clone(),
                org: Some(cx.principal.org),
            };
            healthy |= matches!(env.health.state(&key).await, HealthState::Healthy);
        }
    }
    Some(Facts {
        group: GroupFacts {
            window,
            window_unknown,
            accepts_images: images,
            healthy,
        },
        output_ceiling: output_ceiling(cx.snapshot, cx.principal, &resolved),
    })
}

/// The text a request carries into the model: the text of every message, the top-level system
/// prompt and instructions, and the tool definitions. Images and other binary parts are not text and
/// are not counted.
pub fn prompt_text(body: &Value, messages: &[Value]) -> String {
    let mut parts: Vec<String> = messages
        .iter()
        .map(|message| message_text(message.get("content")))
        .collect();
    parts.push(message_text(body.get("system")));
    if let Some(instructions) = body.get("instructions").and_then(Value::as_str) {
        parts.push(instructions.to_owned());
    }
    if let Some(tools) = body.get("tools") {
        parts.push(tools.to_string());
    }
    parts.retain(|part| !part.is_empty());
    parts.join("\n")
}

/// The tokens of `text` under the router's tokenizer, counted off the async threads; `None` when
/// there is no tokenizer or it cannot count, and the placement rules then leave the request alone.
pub async fn count_tokens(env: Option<&RouteEnv>, text: String) -> Option<u64> {
    let tokenizer = Arc::clone(env?.tokenizer.as_ref()?);
    match tokio::task::spawn_blocking(move || tokenizer.count(&text)).await {
        Ok(Ok(count)) => Some(count),
        Ok(Err(error)) => {
            tracing::debug!(%error, "the request could not be counted; context placement skipped");
            None
        }
        Err(_) => None,
    }
}
