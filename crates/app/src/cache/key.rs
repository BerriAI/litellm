//! The canonical cache key (design §8.5): a digest over the key format version, the team,
//! protocol, model group, captured model, routing and plugin-policy versions, the plugin
//! influence, the result-affecting request controls and the normalized request body.

use litellm_ports::cache::CacheKey;
use litellm_ports::provider::Protocol;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{CacheRequest, KeyedControls};
use litellm_domain::ids::TeamId;

/// Bumped whenever the preimage layout changes, so old digests are never reused.
const FORMAT_VERSION: u32 = 2;

/// Body fields that shape only how the answer is delivered or who asked. `litellm` is removed
/// whole: its result-affecting parts travel in [`KeyedControls`], never inside the body.
const DELIVERY_FIELDS: [&str; 4] = ["stream", "stream_options", "litellm", "user"];

/// Body fields of one protocol that annotate the stored resource and never reach the provider
/// (user ruling 2026-12-04, design Â§8.5): Responses `metadata` is stored on the response and
/// echoed, so two requests that differ only in it share an entry.
fn annotation_fields(protocol: Protocol) -> &'static [&'static str] {
    match protocol {
        Protocol::Responses => &["metadata"],
        _ => &[],
    }
}

fn protocol_tag(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Chat => "chat",
        Protocol::Messages => "messages",
        Protocol::Responses => "responses",
        Protocol::TextCompletion => "text_completion",
        Protocol::GenerateContent => "generate_content",
        Protocol::Interactions => "interactions",
        Protocol::A2a => "a2a",
        Protocol::Embeddings => "embeddings",
        Protocol::ImageGeneration => "image_generation",
        Protocol::ImageEdit => "image_edit",
        Protocol::ImageVariation => "image_variation",
        Protocol::Transcription => "transcription",
        Protocol::Translation => "translation",
        Protocol::Speech => "speech",
        Protocol::Moderations => "moderations",
        Protocol::Rerank => "rerank",
        Protocol::Ocr => "ocr",
        Protocol::Decisions => "decisions",
        Protocol::Extraction => "extraction",
        Protocol::AssistantsRuns => "assistants_runs",
    }
}

/// `value` as JSON with object keys sorted at every depth and no insignificant whitespace.
fn canonical(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_unstable_by_key(|(name, _)| name.as_str());
            out.push('{');
            for (i, (name, member)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(name.clone()).to_string());
                out.push(':');
                canonical(member, out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The request body without its delivery fields and the annotations of its protocol.
fn result_shaping(protocol: Protocol, normalized: &Value) -> Value {
    let annotations = annotation_fields(protocol);
    match normalized {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(name, _)| {
                    !DELIVERY_FIELDS.contains(&name.as_str())
                        && !annotations.contains(&name.as_str())
                })
                .map(|(name, member)| (name.clone(), member.clone()))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn sorted(items: &[String]) -> Vec<&str> {
    let mut sorted: Vec<&str> = items.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sorted.dedup();
    sorted
}

fn controls_value(c: &KeyedControls) -> Value {
    json!({
        "drop_params": c.drop_params,
        "drop": sorted(&c.drop),
        "upstream_headers": c.upstream_headers,
        "response": c.response,
        "search_tool": c.search_tool,
        "deployment_id": c.deployment_id.map(|id| id.to_string()),
        "region": c.region,
        "tags": sorted(&c.tags),
        "fallbacks": c
            .fallbacks
            .iter()
            .map(|(name, groups)| (name.clone(), groups.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .collect::<std::collections::BTreeMap<_, _>>(),
        "semantic_filter": c.semantic_filter,
        "min_quality_tier": c.min_quality_tier,
        "router_group": c.router_group.map(|id| id.to_string()),
    })
}

/// The key of a request in the namespace of `team`. Everything that can change the cached result
/// is part of the digest, so two requests share an entry only when they would get the same
/// answer from the same configuration. Request credentials are never part of it: a request that
/// carries its own bypasses the cache.
pub fn cache_key(team: TeamId, req: &CacheRequest<'_>) -> CacheKey {
    let identity = json!({
        "v": FORMAT_VERSION,
        "team": team.to_string(),
        "protocol": protocol_tag(req.protocol),
        "group": req.group.to_string(),
        "captured": req.captured,
        "routing_version": req.routing_version,
        "plugin_policy_version": req.plugin_policy_version,
        "plugin_influence": req.plugin_influence,
        "controls": controls_value(req.controls),
        "request": result_shaping(req.protocol, req.normalized),
    });
    let mut text = String::new();
    canonical(&identity, &mut text);
    CacheKey {
        team,
        digest: Sha256::digest(text.as_bytes()).into(),
    }
}
