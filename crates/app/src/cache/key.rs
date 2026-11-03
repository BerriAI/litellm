//! The canonical cache key (design §8.5): a digest over the team, protocol, model group,
//! captured model, routing and plugin-policy versions and the normalized request.

use litellm_domain::ids::{ModelGroupId, TeamId};
use litellm_ports::cache::CacheKey;
use litellm_ports::provider::Protocol;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Request fields that shape only how the answer is delivered or who asked, never the answer.
/// A plugin whose result depends on `user` carries that influence in `normalized` under its own
/// name instead.
const DELIVERY_FIELDS: [&str; 4] = ["stream", "stream_options", "litellm", "user"];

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

/// The request without its delivery fields.
fn result_shaping(normalized: &Value) -> Value {
    match normalized {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(name, _)| !DELIVERY_FIELDS.contains(&name.as_str()))
                .map(|(name, member)| (name.clone(), member.clone()))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The key of a request in the namespace of `team`. Everything that can change the cached result
/// is part of the digest, so two requests share an entry only when they would get the same
/// answer from the same configuration.
pub fn cache_key(
    team: TeamId,
    protocol: Protocol,
    group: ModelGroupId,
    captured: Option<&str>,
    routing_version: u64,
    plugin_policy_version: u64,
    normalized: &Value,
) -> CacheKey {
    let identity = serde_json::json!({
        "team": team.to_string(),
        "protocol": protocol_tag(protocol),
        "group": group.to_string(),
        "captured": captured,
        "routing_version": routing_version,
        "plugin_policy_version": plugin_policy_version,
        "request": result_shaping(normalized),
    });
    let mut text = String::new();
    canonical(&identity, &mut text);
    CacheKey {
        team,
        digest: Sha256::digest(text.as_bytes()).into(),
    }
}
