//! Headers the gateway sends to an agent backend (§8.23.7). Identity headers are set by the
//! gateway only, and the caller's own credentials never travel to the agent.

use crate::ids::AgentId;

const GATEWAY_PREFIX: &str = "x-litellm-";
const CALLER_CREDENTIALS: [&str; 2] = ["authorization", "cookie"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentCfg {
    pub id: AgentId,
    pub name: String,
    pub static_headers: Vec<(String, String)>,
    pub passthrough_headers: Vec<String>,
}

/// The human behind the call. For an agent key acting for an invoking user these are that user
/// and team, not the agent key's own.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CallerFacts {
    pub user_id: Option<String>,
    pub team_id: Option<String>,
    pub trace_id: Option<String>,
}

fn is_gateway_header(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with(GATEWAY_PREFIX)
}

fn is_forwardable_client_header(name: &str, value: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    !name.is_empty()
        && !is_gateway_header(name)
        && !CALLER_CREDENTIALS.contains(&lower.as_str())
        && !value.contains(['\r', '\n', '\0'])
}

fn put(headers: &mut Vec<(String, String)>, name: &str, value: &str) {
    headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(name));
    headers.push((name.to_owned(), value.to_owned()));
}

fn client_value<'a>(client: &'a [(String, String)], lower_name: &str) -> Option<&'a str> {
    client
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(lower_name))
        .map(|(_, value)| value.as_str())
}

fn declared_match<'a>(agent: &'a AgentCfg, name: &str) -> Option<&'a str> {
    agent
        .passthrough_headers
        .iter()
        .map(String::as_str)
        .find(|declared| !declared.is_empty() && declared.eq_ignore_ascii_case(name))
}

fn dynamic_headers(agent: &AgentCfg, client: &[(String, String)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for declared in agent
        .passthrough_headers
        .iter()
        .filter(|name| !name.is_empty())
    {
        if let Some(value) = client_value(client, declared) {
            put(&mut out, declared, value);
        }
    }
    for alias in [agent.id.to_string(), agent.name.clone()] {
        let prefix = format!("x-a2a-{}-", alias.to_ascii_lowercase());
        for (name, value) in client {
            let lower = name.to_ascii_lowercase();
            let Some(rest) = lower.strip_prefix(&prefix) else {
                continue;
            };
            if let Some(declared_name) = declared_match(agent, rest) {
                put(&mut out, declared_name, value);
            }
        }
    }
    out.retain(|(name, value)| is_forwardable_client_header(name, value));
    out
}

/// Declared passthrough headers and `x-a2a-{agent}-{header}` convention headers from the client,
/// overlaid by the agent's static headers, minus every `x-litellm-*` name, plus the identity
/// headers of the caller.
pub fn outbound(
    agent: &AgentCfg,
    client_headers: &[(String, String)],
    caller: &CallerFacts,
) -> Vec<(String, String)> {
    let mut merged = dynamic_headers(agent, client_headers);
    for (name, value) in &agent.static_headers {
        put(&mut merged, name, value);
    }
    merged.retain(|(name, _)| !is_gateway_header(name));
    for (name, value) in [
        ("X-LiteLLM-User-Id", &caller.user_id),
        ("X-LiteLLM-Team-Id", &caller.team_id),
        ("X-LiteLLM-Trace-Id", &caller.trace_id),
    ] {
        if let Some(value) = value.as_deref().filter(|value| !value.is_empty()) {
            put(&mut merged, name, value);
        }
    }
    merged
}
