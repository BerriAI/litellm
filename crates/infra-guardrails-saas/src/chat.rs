//! The conversation of a check in the shape the chat-style vendors take it: a list of
//! `{role, content}` messages.

use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, GuardrailInput, Role, TextRef};
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, flagged, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{GuardrailCx, ResolvedGuardrail};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

fn role_name(role: Role, other: &'static str) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Other => other,
    }
}

/// The messages the scan scope left in the call, empty ones dropped. A call without structured
/// messages (the view builds none for embeddings) sends each text as one message of the
/// sender's own role, so no text goes unseen. `other` names a role the vendor has no word for.
pub(crate) fn messages(input: &GuardrailInput, other: &'static str) -> Vec<Value> {
    match input.structured_messages.as_deref() {
        Some(structured) if structured.iter().any(|m| !m.text.is_empty()) => structured
            .iter()
            .filter(|m| !m.text.is_empty())
            .map(|m| json!({ "role": role_name(m.role, other), "content": m.text }))
            .collect(),
        _ => {
            let role = match input.direction {
                Direction::Request => "user",
                Direction::Response => "assistant",
            };
            input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .map(|t| json!({ "role": role, "content": t.text }))
                .collect()
        }
    }
}

pub(crate) fn direction_scope(
    direction: Direction,
    request: &'static str,
    response: &'static str,
) -> &'static str {
    match direction {
        Direction::Request => request,
        Direction::Response => response,
    }
}

/// A correlation id for the vendor, derived from the check's clock reading and its texts: the
/// check context carries no call id of its own.
pub(crate) fn correlation_id(cx: &GuardrailCx<'_>) -> String {
    let mut hash = Sha256::new();
    hash.update(cx.now.as_nanosecond().to_be_bytes());
    for text in &cx.input.texts {
        hash.update(text.text.as_bytes());
    }
    let digest = hash.finalize();
    let hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// The replacement of each text from a vendor answer that rewrote the texts positionally. `None`
/// when the answer does not line up with the texts that were sent one to one.
pub(crate) fn positional_rewrite(answer: Option<&Value>, texts: &[TextRef]) -> Option<Vec<String>> {
    let list = answer?.as_array()?;
    if list.len() != texts.len() {
        return None;
    }
    list.iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

/// A modify verdict carrying only the texts that changed, or allow when none did. Only
/// `pre_call` and `post_call` can change what is sent on, so any other mode reports the rewrite
/// as a flag.
pub(crate) fn edits_verdict(
    mode: Mode,
    category: &str,
    texts: &[TextRef],
    replacements: Vec<String>,
) -> Verdict {
    let edits: Vec<TextEdit> = texts
        .iter()
        .zip(replacements)
        .filter(|(text, new)| text.text != *new)
        .map(|(text, new)| TextEdit {
            path: text.path.clone(),
            span: None,
            replacement: new,
        })
        .collect();
    if edits.is_empty() {
        return Verdict::Allow;
    }
    if !matches!(mode, Mode::PreCall | Mode::PostCall) {
        return flagged(category);
    }
    Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    })
}

/// The texts a call sends to the vendor, with their position among all texts: the ones that are
/// not empty after `trim_blank`.
pub(crate) fn sent_texts(texts: &[TextRef], trim_blank: bool) -> Vec<(usize, &str)> {
    texts
        .iter()
        .enumerate()
        .map(|(index, t)| (index, t.text.as_str()))
        .filter(|(_, text)| {
            if trim_blank {
                !text.trim().is_empty()
            } else {
                !text.is_empty()
            }
        })
        .collect()
}

/// Writes the vendor's replacement for the text at `index`; an index outside the texts is a
/// failure.
pub(crate) fn replace_at(
    replacements: &mut [String],
    index: usize,
    text: String,
) -> Result<(), DriverFailure> {
    *replacements.get_mut(index).ok_or(DriverFailure::Error)? = text;
    Ok(())
}

/// The vendors that speak the Aim firewall protocol, `POST {api_base}/fw/v1/analyze` (aim and
/// cato_networks): the conversation goes out as chat messages, `required_action.action_type`
/// decides. `monitor_action` only flags, `block_action` blocks, `anonymize_action` rewrites the
/// texts with `redacted_chat.all_redacted_messages` when it has exactly one string per message
/// sent. An action the gateway does not know, an answer that is not an object and a rewrite that
/// does not line up with what was sent are failures, never an allow. The vendor's WebSocket
/// stream (`/fw/v1/analyze/stream`) is not used: a streamed answer is checked as the text the
/// stream policy hands to the driver.
pub(crate) struct Firewall {
    pub name: &'static str,
    pub category: &'static str,
    pub kind: DriverKind,
    /// The header that names the phase of the check for the vendor.
    pub hook_header: &'static str,
    /// Whether an answer may omit `required_action` (the vendor's schema says so) instead of
    /// being unreadable.
    pub action_optional: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FirewallConfig {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

const FIREWALL_KEY: &str = "api_key";

impl Firewall {
    pub(crate) fn settings(&self, cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
        let wire: FirewallConfig = parse(cfg)?;
        if secret(cfg, FIREWALL_KEY).is_none() {
            return Err(invalid("secrets.api_key"));
        }
        let raw = wire
            .api_base
            .as_deref()
            .or(self.kind.default_api_base())
            .ok_or_else(|| invalid("api_base"))?;
        checked_base(raw, wire.allow_insecure_http)
    }

    /// The vendor rejects the roles `tool` and `function` without their extra fields, so every
    /// role outside system, user and assistant goes out as `user`.
    fn chat(input: &GuardrailInput) -> Vec<Value> {
        messages(input, "user")
            .into_iter()
            .map(|mut message| {
                let safe = matches!(
                    message.get("role").and_then(Value::as_str),
                    Some("system" | "user" | "assistant")
                );
                if !safe && let Some(role) = message.get_mut("role") {
                    *role = json!("user");
                }
                message
            })
            .collect()
    }

    fn phase(mode: Mode) -> Result<&'static str, DriverFailure> {
        match mode {
            Mode::PreCall => Ok("pre_call"),
            Mode::DuringCall => Ok("moderation"),
            Mode::PostCall => Ok("output"),
            _ => Err(DriverFailure::Error),
        }
    }

    fn action(&self, answer: &Value) -> Result<Option<String>, DriverFailure> {
        let object = answer.as_object().ok_or(DriverFailure::Error)?;
        match object.get("required_action") {
            Some(Value::Object(action)) => match action.get("action_type") {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(kind)) => Ok(Some(kind.clone())),
                Some(_) => Err(DriverFailure::Error),
            },
            None | Some(Value::Null) if self.action_optional => Ok(None),
            _ => Err(DriverFailure::Error),
        }
    }

    fn redacted(answer: &Value, sent: usize) -> Option<Vec<String>> {
        let list = answer
            .get("redacted_chat")?
            .get("all_redacted_messages")?
            .as_array()?;
        if list.len() != sent {
            return None;
        }
        list.iter()
            .map(|m| m.get("content")?.as_str().map(str::to_owned))
            .collect()
    }

    pub(crate) async fn check(&self, cx: &GuardrailCx<'_>) -> Result<Verdict, DriverFailure> {
        let base = self.settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
        let chat = Self::chat(cx.input);
        if chat.is_empty() {
            return Ok(Verdict::Allow);
        }
        let key = secret(cx.cfg, FIREWALL_KEY).ok_or(DriverFailure::Error)?;
        let phase = Self::phase(cx.mode)?;
        let headers = vec![
            (AUTHORIZATION, bearer_header(key)?),
            (
                HeaderName::from_static(self.hook_header),
                HeaderValue::from_static(phase),
            ),
        ];
        let url = endpoint(&base, "/fw/v1/analyze")?;
        let sent = chat.len();
        let response = send_json(cx.egress, &url, headers, &json!({ "messages": chat })).await?;
        let answer = json_answer(&response)?;
        match self.action(&answer)?.as_deref() {
            None => Ok(Verdict::Allow),
            Some("monitor_action") => Ok(flagged(self.category)),
            Some("block_action") => Ok(blocked(self.name, self.category)),
            Some("anonymize_action") => {
                let texts: Vec<_> = cx
                    .input
                    .texts
                    .iter()
                    .filter(|t| !t.text.is_empty())
                    .cloned()
                    .collect();
                if cx.input.structured_messages.is_some() || sent != texts.len() {
                    return Err(DriverFailure::Error);
                }
                let new = Self::redacted(&answer, sent).ok_or(DriverFailure::Error)?;
                Ok(edits_verdict(cx.mode, self.category, &texts, new))
            }
            Some(_) => Err(DriverFailure::Error),
        }
    }
}

/// The AI Guard service of Pangea and CrowdStrike AIDR (one service under two names): the
/// conversation goes out as chat messages with an `event_type` of `input` or `output`, and the
/// answer's `result` decides. The request is blocked when `result.blocked` or
/// `result.guard_output.blocked` is true, the two places the reference and the documentation
/// disagree about. An answer that is not an object, has no `result` object, carries no boolean
/// verdict in either place, or a verdict that is not a boolean, is a failure, never an allow.
/// `result.transformed: true` rewrites the texts with the messages of the answer's output
/// object when it has exactly one string-content message per message sent, and is a failure
/// otherwise.
pub(crate) struct AidrGuard {
    pub name: &'static str,
    pub kind: DriverKind,
    pub path: &'static str,
    /// The request field that holds `{messages}`.
    pub input_field: &'static str,
    /// The `result` field that holds the rewritten `{messages}`.
    pub output_field: &'static str,
    /// Extra constant fields of the request body.
    pub extra_body: &'static [(&'static str, bool)],
    /// Whether the instance may name a recipe per direction.
    pub recipes: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AidrConfig {
    api_base: Option<String>,
    pangea_input_recipe: Option<String>,
    pangea_output_recipe: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

pub(crate) struct AidrSettings {
    base: Url,
    input_recipe: Option<String>,
    output_recipe: Option<String>,
}

const RECIPE_MAX: usize = 128;

impl AidrGuard {
    pub(crate) fn settings(&self, cfg: &ResolvedGuardrail) -> Result<AidrSettings, ConfigError> {
        let wire: AidrConfig = parse(cfg)?;
        if secret(cfg, FIREWALL_KEY).is_none() {
            return Err(invalid("secrets.api_key"));
        }
        let recipes = [
            ("pangea_input_recipe", &wire.pangea_input_recipe),
            ("pangea_output_recipe", &wire.pangea_output_recipe),
        ];
        for (name, recipe) in recipes {
            match recipe {
                Some(_) if !self.recipes => return Err(invalid(name)),
                Some(r) if r.is_empty() || r.len() > RECIPE_MAX => return Err(invalid(name)),
                _ => {}
            }
        }
        let raw = wire
            .api_base
            .as_deref()
            .or(self.kind.default_api_base())
            .ok_or_else(|| invalid("api_base"))?;
        Ok(AidrSettings {
            base: checked_base(raw, wire.allow_insecure_http)?,
            input_recipe: wire.pangea_input_recipe,
            output_recipe: wire.pangea_output_recipe,
        })
    }

    fn blocked_by(answer: &Value) -> Result<bool, DriverFailure> {
        let result = answer
            .get("result")
            .and_then(Value::as_object)
            .ok_or(DriverFailure::Error)?;
        let documented = result.get("guard_output").filter(|v| !v.is_null());
        let places = [
            result.get("blocked"),
            match documented {
                Some(Value::Object(output)) => output.get("blocked"),
                Some(_) => return Err(DriverFailure::Error),
                None => None,
            },
        ];
        let mut seen = false;
        let mut blocked = false;
        for place in places.into_iter().flatten().filter(|v| !v.is_null()) {
            blocked |= place.as_bool().ok_or(DriverFailure::Error)?;
            seen = true;
        }
        if seen {
            Ok(blocked)
        } else {
            Err(DriverFailure::Error)
        }
    }

    fn rewritten(&self, answer: &Value, sent: usize) -> Option<Vec<String>> {
        let result = answer.get("result")?;
        let output = result.get(self.output_field)?;
        let list = output.get("messages")?.as_array()?;
        if list.len() != sent {
            return None;
        }
        list.iter()
            .map(|m| m.get("content")?.as_str().map(str::to_owned))
            .collect()
    }

    pub(crate) async fn check(&self, cx: &GuardrailCx<'_>) -> Result<Verdict, DriverFailure> {
        let s = self.settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
        let chat = messages(cx.input, "user");
        if chat.is_empty() {
            return Ok(Verdict::Allow);
        }
        let (event, recipe) = match cx.mode {
            Mode::PreCall => ("input", &s.input_recipe),
            Mode::PostCall => ("output", &s.output_recipe),
            _ => return Err(DriverFailure::Error),
        };
        let sent = chat.len();
        let mut body = serde_json::Map::new();
        body.insert(self.input_field.to_owned(), json!({ "messages": chat }));
        body.insert("event_type".to_owned(), json!(event));
        for (name, value) in self.extra_body {
            body.insert((*name).to_owned(), json!(value));
        }
        if let Some(recipe) = recipe {
            body.insert("recipe".to_owned(), json!(recipe));
        }
        let key = secret(cx.cfg, FIREWALL_KEY).ok_or(DriverFailure::Error)?;
        let url = endpoint(&s.base, self.path)?;
        let response = send_json(
            cx.egress,
            &url,
            vec![(AUTHORIZATION, bearer_header(key)?)],
            &Value::Object(body),
        )
        .await?;
        let answer = json_answer(&response)?;
        if Self::blocked_by(&answer)? {
            return Ok(blocked(self.name, self.name));
        }
        let transformed = match answer
            .get("result")
            .and_then(|result| result.get("transformed"))
        {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(DriverFailure::Error),
        };
        if !transformed {
            return Ok(Verdict::Allow);
        }
        let texts: Vec<_> = cx
            .input
            .texts
            .iter()
            .filter(|t| !t.text.is_empty())
            .cloned()
            .collect();
        if cx.input.structured_messages.is_some() || sent != texts.len() {
            return Err(DriverFailure::Error);
        }
        let new = self.rewritten(&answer, sent).ok_or(DriverFailure::Error)?;
        Ok(edits_verdict(cx.mode, self.name, &texts, new))
    }
}
