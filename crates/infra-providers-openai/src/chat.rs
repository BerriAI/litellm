//! The chat parameter rules of OpenAI's reasoning models that a parameter matrix cannot express
//! (reference `o_series_transformation.py`, `gpt_reasoning_transformation.py`): a temperature other
//! than 1 and, from gpt-5.1 on, sampling parameters are accepted only while the reasoning effort is
//! `none`. Which parameters a model never takes is in the spec's model rules.

use litellm_infra_providers_compat::quirks::{QuirkError, QuirkReport, UpstreamRequest};
use litellm_ports::provider::FrozenBody;
use litellm_protocol::chat;
use serde_json::Value;

const EFFORT_NONE: &str = "none";
const LEGACY_O1: [&str; 2] = ["o1-mini", "o1-preview"];
const TEMPERATURE_EPSILON: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reasoning {
    No,
    OSeries,
    Gpt { accepts_none: bool },
}

impl Reasoning {
    fn of(model: &str) -> Reasoning {
        if is_o_series(model) {
            return Reasoning::OSeries;
        }
        let gpt =
            (model.contains("gpt-5") || model.contains("gpt-6")) && !model.contains("gpt-5-chat");
        if !gpt {
            return Reasoning::No;
        }
        Reasoning::Gpt {
            accepts_none: gpt_version(model).is_some_and(|version| version >= (5, 1)),
        }
    }
}

fn is_o_series(model: &str) -> bool {
    let mut chars = model.chars();
    chars.next() == Some('o') && chars.next().is_some_and(|c| c.is_ascii_digit())
}

fn take_number(text: &str) -> Option<(u32, &str)> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let (digits, rest) = text.split_at(end);
    Some((digits.parse().ok()?, rest))
}

/// `gpt-<major>[.<minor>]` at the start of the model name.
fn gpt_version(model: &str) -> Option<(u32, u32)> {
    let (major, rest) = take_number(model.strip_prefix("gpt-")?)?;
    let minor = rest
        .strip_prefix('.')
        .and_then(take_number)
        .map_or(0, |(minor, _)| minor);
    Some((major, minor))
}

fn refuse(quirk: &'static str, reason: String) -> QuirkError {
    QuirkError { quirk, reason }
}

/// Applies the reasoning-model rules to a chat request; a violation is refused, the way the
/// reference refuses it without `drop_params`.
pub(crate) fn rewrite(
    quirk: &'static str,
    model: &str,
    req: &mut UpstreamRequest,
) -> Result<QuirkReport, QuirkError> {
    let FrozenBody::Chat(body) = &mut req.body else {
        return Ok(QuirkReport::NONE);
    };
    let messages = serde_json::to_value(&body.messages)
        .map_err(|e| refuse(quirk, format!("unreadable messages: {e}")))?;
    check_media(quirk, &messages)?;
    let mut report = QuirkReport::NONE;
    if LEGACY_O1.iter().any(|legacy| model.starts_with(legacy)) {
        report.rewritten = system_to_user(body);
    }
    let reasoning = Reasoning::of(model);
    let effort_none = body.reasoning_effort.as_deref() == Some(EFFORT_NONE);
    let accepts_sampling =
        matches!(reasoning, Reasoning::Gpt { accepts_none: true }) && effort_none;
    if let Some(temperature) = body.temperature
        && reasoning != Reasoning::No
        && !accepts_sampling
        && (temperature - 1.0).abs() > TEMPERATURE_EPSILON
    {
        return Err(refuse(
            quirk,
            format!("{model} accepts only temperature 1 while reasoning is active"),
        ));
    }
    let sampling = body.top_p.is_some() || body.logprobs.is_some() || body.top_logprobs.is_some();
    if sampling && matches!(reasoning, Reasoning::Gpt { accepts_none: true }) && !effort_none {
        return Err(refuse(
            quirk,
            format!("{model} accepts top_p and logprobs only when reasoning_effort is none"),
        ));
    }
    Ok(report)
}

fn system_to_user(body: &mut chat::Request) -> Vec<&'static str> {
    let mut changed = false;
    for message in &mut body.messages {
        if message.role == "system" || message.role == "developer" {
            "user".clone_into(&mut message.role);
            changed = true;
        }
    }
    if changed {
        vec!["messages.role"]
    } else {
        Vec::new()
    }
}

fn url_allowed(url: &str) -> bool {
    let lower = url.trim_start().to_ascii_lowercase();
    lower.starts_with("https://") || lower.starts_with("data:")
}

fn check_url(quirk: &'static str, url: &str) -> Result<(), QuirkError> {
    if url_allowed(url) {
        Ok(())
    } else {
        Err(refuse(
            quirk,
            "a media URL must be https or a data URL".to_owned(),
        ))
    }
}

fn has_id(value: Option<&Value>) -> bool {
    value.is_some_and(|id| !id.is_null())
}

fn foreign_file(quirk: &'static str) -> QuirkError {
    refuse(
        quirk,
        "a file id cannot be proven to belong to the caller".to_owned(),
    )
}

/// Refuses media the gateway's upstream credential must not be lent to: a URL other than `https`
/// or `data`, and a file id the gateway cannot prove belongs to the caller.
pub(crate) fn check_media(quirk: &'static str, value: &Value) -> Result<(), QuirkError> {
    match value {
        Value::Array(items) => items.iter().try_for_each(|item| check_media(quirk, item)),
        Value::Object(map) => {
            let url_of = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_owned);
            let checked = match map.get("type").and_then(Value::as_str) {
                Some("image_url") => {
                    let image = map.get("image_url");
                    let url = url_of(image.and_then(|i| i.get("url")).or(image));
                    url.map_or(Ok(()), |u| check_url(quirk, &u))
                }
                Some("input_image") if has_id(map.get("file_id")) => Err(foreign_file(quirk)),
                Some("input_image") => {
                    url_of(map.get("image_url")).map_or(Ok(()), |u| check_url(quirk, &u))
                }
                Some("file") if has_id(map.get("file").and_then(|f| f.get("file_id"))) => {
                    Err(foreign_file(quirk))
                }
                Some("input_file") if has_id(map.get("file_id")) => Err(foreign_file(quirk)),
                Some("input_file") => {
                    url_of(map.get("file_url")).map_or(Ok(()), |u| check_url(quirk, &u))
                }
                _ => Ok(()),
            };
            checked?;
            map.values().try_for_each(|item| check_media(quirk, item))
        }
        _ => Ok(()),
    }
}
