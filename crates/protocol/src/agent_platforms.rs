//! The answers of the agent platforms that do not speak A2A, read the same way by the A2A bridges
//! (design §8.23.7) and by the chat adapters over the same platforms (§7.3.8): LangGraph's run,
//! a Langflow flow run and a Databricks ResponsesAgent answer, and where a Databricks agent's
//! call goes.

use serde_json::{Map, Value};
use url::Url;

const DATABRICKS_APP_HOST_SUFFIX: &str = ".databricksapps.com";
const DATABRICKS_MESSAGE_SEPARATOR: &str = "\n\n";

/// The content of the last assistant message of a LangGraph run's `messages`, else of the last
/// `ai` message of `values.messages` (reference `litellm/llms/langgraph/chat/transformation.py`).
/// An answer with neither is not one the gateway can read.
pub fn langgraph_answer_text(answer: &Map<String, Value>) -> Option<String> {
    let last_ai = |messages: &Value, by_role: bool| -> Option<Option<String>> {
        messages.as_array()?.iter().rev().find_map(|message| {
            let kind = message.get("type").and_then(Value::as_str);
            let role = message.get("role").and_then(Value::as_str);
            let is_ai = kind == Some("ai") || (by_role && role == Some("assistant"));
            is_ai.then(|| {
                message
                    .get("content")
                    .map_or_else(|| Some(String::new()), content_text)
            })
        })
    };
    if let Some(found) = answer.get("messages").and_then(|m| last_ai(m, true)) {
        return found;
    }
    answer
        .get("values")
        .and_then(|values| values.get("messages"))
        .and_then(|m| last_ai(m, false))
        .flatten()
}

/// A message's content: a string, or the text blocks of a list of content blocks.
fn content_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => Some(
            blocks
                .iter()
                .filter_map(|block| match block {
                    Value::String(text) => Some(text.as_str()),
                    Value::Object(map)
                        if map
                            .get("type")
                            .and_then(Value::as_str)
                            .is_none_or(|t| t == "text") =>
                    {
                        map.get("text").and_then(Value::as_str)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        ),
        _ => None,
    }
}

/// `outputs[0].outputs[0].results.message.text`, else the first `message.text` among
/// `outputs[0].outputs[0].outputs` of a Langflow run. A flow that does not end in a chat output
/// has none, and the gateway does not hand the client a raw JSON blob as the answer.
pub fn langflow_answer_text(answer: &Map<String, Value>) -> Option<String> {
    let first_inner = answer
        .get("outputs")?
        .as_array()?
        .first()?
        .get("outputs")?
        .as_array()?
        .first()?;
    let message_text = |holder: &Value| -> Option<String> {
        holder
            .get("message")?
            .get("text")?
            .as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    if let Some(text) = first_inner.get("results").and_then(message_text) {
        return Some(text);
    }
    first_inner
        .get("outputs")?
        .as_object()?
        .values()
        .find_map(message_text)
}

/// Where a Databricks agent's call goes and whether the endpoint is named in the body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatabricksTarget {
    pub url: Url,
    pub body_model: Option<String>,
}

fn path_of(url: &Url) -> &str {
    url.path().trim_end_matches('/')
}

fn replace_path(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    url.set_path(path);
    url
}

/// The target the registered address and the endpoint name select (reference
/// `litellm/llms/databricks/agent/transformation.py` `resolve_endpoint_url`): the unified
/// `/serving-endpoints/responses` with the endpoint in the body, an `/invocations` or `/responses`
/// address as it is, a Databricks App's `/responses`, an endpoint address plus `/invocations`, else
/// `{workspace}/serving-endpoints/{endpoint}/invocations`. The error is a fixed text.
pub fn databricks_target(
    base: &Url,
    endpoint: Option<&str>,
) -> Result<DatabricksTarget, &'static str> {
    let need_endpoint = || {
        endpoint
            .filter(|name| !name.is_empty())
            .ok_or("the agent names no endpoint and its address is not an endpoint address")
    };
    let path = path_of(base);
    if path.ends_with("/serving-endpoints/responses") {
        return Ok(DatabricksTarget {
            url: replace_path(base, path),
            body_model: Some(need_endpoint()?.to_owned()),
        });
    }
    if path.ends_with("/invocations") || path.ends_with("/responses") {
        return Ok(DatabricksTarget {
            url: replace_path(base, path),
            body_model: None,
        });
    }
    if base
        .host_str()
        .is_some_and(|host| host.ends_with(DATABRICKS_APP_HOST_SUFFIX))
    {
        let full = if path.is_empty() {
            "/responses".to_owned()
        } else {
            path.to_owned()
        };
        return Ok(DatabricksTarget {
            url: replace_path(base, &full),
            body_model: None,
        });
    }
    if path.contains("/serving-endpoints/") {
        return Ok(DatabricksTarget {
            url: replace_path(base, &format!("{path}/invocations")),
            body_model: None,
        });
    }
    let workspace = path.strip_suffix("/serving-endpoints").unwrap_or(path);
    let mut url = replace_path(base, workspace);
    if let Ok(mut segments) = url.path_segments_mut() {
        segments
            .pop_if_empty()
            .extend(["serving-endpoints", need_endpoint()?, "invocations"]);
    }
    Ok(DatabricksTarget {
        url,
        body_model: None,
    })
}

/// The input and output tokens an answer reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnswerTokens {
    pub input: u64,
    pub output: u64,
}

/// A Databricks ResponsesAgent answer: its text and the tokens it reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatabricksReply {
    pub text: String,
    pub tokens: Option<AnswerTokens>,
}

/// The text of the `message` items of the answer's `output` (their `output_text` parts, items
/// separated by a blank line) and the `usage` it reports. An answer without an `output` list is
/// not a ResponsesAgent answer.
pub fn databricks_reply(answer: &Map<String, Value>) -> Option<DatabricksReply> {
    let items = answer.get("output").and_then(Value::as_array)?;
    let text = items
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .map(|item| {
            item.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<String>()
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(DATABRICKS_MESSAGE_SEPARATOR);
    let tokens = answer
        .get("usage")
        .filter(|usage| usage.is_object())
        .and_then(|usage| {
            Some(AnswerTokens {
                input: usage.get("input_tokens")?.as_u64()?,
                output: usage.get("output_tokens")?.as_u64()?,
            })
        });
    Some(DatabricksReply { text, tokens })
}
