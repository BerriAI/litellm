//! Text documents as text blocks, since Copilot's Messages route takes no text document source.

use litellm_llms_types::{
    formats::messages::{Message, MessageContent, MessagesRequest},
    recognized::Recognized,
};
use litellm_python_compat::unicode::isspace;
use serde_json::{Map, Value, json};

use crate::{Error, ErrorDetail};

const EMPTY_TEXT_PLACEHOLDER: &str =
    "[System: Empty message content sanitised to satisfy protocol]";
const CACHE_CONTROL: &str = "cache_control";
const CITATIONS: &str = "citations";
const PREFIXES: [(&str, &str); 2] = [("title", "Title"), ("context", "Context")];

/// A converted block, or the breakpoint an empty document left for its neighbour.
enum Converted {
    Block(Value),
    Breakpoint(Value),
}

/// Every text document of a user turn as a text block. A document's index is what a citation
/// names, so citations asked for on a document that would shift are dropped, or refused without
/// `drop_params`.
pub(super) fn text_documents_as_text(
    request: MessagesRequest,
    drops_unsupported_params: bool,
) -> Result<MessagesRequest, Error> {
    let contents: Vec<Vec<Value>> = request.messages.iter().map(blocks).collect();
    let documents: Vec<&Value> = contents
        .iter()
        .flatten()
        .flat_map(|block| match kind(block) {
            Some("document") => vec![block],
            Some("tool_result") => nested(block)
                .into_iter()
                .flatten()
                .filter(|inner| kind(inner) == Some("document"))
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    let converted: Vec<bool> = documents
        .iter()
        .map(|document| text_data(document).is_some())
        .collect();
    let Some(first) = converted.iter().position(|is_text| *is_text) else {
        return Ok(request);
    };
    let cites = documents.iter().any(|document| {
        document
            .get(CITATIONS)
            .and_then(|citations| citations.get("enabled"))
            == Some(&Value::Bool(true))
    });
    if cites && !drops_unsupported_params {
        return Err(Error::InvalidRequest(ErrorDetail::CitedTextDocuments {
            model: request.model,
        }));
    }
    let drop_citations = cites && converted[first..].contains(&false);
    let messages = request
        .messages
        .into_iter()
        .zip(contents)
        .map(|(message, blocks)| with_text_blocks(message, blocks, drop_citations))
        .collect::<Result<_, _>>()?;
    Ok(MessagesRequest {
        messages,
        ..request
    })
}

fn blocks(message: &Recognized<Message>) -> Vec<Value> {
    match message {
        Recognized::Known(Message {
            content: MessageContent::Blocks(blocks),
            ..
        }) => blocks
            .iter()
            .filter_map(|block| serde_json::to_value(block).ok())
            .collect(),
        Recognized::Known(_) => Vec::new(),
        Recognized::Unrecognized(message) => message
            .get("content")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    }
}

fn with_text_blocks(
    message: Recognized<Message>,
    blocks: Vec<Value>,
    drop_citations: bool,
) -> Result<Recognized<Message>, Error> {
    if blocks.is_empty() {
        return Ok(message);
    }
    let converted = || {
        kept_or_placeholder(
            blocks
                .iter()
                .flat_map(|block| content_block(block, drop_citations))
                .collect(),
        )
    };
    Ok(match message {
        Recognized::Known(message) if message.role == "user" => Recognized::Known(Message {
            content: serde_json::from_value(Value::Array(converted())).map_err(|error| {
                Error::InvalidRequest(ErrorDetail::invalid("message content", error))
            })?,
            ..message
        }),
        Recognized::Unrecognized(Value::Object(fields))
            if fields.get("role").and_then(Value::as_str) == Some("user") =>
        {
            Recognized::Unrecognized(with_field(&fields, "content", Value::Array(converted())))
        }
        message => message,
    })
}

fn content_block(block: &Value, drop_citations: bool) -> Vec<Converted> {
    match (block, nested(block)) {
        (Value::Object(result), Some(inner)) if !inner.is_empty() => {
            let content = kept_or_placeholder(
                inner
                    .iter()
                    .flat_map(|block| document_block(block, drop_citations))
                    .collect(),
            );
            vec![Converted::Block(with_field(
                result,
                "content",
                Value::Array(content),
            ))]
        }
        _ => document_block(block, drop_citations),
    }
}

fn document_block(block: &Value, drop_citations: bool) -> Vec<Converted> {
    let Some(data) = text_data(block) else {
        let block = match block {
            Value::Object(fields) if drop_citations && kind(block) == Some("document") => {
                without_field(fields, CITATIONS)
            }
            block => block.clone(),
        };
        return vec![Converted::Block(block)];
    };
    let text = PREFIXES
        .iter()
        .filter_map(|(field, label)| {
            let value = block.get(field)?.as_str()?;
            (!value.is_empty()).then(|| format!("{label}: {value}"))
        })
        .chain((!data.is_empty()).then(|| data.to_owned()))
        .collect::<Vec<_>>()
        .join("\n\n");
    let breakpoint = block.get(CACHE_CONTROL).cloned();
    if text.chars().all(isspace) {
        return breakpoint.map(Converted::Breakpoint).into_iter().collect();
    }
    let fields = [
        ("type".to_owned(), json!("text")),
        ("text".to_owned(), Value::String(text)),
    ]
    .into_iter()
    .chain(breakpoint.map(|breakpoint| (CACHE_CONTROL.to_owned(), breakpoint)))
    .collect();
    vec![Converted::Block(Value::Object(fields))]
}

/// The kept blocks, each taking the last breakpoint dropped between it and the next one (the
/// first also those before it), or a placeholder when nothing was kept.
fn kept_or_placeholder(stream: Vec<Converted>) -> Vec<Value> {
    let (leading, kept) = stream.into_iter().fold(
        (None, Vec::<(Value, Option<Value>)>::new()),
        |(leading, mut kept), item| {
            match (item, kept.is_empty()) {
                (Converted::Block(block), true) => kept.push((block, leading.clone())),
                (Converted::Block(block), false) => kept.push((block, None)),
                (Converted::Breakpoint(breakpoint), true) => return (Some(breakpoint), kept),
                (Converted::Breakpoint(breakpoint), false) => {
                    if let Some((_, dropped)) = kept.last_mut() {
                        *dropped = Some(breakpoint);
                    }
                }
            }
            (leading, kept)
        },
    );
    if kept.is_empty() {
        let placeholder = json!({"type": "text", "text": EMPTY_TEXT_PLACEHOLDER});
        return vec![with_breakpoint(placeholder, leading)];
    }
    kept.into_iter()
        .map(|(block, breakpoint)| with_breakpoint(block, breakpoint))
        .collect()
}

fn with_breakpoint(block: Value, breakpoint: Option<Value>) -> Value {
    match (&block, breakpoint) {
        (Value::Object(fields), Some(breakpoint)) if !fields.contains_key(CACHE_CONTROL) => {
            with_field(fields, CACHE_CONTROL, breakpoint)
        }
        _ => block,
    }
}

fn with_field(fields: &Map<String, Value>, name: &str, value: Value) -> Value {
    Value::Object(
        fields
            .iter()
            .filter(|(key, _)| *key != name)
            .map(|(key, value)| (key.clone(), value.clone()))
            .chain([(name.to_owned(), value)])
            .collect(),
    )
}

fn without_field(fields: &Map<String, Value>, name: &str) -> Value {
    Value::Object(
        fields
            .iter()
            .filter(|(key, _)| *key != name)
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    )
}

fn kind(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

fn nested(block: &Value) -> Option<&Vec<Value>> {
    (kind(block) == Some("tool_result"))
        .then(|| block.get("content")?.as_array())
        .flatten()
}

fn text_data(block: &Value) -> Option<&str> {
    let source = block
        .get("source")
        .filter(|source| kind(block) == Some("document") && kind(source) == Some("text"))?;
    source.get("data").and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn request(messages: Value) -> MessagesRequest {
        serde_json::from_value(json!({
            "model": "claude-opus-5.5",
            "max_tokens": 16,
            "messages": messages,
        }))
        .unwrap()
    }

    fn sent(content: Value, drop_params: bool) -> Result<Value, Error> {
        text_documents_as_text(
            request(json!([{"role": "user", "content": content}])),
            drop_params,
        )
        .map(|request| serde_json::to_value(&request.messages[0]).unwrap()["content"].clone())
    }

    fn text_document(data: &str, fields: Value) -> Value {
        let Value::Object(fields) = fields else {
            panic!("document fields are an object")
        };
        Value::Object(
            [
                ("type".to_owned(), json!("document")),
                (
                    "source".to_owned(),
                    json!({"type": "text", "media_type": "text/plain", "data": data}),
                ),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        )
    }

    fn pdf(fields: Value) -> Value {
        let Value::Object(fields) = fields else {
            panic!("document fields are an object")
        };
        Value::Object(
            [
                ("type".to_owned(), json!("document")),
                (
                    "source".to_owned(),
                    json!({"type": "base64", "media_type": "application/pdf", "data": "AAAA"}),
                ),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        )
    }

    fn text(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    fn cached(text: &str, ttl: &str) -> Value {
        json!({"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": ttl}})
    }

    fn cache(ttl: &str) -> Value {
        json!({"cache_control": {"type": "ephemeral", "ttl": ttl}})
    }

    #[rstest]
    #[case::bare(json!([text_document("body", json!({})), text("q")]), json!([text("body"), text("q")]))]
    #[case::title_and_context(
        json!([text_document("body", json!({"title": "t", "context": "c"}))]),
        json!([text("Title: t\n\nContext: c\n\nbody")])
    )]
    #[case::keeps_its_breakpoint(
        json!([text_document("body", cache("5m"))]),
        json!([cached("body", "5m")])
    )]
    #[case::empty_is_dropped(json!([text_document("", json!({})), text("q")]), json!([text("q")]))]
    #[case::leading_breakpoint_moves_on(
        json!([text_document(" ", cache("5m")), text("q")]),
        json!([cached("q", "5m")])
    )]
    #[case::trailing_breakpoint_moves_back(
        json!([text("q"), text_document("", cache("5m"))]),
        json!([cached("q", "5m")])
    )]
    #[case::last_of_two_breakpoints_wins(
        json!([text_document("", cache("5m")), text_document("", cache("1h")), text("q")]),
        json!([cached("q", "1h")])
    )]
    #[case::own_breakpoint_stays(
        json!([cached("q", "1h"), text_document("", cache("5m"))]),
        json!([cached("q", "1h")])
    )]
    #[case::nothing_left(
        json!([text_document("", cache("5m"))]),
        json!([cached(EMPTY_TEXT_PLACEHOLDER, "5m")])
    )]
    #[case::inside_a_tool_result(
        json!([{"type": "tool_result", "tool_use_id": "t", "content": [text_document("body", json!({}))]}]),
        json!([{"type": "tool_result", "tool_use_id": "t", "content": [text("body")]}])
    )]
    #[case::other_documents_stay(json!([pdf(json!({})), text("q")]), json!([pdf(json!({})), text("q")]))]
    fn text_documents_are_sent_as_text(#[case] content: Value, #[case] expected: Value) {
        assert_eq!(sent(content, false).unwrap(), expected);
    }

    #[rstest]
    #[case::on_the_text_document(json!([text_document("body", json!({"citations": {"enabled": true}}))]))]
    #[case::beside_one(json!([pdf(json!({"citations": {"enabled": true}})), text_document("body", json!({}))]))]
    fn citations_beside_a_text_document_are_refused(#[case] content: Value) {
        assert!(matches!(
            sent(content, false),
            Err(Error::InvalidRequest(
                ErrorDetail::CitedTextDocuments { .. }
            ))
        ));
    }

    #[rstest]
    #[case::shifted_index(
        json!([text_document("body", json!({})), pdf(json!({"citations": {"enabled": true}}))]),
        json!([text("body"), pdf(json!({}))])
    )]
    #[case::kept_index(
        json!([pdf(json!({"citations": {"enabled": true}})), text_document("body", json!({}))]),
        json!([pdf(json!({"citations": {"enabled": true}})), text("body")])
    )]
    fn drop_params_keeps_only_citations_that_name_the_right_document(
        #[case] content: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(sent(content, true).unwrap(), expected);
    }

    #[rstest]
    fn only_user_turns_are_converted() {
        let messages = json!([
            {"role": "assistant", "content": [text_document("kept", json!({}))]},
            {"role": "user", "content": [text_document("body", json!({}))]},
        ]);
        let converted = text_documents_as_text(request(messages.clone()), false).unwrap();
        assert_eq!(
            serde_json::to_value(&converted.messages).unwrap(),
            json!([messages[0], {"role": "user", "content": [text("body")]}])
        );
    }
}
