//! ScaleDown's native operations behind chat [用户裁定 2026-12-04：按 Python 参考做原生适配器].
//! Evidence is the reference gateway (`litellm/llms/scaledown/chat/transformation.py` and
//! `tests/unit/llms/scaledown/chat/test_scaledown_chat_transformation.py` at a713ed6bab, read
//! 2026-12-04, not recorded); no vendor page beyond `POST /compress/raw/` was read. The model name
//! picks the operation and its native path under the deployment's base (a trailing `/v1` is
//! dropped, as the reference does): `classify` posts `{text, labels}` to `/classify`, `extract`
//! posts `{text, entities, threshold?, top_n?}` to `/extract`, `summarize` posts
//! `{text, instructions?, max_tokens?}` to `/summarization/abstractive`, `compress` posts
//! `{context, prompt, scaledown: {rate}}` to `/compress/raw/` and `decisions` posts
//! `{model: "classify-1", state: {text}, questions}` to `/v1/scaledown`. The key goes in
//! `x-api-key`. The text is the last user message; summarize sends system and developer messages
//! as its instructions, compress sends every other message as its context, the other operations
//! refuse them. Content that is not text is refused.
//!
//! Each operation names the parameters it takes (`supported_for`); its extra parameters
//! (`labels`, `questions`, `threshold`, `top_n`, `compression_rate`) are an allowlist, and an extra
//! parameter outside it is refused whatever the deployment's unsupported-parameter policy, as the
//! reference refuses it, so text and the model can never arrive outside the messages. classify
//! needs a non-empty `labels` list of `{name, rubric}`, decisions a non-empty `questions` map of
//! `choice` (non-empty criteria map), `noul` or `score` (2 to 10 ordered criteria) questions.
//! extract maps the `response_format` JSON schema to the entity map: each property becomes an
//! entity whose hint is its description (else its name), nested objects stay nested, an array of
//! objects becomes a one-element list, local `$ref`s are followed and a ref that points back into
//! itself is cut at that point. The walk refuses `allOf`, nullable branches beside sibling schema
//! keys, non-local refs, more than `MAX_REF_CHAIN` chained refs or nullable branches, nesting
//! deeper than `MAX_SCHEMA_DEPTH` and more than `MAX_ENTITIES` entities; a strict schema is
//! refused.
//!
//! The answer is the native payload as JSON on the one choice; extract answers the requested
//! fields alone (the first scalar match of each requested scalar, then the structured result,
//! with the provider's `_span_anchor` keys and `{_value}` wrappers removed). The native operations
//! report input tokens only (compress falls back to `original_prompt_tokens`); decisions reports
//! input and output tokens and its upstream `cost` is never read (OD-15). The catalog prices the
//! output side at an explicit 0.0 (ruling 14), so the output count is 0 where the upstream reports
//! none. An answer without an input count settles on the gateway's estimate, never at zero. An
//! answer that is not JSON, an empty native payload, a decisions answer without `answers` and an
//! invalid token count fail as server errors that were sent. Streaming is not offered (the
//! reference fakes a stream from the one answer).

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_protocol::chat::{self, Content, ContentPart};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use crate::rest::{
    Attempt, Backend, Generation, Job, MAX_RESPONSE_BYTES, PromptAdapter, Request, Rest, RestDeps,
    endpoint, header_credentials, json_of, malformed, refused, unexpressible,
};

pub const PROVIDER_ID: &str = "scaledown";
/// The most entities one extraction schema expands to.
pub const MAX_ENTITIES: usize = 1000;
/// The most `$ref`s and nullable branches followed in a row.
pub const MAX_REF_CHAIN: usize = 32;
/// The deepest nesting of an extraction schema.
pub const MAX_SCHEMA_DEPTH: usize = 32;
const JSON: &str = "application/json";
const DECISIONS_UPSTREAM_MODEL: &str = "classify-1";
const QUESTION_TYPES: [&str; 3] = ["choice", "noul", "score"];
const SCORE_LEVELS: RangeInclusive<usize> = 2..=10;
const SYSTEM_ROLES: [&str; 2] = ["system", "developer"];
const WRAPPER_KEYS: [&str; 2] = ["_value", "_span_anchor"];
/// Every parameter some operation takes; `supported_for` narrows it per operation.
const SUPPORTED: [&str; 8] = [
    "max_tokens",
    "max_completion_tokens",
    "response_format",
    "threshold",
    "top_n",
    "compression_rate",
    "labels",
    "questions",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Classify,
    Extract,
    Summarize,
    Compress,
    Decisions,
}

impl Operation {
    /// The operation a model name picks, with or without the `scaledown/` prefix.
    fn of(model: &str) -> Option<Operation> {
        let name = model.split_once('/').map_or(model, |(_, rest)| rest);
        match name {
            "classify" => Some(Operation::Classify),
            "extract" => Some(Operation::Extract),
            "summarize" => Some(Operation::Summarize),
            "compress" => Some(Operation::Compress),
            "decisions" => Some(Operation::Decisions),
            _ => None,
        }
    }

    fn path(self) -> &'static str {
        match self {
            Operation::Classify => "/classify",
            Operation::Extract => "/extract",
            Operation::Summarize => "/summarization/abstractive",
            Operation::Compress => "/compress/raw/",
            Operation::Decisions => "/v1/scaledown",
        }
    }

    /// The parameters the operation takes: its OpenAI parameters and its extra parameters.
    fn params(self) -> &'static [&'static str] {
        match self {
            Operation::Classify => &["labels"],
            Operation::Extract => &["response_format", "threshold", "top_n"],
            Operation::Summarize => &["max_tokens", "max_completion_tokens"],
            Operation::Compress => &["compression_rate"],
            Operation::Decisions => &["questions"],
        }
    }

    /// The extra parameters the operation takes; any other extra parameter is refused.
    fn extra(self) -> &'static [&'static str] {
        match self {
            Operation::Classify => &["labels"],
            Operation::Extract => &["threshold", "top_n"],
            Operation::Summarize => &[],
            Operation::Compress => &["compression_rate"],
            Operation::Decisions => &["questions"],
        }
    }

    /// System and developer messages are part of the operation's input.
    fn takes_system(self) -> bool {
        matches!(self, Operation::Summarize | Operation::Compress)
    }
}

struct ScaleDown;

pub fn adapter(deps: RestDeps) -> PromptAdapter {
    PromptAdapter::new(deps, Arc::new(ScaleDown))
}

fn bad(what: &'static str) -> UpstreamError {
    unexpressible(PROVIDER_ID, what)
}

/// The text of a message, `None` when it has none; a part that is not text is refused.
fn text_of(message: &chat::Message) -> Result<Option<String>, UpstreamError> {
    let text = match message
        .parsed_content()
        .map_err(|_| bad("message_content"))?
    {
        None => None,
        Some(Content::Text(text)) => Some(text),
        Some(Content::Parts(parts)) => {
            let mut texts = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ContentPart::Text { text, .. } => texts.push(text),
                    _ => return Err(bad("content_that_is_not_text")),
                }
            }
            (!texts.is_empty()).then(|| texts.join("\n"))
        }
    };
    Ok(text.filter(|text| !text.is_empty()))
}

struct Turn<'a> {
    role: &'a str,
    text: Option<String>,
}

fn turns(operation: Operation, messages: &[chat::Message]) -> Result<Vec<Turn<'_>>, UpstreamError> {
    messages
        .iter()
        .map(|message| {
            let role = message.role.as_str();
            if !operation.takes_system() && SYSTEM_ROLES.contains(&role) {
                return Err(bad("system_message"));
            }
            Ok(Turn {
                role,
                text: text_of(message)?,
            })
        })
        .collect()
}

/// The index and text of the last user message, which must carry text.
fn last_user<'t>(turns: &'t [Turn<'_>]) -> Result<(usize, &'t str), UpstreamError> {
    let (index, turn) = turns
        .iter()
        .enumerate()
        .rev()
        .find(|(_, turn)| turn.role == "user")
        .ok_or_else(|| bad("no_user_text"))?;
    let text = turn.text.as_deref().ok_or_else(|| bad("no_user_text"))?;
    Ok((index, text))
}

fn refuse_unlisted(
    operation: Operation,
    extra: &BTreeMap<String, Value>,
) -> Result<(), UpstreamError> {
    if extra
        .keys()
        .any(|key| !operation.extra().contains(&key.as_str()))
    {
        return Err(bad("extra_parameter_outside_the_operations_allowlist"));
    }
    Ok(())
}

fn non_empty_string(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
}

fn validate_labels(labels: Option<&Value>) -> Result<&Value, UpstreamError> {
    let Some(value @ Value::Array(list)) = labels else {
        return Err(bad("classify_labels"));
    };
    let valid = !list.is_empty()
        && list.iter().all(|label| {
            non_empty_string(label.get("name")) && non_empty_string(label.get("rubric"))
        });
    if valid {
        Ok(value)
    } else {
        Err(bad("classify_labels"))
    }
}

fn validate_questions(questions: Option<&Value>) -> Result<&Value, UpstreamError> {
    let Some(value @ Value::Object(map)) = questions else {
        return Err(bad("decisions_questions"));
    };
    if map.is_empty() {
        return Err(bad("decisions_questions"));
    }
    for question in map.values() {
        let Value::Object(question) = question else {
            return Err(bad("decisions_question"));
        };
        let kind = question
            .get("type")
            .and_then(Value::as_str)
            .filter(|kind| QUESTION_TYPES.contains(kind))
            .ok_or_else(|| bad("decisions_question_type"))?;
        let criteria = question.get("criteria");
        let valid = match kind {
            "choice" => criteria
                .and_then(Value::as_object)
                .is_some_and(|criteria| !criteria.is_empty()),
            "score" => criteria
                .and_then(Value::as_array)
                .is_some_and(|levels| SCORE_LEVELS.contains(&levels.len())),
            _ => true,
        };
        if !valid {
            return Err(bad("decisions_question_criteria"));
        }
    }
    Ok(value)
}

/// A schema object as a map of borrowed values, so following refs and merging nullable branches
/// never copies the schema.
type View<'a> = BTreeMap<&'a str, &'a Value>;

fn view_of(value: &Value) -> View<'_> {
    value
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(key, value)| (key.as_str(), value))
                .collect()
        })
        .unwrap_or_default()
}

/// The schema a nullable `anyOf`/`oneOf` (one schema plus null) stands for, with the sibling keys
/// laid over it; `None` when the schema has neither.
fn nullable_branch<'a>(schema: &View<'a>) -> Result<Option<View<'a>>, UpstreamError> {
    if schema.contains_key("allOf") {
        return Err(bad("schema_all_of"));
    }
    let Some(variants) = schema.get("anyOf").or_else(|| schema.get("oneOf")).copied() else {
        return Ok(None);
    };
    if ["properties", "items", "$ref", "type"]
        .iter()
        .any(|key| schema.contains_key(*key))
        || (schema.contains_key("anyOf") && schema.contains_key("oneOf"))
    {
        return Err(bad("schema_nullable_branch_beside_sibling_definitions"));
    }
    let branches: Vec<&Value> = variants
        .as_array()
        .filter(|variants| variants.len() == 2)
        .ok_or_else(|| bad("schema_nullable_branch"))?
        .iter()
        .filter(|branch| branch.is_object())
        .collect();
    let non_null: Vec<&Value> = branches
        .iter()
        .copied()
        .filter(|branch| branch.get("type").and_then(Value::as_str) != Some("null"))
        .collect();
    let ([_, _], [only]) = (branches.as_slice(), non_null.as_slice()) else {
        return Err(bad("schema_nullable_branch"));
    };
    let mut merged = view_of(*only);
    merged.extend(
        schema
            .iter()
            .filter(|(key, _)| !["anyOf", "oneOf"].contains(*key))
            .map(|(key, value)| (*key, *value)),
    );
    Ok(Some(merged))
}

/// `%XX` escapes of a JSON Pointer fragment decoded; an invalid escape or text is refused.
fn percent_decode(text: &str) -> Result<String, UpstreamError> {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        if byte == b'%' {
            let hex = bytes
                .get(index + 1..index + 3)
                .and_then(|hex| std::str::from_utf8(hex).ok())
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                .ok_or_else(|| bad("schema_ref_escape"))?;
            decoded.push(hex);
            index += 3;
        } else {
            decoded.push(byte);
            index += 1;
        }
    }
    String::from_utf8(decoded).map_err(|_| bad("schema_ref_escape"))
}

fn child<'a>(node: &'a Value, key: &str) -> Option<&'a Value> {
    node.as_object()?
        .get(&key.replace("~1", "/").replace("~0", "~"))
}

/// A schema after its nullable branches and local refs were followed.
struct Walked<'a> {
    schema: View<'a>,
    followed: Vec<&'a str>,
    /// A ref repeated: the schema points back into itself.
    cyclic: bool,
}

fn deref<'a>(
    start: View<'a>,
    root: &'a Value,
    path: &[&'a str],
) -> Result<Walked<'a>, UpstreamError> {
    let mut current = start;
    let mut followed = path.to_vec();
    for _ in 0..MAX_REF_CHAIN {
        if let Some(branch) = nullable_branch(&current)? {
            current = branch;
            continue;
        }
        let reference = match current.get("$ref").copied() {
            None => {
                return Ok(Walked {
                    schema: current,
                    followed,
                    cyclic: false,
                });
            }
            Some(Value::String(reference)) if reference.starts_with('#') => reference.as_str(),
            Some(_) => return Err(bad("schema_ref_not_local")),
        };
        let pointer = percent_decode(reference.get(1..).unwrap_or_default())?;
        let Some(tokens) = pointer.strip_prefix('/') else {
            return Err(bad("schema_ref_not_a_pointer"));
        };
        if ["properties", "items", "type"]
            .iter()
            .any(|key| current.contains_key(*key))
        {
            return Err(bad("schema_ref_beside_sibling_definitions"));
        }
        if followed.contains(&reference) {
            return Ok(Walked {
                schema: current,
                followed,
                cyclic: true,
            });
        }
        let target = tokens
            .split('/')
            .try_fold(root, child)
            .filter(|target| target.is_object())
            .ok_or_else(|| bad("schema_ref_unresolvable"))?;
        followed.push(reference);
        current = view_of(target);
    }
    Err(bad("schema_ref_chain_too_long"))
}

/// Python truthiness of a JSON value, which picks a description over the property name.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(list) => !list.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// The entity map of `properties`, spending one unit of `budget` per entity; the budget left.
fn build_properties<'a>(
    properties: &'a Map<String, Value>,
    root: &'a Value,
    path: &[&'a str],
    budget: usize,
    depth: usize,
) -> Result<(Map<String, Value>, usize), UpstreamError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(bad("schema_too_deep"));
    }
    let mut built = Map::new();
    let mut remaining = budget;
    for (name, prop) in properties {
        let Some(left) = remaining.checked_sub(1) else {
            return Err(bad("schema_too_many_entities"));
        };
        let (entity, left) = build_entity(name, prop, root, path, left, depth)?;
        built.insert(name.clone(), entity);
        remaining = left;
    }
    Ok((built, remaining))
}

fn build_entity<'a>(
    name: &str,
    prop: &'a Value,
    root: &'a Value,
    path: &[&'a str],
    budget: usize,
    depth: usize,
) -> Result<(Value, usize), UpstreamError> {
    let walked = deref(view_of(prop), root, path)?;
    let leaf = walked
        .schema
        .get("description")
        .copied()
        .filter(|description| truthy(description))
        .cloned()
        .unwrap_or_else(|| Value::from(name));
    if walked.cyclic {
        return Ok((leaf, budget));
    }
    if let Some(Value::Object(nested)) = walked.schema.get("properties").copied() {
        let (built, remaining) =
            build_properties(nested, root, &walked.followed, budget, depth + 1)?;
        return Ok((Value::Object(built), remaining));
    }
    let is_array = match walked.schema.get("type").copied() {
        Some(Value::String(kind)) => kind == "array",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "array"),
        _ => false,
    };
    if let (true, Some(items @ Value::Object(_))) = (is_array, walked.schema.get("items").copied())
    {
        let item = deref(view_of(items), root, &walked.followed)?;
        if let (false, Some(Value::Object(properties))) =
            (item.cyclic, item.schema.get("properties").copied())
        {
            let (built, remaining) =
                build_properties(properties, root, &item.followed, budget, depth + 1)?;
            return Ok((Value::Array(vec![Value::Object(built)]), remaining));
        }
    }
    Ok((leaf, budget))
}

/// The entity map of an extraction's `response_format` schema.
fn entities(response_format: Option<&chat::ResponseFormat>) -> Result<Value, UpstreamError> {
    let json_schema = response_format
        .and_then(|format| format.json_schema.as_ref())
        .ok_or_else(|| bad("extract_without_a_schema"))?;
    if json_schema.strict == Some(true) {
        return Err(bad("extract_strict_schema"));
    }
    let schema: Value = json_schema
        .schema
        .as_ref()
        .map(|raw| serde_json::from_str(raw.get()))
        .transpose()
        .map_err(|_| bad("extract_without_a_schema"))?
        .filter(Value::is_object)
        .ok_or_else(|| bad("extract_without_a_schema"))?;
    let top = deref(view_of(&schema), &schema, &[])?;
    let Some(Value::Object(properties)) = top.schema.get("properties").copied() else {
        return Err(bad("extract_without_a_schema"));
    };
    if properties.is_empty() {
        return Err(bad("extract_without_a_schema"));
    }
    let (built, _) = build_properties(properties, &schema, &[], MAX_ENTITIES, 0)?;
    Ok(Value::Object(built))
}

/// The request body, and for extract the entity map the answer is read against.
fn body(operation: Operation, job: &Job<'_>) -> Result<(Value, Option<Value>), UpstreamError> {
    let turns = turns(operation, job.messages)?;
    let (last, text) = last_user(&turns)?;
    let extra = job.sampling.extra;
    let body = match operation {
        Operation::Classify => {
            json!({"text": text, "labels": validate_labels(extra.get("labels"))?})
        }
        Operation::Decisions => json!({
            "model": DECISIONS_UPSTREAM_MODEL,
            "state": {"text": text},
            "questions": validate_questions(extra.get("questions"))?,
        }),
        Operation::Extract => {
            let entities = entities(job.sampling.response_format)?;
            let mut body = json!({"text": text, "entities": entities.clone()});
            if let Value::Object(body) = &mut body {
                for key in ["threshold", "top_n"] {
                    if let Some(value) = extra.get(key) {
                        body.insert(key.to_owned(), value.clone());
                    }
                }
            }
            return Ok((body, Some(entities)));
        }
        Operation::Summarize => {
            let instructions: Vec<&str> = turns
                .iter()
                .filter(|turn| SYSTEM_ROLES.contains(&turn.role))
                .filter_map(|turn| turn.text.as_deref())
                .collect();
            let mut body = Map::new();
            body.insert("text".to_owned(), Value::from(text));
            if !instructions.is_empty() {
                body.insert(
                    "instructions".to_owned(),
                    Value::from(instructions.join("\n")),
                );
            }
            if let Some(cap) = job.sampling.cap {
                body.insert("max_tokens".to_owned(), Value::from(cap));
            }
            Value::Object(body)
        }
        Operation::Compress => {
            let context: Vec<&str> = turns
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != last)
                .filter_map(|(_, turn)| turn.text.as_deref())
                .collect();
            let rate = extra
                .get("compression_rate")
                .cloned()
                .unwrap_or_else(|| Value::from("auto"));
            json!({"context": context.join("\n\n"), "prompt": text, "scaledown": {"rate": rate}})
        }
    };
    Ok((body, None))
}

/// The deployment's base without a trailing `/v1`, followed by the operation's path.
fn url_of(base: &Url, operation: Operation) -> Url {
    let mut root = base.clone();
    let path = base.path().trim_end_matches('/');
    root.set_path(path.strip_suffix("/v1").unwrap_or(path));
    endpoint(&root, operation.path())
}

/// A token count: `None` when absent or null, a failure when it is not a non-negative integer.
fn token_count(value: Option<&Value>) -> Result<Option<u64>, UpstreamError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(malformed),
    }
}

/// The input tokens a native answer reports: `input_tokens`, for compress then
/// `results.original_prompt_tokens` and `original_prompt_tokens`, the first that is not zero; zero
/// when one says zero and none says more; `None` when none is given.
fn input_tokens(
    operation: Operation,
    raw: &Map<String, Value>,
) -> Result<Option<u64>, UpstreamError> {
    let mut candidates = vec![raw.get("input_tokens")];
    if operation == Operation::Compress {
        candidates.push(
            raw.get("results")
                .and_then(|results| results.get("original_prompt_tokens")),
        );
        candidates.push(raw.get("original_prompt_tokens"));
    }
    let mut zero = false;
    for candidate in candidates {
        match token_count(candidate)? {
            Some(0) => zero = true,
            Some(count) => return Ok(Some(count)),
            None => {}
        }
    }
    Ok(zero.then_some(0))
}

fn unwrap_value(value: &Value) -> Value {
    match value {
        Value::Object(map)
            if map.contains_key("_value")
                && map.keys().all(|key| WRAPPER_KEYS.contains(&key.as_str())) =>
        {
            map.get("_value").cloned().unwrap_or(Value::Null)
        }
        other => other.clone(),
    }
}

/// An extraction reduced to the fields the entity map asked for.
fn clean_extraction(value: &Value, requested: &Value) -> Value {
    match (value, requested) {
        (Value::Object(value), Value::Object(requested)) => Value::Object(
            requested
                .iter()
                .filter_map(|(key, wanted)| {
                    value
                        .get(key)
                        .map(|found| (key.clone(), clean_extraction(found, wanted)))
                })
                .collect(),
        ),
        (Value::Array(items), Value::Array(requested)) if !requested.is_empty() => {
            let wanted = requested.first().unwrap_or(&Value::Null);
            Value::Array(
                items
                    .iter()
                    .map(|item| clean_extraction(item, wanted))
                    .collect(),
            )
        }
        (other, _) => unwrap_value(other),
    }
}

/// The requested fields of an extraction: the first matching entity's text for each requested
/// scalar, then the structured result over them, cleaned.
fn extracted_fields(raw: &Map<String, Value>, requested: &Value) -> Value {
    let matches: Vec<&Map<String, Value>> = raw
        .get("entities")
        .and_then(Value::as_array)
        .map(|entities| entities.iter().filter_map(Value::as_object).collect())
        .unwrap_or_default();
    let mut merged = Map::new();
    if let Value::Object(requested) = requested {
        for (name, _) in requested.iter().filter(|(_, hint)| hint.is_string()) {
            let found = matches.iter().find_map(|entity| {
                (entity.get("type").and_then(Value::as_str) == Some(name.as_str()))
                    .then(|| entity.get("text"))
                    .flatten()
            });
            if let Some(text) = found {
                merged.insert(name.clone(), text.clone());
            }
        }
    }
    if let Some(Value::Object(structured)) = raw.get("structured_result") {
        merged.extend(
            structured
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    clean_extraction(&Value::Object(merged), requested)
}

fn compact(value: &Value) -> Result<String, UpstreamError> {
    serde_json::to_string(value).map_err(|_| malformed())
}

fn native_answer(
    operation: Operation,
    raw: Value,
    requested: Option<&Value>,
) -> Result<Generation, UpstreamError> {
    let Value::Object(raw) = raw else {
        return Err(malformed());
    };
    if raw.is_empty() {
        tracing::debug!("scaledown_empty_native_answer");
        return Err(malformed());
    }
    let input = input_tokens(operation, &raw)?;
    let text = match (operation, requested) {
        (Operation::Extract, Some(requested)) => compact(&extracted_fields(&raw, requested))?,
        _ => compact(&Value::Object(raw))?,
    };
    Ok(Generation {
        // The native operations report no output count; the output price is an explicit 0.0.
        tokens: input.map(|input| (input, 0)),
        ..Generation::text(text)
    })
}

fn decisions_answer(raw: Value) -> Result<Generation, UpstreamError> {
    let answers = raw
        .get("answers")
        .filter(|answers| !answers.is_null())
        .ok_or_else(|| {
            tracing::debug!("scaledown_decisions_answer_without_answers");
            malformed()
        })?;
    let usage = raw.get("usage").filter(|usage| usage.is_object());
    let input = token_count(usage.and_then(|usage| usage.get("input_tokens")))?;
    let output = token_count(usage.and_then(|usage| usage.get("output_tokens")))?;
    Ok(Generation {
        // The output price is an explicit 0.0, so an absent output count settles as 0.
        tokens: input.map(|input| (input, output.unwrap_or(0))),
        ..Generation::text(compact(answers)?)
    })
}

impl Backend for ScaleDown {
    fn id(&self) -> &'static str {
        PROVIDER_ID
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(header_credentials("x-api-key", key.expose().to_owned()))
    }

    fn supported(&self) -> &'static [&'static str] {
        &SUPPORTED
    }

    fn supported_for(&self, model: &str) -> &'static [&'static str] {
        Operation::of(model).map_or(&[], Operation::params)
    }

    fn serves_completions(&self) -> bool {
        false
    }

    fn renders_prompt(&self) -> bool {
        false
    }

    fn enforces_cap(&self) -> bool {
        false
    }

    fn reports_usage(&self) -> bool {
        true
    }

    fn generate<'a>(
        &'a self,
        rest: &'a Rest,
        attempt: &'a Attempt<'a>,
        job: Job<'a>,
    ) -> BoxFuture<'a, Result<Generation, UpstreamError>> {
        Box::pin(async move {
            let operation = Operation::of(job.model).ok_or_else(|| bad("unknown_model"))?;
            refuse_unlisted(operation, job.sampling.extra)?;
            let (body, requested) = body(operation, &job)?;
            let request = Request {
                method: Method::POST,
                url: url_of(attempt.deployment.base_url, operation),
                content_type: Some(JSON),
                headers: Vec::new(),
                body: serde_json::to_vec(&body)
                    .map_err(|_| refused(UpstreamErrorClass::Server))?
                    .into(),
            };
            let bytes = rest.exchange(attempt, request, MAX_RESPONSE_BYTES).await?;
            let raw = json_of(&bytes)?;
            match operation {
                Operation::Decisions => decisions_answer(raw),
                _ => native_answer(operation, raw, requested.as_ref()),
            }
        })
    }
}
