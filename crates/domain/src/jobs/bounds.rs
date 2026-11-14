//! The quantity bounds of a batch input file, computed while the file is uploaded (design
//! §8.18.6.4). A bound counts lines and tokens, never money, so a price change between the upload
//! and the batch does not invalidate it.

use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroU64;

use serde_json::Value;

use crate::ids::ModelGroupId;

/// Lines one batch input file may have unless configured otherwise.
pub const MAX_BATCH_LINES: u64 = 50_000;

/// Longest `custom_id` an upstream that takes its batch lines inline accepts.
const MAX_STORED_LINE_CUSTOM_ID_BYTES: usize = 64;

/// Whether `id` is 1 to 64 characters of letters, digits, underscore or hyphen, the form an
/// upstream that takes its batch lines inline accepts.
pub fn is_stored_line_custom_id(id: &str) -> bool {
    (1..=MAX_STORED_LINE_CUSTOM_ID_BYTES).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// The endpoints a batch line may call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchEndpoint {
    ChatCompletions,
    Completions,
    Embeddings,
    Responses,
    Moderations,
}

impl BatchEndpoint {
    pub const ALL: [BatchEndpoint; 5] = [
        BatchEndpoint::ChatCompletions,
        BatchEndpoint::Completions,
        BatchEndpoint::Embeddings,
        BatchEndpoint::Responses,
        BatchEndpoint::Moderations,
    ];

    pub fn url(self) -> &'static str {
        match self {
            BatchEndpoint::ChatCompletions => "/v1/chat/completions",
            BatchEndpoint::Completions => "/v1/completions",
            BatchEndpoint::Embeddings => "/v1/embeddings",
            BatchEndpoint::Responses => "/v1/responses",
            BatchEndpoint::Moderations => "/v1/moderations",
        }
    }

    pub fn from_url(url: &str) -> Option<BatchEndpoint> {
        BatchEndpoint::ALL
            .into_iter()
            .find(|endpoint| endpoint.url() == url)
    }

    /// Whether the endpoint generates output tokens.
    fn generates(self) -> bool {
        matches!(
            self,
            BatchEndpoint::ChatCompletions | BatchEndpoint::Completions | BatchEndpoint::Responses
        )
    }
}

/// Why a line cannot be part of a batch input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BoundError {
    #[error("a line is not a JSON object")]
    NotAnObject,
    #[error("a line lacks `{0}`")]
    MissingField(&'static str),
    #[error("a line has a method other than POST")]
    MethodNotAllowed,
    #[error("a line calls an endpoint a batch does not serve")]
    UrlNotAllowed,
    #[error("two lines have the same custom_id")]
    DuplicateCustomId,
    #[error("the file has more than {limit} lines")]
    TooManyLines { limit: u64 },
}

/// One request of a batch input file.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchLine {
    pub custom_id: String,
    pub endpoint: BatchEndpoint,
    pub model: String,
    pub body: Value,
}

impl BatchLine {
    pub fn parse(line: &[u8]) -> Result<BatchLine, BoundError> {
        let value: Value = serde_json::from_slice(line).map_err(|_| BoundError::NotAnObject)?;
        let Value::Object(map) = value else {
            return Err(BoundError::NotAnObject);
        };
        let text = |key: &'static str| {
            map.get(key)
                .and_then(Value::as_str)
                .ok_or(BoundError::MissingField(key))
        };
        let custom_id = text("custom_id")?.to_owned();
        if text("method")? != "POST" {
            return Err(BoundError::MethodNotAllowed);
        }
        let endpoint = BatchEndpoint::from_url(text("url")?).ok_or(BoundError::UrlNotAllowed)?;
        let body = map.get("body").ok_or(BoundError::MissingField("body"))?;
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .ok_or(BoundError::MissingField("body.model"))?
            .to_owned();
        Ok(BatchLine {
            custom_id,
            endpoint,
            model,
            body: body.clone(),
        })
    }

    /// Every string the request carries, the text a tokenizer counts.
    pub fn text(&self) -> String {
        let mut out = String::new();
        collect_text(&self.body, &mut out);
        out
    }

    fn body_bytes(&self) -> u64 {
        u64::try_from(self.body.to_string().len()).unwrap_or(u64::MAX)
    }
}

fn collect_text(value: &Value, out: &mut String) {
    match value {
        Value::String(text) => {
            out.push_str(text);
            out.push('\n');
        }
        Value::Array(items) => items.iter().for_each(|item| collect_text(item, out)),
        Value::Object(map) => map.values().for_each(|item| collect_text(item, out)),
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn image_parts(value: &Value) -> u64 {
    match value {
        Value::Array(items) => items.iter().map(image_parts).sum(),
        Value::Object(map) => {
            let own = matches!(
                map.get("type").and_then(Value::as_str),
                Some("image_url" | "input_image")
            );
            u64::from(own) + map.values().map(image_parts).sum::<u64>()
        }
        _ => 0,
    }
}

/// What the target model of a line contributes to its bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCaps {
    /// The output a request may produce when it sets no cap.
    pub max_output_tokens: u64,
    /// The fewest bytes of text one token of the model's tokenizer family can stand for. It is the
    /// conversion when no trusted tokenizer counts the input, never an average.
    pub min_bytes_per_token: NonZeroU64,
}

/// The bound of one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineBound {
    pub endpoint: BatchEndpoint,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub image_units: u64,
}

/// The bound of `line`: `counted` input tokens when a trusted tokenizer counted them, otherwise
/// the request's bytes divided by the fewest bytes a token can have, rounded up.
pub fn line_bound(line: &BatchLine, counted: Option<u64>, model: &ModelCaps) -> LineBound {
    let input_tokens =
        counted.unwrap_or_else(|| line.body_bytes().div_ceil(model.min_bytes_per_token.get()));
    LineBound {
        endpoint: line.endpoint,
        input_tokens,
        output_tokens: output_bound(line, model),
        image_units: image_parts(&line.body),
    }
}

fn output_bound(line: &BatchLine, model: &ModelCaps) -> u64 {
    if !line.endpoint.generates() {
        return 0;
    }
    let cap = ["max_completion_tokens", "max_tokens", "max_output_tokens"]
        .iter()
        .find_map(|key| line.body.get(*key).and_then(Value::as_u64))
        .unwrap_or(model.max_output_tokens);
    let n = line
        .body
        .get("n")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    cap.saturating_mul(n)
}

/// The bounds of one model group on one endpoint, what `batch_input_bounds` stores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupBound {
    pub endpoint: BatchEndpoint,
    pub model_group: ModelGroupId,
    pub line_count: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub image_units: u64,
    pub computed_with: String,
}

/// The lines of a file as they are read: the count, the unique `custom_id`s and the sums per
/// endpoint and model group.
#[derive(Debug)]
pub struct BoundsAggregate {
    max_lines: u64,
    lines: u64,
    ids: HashSet<String>,
    groups: BTreeMap<(BatchEndpoint, ModelGroupId), GroupSums>,
}

#[derive(Debug, Default, Clone, Copy)]
struct GroupSums {
    lines: u64,
    input: u64,
    output: u64,
    images: u64,
}

impl BoundsAggregate {
    pub fn new(max_lines: u64) -> BoundsAggregate {
        BoundsAggregate {
            max_lines,
            lines: 0,
            ids: HashSet::new(),
            groups: BTreeMap::new(),
        }
    }

    /// Adds one line; the line is refused when it repeats a `custom_id` or is over the line limit.
    pub fn push(
        &mut self,
        line: &BatchLine,
        group: ModelGroupId,
        bound: &LineBound,
    ) -> Result<(), BoundError> {
        if self.lines >= self.max_lines {
            return Err(BoundError::TooManyLines {
                limit: self.max_lines,
            });
        }
        if !self.ids.insert(line.custom_id.clone()) {
            return Err(BoundError::DuplicateCustomId);
        }
        self.lines += 1;
        let sums = self.groups.entry((bound.endpoint, group)).or_default();
        sums.lines += 1;
        sums.input = sums.input.saturating_add(bound.input_tokens);
        sums.output = sums.output.saturating_add(bound.output_tokens);
        sums.images = sums.images.saturating_add(bound.image_units);
        Ok(())
    }

    pub fn finish(self, computed_with: &str) -> Vec<GroupBound> {
        self.groups
            .into_iter()
            .map(|((endpoint, model_group), sums)| GroupBound {
                endpoint,
                model_group,
                line_count: sums.lines,
                input_tokens: sums.input,
                output_tokens: sums.output,
                image_units: sums.images,
                computed_with: computed_with.to_owned(),
            })
            .collect()
    }
}

/// The stored bounds of one file as one canonical text, so that the bounds a batch was priced from
/// can be compared with the stored rows again, whatever order they are read in.
pub fn bounds_digest(bounds: &[GroupBound]) -> String {
    let mut rows: Vec<&GroupBound> = bounds.iter().collect();
    rows.sort_by_key(|row| (row.endpoint, row.model_group));
    rows.iter()
        .map(|row| {
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                row.endpoint.url(),
                row.model_group,
                row.line_count,
                row.input_tokens,
                row.output_tokens,
                row.image_units,
                row.computed_with
            )
        })
        .collect::<Vec<_>>()
        .join(";")
}
