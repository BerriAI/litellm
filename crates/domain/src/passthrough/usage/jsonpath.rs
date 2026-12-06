//! The usage parser of a configured passthrough endpoint (design §8.18.9, the JSONPath parser of
//! the legacy `jsonpath_extractor.py`). The operator names where the response keeps the cost, the
//! token counts and the model. Only plain single-node paths are accepted (`$.usage.total`,
//! `$.items[0].cost`): no wildcard, descendant, filter, slice or union, a bounded length and a
//! bounded depth, so an expression can neither select many nodes nor cost much to evaluate.

use std::str::FromStr;

use rust_decimal::Decimal;
use serde_json::Value;
use serde_json_path::JsonPath;

use super::{Facts, ParseResult, Unparsed, parse_json};
use crate::usage::{Usage, UsageSource};

const MAX_PATH_BYTES: usize = 128;
const MAX_SEGMENTS: usize = 8;
const MAX_INDEX_DIGITS: usize = 6;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JsonPathError {
    #[error("the usage parser is a JSON object of field names to JSONPath expressions")]
    NotAnObject,
    #[error("`{0}` is not a usage field (cost, input_tokens, output_tokens, model)")]
    UnknownField(String),
    #[error("the `{0}` expression is not a string")]
    NotAString(String),
    #[error("the `{0}` expression is not a plain path of at most 8 name or index steps")]
    NotPlain(String),
    #[error("the usage parser selects neither a cost nor a token count")]
    Empty,
}

/// Where a configured endpoint's response keeps its usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonUsageSpec {
    cost: Option<JsonPath>,
    input_tokens: Option<JsonPath>,
    output_tokens: Option<JsonPath>,
    model: Option<JsonPath>,
}

fn is_plain(expr: &str) -> bool {
    if expr.len() > MAX_PATH_BYTES {
        return false;
    }
    let Some(mut rest) = expr.strip_prefix('$') else {
        return false;
    };
    let mut segments = 0usize;
    while !rest.is_empty() {
        segments += 1;
        if segments > MAX_SEGMENTS {
            return false;
        }
        if let Some(after) = rest.strip_prefix('.') {
            let end = after.find(['.', '[']).unwrap_or(after.len());
            let (name, tail) = after.split_at(end);
            let valid = !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
            if !valid {
                return false;
            }
            rest = tail;
        } else if let Some(after) = rest.strip_prefix('[') {
            let Some((index, tail)) = after.split_once(']') else {
                return false;
            };
            let valid = !index.is_empty()
                && index.len() <= MAX_INDEX_DIGITS
                && index.bytes().all(|b| b.is_ascii_digit());
            if !valid {
                return false;
            }
            rest = tail;
        } else {
            return false;
        }
    }
    segments > 0
}

fn compile(field: &str, value: &Value) -> Result<JsonPath, JsonPathError> {
    let expr = value
        .as_str()
        .ok_or_else(|| JsonPathError::NotAString(field.to_owned()))?;
    if !is_plain(expr) {
        return Err(JsonPathError::NotPlain(field.to_owned()));
    }
    JsonPath::parse(expr).map_err(|_| JsonPathError::NotPlain(field.to_owned()))
}

fn select<'a>(path: Option<&JsonPath>, doc: &'a Value) -> Option<&'a Value> {
    path?.query(doc).at_most_one().ok().flatten()
}

fn decimal(value: &Value) -> Option<Decimal> {
    let raw = match value {
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.trim().to_owned(),
        _ => return None,
    };
    let parsed = Decimal::from_str(&raw)
        .or_else(|_| Decimal::from_scientific(&raw))
        .ok()?;
    (!parsed.is_sign_negative() || parsed.is_zero()).then_some(parsed)
}

impl JsonUsageSpec {
    pub fn from_value(value: &Value) -> Result<JsonUsageSpec, JsonPathError> {
        let object = value.as_object().ok_or(JsonPathError::NotAnObject)?;
        let mut spec = JsonUsageSpec {
            cost: None,
            input_tokens: None,
            output_tokens: None,
            model: None,
        };
        for (field, expr) in object {
            let slot = match field.as_str() {
                "cost" => &mut spec.cost,
                "input_tokens" => &mut spec.input_tokens,
                "output_tokens" => &mut spec.output_tokens,
                "model" => &mut spec.model,
                other => return Err(JsonPathError::UnknownField(other.to_owned())),
            };
            *slot = Some(compile(field, expr)?);
        }
        if spec.cost.is_none() && spec.input_tokens.is_none() && spec.output_tokens.is_none() {
            return Err(JsonPathError::Empty);
        }
        Ok(spec)
    }

    /// Whether the parser settles on a cost the upstream reports: the exception to ruling 23 that
    /// only a capped endpoint may take (user ruling 78).
    pub fn reads_cost(&self) -> bool {
        self.cost.is_some()
    }

    pub fn parse(&self, body: &[u8]) -> ParseResult {
        let doc = match parse_json(body) {
            Ok(doc) => doc,
            Err(reason) => return ParseResult::Unparseable(reason),
        };
        let cost = select(self.cost.as_ref(), &doc).and_then(decimal);
        let input = select(self.input_tokens.as_ref(), &doc).and_then(Value::as_u64);
        let output = select(self.output_tokens.as_ref(), &doc).and_then(Value::as_u64);
        if cost.is_none() && input.is_none() && output.is_none() {
            return ParseResult::Unparseable(Unparsed::UsageAbsent);
        }
        let model = select(self.model.as_ref(), &doc)
            .and_then(Value::as_str)
            .map(str::to_owned);
        let usage = Usage {
            requests: 1,
            input_uncached: input.unwrap_or_default(),
            output_text: output.unwrap_or_default(),
            usage_source: UsageSource::Upstream,
            ..Usage::default()
        };
        let mut facts = Facts::priced(model, usage);
        facts.reported_cost = cost;
        ParseResult::Authoritative(facts)
    }
}
