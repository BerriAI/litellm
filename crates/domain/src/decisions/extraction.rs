//! The extraction request: a text and up to four images, and named typed fields to read out of
//! them (design §8.23.3).

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use super::{
    DecisionsError, as_array, as_bool, as_object, as_str, extras, invalid, join, merged,
    opt_string, optional, required,
};

pub const MAX_IMAGES: usize = 4;
const MAX_FIELD_NAME: usize = 64;
const BODY_KEYS: [&str; 6] = [
    "model",
    "state",
    "fields",
    "images",
    "reference_date",
    "options",
];
const ITEM_KINDS: [&str; 3] = ["text", "number", "date"];
const SCALES: [&str; 2] = ["linear", "log"];
const INTERVALS: [&str; 8] = [
    "step", "minute", "hour", "day", "week", "month", "quarter", "year",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Text,
    Number,
    Date,
    Time,
    Datetime,
    Duration,
    List,
    Estimate,
    Forecast,
}

persisted_names!(FieldKind, name, {
    Text => "text",
    Number => "number",
    Date => "date",
    Time => "time",
    Datetime => "datetime",
    Duration => "duration",
    List => "list",
    Estimate => "estimate",
    Forecast => "forecast",
});

/// One field to extract. Keys the format does not define are kept, so a provider gets them.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionField {
    pub kind: FieldKind,
    pub instructions: Option<String>,
    pub unit: Option<String>,
    pub integer: Option<bool>,
    pub decimals: Option<Value>,
    pub items: Option<String>,
    pub min: Option<Value>,
    pub max: Option<Value>,
    pub step: Option<Value>,
    pub scale: Option<String>,
    pub null_threshold: Option<Value>,
    pub horizon: Option<Value>,
    pub interval: Option<String>,
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExtractionImage {
    DataUrl(String),
    Base64 {
        content_type: String,
        base64: String,
        extra: Map<String, Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExtractionOptions {
    pub include_quantiles: Option<bool>,
    pub return_state_text: Option<bool>,
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionRequest {
    pub state: String,
    pub fields: Vec<(String, ExtractionField)>,
    pub images: Vec<ExtractionImage>,
    pub reference_date: Option<String>,
    pub options: Option<ExtractionOptions>,
}

/// Which keys the request may carry that extraction does not define: all of them when the
/// caller drops unsupported parameters, otherwise only the named ones.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DropPolicy {
    pub drop_params: bool,
    pub additional: BTreeSet<String>,
}

impl DropPolicy {
    fn drops(&self, key: &str) -> bool {
        self.drop_params || self.additional.contains(key)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub request: ExtractionRequest,
    /// The unknown top-level keys the policy dropped.
    pub dropped: Vec<String>,
}

fn field_name_ok(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && name.len() <= MAX_FIELD_NAME
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// A JSON number, not a boolean and not a string.
fn number(value: &Value, path: &str) -> Result<Value, DecisionsError> {
    if value.is_number() {
        Ok(value.clone())
    } else {
        Err(invalid(path, "must be a number"))
    }
}

fn number_or_text(value: &Value, path: &str) -> Result<Value, DecisionsError> {
    if value.is_number() || value.is_string() {
        Ok(value.clone())
    } else {
        Err(invalid(path, "must be a number or a string"))
    }
}

fn one_of(value: &Value, allowed: &[&str], path: &str) -> Result<String, DecisionsError> {
    let text = as_str(value, path)?;
    if allowed.contains(&text) {
        Ok(text.to_owned())
    } else {
        Err(invalid(
            path,
            format!("must be one of {}", allowed.join(", ")),
        ))
    }
}

fn typed<T>(
    map: &Map<String, Value>,
    key: &str,
    path: &str,
    read: impl FnOnce(&Value, &str) -> Result<T, DecisionsError>,
) -> Result<Option<T>, DecisionsError> {
    optional(map, key)
        .map(|value| read(value, &join(path, key)))
        .transpose()
}

fn parse_field(value: &Value, path: &str) -> Result<ExtractionField, DecisionsError> {
    let map = as_object(value, path)?;
    let kind_path = join(path, "type");
    let kind_text = as_str(required(map, "type", path)?, &kind_path)?;
    let kind = kind_text.parse::<FieldKind>().map_err(|_| {
        invalid(
            &kind_path,
            "must be text, number, date, time, datetime, duration, list, estimate or forecast",
        )
    })?;
    let items = typed(map, "items", path, |value, path| {
        one_of(value, &ITEM_KINDS, path)
    })?;
    if kind == FieldKind::List && items.is_none() {
        return Err(invalid(
            path,
            "list fields need items set to text, number or date",
        ));
    }
    Ok(ExtractionField {
        kind,
        instructions: opt_string(map, "instructions", path)?,
        unit: opt_string(map, "unit", path)?,
        integer: typed(map, "integer", path, as_bool)?,
        decimals: typed(map, "decimals", path, number)?,
        items,
        min: typed(map, "min", path, number_or_text)?,
        max: typed(map, "max", path, number_or_text)?,
        step: typed(map, "step", path, number_or_text)?,
        scale: typed(map, "scale", path, |value, path| {
            one_of(value, &SCALES, path)
        })?,
        null_threshold: typed(map, "null_threshold", path, number)?,
        horizon: typed(map, "horizon", path, number)?,
        interval: typed(map, "interval", path, |value, path| {
            one_of(value, &INTERVALS, path)
        })?,
        extra: extras(
            map,
            &[
                "type",
                "instructions",
                "unit",
                "integer",
                "decimals",
                "items",
                "min",
                "max",
                "step",
                "scale",
                "null_threshold",
                "horizon",
                "interval",
            ],
        ),
    })
}

fn parse_fields(
    map: &Map<String, Value>,
) -> Result<Vec<(String, ExtractionField)>, DecisionsError> {
    let fields = as_object(required(map, "fields", "")?, "fields")?;
    if fields.is_empty() {
        return Err(invalid("fields", "must have at least one field"));
    }
    fields
        .iter()
        .map(|(name, field)| {
            let path = join("fields", name);
            if !field_name_ok(name) {
                return Err(invalid(
                    "fields",
                    format!("`{name}` is not a valid field name"),
                ));
            }
            Ok((name.clone(), parse_field(field, &path)?))
        })
        .collect()
}

fn parse_image(value: &Value, path: &str) -> Result<ExtractionImage, DecisionsError> {
    match value {
        Value::String(url)
            if url
                .get(..5)
                .is_some_and(|head| head.eq_ignore_ascii_case("data:")) =>
        {
            Ok(ExtractionImage::DataUrl(url.clone()))
        }
        Value::String(_) => Err(invalid(
            path,
            "must be a data URL, remote URLs are not accepted",
        )),
        Value::Object(map) => Ok(ExtractionImage::Base64 {
            content_type: as_str(
                required(map, "content_type", path)?,
                &join(path, "content_type"),
            )?
            .to_owned(),
            base64: as_str(required(map, "base64", path)?, &join(path, "base64"))?.to_owned(),
            extra: extras(map, &["content_type", "base64"]),
        }),
        _ => Err(invalid(path, "must be a data URL or an object")),
    }
}

fn parse_images(map: &Map<String, Value>) -> Result<Vec<ExtractionImage>, DecisionsError> {
    let Some(value) = optional(map, "images") else {
        return Ok(Vec::new());
    };
    let images = as_array(value, "images")?;
    if images.len() > MAX_IMAGES {
        return Err(invalid("images", "must have at most 4 images"));
    }
    images
        .iter()
        .enumerate()
        .map(|(index, image)| parse_image(image, &join("images", &index.to_string())))
        .collect()
}

fn parse_options(value: &Value) -> Result<ExtractionOptions, DecisionsError> {
    let map = as_object(value, "options")?;
    Ok(ExtractionOptions {
        include_quantiles: typed(map, "include_quantiles", "options", as_bool)?,
        return_state_text: typed(map, "return_state_text", "options", as_bool)?,
        extra: extras(map, &["include_quantiles", "return_state_text"]),
    })
}

/// A key the format does not define counts only when it carries a value: null and false mean
/// the caller did not set it.
fn unknown_keys(map: &Map<String, Value>) -> impl Iterator<Item = &String> {
    map.iter()
        .filter(|(key, value)| {
            !BODY_KEYS.contains(&key.as_str()) && !value.is_null() && **value != Value::Bool(false)
        })
        .map(|(key, _)| key)
}

/// Reads an extraction request body. A top-level key extraction does not define is an
/// [`DecisionsError::UnknownKey`], unless `policy` drops it.
pub fn parse(body: &Value, policy: &DropPolicy) -> Result<Parsed, DecisionsError> {
    let map = as_object(body, "")?;
    let (dropped, refused): (Vec<&String>, Vec<&String>) =
        unknown_keys(map).partition(|key| policy.drops(key));
    if let Some(key) = refused.first() {
        return Err(DecisionsError::UnknownKey {
            key: (*key).clone(),
        });
    }
    Ok(Parsed {
        request: ExtractionRequest {
            state: opt_string(map, "state", "")?.unwrap_or_default(),
            fields: parse_fields(map)?,
            images: parse_images(map)?,
            reference_date: opt_string(map, "reference_date", "")?,
            options: optional(map, "options").map(parse_options).transpose()?,
        },
        dropped: dropped.into_iter().cloned().collect(),
    })
}

fn present(pairs: Vec<(&'static str, Option<Value>)>) -> Vec<(&'static str, Value)> {
    pairs
        .into_iter()
        .filter_map(|(key, value)| value.map(|value| (key, value)))
        .collect()
}

fn field_json(field: &ExtractionField) -> Value {
    Value::Object(merged(
        &field.extra,
        present(vec![
            ("type", Some(Value::String(field.kind.name().to_owned()))),
            (
                "instructions",
                field.instructions.clone().map(Value::String),
            ),
            ("unit", field.unit.clone().map(Value::String)),
            ("integer", field.integer.map(Value::Bool)),
            ("decimals", field.decimals.clone()),
            ("items", field.items.clone().map(Value::String)),
            ("min", field.min.clone()),
            ("max", field.max.clone()),
            ("step", field.step.clone()),
            ("scale", field.scale.clone().map(Value::String)),
            ("null_threshold", field.null_threshold.clone()),
            ("horizon", field.horizon.clone()),
            ("interval", field.interval.clone().map(Value::String)),
        ]),
    ))
}

fn image_json(image: &ExtractionImage) -> Value {
    match image {
        ExtractionImage::DataUrl(url) => Value::String(url.clone()),
        ExtractionImage::Base64 {
            content_type,
            base64,
            extra,
        } => Value::Object(merged(
            extra,
            vec![
                ("content_type", Value::String(content_type.clone())),
                ("base64", Value::String(base64.clone())),
            ],
        )),
    }
}

fn options_json(options: &ExtractionOptions) -> Value {
    Value::Object(merged(
        &options.extra,
        present(vec![
            (
                "include_quantiles",
                options.include_quantiles.map(Value::Bool),
            ),
            (
                "return_state_text",
                options.return_state_text.map(Value::Bool),
            ),
        ]),
    ))
}

/// The request as a provider is sent it, for `model`: only what the caller set, the fields in the
/// caller's order of names.
pub fn to_json(model: &str, request: &ExtractionRequest) -> Value {
    Value::Object(merged(
        &Map::new(),
        present(vec![
            ("model", Some(Value::String(model.to_owned()))),
            (
                "state",
                Some(request.state.clone())
                    .filter(|state| !state.is_empty())
                    .map(Value::String),
            ),
            (
                "fields",
                Some(Value::Object(
                    request
                        .fields
                        .iter()
                        .map(|(name, field)| (name.clone(), field_json(field)))
                        .collect(),
                )),
            ),
            (
                "images",
                Some(request.images.iter().map(image_json).collect::<Vec<_>>())
                    .filter(|images| !images.is_empty())
                    .map(Value::Array),
            ),
            (
                "reference_date",
                request.reference_date.clone().map(Value::String),
            ),
            ("options", request.options.as_ref().map(options_json)),
        ]),
    ))
}

const SCALAR_FIELD_TOKENS: u64 = 64;
const COMPOUND_FIELD_TOKENS: u64 = 1024;

impl ExtractionRequest {
    /// The most output tokens the answers can take: a scalar field is a few tokens, a list or an
    /// estimate or a forecast is many.
    pub fn output_token_bound(&self) -> u64 {
        self.fields
            .iter()
            .map(|(_, field)| match field.kind {
                FieldKind::List | FieldKind::Estimate | FieldKind::Forecast => {
                    COMPOUND_FIELD_TOKENS
                }
                _ => SCALAR_FIELD_TOKENS,
            })
            .fold(0, u64::saturating_add)
    }
}
