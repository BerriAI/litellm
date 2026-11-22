use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;

use serde::Deserializer;
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

use super::merge::Params;
use super::reference;

pub const NAME_MAX_CHARS: usize = 128;
pub const ENVIRONMENT_MAX_CHARS: usize = 64;
pub const CONTENT_MAX_BYTES: usize = 256 * 1024;
pub const METADATA_MAX_BYTES: usize = 64 * 1024;
const FRONTMATTER_NODE_BUDGET: usize = 10_000;
const NOT_PARAMS: [&str; 3] = ["model", "input", "output"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TemplateInvalid {
    #[error("the template must be an object with a text `content` and an object `metadata`")]
    Shape,
    #[error("the template text is longer than allowed")]
    ContentTooLarge,
    #[error("the template metadata is larger than allowed")]
    MetadataTooLarge,
    #[error("`model` must be a text")]
    Model,
    #[error("`input.schema` must map names to type names")]
    InputSchema,
    #[error("the front matter is not valid YAML")]
    Yaml,
    #[error("the front matter is too large once its references are expanded")]
    TooComplex,
}

/// A prompt version's template as it is stored: the text with its placeholders and the front
/// matter of a `.prompt` file (`model`, `input`, `output` and every other key as a request
/// parameter), the same shape the old `/utils/dotprompt_json_converter` answered with.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    content: String,
    metadata: Map<String, Value>,
}

impl PromptTemplate {
    pub fn new(
        content: String,
        metadata: Map<String, Value>,
    ) -> Result<PromptTemplate, TemplateInvalid> {
        if content.len() > CONTENT_MAX_BYTES {
            return Err(TemplateInvalid::ContentTooLarge);
        }
        if Value::Object(metadata.clone()).to_string().len() > METADATA_MAX_BYTES {
            return Err(TemplateInvalid::MetadataTooLarge);
        }
        let template = PromptTemplate { content, metadata };
        if template
            .metadata
            .get("model")
            .is_some_and(|model| !model.is_string())
        {
            return Err(TemplateInvalid::Model);
        }
        template.input_schema()?;
        Ok(template)
    }

    pub fn from_value(value: &Value) -> Result<PromptTemplate, TemplateInvalid> {
        let object = value.as_object().ok_or(TemplateInvalid::Shape)?;
        if object
            .keys()
            .any(|key| key != "content" && key != "metadata")
        {
            return Err(TemplateInvalid::Shape);
        }
        let content = object
            .get("content")
            .and_then(Value::as_str)
            .ok_or(TemplateInvalid::Shape)?;
        let metadata = match object.get("metadata") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(metadata)) => metadata.clone(),
            Some(_) => return Err(TemplateInvalid::Shape),
        };
        PromptTemplate::new(content.to_owned(), metadata)
    }

    pub fn to_value(&self) -> Value {
        let mut object = Map::new();
        object.insert("content".to_owned(), Value::String(self.content.clone()));
        object.insert("metadata".to_owned(), Value::Object(self.metadata.clone()));
        Value::Object(object)
    }

    /// The `.prompt` file text: optional YAML front matter between `---` lines, then the text.
    pub fn from_dotprompt(source: &str) -> Result<PromptTemplate, TemplateInvalid> {
        match split_frontmatter(source) {
            None => PromptTemplate::new(source.to_owned(), Map::new()),
            Some((yaml, body)) => PromptTemplate::new(body.to_owned(), frontmatter(yaml)?),
        }
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }

    pub fn model(&self) -> Option<&str> {
        self.metadata.get("model").and_then(Value::as_str)
    }

    /// Every front matter key but `model`, `input` and `output`.
    pub fn params(&self) -> Params {
        self.metadata
            .iter()
            .filter(|(key, _)| !NOT_PARAMS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    /// The declared input variables and their type names.
    pub fn input_schema(&self) -> Result<BTreeMap<String, String>, TemplateInvalid> {
        let Some(schema) = self
            .metadata
            .get("input")
            .and_then(|input| input.get("schema"))
        else {
            return Ok(BTreeMap::new());
        };
        let fields = schema.as_object().ok_or(TemplateInvalid::InputSchema)?;
        fields
            .iter()
            .map(|(name, kind)| {
                kind.as_str()
                    .map(|kind| (name.clone(), kind.to_owned()))
                    .ok_or(TemplateInvalid::InputSchema)
            })
            .collect()
    }

    /// Whether every variable the template declares in `input.schema` that `variables` gives has
    /// the declared type. An undeclared or an absent variable is not judged.
    pub fn accepts(&self, variables: &Value) -> bool {
        let Ok(schema) = self.input_schema() else {
            return false;
        };
        schema.iter().all(|(name, kind)| {
            variables
                .get(name)
                .is_none_or(|value| has_type(value, kind))
        })
    }

    /// SHA-256 of the canonical JSON of the template (object keys are sorted), lower-case hex.
    pub fn content_hash(&self) -> String {
        hex::encode(Sha256::digest(self.to_value().to_string().as_bytes()))
    }
}

/// Whether `name` can name a prompt: not empty, not longer than allowed, no control characters,
/// and not ending in `.v` and digits, which a request reads as a version.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= NAME_MAX_CHARS
        && !name.chars().any(char::is_control)
        && reference::parse(name, None)
            .is_ok_and(|parsed| parsed.version.is_none() && parsed.name == name)
}

pub fn valid_environment(environment: &str) -> bool {
    !environment.is_empty()
        && environment.chars().count() <= ENVIRONMENT_MAX_CHARS
        && environment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// The front matter and the text after it, when `source` starts with a `---` line and a later
/// `---` line closes it (the reference `^---\s*\n(.*?)\n---\s*\n(.*)$`).
fn split_frontmatter(source: &str) -> Option<(&str, &str)> {
    let rest = source.strip_prefix("---")?;
    let gap = rest.len() - rest.trim_start().len();
    let starts = rest
        .get(..gap)?
        .match_indices('\n')
        .map(|(at, _)| at + 1)
        .rev();
    starts
        .filter_map(|start| rest.get(start..))
        .find_map(closing_line)
}

fn closing_line(tail: &str) -> Option<(&str, &str)> {
    tail.match_indices('\n').find_map(|(at, _)| {
        let after = tail.get(at + 1..)?.strip_prefix("---")?;
        let gap = after.len() - after.trim_start().len();
        let last_newline = after.get(..gap)?.rfind('\n')?;
        Some((tail.get(..at)?, after.get(last_newline + 1..)?))
    })
}

fn frontmatter(yaml: &str) -> Result<Map<String, Value>, TemplateInvalid> {
    if yaml.len() > METADATA_MAX_BYTES {
        return Err(TemplateInvalid::MetadataTooLarge);
    }
    let budget = Cell::new(FRONTMATTER_NODE_BUDGET);
    let deserializer = serde_yaml::Deserializer::from_str(yaml);
    let value = Bounded { budget: &budget }
        .deserialize(deserializer)
        .map_err(|_| {
            if budget.get() == 0 {
                TemplateInvalid::TooComplex
            } else {
                TemplateInvalid::Yaml
            }
        })?;
    match value {
        Value::Null => Ok(Map::new()),
        Value::Object(map) => Ok(map),
        _ => Err(TemplateInvalid::Yaml),
    }
}

/// Reads one YAML document into a JSON value and stops when the nodes read (aliases are expanded
/// while reading) exceed the budget.
struct Bounded<'a> {
    budget: &'a Cell<usize>,
}

impl Bounded<'_> {
    fn spend<E: serde::de::Error>(&self) -> Result<(), E> {
        match self.budget.get().checked_sub(1) {
            Some(left) => {
                self.budget.set(left);
                Ok(())
            }
            None => Err(E::custom("too many nodes")),
        }
    }
}

impl<'de> DeserializeSeed<'de> for Bounded<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        self.spend::<D::Error>()?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Bounded<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a YAML value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(Number::from_f64(value).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(Bounded {
            budget: self.budget,
        })? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.spend::<A::Error>()?;
            let value = map.next_value_seed(Bounded {
                budget: self.budget,
            })?;
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Inline,
    Dotprompt,
    Gitlab,
    Bitbucket,
    GenericApi,
    ArizePhoenix,
    Langfuse,
    Humanloop,
}

persisted_names!(SourceKind, as_str, {
    Inline => "inline",
    Dotprompt => "dotprompt",
    Gitlab => "gitlab",
    Bitbucket => "bitbucket",
    GenericApi => "generic_api",
    ArizePhoenix => "arize_phoenix",
    Langfuse => "langfuse",
    Humanloop => "humanloop",
});

impl SourceKind {
    /// Whether the version text is written through the API; the others are imported from their
    /// source.
    pub fn is_authored(self) -> bool {
        matches!(self, SourceKind::Inline | SourceKind::Dotprompt)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionOrigin {
    Api,
    Sync,
    OnDemand,
}

persisted_names!(VersionOrigin, as_str, {
    Api => "api",
    Sync => "sync",
    OnDemand => "on_demand",
});

fn has_type(value: &Value, kind: &str) -> bool {
    match kind.to_ascii_lowercase().as_str() {
        "number" => value.is_number(),
        "integer" | "int" => value.is_i64() || value.is_u64(),
        "float" => value.is_f64(),
        "boolean" | "bool" => value.is_boolean(),
        "array" | "list" => value.is_array(),
        "object" | "dict" => value.is_object(),
        _ => value.is_string(),
    }
}
