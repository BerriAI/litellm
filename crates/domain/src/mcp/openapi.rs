//! OpenAPI 3 documents behind spec-backed MCP servers (design §8.10.14): the bounded parse of a
//! stored document, the tools it generates (one per operation) and the translation of a tool call
//! into the upstream request. Pure functions, no I/O: the executor that sends the request lives
//! in the upstream client crate, and the same parse serves the management preview.
//!
//! A document is untrusted input. It is size limited before it is read, parsed with a node budget
//! that also bounds what YAML aliases expand to (an alias bomb stops at the budget, not after it),
//! and its local `$ref`s are inlined within a depth limit and a node budget. A reference cycle
//! ends in `{}` (recursive schemas are legitimate); a chain deeper than the limit refuses the
//! whole document.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value, json};
use url::Url;

use super::pin::ToolDef;

/// The default size limit of a stored document (design §8.10.14).
pub const DEFAULT_MAX_SPEC_BYTES: usize = 10 * 1024 * 1024;
/// The default node budget of a parse and of the `$ref` inlining.
pub const DEFAULT_MAX_NODES: usize = 500_000;
/// The default depth of a `$ref` chain.
pub const DEFAULT_MAX_REF_DEPTH: usize = 16;
/// The longest tool name (the most restrictive of the major providers).
pub const MAX_TOOL_NAME_LEN: usize = 128;

const BODY_FIELD: &str = "body";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecLimits {
    pub max_bytes: usize,
    pub max_nodes: usize,
    pub max_ref_depth: usize,
}

impl Default for SpecLimits {
    fn default() -> SpecLimits {
        SpecLimits {
            max_bytes: DEFAULT_MAX_SPEC_BYTES,
            max_nodes: DEFAULT_MAX_NODES,
            max_ref_depth: DEFAULT_MAX_REF_DEPTH,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpecError {
    #[error("the document is larger than allowed")]
    TooLarge,
    #[error("the document is not valid JSON or YAML")]
    Syntax,
    #[error("the document has more nodes than allowed (alias expansion included)")]
    TooManyNodes,
    #[error("a `$ref` chain is deeper than allowed")]
    RefDepth,
    #[error("the document is not an OpenAPI 3 document")]
    Version,
    #[error("the document has no `paths`")]
    NoPaths,
    #[error("a path is not an absolute path template")]
    BadPath,
    #[error("two operations generate the same tool name")]
    DuplicateOperation,
    #[error("the document has no operations")]
    NoOperations,
}

impl SpecError {
    /// The short reason a management reply names.
    pub fn reason(self) -> &'static str {
        match self {
            Self::TooLarge => "too_large",
            Self::Syntax => "parse",
            Self::TooManyNodes => "too_many_nodes",
            Self::RefDepth => "ref_depth",
            Self::Version => "openapi_version",
            Self::NoPaths => "paths",
            Self::BadPath => "bad_path",
            Self::DuplicateOperation => "duplicate_operation",
            Self::NoOperations => "no_operations",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Patch,
    Delete,
}

impl HttpMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Get => "get",
            Self::Post => "post",
            Self::Put => "put",
            Self::Patch => "patch",
            Self::Delete => "delete",
        }
    }
}

const METHODS: [HttpMethod; 5] = [
    HttpMethod::Get,
    HttpMethod::Post,
    HttpMethod::Put,
    HttpMethod::Patch,
    HttpMethod::Delete,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamPlace {
    Path,
    Query,
    Header,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub place: ParamPlace,
    pub required: bool,
}

/// One operation of the document and the tool it generates.
#[derive(Debug, Clone, PartialEq)]
pub struct Operation {
    pub tool: ToolDef,
    pub method: HttpMethod,
    /// The path template, absolute, without query or fragment.
    pub path: String,
    pub params: Vec<Param>,
    pub has_body: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpenApiSpec {
    operations: Vec<Operation>,
    server_url: Option<String>,
}

/// The node budget of one parse. Spending it past zero stops the deserializer at once, so an
/// alias that expands into a huge tree never materializes.
struct Budget {
    left: Cell<usize>,
    exceeded: Cell<bool>,
}

impl Budget {
    fn spend<E: de::Error>(&self) -> Result<(), E> {
        match self.left.get().checked_sub(1) {
            Some(left) => {
                self.left.set(left);
                Ok(())
            }
            None => {
                self.exceeded.set(true);
                Err(E::custom("node budget exhausted"))
            }
        }
    }
}

struct Bounded<'a>(&'a Budget);

impl<'de> DeserializeSeed<'de> for Bounded<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        self.0.spend::<D::Error>()?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Bounded<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON-compatible value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(Bounded(self.0))? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.0.spend::<A::Error>()?;
            out.insert(key, map.next_value_seed(Bounded(self.0))?);
        }
        Ok(Value::Object(out))
    }
}

fn read_document(bytes: &[u8], limits: SpecLimits) -> Result<Value, SpecError> {
    if bytes.len() > limits.max_bytes {
        return Err(SpecError::TooLarge);
    }
    let budget = Budget {
        left: Cell::new(limits.max_nodes),
        exceeded: Cell::new(false),
    };
    let json_first = bytes
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|b| *b == b'{');
    let parsed = if json_first {
        let mut de = serde_json::Deserializer::from_slice(bytes);
        Bounded(&budget)
            .deserialize(&mut de)
            .and_then(|value| de.end().map(|()| value))
            .map_err(|_| ())
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| ());
        text.and_then(|text| {
            Bounded(&budget)
                .deserialize(serde_yaml::Deserializer::from_str(text))
                .map_err(|_| ())
        })
    };
    match parsed {
        Ok(value) => Ok(value),
        Err(()) if budget.exceeded.get() => Err(SpecError::TooManyNodes),
        Err(()) => Err(SpecError::Syntax),
    }
}

/// Replaces every character outside `[a-zA-Z0-9_-]` with `_`, lower-cases and caps the length
/// (the legacy `sanitize_openapi_tool_name`). The empty name stays empty.
pub fn sanitize_tool_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(MAX_TOOL_NAME_LEN)
        .collect()
}

struct Resolver<'a> {
    root: &'a Value,
    limits: SpecLimits,
    nodes: usize,
}

impl Resolver<'_> {
    fn spend(&mut self) -> Result<(), SpecError> {
        self.nodes += 1;
        if self.nodes > self.limits.max_nodes {
            Err(SpecError::TooManyNodes)
        } else {
            Ok(())
        }
    }

    /// `value` with every local `$ref` replaced by its target. A reference already being
    /// resolved on this path (a cycle), an external reference and a dangling one end in `{}`.
    fn inline(&mut self, value: &Value, stack: &mut Vec<String>) -> Result<Value, SpecError> {
        self.spend()?;
        match value {
            Value::Object(map) => {
                if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                    return self.follow(reference, stack);
                }
                let mut out = Map::new();
                for (key, inner) in map {
                    out.insert(key.clone(), self.inline(inner, stack)?);
                }
                Ok(Value::Object(out))
            }
            Value::Array(items) => items
                .iter()
                .map(|inner| self.inline(inner, stack))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array),
            other => Ok(other.clone()),
        }
    }

    fn follow(&mut self, reference: &str, stack: &mut Vec<String>) -> Result<Value, SpecError> {
        let Some(target) = reference
            .strip_prefix('#')
            .and_then(|pointer| self.root.pointer(pointer))
        else {
            return Ok(json!({}));
        };
        if stack.iter().any(|seen| seen == reference) {
            return Ok(json!({}));
        }
        if stack.len() >= self.limits.max_ref_depth {
            return Err(SpecError::RefDepth);
        }
        stack.push(reference.to_owned());
        let resolved = self.inline(target, stack);
        stack.pop();
        resolved
    }
}

impl OpenApiSpec {
    /// Parses and judges a stored document: bounded read, OpenAPI 3, at least one operation,
    /// unique tool names.
    pub fn parse(bytes: &[u8], limits: SpecLimits) -> Result<OpenApiSpec, SpecError> {
        let root = read_document(bytes, limits)?;
        let version = root
            .get("openapi")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !version.starts_with("3.") {
            return Err(SpecError::Version);
        }
        let paths = root
            .get("paths")
            .and_then(Value::as_object)
            .ok_or(SpecError::NoPaths)?;
        let mut resolver = Resolver {
            root: &root,
            limits,
            nodes: 0,
        };
        let mut operations = Vec::new();
        let mut names = BTreeSet::new();
        for (path, item) in paths {
            if !valid_path(path) {
                return Err(SpecError::BadPath);
            }
            for method in METHODS {
                let Some(operation) = item.get(method.name()).and_then(Value::as_object) else {
                    continue;
                };
                let built = build_operation(&mut resolver, item, operation, method, path)?;
                if !names.insert(built.tool.name.clone()) {
                    return Err(SpecError::DuplicateOperation);
                }
                operations.push(built);
            }
        }
        if operations.is_empty() {
            return Err(SpecError::NoOperations);
        }
        Ok(OpenApiSpec {
            operations,
            server_url: server_url(&root),
        })
    }

    /// One tool per operation.
    pub fn tools(&self) -> Vec<ToolDef> {
        self.operations.iter().map(|op| op.tool.clone()).collect()
    }

    pub fn operation(&self, tool: &str) -> Option<&Operation> {
        self.operations.iter().find(|op| op.tool.name == tool)
    }

    /// `servers[0].url` with its variables at their defaults; `None` when the document has none,
    /// or when the address is not absolute.
    pub fn server_url(&self) -> Option<&str> {
        self.server_url.as_deref()
    }
}

fn valid_path(path: &str) -> bool {
    path.starts_with('/') && !path.contains(['?', '#'])
}

fn server_url(root: &Value) -> Option<String> {
    let server = root.get("servers")?.as_array()?.first()?;
    let mut url = server.get("url")?.as_str()?.to_owned();
    if let Some(variables) = server.get("variables").and_then(Value::as_object) {
        for (name, variable) in variables {
            let default = variable.get("default").and_then(Value::as_str)?;
            url = url.replace(&format!("{{{name}}}"), default);
        }
    }
    (!url.contains(['{', '}']) && Url::parse(&url).is_ok()).then_some(url)
}

fn build_operation(
    resolver: &mut Resolver<'_>,
    item: &Value,
    operation: &Map<String, Value>,
    method: HttpMethod,
    path: &str,
) -> Result<Operation, SpecError> {
    let raw_name = operation
        .get("operationId")
        .and_then(Value::as_str)
        .map_or_else(|| format!("{}_{path}", method.name()), str::to_owned);
    let mut properties = Map::new();
    let mut required = Vec::new();
    let mut params: Vec<Param> = Vec::new();
    let shared = item.get("parameters").and_then(Value::as_array);
    let own = operation.get("parameters").and_then(Value::as_array);
    for parameter in shared.into_iter().chain(own).flatten() {
        let parameter = resolver.inline(parameter, &mut Vec::new())?;
        let (Some(name), Some(place)) = (
            parameter.get("name").and_then(Value::as_str),
            parameter.get("in").and_then(Value::as_str),
        ) else {
            continue;
        };
        let place = match place {
            "path" => ParamPlace::Path,
            "query" => ParamPlace::Query,
            "header" => ParamPlace::Header,
            _ => continue,
        };
        let is_required = place == ParamPlace::Path
            || parameter.get("required").and_then(Value::as_bool) == Some(true);
        let schema = parameter
            .get("schema")
            .cloned()
            .unwrap_or_else(|| json!({}));
        properties.insert(name.to_owned(), schema);
        params.retain(|known| !(known.name == name && known.place == place));
        params.push(Param {
            name: name.to_owned(),
            place,
            required: is_required,
        });
    }
    required.extend(
        params
            .iter()
            .filter(|param| param.required)
            .map(|param| Value::String(param.name.clone())),
    );
    let body = match operation.get("requestBody") {
        Some(body) => {
            let body = resolver.inline(body, &mut Vec::new())?;
            body.pointer("/content/application~1json/schema")
                .cloned()
                .map(|schema| {
                    (
                        schema,
                        body.get("required").and_then(Value::as_bool) == Some(true),
                    )
                })
        }
        None => None,
    };
    let has_body = body.is_some();
    if let Some((schema, body_required)) = body {
        properties.insert(BODY_FIELD.to_owned(), schema);
        if body_required {
            required.push(Value::String(BODY_FIELD.to_owned()));
        }
    }
    Ok(Operation {
        tool: ToolDef {
            name: sanitize_tool_name(&raw_name),
            description: operation
                .get("summary")
                .or_else(|| operation.get("description"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            input_schema: json!({"type": "object", "properties": properties, "required": required}),
            read_only: false,
        },
        method,
        path: path.to_owned(),
        params,
        has_body,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ArgumentError {
    #[error("the arguments are not an object")]
    NotAnObject,
    #[error("path parameter `{0}` is missing")]
    MissingPathParameter(String),
    #[error("path parameter `{0}` must not contain path separators")]
    PathSeparator(String),
    #[error("path parameter `{0}` cannot be a `.` or `..` segment")]
    DotSegment(String),
    #[error("parameter `{0}` must be a string, number or boolean")]
    NotScalar(String),
    #[error("the request address cannot be built")]
    BadUrl,
}

/// The upstream request of one tool call, before credentials are attached.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedRequest {
    pub method: HttpMethod,
    pub url: Url,
    /// Header parameters, by declared name.
    pub headers: Vec<(String, String)>,
    pub body: Option<Value>,
}

fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

/// A path parameter value as one escaped path segment: no separator, no dot segment, everything
/// outside the unreserved characters percent-encoded (the legacy `_sanitize_path_parameter_value`).
pub fn escape_path_segment(name: &str, value: &Value) -> Result<String, ArgumentError> {
    let text = scalar_text(value).ok_or_else(|| ArgumentError::NotScalar(name.to_owned()))?;
    if text.contains(['/', '\\']) {
        return Err(ArgumentError::PathSeparator(name.to_owned()));
    }
    if text == "." || text == ".." {
        return Err(ArgumentError::DotSegment(name.to_owned()));
    }
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    Ok(out)
}

fn fill_path(template: &str, arguments: &Map<String, Value>) -> Result<String, ArgumentError> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some((literal, after)) = rest.split_once('{') {
        out.push_str(literal);
        let (name, tail) = after.split_once('}').ok_or(ArgumentError::BadUrl)?;
        let value = arguments
            .get(name)
            .filter(|value| !value.is_null())
            .ok_or_else(|| ArgumentError::MissingPathParameter(name.to_owned()))?;
        out.push_str(&escape_path_segment(name, value)?);
        rest = tail;
    }
    out.push_str(rest);
    Ok(out)
}

fn query_pairs(name: &str, value: &Value) -> Vec<(String, String)> {
    match value {
        Value::Null => Vec::new(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                scalar_text(item)
                    .or_else(|| (!item.is_null()).then(|| item.to_string()))
                    .map(|text| (name.to_owned(), text))
            })
            .collect(),
        other => vec![(
            name.to_owned(),
            scalar_text(other).unwrap_or_else(|| other.to_string()),
        )],
    }
}

impl OpenApiSpec {
    /// The request of `operation` for `arguments` against `base`. The address stays on the origin
    /// of `base`: the path template starts with `/` and every parameter value is one escaped
    /// segment.
    pub fn prepare(
        &self,
        operation: &Operation,
        base: &Url,
        arguments: Option<&Value>,
    ) -> Result<PreparedRequest, ArgumentError> {
        let empty = Map::new();
        let arguments = match arguments {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(_) => return Err(ArgumentError::NotAnObject),
        };
        let path = fill_path(&operation.path, arguments)?;
        let mut root = base.clone();
        root.set_query(None);
        root.set_fragment(None);
        let address = format!("{}{path}", root.as_str().trim_end_matches('/'));
        let mut url = Url::parse(&address).map_err(|_| ArgumentError::BadUrl)?;
        if url.origin() != base.origin() {
            return Err(ArgumentError::BadUrl);
        }
        let mut pairs = Vec::new();
        let mut headers = Vec::new();
        for param in &operation.params {
            let Some(value) = arguments.get(&param.name).filter(|v| !v.is_null()) else {
                continue;
            };
            match param.place {
                ParamPlace::Path => {}
                ParamPlace::Query => pairs.extend(query_pairs(&param.name, value)),
                ParamPlace::Header => {
                    let text = scalar_text(value)
                        .ok_or_else(|| ArgumentError::NotScalar(param.name.clone()))?;
                    headers.push((param.name.clone(), text));
                }
            }
        }
        if !pairs.is_empty() {
            url.query_pairs_mut().extend_pairs(pairs);
        }
        let body = operation
            .has_body
            .then(|| arguments.get(BODY_FIELD).filter(|v| !v.is_null()))
            .flatten()
            .map(|body| match body {
                Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| body.clone()),
                other => other.clone(),
            });
        Ok(PreparedRequest {
            method: operation.method,
            url,
            headers,
            body,
        })
    }
}
