//! The spec's parameter matrix applied to a typed protocol request (§7.4.2 `[params.*]`,
//! §7.4.7, E-T5-1 ⑦): unsupported parameters are dropped or refused through
//! `ParamMatrix::check`, clamps and fixed values are written into the typed fields or the
//! top-level `extra`, and renames are applied when the request is serialized. No
//! `serde_json::Value` tree of the request is built.

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_ports::provider::{ModelFlags, ParamMatrix, UnsupportedParam};
use litellm_protocol::{Nullable, chat, completions, embeddings, messages, responses};
use serde::ser::{self, Error as _, Serialize, SerializeMap, Serializer};
use serde_json::{Number, Value};

use crate::spec::{ClampWhen, ContentMode, ParamTable, SpecProtocol, ValidatedSpec};

/// What `apply` changed; `renamed` is applied by [`to_upstream_json`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParamReport {
    pub renamed: Vec<(String, String)>,
    pub clamped: Vec<String>,
    pub fixed: Vec<String>,
    pub dropped: Vec<String>,
}

/// A protocol request whose optional parameters `apply` reads and writes by name.
pub trait ParamTarget: Serialize {
    const PROTOCOL: SpecProtocol;
    /// Every field the request type names (§7.4.3 rule 4).
    const KNOWN: &'static [&'static str];
    /// The optional fields that are parameters; the others (model, content) are always sent.
    const PARAMS: &'static [&'static str];
    /// The parameters a clamp may apply to.
    const NUMERIC: &'static [&'static str];
    /// Documented parameters the type keeps in `extra` rather than naming a field.
    const DOCUMENTED_EXTRA: &'static [&'static str];
    /// The integer fields that can carry an output cap.
    const CAP_FIELDS: &'static [&'static str];

    /// Whether `value` fits parameter `name`; an `extra` parameter takes any value.
    fn accepts(name: &str, value: &toml::Value) -> bool;
    /// Present parameters: set fields in declaration order, then the `extra` keys.
    fn present(&self) -> Vec<String>;
    fn remove(&mut self, name: &str) -> bool;
    fn number(&self, name: &str) -> Option<f64>;
    fn set(&mut self, name: &str, value: &toml::Value) -> bool;
    /// The value of cap field `name`, read as the integer it is.
    fn cap(&self, name: &str) -> Option<u64>;
    /// The value of a parameter the request type keeps in `extra`.
    fn extra_value(&self, name: &str) -> Option<&Value>;
    /// The JSON of parameter `name` as the client sent it, `None` when it is not set.
    fn value(&self, name: &str) -> Option<Value>;
}

macro_rules! param_target {
    (
        $req:ty, $protocol:expr,
        params { $($field:ident: $ty:ty),* $(,)? },
        numeric [$($num:literal),* $(,)?],
        extra [$($extra:literal),* $(,)?],
        cap [$($cap:ident),* $(,)?] $(,)?
    ) => {
        impl ParamTarget for $req {
            const PROTOCOL: SpecProtocol = $protocol;
            const KNOWN: &'static [&'static str] = <$req>::KNOWN_FIELDS;
            const PARAMS: &'static [&'static str] = &[$(stringify!($field)),*];
            const NUMERIC: &'static [&'static str] = &[$($num),*];
            const DOCUMENTED_EXTRA: &'static [&'static str] = &[$($extra),*];
            const CAP_FIELDS: &'static [&'static str] = &[$(stringify!($cap)),*];

            fn cap(&self, name: &str) -> Option<u64> {
                match name {
                    $(stringify!($cap) => self.$cap,)*
                    _ => None,
                }
            }

            fn extra_value(&self, name: &str) -> Option<&Value> {
                self.extra.get(name)
            }

            fn value(&self, name: &str) -> Option<Value> {
                match name {
                    $(stringify!($field) => self
                        .$field
                        .as_ref()
                        .and_then(|v| serde_json::to_value(v).ok()),)*
                    _ => self.extra.get(name).cloned(),
                }
            }

            fn accepts(name: &str, value: &toml::Value) -> bool {
                match name {
                    $(stringify!($field) => value.clone().try_into::<$ty>().is_ok(),)*
                    _ => true,
                }
            }

            fn present(&self) -> Vec<String> {
                [$((stringify!($field), self.$field.is_some())),*]
                    .into_iter()
                    .filter_map(|(name, set)| set.then(|| name.to_owned()))
                    .chain(self.extra.keys().cloned())
                    .collect()
            }

            fn remove(&mut self, name: &str) -> bool {
                match name {
                    $(stringify!($field) => self.$field.take().is_some(),)*
                    _ => self.extra.remove(name).is_some(),
                }
            }

            fn number(&self, name: &str) -> Option<f64> {
                match name {
                    $(stringify!($field) => self
                        .$field
                        .as_ref()
                        .and_then(|v| serde_json::to_value(v).ok())
                        .and_then(|v| v.as_f64()),)*
                    _ => self.extra.get(name).and_then(Value::as_f64),
                }
            }

            fn set(&mut self, name: &str, value: &toml::Value) -> bool {
                match name {
                    $(stringify!($field) => match value.clone().try_into::<$ty>() {
                        Ok(v) => {
                            self.$field = Some(v);
                            true
                        }
                        Err(_) => false,
                    },)*
                    _ => match serde_json::to_value(value) {
                        Ok(v) => {
                            self.extra.insert(name.to_owned(), v);
                            true
                        }
                        Err(_) => false,
                    },
                }
            }
        }
    };
}

param_target!(
    chat::Request, SpecProtocol::Chat,
    params {
        temperature: f64, top_p: f64, max_tokens: u64, max_completion_tokens: u64,
        stop: chat::Stop, n: u32, stream: bool, stream_options: chat::StreamOptions,
        tools: Vec<chat::Tool>, tool_choice: chat::ToolChoice, parallel_tool_calls: bool,
        response_format: chat::ResponseFormat, seed: i64, user: String,
        reasoning_effort: String, logprobs: bool, top_logprobs: u32,
        logit_bias: BTreeMap<String, Number>, presence_penalty: f64, frequency_penalty: f64,
        metadata: Value, store: bool, service_tier: String, modalities: Vec<String>,
        audio: Value, prediction: Value, web_search_options: Value,
    },
    numeric [
        "temperature", "top_p", "max_tokens", "max_completion_tokens", "n", "seed",
        "top_logprobs", "presence_penalty", "frequency_penalty",
    ],
    extra ["verbosity", "prompt_cache_key", "safety_identifier", "functions", "function_call"],
    cap [max_tokens, max_completion_tokens],
);

param_target!(
    completions::Request, SpecProtocol::TextCompletion,
    params {
        suffix: String, max_tokens: u64, temperature: f64, top_p: f64, n: u32, stream: bool,
        stream_options: chat::StreamOptions, logprobs: u32, echo: bool, stop: chat::Stop,
        presence_penalty: f64, frequency_penalty: f64, best_of: u32,
        logit_bias: BTreeMap<String, Number>, seed: i64, user: String,
    },
    numeric [
        "max_tokens", "temperature", "top_p", "n", "logprobs", "presence_penalty",
        "frequency_penalty", "best_of", "seed",
    ],
    extra [],
    cap [max_tokens],
);

param_target!(
    embeddings::Request, SpecProtocol::Embeddings,
    params { encoding_format: embeddings::EncodingFormat, dimensions: u32, user: String },
    numeric ["dimensions"],
    extra [],
    cap [],
);

param_target!(
    responses::Request, SpecProtocol::Responses,
    params {
        instructions: String, previous_response_id: String, tools: Vec<responses::Tool>,
        tool_choice: Value, parallel_tool_calls: bool, temperature: f64, top_p: f64,
        max_output_tokens: u64, max_tool_calls: u64, stream: bool, stream_options: Value,
        store: bool, metadata: Value, reasoning: responses::ReasoningConfig, text: Value,
        truncation: String, include: Vec<String>, user: String, service_tier: String,
        background: bool, conversation: Value, prompt_cache_key: String,
        safety_identifier: String,
    },
    numeric ["temperature", "top_p", "max_output_tokens", "max_tool_calls"],
    extra ["top_logprobs", "prompt"],
    cap [max_output_tokens],
);

param_target!(
    messages::Request, SpecProtocol::Messages,
    params {
        metadata: messages::Metadata, stop_sequences: Vec<String>, stream: bool,
        temperature: f64, top_k: u64, top_p: f64, tool_choice: messages::ToolChoice,
        tools: Vec<messages::Tool>, thinking: messages::ThinkingConfig, output_config: Value,
        service_tier: String, container: Value, mcp_servers: Value,
        context_management: Value, cache_control: messages::CacheControl,
        inference_geo: String, speed: String, diagnostics: Value,
    },
    numeric ["temperature", "top_k", "top_p"],
    extra [],
    cap [],
);

/// The keys nested in a Messages request that Anthropic documents and `messages::Request` does
/// not name (user ruling 122): text block citations, the configuration of the server tools and
/// the tool options, and the thinking display. Every adapter that speaks the Messages wire to an
/// Anthropic model takes these and no other nested key.
pub const MESSAGES_NESTED_EXTRA: &[&str] = &[
    "messages.content.citations",
    "tools.allowed_callers",
    "tools.allowed_domains",
    "tools.blocked_domains",
    "tools.citations",
    "tools.defer_loading",
    "tools.display_height_px",
    "tools.display_number",
    "tools.display_width_px",
    "tools.enable_zoom",
    "tools.input_examples",
    "tools.max_content_tokens",
    "tools.max_uses",
    "tools.strict",
    "tools.user_location",
    "thinking.display",
];

/// The static parameter facts of one protocol, for the validator.
pub(crate) struct ParamShape {
    pub(crate) known: &'static [&'static str],
    pub(crate) params: &'static [&'static str],
    pub(crate) numeric: &'static [&'static str],
    pub(crate) extra: &'static [&'static str],
    pub(crate) cap: &'static [&'static str],
    pub(crate) accepts: fn(&str, &toml::Value) -> bool,
}

impl ParamShape {
    fn of<R: ParamTarget>() -> ParamShape {
        ParamShape {
            known: R::KNOWN,
            params: R::PARAMS,
            numeric: R::NUMERIC,
            extra: R::DOCUMENTED_EXTRA,
            cap: R::CAP_FIELDS,
            accepts: R::accepts,
        }
    }

    pub(crate) fn for_protocol(protocol: SpecProtocol) -> ParamShape {
        match protocol {
            SpecProtocol::Chat => ParamShape::of::<chat::Request>(),
            SpecProtocol::Responses => ParamShape::of::<responses::Request>(),
            SpecProtocol::Messages => ParamShape::of::<messages::Request>(),
            SpecProtocol::Embeddings => ParamShape::of::<embeddings::Request>(),
            SpecProtocol::TextCompletion => ParamShape::of::<completions::Request>(),
        }
    }

    /// A name a spec may list: a field of the type or a documented `extra` parameter.
    pub(crate) fn knows(&self, name: &str) -> bool {
        self.known.contains(&name) || self.extra.contains(&name)
    }

    /// A name `apply` can drop, clamp or set.
    pub(crate) fn settable(&self, name: &str) -> bool {
        self.params.contains(&name) || self.extra.contains(&name)
    }

    /// A numeric parameter stored as an integer.
    pub(crate) fn integral(&self, name: &str) -> bool {
        !(self.accepts)(name, &toml::Value::Float(0.5))
    }

    /// A count or size the client sets as a limit: an output cap field or one of
    /// `LIMIT_PARAMS`. A spec may not clamp one, because a cap refuses, never clamps
    /// (ruling 125); a provider bound on it is an `allowed_values` refusal instead.
    pub(crate) fn is_limit(&self, name: &str) -> bool {
        self.cap.contains(&name) || LIMIT_PARAMS.contains(&name)
    }
}

/// The numeric limit parameters outside the output cap fields: how many choices, log
/// probabilities, tool calls, candidates or dimensions the client asks for.
const LIMIT_PARAMS: &[&str] = &[
    "n",
    "top_logprobs",
    "max_tool_calls",
    "best_of",
    "logprobs",
    "dimensions",
];

/// Applies the spec's matrix for `model` to `req`. The supported set is the spec's (support
/// table, rename sources and model rules) intersected with `matrix`, less the deployment's
/// `params_remove`, so neither the caller's matrix nor the deployment can widen the spec.
/// Unsupported parameters go through `ParamMatrix::check` under `policy` (`n` is never
/// dropped). The output cap and its rename sources are refused like `n` under every policy:
/// dropping one would let the upstream generate past the bounded cap (E-T11-1 ①). When a
/// rename source and its target are both present, the target is dropped.
pub fn apply<R: ParamTarget>(
    spec: &ValidatedSpec,
    model: &str,
    req: &mut R,
    d: &DeploymentParams,
    matrix: &ParamMatrix,
    policy: UnsupportedPolicy,
    flags: ModelFlags,
) -> Result<ParamReport, UnsupportedParam> {
    let own = spec.param_matrix(R::PROTOCOL, model, d, flags);
    let effective = ParamMatrix {
        supported: own
            .supported
            .intersection(&matrix.supported)
            .cloned()
            .collect(),
    };
    let present = req.present();
    let names: Vec<&str> = present.iter().map(String::as_str).collect();
    let mut dropped = effective.check(&names, policy)?;
    let aliases = spec.cap_aliases(R::PROTOCOL);
    if let Some(cap) = dropped.iter().find(|name| aliases.contains(&name.as_str())) {
        return Err(UnsupportedParam { name: cap.clone() });
    }
    dropped.iter().for_each(|name| {
        req.remove(name);
    });
    let Some(table) = spec.spec().params.table(R::PROTOCOL) else {
        return Ok(ParamReport {
            dropped,
            ..ParamReport::default()
        });
    };
    if let Some((name, _)) = table.extra.iter().find(|(name, declared)| {
        req.extra_value(name)
            .is_some_and(|value| !declared.admits(value))
    }) {
        return Err(UnsupportedParam { name: name.clone() });
    }
    if let Some(name) = disallowed_value(table, req) {
        return Err(UnsupportedParam { name });
    }
    let still: BTreeSet<String> = req.present().into_iter().collect();
    let renamed: Vec<(String, String)> = table
        .renames
        .iter()
        .filter(|(from, _)| still.contains(*from))
        .map(|(from, to)| (from.clone(), to.clone()))
        .collect();
    for (_, to) in &renamed {
        if req.remove(to) {
            dropped.push(to.clone());
        }
    }
    let n = req.number("n").unwrap_or(1.0);
    let clamped: Vec<String> = table
        .clamps
        .iter()
        .filter(|(_, clamp)| clamp.when != Some(ClampWhen::NAboveOne) || n > 1.0)
        .filter_map(|(name, clamp)| {
            let value = req.number(name)?;
            let bounded = clamp
                .max
                .map_or(value, |max| value.min(max))
                .max(clamp.min.unwrap_or(f64::NEG_INFINITY));
            (bounded != value && set_number(req, name, bounded)).then(|| name.clone())
        })
        .collect();
    let fixed: Vec<String> = table
        .fixed
        .iter()
        .filter(|(name, value)| req.set(name, value))
        .map(|(name, _)| name.clone())
        .collect();
    Ok(ParamReport {
        renamed,
        clamped,
        fixed,
        dropped,
    })
}

/// The first `allowed_values` entry whose parameter is set to a value the entry does not list.
fn disallowed_value<R: ParamTarget>(table: &ParamTable, req: &R) -> Option<String> {
    table.allowed_values.iter().find_map(|(key, allowed)| {
        let (name, member) = match key.split_once('.') {
            Some((name, member)) => (name, Some(member)),
            None => (key.as_str(), None),
        };
        let whole = req.value(name)?;
        let value = match member {
            Some(member) => whole.get(member).cloned(),
            None => Some(whole),
        };
        let listed = value.is_some_and(|value| {
            allowed
                .iter()
                .filter_map(|candidate| serde_json::to_value(candidate).ok())
                .any(|candidate| candidate == value)
        });
        (!listed).then(|| key.clone())
    })
}

/// Chat content a spec's `content` mode cannot shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContentRefused;

const CACHE_CONTROL: &str = "cache_control";

/// Shapes the content of every message by the spec's mode: `cache_control` markers are removed
/// unless the mode preserves them, and `flatten_text` turns a list of text parts into one string.
pub fn apply_content(
    req: &mut chat::Request,
    mode: Option<ContentMode>,
) -> Result<(), ContentRefused> {
    req.messages.iter_mut().try_for_each(|message| {
        if mode != Some(ContentMode::PreserveCacheControl) {
            message.extra.remove(CACHE_CONTROL);
        }
        reshape(message, mode)
    })
}

fn reshape(message: &mut chat::Message, mode: Option<ContentMode>) -> Result<(), ContentRefused> {
    let Some(raw) = message.content.value() else {
        return Ok(());
    };
    let flatten = mode == Some(ContentMode::FlattenText);
    let strip =
        mode != Some(ContentMode::PreserveCacheControl) && raw.get().contains(CACHE_CONTROL);
    if !flatten && !strip {
        return Ok(());
    }
    let mut content: Value = serde_json::from_str(raw.get()).map_err(|_| ContentRefused)?;
    if let Value::Array(parts) = &mut content {
        if strip {
            parts
                .iter_mut()
                .filter_map(Value::as_object_mut)
                .for_each(|part| {
                    part.remove(CACHE_CONTROL);
                });
        }
        if flatten {
            content = Value::String(joined_text(parts)?);
        }
    }
    let raw = serde_json::value::to_raw_value(&content).map_err(|_| ContentRefused)?;
    message.content = Nullable::Value(raw);
    Ok(())
}

fn joined_text(parts: &[Value]) -> Result<String, ContentRefused> {
    parts
        .iter()
        .map(|part| match (part.get("type"), part.get("text")) {
            (Some(Value::String(kind)), Some(Value::String(text))) if kind == "text" => {
                Ok(text.as_str())
            }
            _ => Err(ContentRefused),
        })
        .collect()
}

/// Clamped values of integer parameters stay integral: the validator only allows integral
/// bounds for them.
fn set_number<R: ParamTarget>(req: &mut R, name: &str, value: f64) -> bool {
    req.set(name, &toml::Value::Float(value)) || req.set(name, &toml::Value::Integer(value as i64))
}

/// The upstream request body: `req` serialized with `report.renamed` applied to its top-level
/// keys, in one pass.
pub fn to_upstream_json<R: Serialize>(
    req: &R,
    report: &ParamReport,
) -> Result<Vec<u8>, serde_json::Error> {
    let mut out = Vec::new();
    req.serialize(Renaming {
        inner: &mut serde_json::Serializer::new(&mut out),
        renames: &report.renamed,
    })?;
    Ok(out)
}

/// A serializer for a top-level object whose keys are renamed on the way out.
struct Renaming<'r, S> {
    inner: S,
    renames: &'r [(String, String)],
}

struct RenamingMap<'r, M> {
    inner: M,
    renames: &'r [(String, String)],
}

impl<M: SerializeMap> RenamingMap<'_, M> {
    fn key<T: Serialize + ?Sized>(&self, key: &T) -> Result<String, M::Error> {
        let name = serde_json::to_string(key)
            .and_then(|text| serde_json::from_str::<String>(&text))
            .map_err(M::Error::custom)?;
        Ok(self
            .renames
            .iter()
            .find(|(from, _)| *from == name)
            .map_or(name, |(_, to)| to.clone()))
    }
}

impl<M: SerializeMap> SerializeMap for RenamingMap<'_, M> {
    type Ok = M::Ok;
    type Error = M::Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), M::Error> {
        let name = self.key(key)?;
        self.inner.serialize_key(&name)
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), M::Error> {
        self.inner.serialize_value(value)
    }

    fn end(self) -> Result<M::Ok, M::Error> {
        self.inner.end()
    }
}

impl<M: SerializeMap> ser::SerializeStruct for RenamingMap<'_, M> {
    type Ok = M::Ok;
    type Error = M::Error;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), M::Error> {
        let name = self.key(key)?;
        self.inner.serialize_entry(&name, value)
    }

    fn end(self) -> Result<M::Ok, M::Error> {
        self.inner.end()
    }
}

fn not_an_object<E: ser::Error>() -> E {
    E::custom("a request body must serialize as an object")
}

impl<'r, S: Serializer> Serializer for Renaming<'r, S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = ser::Impossible<S::Ok, S::Error>;
    type SerializeTuple = ser::Impossible<S::Ok, S::Error>;
    type SerializeTupleStruct = ser::Impossible<S::Ok, S::Error>;
    type SerializeTupleVariant = ser::Impossible<S::Ok, S::Error>;
    type SerializeMap = RenamingMap<'r, S::SerializeMap>;
    type SerializeStruct = RenamingMap<'r, S::SerializeMap>;
    type SerializeStructVariant = ser::Impossible<S::Ok, S::Error>;

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, S::Error> {
        Ok(RenamingMap {
            inner: self.inner.serialize_map(len)?,
            renames: self.renames,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, S::Error> {
        self.serialize_map(Some(len))
    }

    fn serialize_bool(self, _: bool) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_i8(self, _: i8) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_i16(self, _: i16) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_i32(self, _: i32) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_i64(self, _: i64) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_u8(self, _: u8) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_u16(self, _: u16) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_u32(self, _: u32) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_u64(self, _: u64) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_f32(self, _: f32) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_f64(self, _: f64) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_char(self, _: char) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_str(self, _: &str) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_none(self) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, _: &T) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_unit(self) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<S::Ok, S::Error> {
        Err(not_an_object())
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, S::Error> {
        Err(not_an_object())
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, S::Error> {
        Err(not_an_object())
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, S::Error> {
        Err(not_an_object())
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, S::Error> {
        Err(not_an_object())
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, S::Error> {
        Err(not_an_object())
    }
}
