//! Types and parsing helpers shared by more than one protocol family.

use std::borrow::Cow;

use serde::{
    Deserialize, Serialize,
    de::{self, DeserializeOwned},
};
use serde_json::{Value, value::RawValue};

use crate::Extra;

/// Where a `document` (or Anthropic image/document block) gets its bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentSource {
    Base64 {
        media_type: String,
        data: String,
        #[serde(flatten)]
        extra: Extra,
    },
    Url {
        url: String,
        #[serde(flatten)]
        extra: Extra,
    },
    File {
        file_id: String,
        #[serde(flatten)]
        extra: Extra,
    },
    Text {
        media_type: String,
        data: String,
        #[serde(flatten)]
        extra: Extra,
    },
    /// Inline content: a string or an array of content blocks, kept as received.
    Content {
        content: Value,
        #[serde(flatten)]
        extra: Extra,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CitationsConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A body type whose JSON object also carries the discriminator key of its enum. The key lands in
/// `extra` when the body is built from the item's text and is dropped there, since the enum's
/// serializer writes it back.
pub(crate) trait TaggedBody: DeserializeOwned {
    fn extra_mut(&mut self) -> &mut Extra;
}

macro_rules! tagged_body {
    ($($body:ty),+ $(,)?) => {
        $(impl $crate::common::TaggedBody for $body {
            fn extra_mut(&mut self) -> &mut $crate::Extra {
                &mut self.extra
            }
        })+
    };
}
pub(crate) use tagged_body;

/// Serializes a body under its `type` discriminator.
#[derive(Serialize)]
pub(crate) struct Tagged<'a, T: Serialize> {
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    #[serde(flatten)]
    pub(crate) body: &'a T,
}

/// Serializes a body under its `kind` discriminator (A2A).
#[derive(Serialize)]
pub(crate) struct KindTagged<'a, T: Serialize> {
    pub(crate) kind: &'static str,
    #[serde(flatten)]
    pub(crate) body: &'a T,
}

#[derive(Deserialize)]
struct TypeTag<'a> {
    #[serde(borrow, rename = "type")]
    tag: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct KindTag<'a> {
    #[serde(borrow, rename = "kind")]
    tag: Option<Cow<'a, str>>,
}

/// The `type` of an object held as raw text, read without building the object.
pub(crate) fn type_tag<E: de::Error>(raw: &RawValue) -> Result<Option<Cow<'_, str>>, E> {
    serde_json::from_str::<TypeTag<'_>>(raw.get())
        .map(|peek| peek.tag)
        .map_err(E::custom)
}

/// The `kind` of an object held as raw text (A2A's discriminator).
pub(crate) fn kind_tag<E: de::Error>(raw: &RawValue) -> Result<Option<Cow<'_, str>>, E> {
    serde_json::from_str::<KindTag<'_>>(raw.get())
        .map(|peek| peek.tag)
        .map_err(E::custom)
}

pub(crate) fn parse_raw<T: DeserializeOwned, E: de::Error>(raw: &RawValue) -> Result<T, E> {
    serde_json::from_str(raw.get()).map_err(E::custom)
}

/// Builds a tagged body from its item's text and drops the discriminator `key` from `extra`.
pub(crate) fn parse_body<T: TaggedBody, E: de::Error>(raw: &RawValue, key: &str) -> Result<T, E> {
    let mut body: T = parse_raw(raw)?;
    body.extra_mut().remove(key);
    Ok(body)
}
