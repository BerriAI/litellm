//! OpenAI embeddings (`POST /v1/embeddings`).

use std::fmt;

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, SeqAccess, Visitor},
};

use crate::Extra;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub input: Input,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<EncodingFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Request {
    /// Every field this type names (§7.4.3 rule 4).
    pub const KNOWN_FIELDS: &'static [&'static str] =
        &["model", "input", "encoding_format", "dimensions", "user"];
}

/// One string, a batch of strings, one token array or a batch of token arrays.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenArrays(Vec<Vec<u32>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    pub object: String,
    pub data: Vec<Embedding>,
    pub model: String,
    pub usage: Usage,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Embedding {
    pub object: String,
    pub index: u32,
    pub embedding: Vector,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A float array, or the base64 of little-endian `f32`s when `encoding_format` is `base64`.
///
/// Deserialized by hand: with serde_json's `arbitrary_precision`, a float inside an untagged enum
/// is buffered as a map and no longer reads back as `f64`.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Vector {
    Floats(Vec<f64>),
    Base64(String),
}

impl<'de> Deserialize<'de> for Vector {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(VectorVisitor)
    }
}

struct VectorVisitor;

impl<'de> Visitor<'de> for VectorVisitor {
    type Value = Vector;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an array of floats or a base64 string")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Vector, E> {
        Ok(Vector::Base64(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Vector, E> {
        Ok(Vector::Base64(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vector, A::Error> {
        let mut floats = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 16));
        while let Some(float) = seq.next_element::<f64>()? {
            floats.push(float);
        }
        Ok(Vector::Floats(floats))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}
