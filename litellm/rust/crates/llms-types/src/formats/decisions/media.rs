use serde::Deserialize;
use serde_json::Value;

/// An image, audio clip, video or PDF, given by URL or data URL, or as a media type and base64 bytes
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum DecisionsMedia {
    Url(String),
    Base64(DecisionsBase64Media),
}

/// Embedded bytes and their `image/*`, `audio/*`, `video/*` or `application/pdf` media type
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct DecisionsBase64Media {
    pub content_type: String,
    pub base64: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum DecisionsAssetFormat {
    Png,
    Jpg,
    Jpeg,
}

/// An image keyed by the reference the state names it by
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct DecisionsAsset {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<DecisionsAssetKind>,
    pub format: DecisionsAssetFormat,
    pub data_base64: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum DecisionsAssetKind {
    Image,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct DecisionsBox {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// Reads `null` as none, as Python's `_null_means_no_clips` does
pub(crate) fn null_as_empty<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}
