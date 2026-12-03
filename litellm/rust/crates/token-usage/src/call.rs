/// Anthropic `speed`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(rename_all = "lowercase")
)]
pub enum Speed {
    Fast,
}

/// Anthropic and Bedrock `inference_geo`, lowercased as in Python
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(from = "String"))]
pub struct InferenceGeo(Box<str>);

impl From<String> for InferenceGeo {
    fn from(geo: String) -> Self {
        Self::new(&geo)
    }
}

impl InferenceGeo {
    pub fn new(geo: &str) -> Self {
        Self(geo.to_lowercase().into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}
