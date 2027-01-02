use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub enum CacheMode {
    #[default]
    #[serde(rename = "default_on")]
    DefaultOn,
    #[serde(rename = "default_off")]
    DefaultOff,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CacheKeyField {
    pub name: String,
    pub value: Option<String>,
    pub api_parameter: bool,
    pub internal_parameter: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct CacheKeyInput {
    pub fields: Vec<CacheKeyField>,
    pub preset: Option<String>,
    pub namespace: Option<String>,
    pub include_provider_parameters: bool,
}

#[derive(Default)]
pub struct CacheKeyContext {
    pub model_group: Option<String>,
    pub caching_groups: Vec<(Vec<String>, String)>,
    pub file_checksum: Option<String>,
    pub file_object_name: Option<String>,
    pub metadata_file_name: Option<String>,
    pub parameters_file_name: Option<String>,
}

impl CacheKeyContext {
    pub fn apply(self, input: &mut CacheKeyInput) {
        let group = self.model_group.as_ref().and_then(|model| {
            self.caching_groups
                .iter()
                .find(|(models, _)| models.contains(model))
        });
        for field in &mut input.fields {
            match field.name.as_str() {
                "model" => {
                    field.value = group
                        .map(|(_, formatted)| formatted.clone())
                        .or_else(|| self.model_group.clone())
                        .or_else(|| field.value.take())
                }
                "file" => {
                    field.value = self
                        .file_checksum
                        .clone()
                        .or_else(|| self.file_object_name.clone())
                        .or_else(|| self.metadata_file_name.clone())
                        .or_else(|| self.parameters_file_name.clone())
                }
                _ => {}
            }
        }
    }
}

pub fn get_cache_key(input: &CacheKeyInput) -> String {
    cache_key(input)
}

pub fn cache_key(input: &CacheKeyInput) -> String {
    if let Some(preset) = &input.preset {
        return preset.clone();
    }
    let mut digest = Sha256::new();
    for field in &input.fields {
        if (field.api_parameter || (input.include_provider_parameters && !field.internal_parameter))
            && let Some(value) = &field.value
        {
            digest.update(field.name.as_bytes());
            digest.update(b": ");
            digest.update(value.as_bytes());
        }
    }
    let hash = format!("{:x}", digest.finalize());
    input
        .namespace
        .as_deref()
        .filter(|namespace| !namespace.is_empty())
        .map_or(hash.clone(), |namespace| format!("{namespace}:{hash}"))
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct CacheControls {
    pub supported_call_type: bool,
    pub configured: bool,
    pub native_backend: bool,
    pub default_on: bool,
    pub caching: Option<bool>,
    pub no_cache: bool,
    pub no_store: bool,
    #[serde(default)]
    pub use_cache: bool,
}

impl CacheControls {
    pub fn reads(self) -> bool {
        self.supported_call_type
            && self.configured
            && self.caching.unwrap_or(true)
            && !self.no_cache
            && (self.default_on || self.use_cache)
    }

    pub fn writes(self) -> bool {
        self.supported_call_type
            && self.configured
            && self.caching.unwrap_or(true)
            && !self.no_store
            && (self.default_on || self.use_cache)
    }
}

pub fn should_use_cache(controls: CacheControls) -> bool {
    controls.reads() || controls.writes()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<f64>,
    pub response: Value,
}

impl CacheEntry {
    pub fn fresh(&self, now: Duration, max_age: Option<Duration>) -> bool {
        self.timestamp.is_none_or(|timestamp| {
            timestamp.is_finite()
                && max_age.is_none_or(|age| now.as_secs_f64() - timestamp <= age.as_secs_f64())
        })
    }

    /// How long before `now` the entry was first written, zero for one a host with a faster clock
    /// wrote. `None` without a usable timestamp.
    pub fn age(&self, now: Duration) -> Option<Duration> {
        let written = self.timestamp.filter(|timestamp| timestamp.is_finite())?;
        Duration::try_from_secs_f64((now.as_secs_f64() - written).max(0.0)).ok()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::written_earlier(Some(50.0), Some(Duration::from_secs(52)))]
    #[case::written_by_a_host_with_a_faster_clock(Some(110.0), Some(Duration::ZERO))]
    #[case::without_a_timestamp(None, None)]
    #[case::not_a_number(Some(f64::NAN), None)]
    #[case::infinitely_old(Some(f64::NEG_INFINITY), None)]
    #[case::older_than_a_duration_holds(Some(f64::MIN), None)]
    fn an_entry_is_as_old_as_its_first_write_says(
        #[case] timestamp: Option<f64>,
        #[case] age: Option<Duration>,
    ) {
        let entry = CacheEntry {
            timestamp,
            response: Value::Null,
        };
        assert_eq!(entry.age(Duration::from_secs(102)), age);
    }
}
