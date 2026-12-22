//! The OpenAI-compatible hosts Python's `JSONProviderRegistry` loads, read from the same
//! `providers.json` so a host's URL, keys and endpoints are written once.

use std::{collections::HashMap, sync::LazyLock};

use serde::Deserialize;

const PROVIDERS_JSON: &str = include_str!("../../../../../llms/openai_like/providers.json");

static PROVIDERS: LazyLock<HashMap<&'static str, SimpleProviderConfig>> = LazyLock::new(|| {
    serde_json::from_str::<HashMap<&'static str, ProviderEntry<'static>>>(PROVIDERS_JSON)
        .inspect_err(|error| tracing::error!(%error, "providers.json did not load"))
        .unwrap_or_default()
        .into_iter()
        .map(|(slug, entry)| (slug, SimpleProviderConfig::new(slug, entry)))
        .collect()
});

pub fn provider(slug: &str) -> Option<&'static SimpleProviderConfig> {
    PROVIDERS.get(slug)
}

pub(crate) fn providers() -> impl Iterator<Item = &'static SimpleProviderConfig> {
    PROVIDERS.values()
}

/// One host of the registry, with the settings a Rust route reads.
#[derive(Debug)]
pub struct SimpleProviderConfig {
    slug: &'static str,
    entry: ProviderEntry<'static>,
    secret_names: Vec<&'static str>,
}

#[derive(Debug, Deserialize)]
struct ProviderEntry<'a> {
    base_url: &'a str,
    #[serde(borrow)]
    api_key_env: OneOrMany<'a>,
    api_base_env: Option<&'a str>,
    #[serde(borrow, default)]
    supported_endpoints: Vec<&'a str>,
    #[serde(borrow, default)]
    model_supported_endpoints: HashMap<&'a str, Vec<&'a str>>,
    #[serde(borrow, default)]
    model_base_urls: HashMap<&'a str, &'a str>,
    #[serde(default)]
    constraints: Constraints,
    #[serde(borrow, default)]
    provider_info: HashMap<&'a str, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OneOrMany<'a> {
    One(&'a str),
    #[serde(borrow)]
    Many(Vec<&'a str>),
}

impl<'a> OneOrMany<'a> {
    fn as_slice(&self) -> &[&'a str] {
        match self {
            Self::One(name) => std::slice::from_ref(name),
            Self::Many(names) => names,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct Constraints {
    #[serde(default)]
    cache_control_ttl: bool,
}

impl SimpleProviderConfig {
    fn new(slug: &'static str, entry: ProviderEntry<'static>) -> Self {
        let secret_names = entry
            .api_key_env
            .as_slice()
            .iter()
            .copied()
            .chain(entry.api_base_env)
            .collect();
        Self {
            slug,
            entry,
            secret_names,
        }
    }

    pub fn slug(&self) -> &'static str {
        self.slug
    }

    pub fn secret_names(&self) -> &[&'static str] {
        &self.secret_names
    }

    pub fn api_key_envs(&self) -> &[&'static str] {
        self.entry.api_key_env.as_slice()
    }

    pub fn api_base_env(&self) -> Option<&'static str> {
        self.entry.api_base_env
    }

    pub fn supports_cache_control_ttl(&self) -> bool {
        self.entry.constraints.cache_control_ttl
    }

    /// Whether the host declares `capability` for every model it serves.
    pub fn supports(&self, capability: &str) -> bool {
        self.entry
            .provider_info
            .get(capability)
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    }

    pub fn default_base_url(&self, model: &str) -> &'static str {
        self.entry
            .model_base_urls
            .get(self.own_model(model))
            .copied()
            .unwrap_or(self.entry.base_url)
    }

    pub fn serves_endpoint(&self, model: &str, endpoint: &str) -> bool {
        self.entry.supported_endpoints.contains(&endpoint)
            || self
                .entry
                .model_supported_endpoints
                .get(self.own_model(model))
                .is_some_and(|endpoints| endpoints.contains(&endpoint))
    }

    pub fn serves_endpoint_for_some_model(&self, endpoint: &str) -> bool {
        self.entry
            .model_supported_endpoints
            .values()
            .chain([&self.entry.supported_endpoints])
            .any(|endpoints| endpoints.contains(&endpoint))
    }

    fn own_model<'m>(&self, model: &'m str) -> &'m str {
        model
            .strip_prefix(self.slug)
            .and_then(|model| model.strip_prefix('/'))
            .unwrap_or(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn config(entry: &'static str) -> SimpleProviderConfig {
        SimpleProviderConfig::new("host", serde_json::from_str(entry).unwrap())
    }

    #[rstest]
    fn every_entry_of_the_file_loads() {
        let written: HashMap<&str, serde_json::Value> =
            serde_json::from_str(PROVIDERS_JSON).unwrap();
        assert_eq!(PROVIDERS.len(), written.len());
        assert!(!written.is_empty());
    }

    #[rstest]
    #[case::one_key(
        r#"{"base_url": "https://h.test/v1", "api_key_env": "HOST_KEY", "api_base_env": "HOST_BASE"}"#,
        &["HOST_KEY"],
        &["HOST_KEY", "HOST_BASE"]
    )]
    #[case::keys_in_order(
        r#"{"base_url": "https://h.test/v1", "api_key_env": ["HOST_KEY", "OLD_KEY"]}"#,
        &["HOST_KEY", "OLD_KEY"],
        &["HOST_KEY", "OLD_KEY"]
    )]
    fn secrets_are_the_keys_and_the_base(
        #[case] entry: &'static str,
        #[case] keys: &[&str],
        #[case] secrets: &[&str],
    ) {
        let config = config(entry);
        assert_eq!(config.api_key_envs(), keys);
        assert_eq!(config.secret_names(), secrets);
    }

    #[rstest]
    #[case::own_model("special", true, "https://special.test")]
    #[case::prefixed_model("host/special", true, "https://special.test")]
    #[case::other_model("plain", false, "https://h.test/v1")]
    fn a_models_own_endpoints_and_base_url_are_read_with_or_without_the_provider_prefix(
        #[case] model: &str,
        #[case] serves: bool,
        #[case] base_url: &str,
    ) {
        let config = config(
            r#"{"base_url": "https://h.test/v1", "api_key_env": "K", "supported_endpoints": ["/v1/chat/completions"],
                "model_supported_endpoints": {"special": ["/v1/messages"]}, "model_base_urls": {"special": "https://special.test"}}"#,
        );
        assert_eq!(config.serves_endpoint(model, "/v1/messages"), serves);
        assert_eq!(config.default_base_url(model), base_url);
        assert!(config.serves_endpoint_for_some_model("/v1/messages"));
        assert!(!config.serves_endpoint_for_some_model("/v1/responses"));
    }
}
