//! The environment as a layer under config.yaml. A key the config leaves unset and a variable
//! backs is read from that variable here, once, so nothing past this crate asks which of the two
//! set it.
//!
//! One rule for every such key: the config's own value first, then `LITELLM_<KEY>`, then the
//! default. `general_settings.proxy_config_reload_interval_seconds` follows it with
//! `PROXY_CONFIG_RELOAD_INTERVAL_SECONDS`, the name the proxy reads. A flag is read by the one
//! flag rule, `lax_bool`, whichever of the two wrote it, and leaves this crate as a `bool`. Four
//! keys are read as the proxy reads them instead. `enable_anthropic_prompt_caching` is on for a
//! config value that is `true` itself or, under a config that leaves it unset, a variable that is
//! `true` in any case. `reasoning_auto_summary` is on when the config's
//! value is truthy or its variable is `true` in any case, even under a config that sets it to
//! `false`. `request_timeout` is read from `REQUEST_TIMEOUT`, the name the proxy reads it by, as
//! `float()` reads its text, and only from the process's own environment, since the proxy reads it
//! once when `litellm` is imported, before the config's `environment_variables` are exported, so a
//! timeout the config exports times nothing out there. A `file://` `model_cost_map_url` is read
//! only from the process's own environment too, so a saved setting never points the Rust app at a
//! host file, and a URL of any other scheme follows the one rule.
//!
//! The proxy differs in two places, and neither is kept. It reads some of the `LITELLM_<KEY>`
//! variables only when it starts too, where the variable here is read from whatever `environment`
//! is given. It reads each flag variable by a rule of its own, one of which takes any word as on,
//! where a word that is no flag leaves the key unset here.

use std::collections::BTreeMap;

use litellm_env::Lookup;
use litellm_python_compat::{
    flags::{lax_bool, lower_is_true},
    number::float,
};
use litellm_secret_value::SecretValue;
use url::Url;

use crate::{Config, GeneralSettings, IsTrueFlag, LiteLlmSettings, Spelled};

const PROMPT_CACHING: &str = "litellm_settings.enable_anthropic_prompt_caching";
const PROMPT_CACHING_VARIABLE: &str = "LITELLM_ENABLE_ANTHROPIC_PROMPT_CACHING";
const REASONING_AUTO_SUMMARY: &str = "litellm_settings.reasoning_auto_summary";
const REASONING_AUTO_SUMMARY_VARIABLE: &str = "LITELLM_REASONING_AUTO_SUMMARY";
const MODEL_COST_MAP_URL: &str = "litellm_settings.model_cost_map_url";
const MODEL_COST_MAP_URL_VARIABLE: &str = "LITELLM_MODEL_COST_MAP_URL";

/// What the environment did to each config key the config left unset, with the variable it read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Origins(BTreeMap<&'static str, Origin>);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Origin {
    Set(String),
    Unread(String),
}

impl Origins {
    /// The variable that set the config key `key`, as `litellm_settings.drop_params` names one,
    /// when the environment set it.
    pub fn variable(&self, key: &str) -> Option<&str> {
        match self.0.get(key)? {
            Origin::Set(variable) => Some(variable),
            Origin::Unread(_) => None,
        }
    }

    /// The variable of the config key `key` when it holds text the key is not read from, which
    /// leaves the key unset.
    pub fn unread(&self, key: &str) -> Option<&str> {
        match self.0.get(key)? {
            Origin::Unread(variable) => Some(variable),
            Origin::Set(_) => None,
        }
    }
}

/// What a key holds when its variable sets it, `None` for text the key is not read from.
trait Written: Sized {
    fn from_env_text(text: String) -> Option<Self>;
}

impl Written for bool {
    fn from_env_text(text: String) -> Option<Self> {
        lax_bool(&text.as_str().into())
    }
}

impl Written for IsTrueFlag {
    fn from_env_text(text: String) -> Option<Self> {
        bool::from_env_text(text).map(Self::Bool)
    }
}

impl Written for i64 {
    fn from_env_text(text: String) -> Option<Self> {
        text.trim().parse().ok()
    }
}

impl Written for String {
    fn from_env_text(text: String) -> Option<Self> {
        Some(text)
    }
}

impl Written for SecretValue {
    fn from_env_text(text: String) -> Option<Self> {
        Some(Self::new(text))
    }
}

impl Written for Spelled<f64> {
    fn from_env_text(text: String) -> Option<Self> {
        float(&text).map(Self::Value)
    }
}

/// The config's `own` value of `key` when it set one, else what `variable` holds, with what the
/// variable did to the key. A blank variable is unset.
fn fill_from_env<T: Written>(
    own: Option<T>,
    environment: &dyn Lookup,
    key: &'static str,
    variable: String,
) -> (Option<T>, Option<(&'static str, Origin)>) {
    if own.is_some() {
        return (own, None);
    }
    let Some(text) = environment
        .get(&variable)
        .filter(|text| !text.trim().is_empty())
    else {
        return (None, None);
    };
    match T::from_env_text(text) {
        Some(value) => (Some(value), Some((key, Origin::Set(variable)))),
        None => (None, Some((key, Origin::Unread(variable)))),
    }
}

/// The config's `own` value when it set one, else whether the variable is `true` in any case, with
/// the variable when it set the key.
fn prompt_caching(
    own: Option<bool>,
    environment: &dyn Lookup,
) -> (Option<bool>, Option<(&'static str, Origin)>) {
    let written = environment
        .get(PROMPT_CACHING_VARIABLE)
        .filter(|text| own.is_none() && !text.trim().is_empty());
    let origin = Origin::Set(PROMPT_CACHING_VARIABLE.to_owned());
    match written {
        Some(text) => (Some(lower_is_true(&text)), Some((PROMPT_CACHING, origin))),
        None => (own, None),
    }
}

fn names_a_local_file(text: &str) -> bool {
    Url::parse(text).is_ok_and(|url| url.scheme() == "file")
}

/// `is_reasoning_auto_summary_enabled`: on when the config's `own` value is, else when the
/// variable is `true` in any case, with the variable when it turned the key on.
fn reasoning_auto_summary(
    own: bool,
    environment: &dyn Lookup,
) -> (bool, Option<(&'static str, Origin)>) {
    if own {
        return (true, None);
    }
    let on = environment
        .get(REASONING_AUTO_SUMMARY_VARIABLE)
        .is_some_and(|text| lower_is_true(&text));
    let origin = Origin::Set(REASONING_AUTO_SUMMARY_VARIABLE.to_owned());
    (on, on.then_some((REASONING_AUTO_SUMMARY, origin)))
}

/// `$settings` with each of the fields it leaves unset read from `LITELLM_<FIELD>`, and what the
/// variable did to each key it was read for.
macro_rules! layered {
    ($section:ident, $settings:expr, $environment:expr, $key:literal, [$($field:ident),+ $(,)?]) => {{
        let settings = $settings;
        $(
            let $field = fill_from_env(
                settings.$field,
                $environment,
                concat!($key, ".", stringify!($field)),
                concat!("LITELLM_", stringify!($field)).to_uppercase(),
            );
        )+
        let origins = [$($field.1),+];
        ($section { $($field: $field.0,)+ ..settings }, origins)
    }};
}

impl Config {
    /// This config with `environment` under it.
    pub fn with_environment(self, environment: &dyn Lookup) -> Self {
        let (litellm_settings, origins) = layered!(
            LiteLlmSettings,
            self.litellm_settings,
            environment,
            "litellm_settings",
            [
                drop_params,
                modify_params,
                use_chat_completions_url_for_anthropic_messages,
                route_all_chat_openai_to_responses,
                gemini_live_defer_setup,
                anthropic_prompt_caching_ttl,
                blog_posts_url,
                anthropic_beta_headers_url,
                autorouter_presets_url,
            ]
        );
        let (enable_anthropic_prompt_caching, cached) = prompt_caching(
            litellm_settings.enable_anthropic_prompt_caching,
            environment,
        );
        let (reasoning_auto_summary, summarized) =
            reasoning_auto_summary(litellm_settings.reasoning_auto_summary, environment);
        let (proxy_config_reload_interval_seconds, interval_origin) = fill_from_env(
            self.general_settings.proxy_config_reload_interval_seconds,
            environment,
            "general_settings.proxy_config_reload_interval_seconds",
            "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS".to_owned(),
        );
        let (model_cost_map_url, priced) = fill_from_env(
            litellm_settings.model_cost_map_url,
            &|name: &str| {
                environment
                    .get(name)
                    .filter(|text| !names_a_local_file(text))
            },
            MODEL_COST_MAP_URL,
            MODEL_COST_MAP_URL_VARIABLE.to_owned(),
        );
        Self {
            litellm_settings: LiteLlmSettings {
                enable_anthropic_prompt_caching,
                reasoning_auto_summary,
                model_cost_map_url,
                ..litellm_settings
            },
            general_settings: GeneralSettings {
                proxy_config_reload_interval_seconds,
                ..self.general_settings
            },
            origins: Origins(
                self.origins
                    .0
                    .into_iter()
                    .chain(origins.into_iter().flatten())
                    .chain(cached)
                    .chain(summarized)
                    .chain(interval_origin)
                    .chain(priced)
                    .collect(),
            ),
            ..self
        }
    }

    /// This config with the process's own environment, `process`, under the keys the proxy reads
    /// only from it.
    pub fn with_process_environment(self, process: &dyn Lookup) -> Self {
        let (request_timeout, timed) = fill_from_env(
            self.litellm_settings.request_timeout,
            process,
            "litellm_settings.request_timeout",
            "REQUEST_TIMEOUT".to_owned(),
        );
        let (model_cost_map_url, priced) = fill_from_env(
            self.litellm_settings.model_cost_map_url,
            process,
            MODEL_COST_MAP_URL,
            MODEL_COST_MAP_URL_VARIABLE.to_owned(),
        );
        Self {
            litellm_settings: LiteLlmSettings {
                request_timeout,
                model_cost_map_url,
                ..self.litellm_settings
            },
            origins: Origins(
                self.origins
                    .0
                    .into_iter()
                    .chain(timed)
                    .chain(priced)
                    .collect(),
            ),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const KEY: &str = "litellm_settings.drop_params";

    fn layered(yaml: &str, written: Option<&str>) -> Config {
        let lookup = |name: &str| {
            (name == "LITELLM_DROP_PARAMS")
                .then_some(written)
                .flatten()
                .map(str::to_owned)
        };
        Config::from_yaml(yaml).unwrap().with_environment(&lookup)
    }

    #[rstest]
    #[case::the_variable_when_the_config_leaves_the_key_unset(
        "model_list: []\n",
        Some("true"),
        Some(true),
        Some("LITELLM_DROP_PARAMS")
    )]
    #[case::the_config_when_both_set_it(
        "litellm_settings:\n  drop_params: false\n",
        Some("true"),
        Some(false),
        None
    )]
    #[case::neither("model_list: []\n", None, None, None)]
    #[case::a_blank_variable("model_list: []\n", Some("  "), None, None)]
    fn a_key_is_read_from_the_config_first_and_its_variable_second(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
        #[case] value: Option<bool>,
        #[case] variable: Option<&str>,
    ) {
        let config = layered(yaml, written);

        assert_eq!(
            (
                config.litellm_settings.drop_params,
                config.origins.variable(KEY)
            ),
            (value, variable)
        );
    }

    #[rstest]
    fn a_variable_is_named_after_its_key() {
        let lookup = |name: &str| {
            (name == "LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES")
                .then(|| "true".to_owned())
        };

        let config = Config::default().with_environment(&lookup);

        assert_eq!(
            config
                .litellm_settings
                .use_chat_completions_url_for_anthropic_messages,
            Some(true)
        );
    }

    #[rstest]
    #[case::off("false", Some(false), Some("LITELLM_DROP_PARAMS"), None)]
    #[case::another_word_for_on("yes", Some(true), Some("LITELLM_DROP_PARAMS"), None)]
    #[case::a_word_that_is_no_flag("banana", None, None, Some("LITELLM_DROP_PARAMS"))]
    fn a_flag_variable_is_read_by_the_one_flag_rule(
        #[case] written: &str,
        #[case] value: Option<bool>,
        #[case] variable: Option<&str>,
        #[case] unread: Option<&str>,
    ) {
        let config = layered("model_list: []\n", Some(written));

        assert_eq!(
            (
                config.litellm_settings.drop_params,
                config.origins.variable(KEY),
                config.origins.unread(KEY)
            ),
            (value, variable, unread)
        );
    }

    fn read_with(yaml: &str, variable: &str, written: Option<&str>) -> Config {
        let lookup = |name: &str| {
            (name == variable)
                .then_some(written)
                .flatten()
                .map(str::to_owned)
        };
        Config::from_yaml(yaml)
            .unwrap()
            .with_environment(&lookup)
            .with_process_environment(&lookup)
    }

    #[rstest]
    #[case::unset("model_list: []\n", None, false)]
    #[case::the_config("litellm_settings:\n  reasoning_auto_summary: true\n", None, true)]
    #[case::config_text_that_is_truthy(
        "litellm_settings:\n  reasoning_auto_summary: \"false\"\n",
        None,
        true
    )]
    #[case::the_variable_under_a_config_set_to_false(
        "litellm_settings:\n  reasoning_auto_summary: false\n",
        Some("TRUE"),
        true
    )]
    #[case::a_variable_word_other_than_true("model_list: []\n", Some("yes"), false)]
    #[case::a_padded_variable("model_list: []\n", Some(" true"), false)]
    fn reasoning_auto_summary_is_on_when_the_config_is_truthy_or_its_variable_is_true(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
        #[case] expected: bool,
    ) {
        let config = read_with(yaml, "LITELLM_REASONING_AUTO_SUMMARY", written);

        assert_eq!(config.litellm_settings.reasoning_auto_summary, expected);
    }

    #[rstest]
    #[case::neither("model_list: []\n", None, None)]
    #[case::the_config(
        "litellm_settings:\n  enable_anthropic_prompt_caching: true\n",
        None,
        Some(true)
    )]
    #[case::config_text(
        "litellm_settings:\n  enable_anthropic_prompt_caching: \"true\"\n",
        Some("true"),
        Some(false)
    )]
    #[case::the_variable("model_list: []\n", Some("True"), Some(true))]
    #[case::a_variable_word_other_than_true("model_list: []\n", Some("1"), Some(false))]
    #[case::the_config_when_both_set_it(
        "litellm_settings:\n  enable_anthropic_prompt_caching: false\n",
        Some("true"),
        Some(false)
    )]
    #[case::a_null_in_the_config(
        "litellm_settings:\n  enable_anthropic_prompt_caching: null\n",
        Some("true"),
        Some(false)
    )]
    fn prompt_caching_is_on_only_for_true(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
        #[case] expected: Option<bool>,
    ) {
        let config = read_with(yaml, "LITELLM_ENABLE_ANTHROPIC_PROMPT_CACHING", written);

        assert_eq!(
            config.litellm_settings.enable_anthropic_prompt_caching,
            expected
        );
    }

    #[rstest]
    #[case::the_variable_when_the_config_leaves_it_unset(
        "model_list: []\n",
        Some(" 2.5 "),
        Some(2.5),
        Some("REQUEST_TIMEOUT")
    )]
    #[case::the_config_when_both_set_it(
        "litellm_settings:\n  request_timeout: 30\n",
        Some("5"),
        Some(30.0),
        None
    )]
    #[case::text_float_refuses("model_list: []\n", Some("soon"), None, None)]
    fn a_request_timeout_is_read_from_the_config_first_and_request_timeout_second(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
        #[case] seconds: Option<f64>,
        #[case] variable: Option<&str>,
    ) {
        let config = read_with(yaml, "REQUEST_TIMEOUT", written);

        assert_eq!(
            (
                config.litellm_settings.request_timeout,
                config.origins.variable("litellm_settings.request_timeout")
            ),
            (seconds.map(Spelled::Value), variable)
        );
    }

    const COST_MAP_URL_VARIABLE: &str = "LITELLM_MODEL_COST_MAP_URL";

    fn holding_cost_map_url(written: Option<&str>) -> impl Fn(&str) -> Option<String> + '_ {
        move |name: &str| {
            (name == COST_MAP_URL_VARIABLE)
                .then_some(written)
                .flatten()
                .map(str::to_owned)
        }
    }

    #[rstest]
    #[case::an_exported_file_leaves_it_unset(
        "model_list: []\n",
        Some("file:///exported.json"),
        None,
        None,
        None
    )]
    #[case::an_exported_https_url_sets_it(
        "model_list: []\n",
        Some("https://prices.example.com/exported.json"),
        None,
        Some("https://prices.example.com/exported.json"),
        Some(COST_MAP_URL_VARIABLE)
    )]
    #[case::the_process_environment_sets_a_file(
        "model_list: []\n",
        None,
        Some("file:///process.json"),
        Some("file:///process.json"),
        Some(COST_MAP_URL_VARIABLE)
    )]
    #[case::the_process_environment_wins_over_an_exported_file(
        "model_list: []\n",
        Some("file:///exported.json"),
        Some("https://prices.example.com/process.json"),
        Some("https://prices.example.com/process.json"),
        Some(COST_MAP_URL_VARIABLE)
    )]
    #[case::the_config_wins_over_both(
        "litellm_settings:\n  model_cost_map_url: file:///config.json\n",
        Some("https://prices.example.com/exported.json"),
        Some("file:///process.json"),
        Some("file:///config.json"),
        None
    )]
    fn a_file_cost_map_url_is_read_only_from_the_process_environment(
        #[case] yaml: &str,
        #[case] exported: Option<&str>,
        #[case] process: Option<&str>,
        #[case] url: Option<&str>,
        #[case] variable: Option<&str>,
    ) {
        let config = Config::from_yaml(yaml)
            .unwrap()
            .with_environment(&holding_cost_map_url(exported))
            .with_process_environment(&holding_cost_map_url(process));

        assert_eq!(
            (
                config
                    .litellm_settings
                    .model_cost_map_url
                    .as_ref()
                    .map(SecretValue::expose),
                config
                    .origins
                    .variable("litellm_settings.model_cost_map_url")
            ),
            (url, variable)
        );
    }

    #[rstest]
    #[case::the_config_when_both_set_it(
        "general_settings:\n  proxy_config_reload_interval_seconds: 5\n",
        Some("7"),
        Some(5),
        None
    )]
    #[case::the_variable_when_the_config_leaves_it_unset(
        "model_list: []\n",
        Some(" 7 "),
        Some(7),
        Some("PROXY_CONFIG_RELOAD_INTERVAL_SECONDS")
    )]
    #[case::a_variable_that_is_no_integer("model_list: []\n", Some("soon"), None, None)]
    #[case::neither("model_list: []\n", None, None, None)]
    fn the_reload_interval_is_read_from_the_config_first_and_its_variable_second(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
        #[case] value: Option<i64>,
        #[case] variable: Option<&str>,
    ) {
        let lookup = |name: &str| {
            (name == "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS")
                .then_some(written)
                .flatten()
                .map(str::to_owned)
        };

        let config = Config::from_yaml(yaml).unwrap().with_environment(&lookup);

        assert_eq!(
            (
                config.general_settings.proxy_config_reload_interval_seconds,
                config
                    .origins
                    .variable("general_settings.proxy_config_reload_interval_seconds")
            ),
            (value, variable)
        );
    }

    #[rstest]
    fn a_text_key_holds_its_variables_text() {
        let lookup =
            |name: &str| (name == "LITELLM_ANTHROPIC_PROMPT_CACHING_TTL").then(|| "1h".to_owned());

        let config = Config::default().with_environment(&lookup);

        assert_eq!(
            (
                config
                    .litellm_settings
                    .anthropic_prompt_caching_ttl
                    .as_deref(),
                config
                    .origins
                    .variable("litellm_settings.anthropic_prompt_caching_ttl")
            ),
            (Some("1h"), Some("LITELLM_ANTHROPIC_PROMPT_CACHING_TTL"))
        );
    }

    #[rstest]
    fn a_second_environment_keeps_what_the_first_one_set() {
        let first = |name: &str| (name == "LITELLM_DROP_PARAMS").then(|| "true".to_owned());
        let second = |name: &str| (name == "LITELLM_MODIFY_PARAMS").then(|| "true".to_owned());

        let config = Config::default()
            .with_environment(&first)
            .with_environment(&second);

        assert_eq!(
            (
                config.origins.variable(KEY),
                config.origins.variable("litellm_settings.modify_params")
            ),
            (Some("LITELLM_DROP_PARAMS"), Some("LITELLM_MODIFY_PARAMS"))
        );
    }

    #[rstest]
    #[case::the_config(
        "litellm_settings:\n  model_cost_map_url: https://user:credential-value@a.example/map.json\n",
        None
    )]
    #[case::its_variable(
        "model_list: []\n",
        Some("https://user:credential-value@a.example/map.json")
    )]
    fn a_url_key_is_hidden_whichever_of_the_two_set_it(
        #[case] yaml: &str,
        #[case] written: Option<&str>,
    ) {
        let lookup = |name: &str| {
            (name == "LITELLM_MODEL_COST_MAP_URL")
                .then_some(written)
                .flatten()
                .map(str::to_owned)
        };

        let config = Config::from_yaml(yaml)
            .unwrap()
            .with_process_environment(&lookup);
        let debug = format!("{:?}", config.litellm_settings);

        assert!(!debug.contains("credential-value"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }
}
