//! The gateway's router: `model_list` built through router-core's deployment build, and
//! `router_settings` read by the core. The config load resolved every `os.environ/` reference.

use std::time::Duration;

use crate::host::RustBootHost;
use litellm_config::{Config, Environment, LiteLlmSettings, Model, RouterSettings, Spelled};
use litellm_inference_messages::MessagesSettings;
use litellm_python_compat::{lenient::Lenient, number::float};
use litellm_router_core::{
    BuildPath, ConfigError, Router, RouterConfig, RouterDynamicConfig, build::Install,
    registry::deployment_id,
};
use serde_json::{Map, Value};

use crate::Error;

fn to_json_object(value: &impl serde::Serialize) -> Map<String, Value> {
    match serde_json::to_value(value) {
        Ok(Value::Object(fields)) => fields,
        _ => Map::new(),
    }
}

/// The model's `model_info`. One that declares no id and names a credential is given the id Python
/// hashes from the params as written, since the router would hash the credential's values too, and
/// the two name the deployment in the same logs, cooldowns and limits.
fn model_info(model: &Model) -> Map<String, Value> {
    let mut info = to_json_object(&*model.model_info);
    if let (None, Some(params)) = (info.get("id"), &model.params_before_credential) {
        let id = deployment_id(&model.model_name, &to_json_object(params));
        info.insert("id".to_owned(), Value::String(id));
    }
    info
}

fn entries(config: &Config) -> Vec<Map<String, Value>> {
    config
        .model_list
        .iter()
        .map(|model| {
            let params = to_json_object(&model.written_params);
            to_json_object(&*model.additional_fields)
                .into_iter()
                .chain([
                    (
                        "model_name".to_owned(),
                        Value::from(model.model_name.as_str()),
                    ),
                    ("litellm_params".to_owned(), Value::Object(params)),
                    ("model_info".to_owned(), Value::Object(model_info(model))),
                ])
                .collect()
        })
        .collect()
}

/// `litellm_settings.request_timeout` as Python's `float()` reads it, when the Rust call keeps
/// it as a timeout: zero and a value no `Duration` holds are none.
pub(crate) fn request_timeout(settings: &LiteLlmSettings) -> Option<f64> {
    let seconds = match settings.request_timeout.as_ref()? {
        Spelled::Value(seconds) => *seconds,
        Spelled::Text(text) => float(text)?,
    };
    Duration::try_from_secs_f64(seconds)
        .is_ok_and(|timeout| !timeout.is_zero())
        .then_some(seconds)
}

/// Python's `ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS` and
/// `ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS` defaults.
const DETACHED_DRAIN_TIMEOUT_SECONDS: f64 = 600.0;
const MAX_DETACHED_DRAINS: u64 = 100;

/// What `litellm_settings` and the environment set for a messages call to any deployment. A
/// stream whose client left is still read to its end, for as long and in as many calls at once
/// as Python's async relay reads a Bedrock invoke stream. The route drains only a stream it
/// decodes itself.
pub(crate) fn configured(
    settings: &LiteLlmSettings,
    environment: &Environment,
) -> MessagesSettings {
    let stream_cost = settings.include_cost_in_streaming_usage == Some(true);
    MessagesSettings {
        global_drop_params: settings.drop_params == Some(true),
        whole_sse_frames: stream_cost,
        inject_stream_cost: stream_cost,
        reasoning_auto_summary: settings.reasoning_auto_summary,
        request_timeout: request_timeout(settings),
        detached_drain_timeout: Some(
            environment
                .anthropic_messages_detached_stream_drain_timeout_seconds
                .unwrap_or(DETACHED_DRAIN_TIMEOUT_SECONDS),
        ),
        detached_drain_limit: Some(
            usize::try_from(
                environment
                    .anthropic_messages_max_detached_stream_drains
                    .unwrap_or(MAX_DETACHED_DRAINS),
            )
            .unwrap_or(usize::MAX),
        ),
        ..MessagesSettings::default()
    }
}

/// `router_settings` as Python's router resolves it: a count or a fallback list it leaves out, or
/// a list it leaves empty, is the one `litellm_settings` names. An `allowed_fails` from there is
/// still the process default, which cools a deployment down by its failure ratio and not by the
/// count.
fn router_config(config: &Config) -> Result<(RouterConfig, RouterDynamicConfig), ConfigError> {
    let process = &config.litellm_settings;
    let router = &config.router_settings;
    let written = |list: &Option<Vec<Value>>, default: &Option<Lenient<Vec<Value>>>| {
        list.clone()
            .filter(|list| !list.is_empty())
            .or_else(|| default.as_ref()?.valid().cloned())
    };
    let count = |set: Option<u32>, default: &Option<Lenient<u32>>| {
        set.or_else(|| default.as_ref()?.valid().copied())
    };
    let (settings, dynamic) = RouterConfig::from_settings(&RouterSettings {
        num_retries: count(router.num_retries, &process.num_retries),
        max_fallbacks: count(router.max_fallbacks, &process.max_fallbacks),
        allowed_fails: count(router.allowed_fails, &process.allowed_fails),
        fallbacks: written(&router.fallbacks, &process.fallbacks),
        context_window_fallbacks: written(
            &router.context_window_fallbacks,
            &process.context_window_fallbacks,
        ),
        content_policy_fallbacks: written(
            &router.content_policy_fallbacks,
            &process.content_policy_fallbacks,
        ),
        default_fallbacks: router
            .default_fallbacks
            .clone()
            .filter(|groups| !groups.is_empty())
            .or_else(|| process.default_fallbacks.as_ref()?.valid().cloned()),
        ..router.clone()
    })?;
    let dynamic = RouterDynamicConfig {
        allowed_fails_is_default: router.allowed_fails.is_none(),
        ..dynamic
    };
    Ok((settings, dynamic))
}

/// The router `config` describes.
pub(crate) async fn router(config: &Config) -> Result<Router, Error> {
    let (settings, dynamic) = router_config(config)?;
    let router = Router::new(settings, dynamic)?;
    router
        .build(
            &RustBootHost,
            BuildPath::Create,
            entries(config),
            true,
            Install::Replace,
        )
        .await?;
    Ok(router)
}

/// The router `config` describes with no host behind its build, for a test that asks it only what
/// its settings and model groups say.
#[cfg(test)]
pub(crate) fn router_without_host(config: &Config) -> Router {
    let (settings, dynamic) = router_config(config).unwrap();
    let model_list = entries(config)
        .into_iter()
        .map(|entry| serde_json::from_value(Value::Object(entry)).unwrap())
        .collect();
    let settings = RouterConfig {
        model_list,
        ..settings
    };
    Router::new(settings, dynamic).unwrap()
}

#[cfg(test)]
mod tests {
    use litellm_config::{Config, Environment, db::models};
    use rstest::rstest;

    /// The unnamed ids are `litellm.router_api.deployment_id` of the params as written.
    #[rstest]
    #[case::hashed_as_written(
        "{}",
        "fdc7a82acf500bbdbddd9932e147ea4b65c782de0d30d31fb9dab244cbb0fd7a"
    )]
    #[case::declared("{id: own}", "own")]
    fn a_model_that_names_a_credential_has_the_id_python_gives_it(
        #[case] model_info: &str,
        #[case] id: &str,
    ) {
        let document = serde_yaml_ng::from_str(&format!(
            "credential_list:\n  - credential_name: shared\n    credential_values: {{api_key: dummy, api_base: 'http://127.0.0.1:9911'}}\n\
             model_list:\n  - model_name: credentialed\n    litellm_params: {{model: anthropic/claude-haiku-5-5, litellm_credential_name: shared}}\n    model_info: {model_info}\n"
        ))
        .unwrap();
        let config = models::merge(document, [], [])
            .unwrap()
            .into_config()
            .unwrap();
        let router = super::router_without_host(&config);
        let deployments = router.registry().deployments(&Default::default());

        assert_eq!(deployments[0].id, id);
        assert!(deployments[0].params.api_key.is_some());
    }

    #[rstest]
    #[case::unset("model_list: []\n", None)]
    #[case::seconds("litellm_settings:\n  request_timeout: 30\n", Some(30.0))]
    #[case::text_float_reads("litellm_settings:\n  request_timeout: \" 2.5 \"\n", Some(2.5))]
    #[case::text_float_refuses("litellm_settings:\n  request_timeout: soon\n", None)]
    #[case::zero("litellm_settings:\n  request_timeout: 0\n", None)]
    #[case::negative("litellm_settings:\n  request_timeout: -1\n", None)]
    fn a_request_timeout_is_read_as_float_reads_it(
        #[case] yaml: &str,
        #[case] expected: Option<f64>,
    ) {
        let config = Config::from_yaml(yaml).unwrap();

        assert_eq!(super::request_timeout(&config.litellm_settings), expected);
    }

    /// The retries, the fallback hops, the allowed fails and whether those are the default.
    #[rstest]
    #[case::neither("{}", "{}", (Some(2), 5, Some(3), true))]
    #[case::process_wide(
        "{}",
        "{num_retries: 4, max_fallbacks: 1, allowed_fails: 7}",
        (Some(4), 1, Some(7), true)
    )]
    #[case::the_routers_own_win(
        "{num_retries: 0, max_fallbacks: 2, allowed_fails: 1}",
        "{num_retries: 4, max_fallbacks: 1, allowed_fails: 7}",
        (Some(0), 2, Some(1), false)
    )]
    fn a_count_the_router_settings_leave_out_is_the_process_wide_one(
        #[case] router: &str,
        #[case] process: &str,
        #[case] expected: (Option<u32>, u32, Option<u32>, bool),
    ) {
        let config = Config::from_yaml(&format!(
            "router_settings: {router}\nlitellm_settings: {process}\n"
        ))
        .unwrap();
        let (_, dynamic) = super::router_config(&config).unwrap();

        assert_eq!(
            (
                dynamic.num_retries,
                dynamic.max_fallbacks,
                dynamic.allowed_fails,
                dynamic.allowed_fails_is_default,
            ),
            expected
        );
    }

    /// The groups a request for `claude` may be served by.
    #[rstest]
    #[case::neither("{}", "{}", &["claude"])]
    #[case::process_wide("{}", "{fallbacks: [{claude: [b]}]}", &["claude", "b"])]
    #[case::an_empty_list_is_none("{fallbacks: []}", "{fallbacks: [{claude: [b]}]}", &["claude", "b"])]
    #[case::the_routers_own_win(
        "{fallbacks: [{claude: [c]}]}",
        "{fallbacks: [{claude: [b]}]}",
        &["claude", "c"]
    )]
    #[case::default_fallbacks("{}", "{default_fallbacks: [b]}", &["claude", "b"])]
    #[case::context_window_fallbacks(
        "{}",
        "{context_window_fallbacks: [{claude: [c]}]}",
        &["claude", "c"]
    )]
    #[case::content_policy_fallbacks(
        "{}",
        "{content_policy_fallbacks: [{claude: [c]}]}",
        &["claude", "c"]
    )]
    fn a_fallback_list_the_router_settings_leave_out_is_the_process_wide_one(
        #[case] router: &str,
        #[case] process: &str,
        #[case] expected: &[&str],
    ) {
        let models: String = ["claude", "b", "c"]
            .iter()
            .map(|group| {
                format!("  - model_name: {group}\n    litellm_params: {{model: anthropic/claude-haiku-5-5}}\n")
            })
            .collect();
        let config = Config::from_yaml(&format!(
            "model_list:\n{models}router_settings: {router}\nlitellm_settings: {process}\n"
        ))
        .unwrap();
        let reached: Vec<String> = super::router_without_host(&config)
            .reach("claude")
            .unwrap()
            .into_iter()
            .map(|reached| reached.group)
            .collect();

        assert_eq!(reached, expected);
    }

    #[rstest]
    #[case::unset("model_list: []\n", (false, false, false, false, None))]
    #[case::set(
        "litellm_settings:\n  drop_params: true\n  reasoning_auto_summary: true\n  request_timeout: 30\n  include_cost_in_streaming_usage: true\n",
        (true, true, true, true, Some(30.0))
    )]
    #[case::drop_params_as_text("litellm_settings:\n  drop_params: \"true\"\n", (true, false, false, false, None))]
    fn litellm_settings_reach_every_messages_call(
        #[case] yaml: &str,
        #[case] expected: (bool, bool, bool, bool, Option<f64>),
    ) {
        let config = Config::from_yaml(yaml).unwrap();

        let settings = super::configured(&config.litellm_settings, &Environment::default());

        assert_eq!(
            (
                settings.global_drop_params,
                settings.reasoning_auto_summary,
                settings.inject_stream_cost,
                settings.whole_sse_frames,
                settings.request_timeout,
            ),
            expected
        );
    }

    #[rstest]
    #[case::python_defaults(None, None, 600.0, 100)]
    #[case::set_in_the_environment(Some(30.0), Some(4), 30.0, 4)]
    fn a_stream_whose_client_left_is_drained_as_python_drains_it(
        #[case] timeout: Option<f64>,
        #[case] limit: Option<u64>,
        #[case] expected_timeout: f64,
        #[case] expected_limit: usize,
    ) {
        let environment = Environment {
            anthropic_messages_detached_stream_drain_timeout_seconds: timeout,
            anthropic_messages_max_detached_stream_drains: limit,
            ..Environment::default()
        };

        let settings = super::configured(&Config::default().litellm_settings, &environment);

        assert_eq!(
            (
                settings.detached_drain_timeout,
                settings.detached_drain_limit
            ),
            (Some(expected_timeout), Some(expected_limit))
        );
    }
}
