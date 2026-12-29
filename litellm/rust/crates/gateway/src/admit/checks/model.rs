//! The model a request names: its group, every group that group can fall back to, and each of
//! their deployments. The router says which groups those are and which host steps a call served by
//! each one makes (`Router::reach`), so nothing here reads a fallback list or an alias. The router
//! picks the deployment after the request is admitted, so one deployment the Rust app does not
//! serve as Python does sends its whole group to Python, and so does a fallback to such a group.

use axum::http::Uri;
use litellm_config::{LitellmParams, Model, Spelled};
use litellm_core_utils::get_llm_provider_logic::LlmProviders;
use litellm_gateway_inference::decisions;
use litellm_inference::provider::resolve_llm_provider;
use litellm_model_catalog::Catalog;
use litellm_router_core::{HostStep, Reached, registry::DeploymentFilter};
use serde_json::{Map, Value};

use super::{
    Admit, Api, Reason, Refused,
    fields::{IsSet, other, unknown},
};

/// The providers the Python proxy itself serves `/v1/messages` through the Rust route for, as
/// `RULES` in `litellm/rust_bridge/catalog.py` lists them. Python answers any other provider
/// through an adapter the gateway has not been compared with.
const MESSAGES_PROVIDERS: [LlmProviders; 5] = [
    LlmProviders::Anthropic,
    LlmProviders::AzureAi,
    LlmProviders::Bedrock,
    LlmProviders::BedrockMantle,
    LlmProviders::VertexAi,
];

/// The `model_info` keys the router reads as Python's does. `access_groups` only decides which
/// models a caller other than the master key may call, and `max_input_tokens` is the context
/// window the pre-call checks hold a prompt to. `db_model` only marks a model the database stores,
/// and `blocked`, which boot copies from its row, is honored while it is `false`.
const HONORED_MODEL_INFO: [&str; 5] = [
    "id",
    "access_groups",
    "max_input_tokens",
    "db_model",
    "blocked",
];
const BLOCKED: &str = "blocked";

/// The `litellm_params` flags Python's `/model/new` stores as `false`, their default, beside the
/// params it was given. Written `false` they ask for nothing.
const OFF_BY_DEFAULT_PARAMS: [&str; 4] = [
    "use_xai_oauth",
    "use_litellm_proxy",
    "allow_client_keepalive_override",
    "merge_reasoning_content_in_choices",
];
/// `ModelInfo.member_auto_router`, which `/model/new` stores as `false`, its default.
const OFF_BY_DEFAULT_MODEL_INFO: [&str; 1] = ["member_auto_router"];
const MODE: &str = "mode";

pub(in crate::admit) fn model(
    admit: &Admit,
    api: Api,
    fields: &Map<String, Value>,
    team_id: Option<&str>,
) -> Option<Reason> {
    let model = fields.get("model").and_then(Value::as_str)?;
    let Some(reached) = admit.router.reach_for_team(model, team_id) else {
        return Some(Reason::new(Refused::Model, "unknown_model"));
    };
    reached
        .iter()
        .enumerate()
        .find_map(|(hop, reached)| {
            let group = &reached.group;
            match (reached.served, hop) {
                (false, _) => Some(format!("router_settings fallback to {group}").into()),
                (true, 0) => unserved_in_group(admit, api, fields, reached),
                (true, _) => unserved_in_group(admit, api, fields, reached)
                    .map(|over| format!("router_settings fallback to {group}: {over}").into()),
            }
        })
        .map(|over| Reason::new(Refused::Model, over))
}

/// What a router setting the Rust host does not serve for the group `reached`, or the first of
/// its deployments the Rust app does not serve as Python does, is over.
fn unserved_in_group(
    admit: &Admit,
    api: Api,
    fields: &Map<String, Value>,
    reached: &Reached,
) -> Option<Box<str>> {
    let group = reached.group.as_str();
    super::router::group(&admit.config.router_settings, group)
        .or_else(|| admit.host.unhandled_step(reached))
        .or_else(|| {
            admit
                .config
                .model_list
                .iter()
                .filter(|model| model.model_name == group)
                .find_map(|model| deployment(api, model).into_iter().next())
        })
        .or_else(|| match api {
            Api::Messages => unserved_by_messages(admit, group),
            Api::Decisions | Api::SystemOne => unserved_by_decisions(admit, fields, reached),
        })
        .or_else(|| {
            let cost_map = admit.inference.as_ref()?.cost_map();
            admit
                .router
                .registry()
                .deployments(&DeploymentFilter {
                    model_name: Some(group),
                    ..DeploymentFilter::default()
                })
                .iter()
                .find_map(|deployment| {
                    alias(
                        cost_map.catalog(),
                        deployment.provider(),
                        &deployment.params.model,
                    )
                })
                .map(|alias| format!("model_list.litellm_params.model alias {alias}").into())
        })
}

/// The first deployment of `group` the Rust `/v1/messages` does not serve as Python does: one of
/// a provider it was not compared on, or one Python translates to another API.
fn unserved_by_messages(admit: &Admit, group: &str) -> Option<Box<str>> {
    admit
        .deployed
        .iter()
        .filter(|(deployed, _)| deployed == group)
        .find_map(|(_, provider)| match provider {
            Ok(provider) if MESSAGES_PROVIDERS.contains(provider) => None,
            Ok(provider) => Some(of_provider(provider.into())),
            Err(unlisted) => Some(of_provider(unlisted)),
        })
        .or_else(|| {
            admit
                .router
                .registry()
                .deployments(&DeploymentFilter {
                    model_name: Some(group),
                    ..DeploymentFilter::default()
                })
                .iter()
                .find(|deployment| {
                    !litellm_inference_messages::serves(
                        &deployment.params.model,
                        deployment.params.custom_llm_provider.as_deref(),
                    )
                })
                .map(|deployment| {
                    format!(
                        "model_list.litellm_params.model {} is bridged to chat completions",
                        deployment.params.model
                    )
                    .into()
                })
        })
}

/// What of a Decisions call to the group `reached` only Python serves: the pre-call checks it runs
/// over the call's `input`, `documents` Python refuses, a deployment whose provider the Rust route
/// declines or whose price only Python finds, or audio, videos, documents, or JSON or file input in
/// a group of several deployments, where Python's router skips the ones that refuse them.
fn unserved_by_decisions(
    admit: &Admit,
    fields: &Map<String, Value>,
    reached: &Reached,
) -> Option<Box<str>> {
    if reached.steps.contains(&HostStep::PreCallFacts) {
        return Some("router_settings.enable_pre_call_checks".into());
    }
    let deployments = admit.router.registry().deployments(&DeploymentFilter {
        model_name: Some(&reached.group),
        ..DeploymentFilter::default()
    });
    if deployments.len() > 1 && decisions::carries_media(fields) {
        return Some("media in a group of several deployments".into());
    }
    if deployments
        .iter()
        .any(|deployment| !decisions::reads_documents(fields, deployment))
    {
        return Some("documents that are not PDFs".into());
    }
    let cost_map = admit
        .inference
        .as_ref()
        .map(|inference| inference.cost_map());
    let catalog = cost_map.as_ref().map(|cost_map| cost_map.catalog());
    deployments
        .iter()
        .find(|deployment| !decisions::serves(catalog, deployment))
        .map(|declined| of_provider(declined.provider()))
        .or_else(|| {
            let priced = deployments
                .iter()
                .find(|deployment| decisions::priced_by_python(deployment))?;
            Some(
                format!(
                    "price of model_list.litellm_params.model {}",
                    priced.params.model
                )
                .into(),
            )
        })
}

/// The name `catalog` holds `model` of `provider` under as another model's alias, as it holds
/// `claude-haiku-latest`. Python sends the model the alias stands for
/// (`resolve_model_latest_alias`), and the Rust app sends the name as written.
fn alias(catalog: &Catalog, provider: &str, model: &str) -> Option<Box<str>> {
    let name = model
        .strip_prefix(provider)
        .and_then(|rest| rest.strip_prefix('/'))
        .unwrap_or(model);
    [format!("{provider}/{name}"), name.to_owned()]
        .into_iter()
        .find(|key| catalog.aliases().contains_key(key))
        .map(String::into_boxed_str)
}

fn of_provider(provider: &str) -> Box<str> {
    format!("model_list.litellm_params.model of provider {provider}").into()
}

/// An `api_base` the Rust client and the proxy's both send to as written. The proxy sends any
/// other one through its own client.
fn is_sendable(api_base: &str) -> bool {
    api_base.parse::<Uri>().is_ok_and(|uri| {
        matches!(uri.scheme_str(), Some("http" | "https"))
            && uri.authority().is_some_and(|authority| {
                let host_only = authority.as_str() == authority.host();
                !authority.host().is_empty()
                    && !authority.as_str().contains('@')
                    && (host_only || authority.port().is_some())
            })
    })
}

fn is_not_positive(timeout: &Option<Spelled<f64>>) -> bool {
    matches!(timeout, Some(Spelled::Value(seconds)) if *seconds <= 0.0)
}

/// A `request_timeout` other than a number of seconds above zero, which Python reads with
/// `TypeAdapter(float)` and the Rust call does not read.
fn is_no_seconds(request_timeout: Option<&Value>) -> bool {
    request_timeout.is_some_and(|written| {
        !written.is_null() && !written.as_f64().is_some_and(|seconds| seconds > 0.0)
    })
}

/// The providers whose Rust route signs or logs in from the deployment's own `aws_*` or
/// `vertex_*` params and the environment, with no host, so they need no `api_key`.
const CLOUD_CREDENTIAL_PROVIDERS: [LlmProviders; 3] = [
    LlmProviders::Bedrock,
    LlmProviders::BedrockMantle,
    LlmProviders::VertexAi,
];

/// An `api_key` that names a token Python fetches for each call instead of holding it.
const OIDC_REFERENCE: &str = "oidc/";

fn signs_itself(params: &LitellmParams) -> bool {
    resolve_llm_provider(
        &params.model,
        params.custom_llm_provider.as_deref(),
        "messages",
    )
    .is_ok_and(|resolved| CLOUD_CREDENTIAL_PROVIDERS.contains(&resolved.provider))
}

/// `rpm` and `tpm` are honored as the shuffle's weights, and `tags` as the tags a served call is
/// logged and charged under. A Messages deployment with no `api_key` outside the cloud credential
/// providers, and a Decisions one of a provider Python mints a credential for, gets its credential
/// from a flow the proxy can host and the gateway may not, as Entra and workload identity are.
fn params(api: Api, params: &LitellmParams) -> Vec<Box<str>> {
    let needs_api_key = match api {
        Api::Messages => !signs_itself(params),
        Api::Decisions | Api::SystemOne => litellm_inference_decisions::mints_credential(
            &params.model,
            params.custom_llm_provider.as_deref(),
        ),
    };
    let LitellmParams {
        model: _,
        api_version: _,
        aws: _,
        vertex: _,
        custom_llm_provider: _,
        tpm: _,
        rpm: _,
        tpd: _,
        rpd: _,
        daily_reset_time: _,
        tpm_counts_cached_tokens,
        drop_params: _,
        aws_bedrock_project_id: _,
        claude_platform: _,
        cache_control_injection_points: _,
        api_key,
        api_base,
        timeout,
        stream_timeout,
        max_retries,
        itpm,
        otpm,
        max_parallel_requests,
        organization,
        tags: _,
        tag_regex,
        max_budget,
        budget_duration,
        default_api_key_tpm_limit,
        default_api_key_rpm_limit,
        use_in_pass_through,
        use_chat_completions_api,
        litellm_credential_name,
        provider_affinity_header,
        extra,
    } = params;
    let unsent = [
        ("api_key unset", needs_api_key && api_key.is_none()),
        (
            "api_base",
            api_base.as_deref().is_some_and(|base| !is_sendable(base)),
        ),
        (
            "tpm_counts_cached_tokens",
            *tpm_counts_cached_tokens == Some(false),
        ),
        ("timeout", is_not_positive(timeout)),
        ("stream_timeout", is_not_positive(stream_timeout)),
        (
            "request_timeout",
            is_no_seconds(extra.get("request_timeout")),
        ),
        (
            "api_key",
            api != Api::Messages
                && api_key
                    .as_ref()
                    .is_some_and(|key| key.expose().starts_with(OIDC_REFERENCE)),
        ),
        (
            "extra_headers",
            extra
                .get("extra_headers")
                .is_some_and(|headers| !decisions::sends_headers_as_python(headers)),
        ),
    ]
    .into_iter()
    .filter(|(_, found)| *found)
    .map(|(name, _)| format!("model_list.litellm_params.{name}").into());
    set!(
        "model_list.litellm_params.",
        [
            max_retries,
            itpm,
            otpm,
            max_parallel_requests,
            organization,
            tag_regex,
            max_budget,
            budget_duration,
            default_api_key_tpm_limit,
            default_api_key_rpm_limit,
            litellm_credential_name,
            provider_affinity_header,
        ],
        on: [use_in_pass_through, use_chat_completions_api]
    )
    .chain(unsent)
    .chain(other(
        "model_list.litellm_params.",
        extra.iter().filter_map(|(key, value)| {
            let off = *value == Value::Bool(false) && OFF_BY_DEFAULT_PARAMS.contains(&key.as_str());
            (!off && !api.reads_param(key)).then_some(key)
        }),
        &[],
    ))
    .collect()
}

fn deployment(api: Api, model: &Model) -> Vec<Box<str>> {
    let Model {
        model_name: _,
        written_params: _,
        litellm_params,
        model_info,
        blocked,
        additional_fields,
    } = model;
    params(api, litellm_params)
        .into_iter()
        .chain(other(
            "model_list.model_info.",
            model_info.iter().filter_map(|(key, value)| {
                let off = *value == litellm_config::Value::Bool(false)
                    && OFF_BY_DEFAULT_MODEL_INFO.contains(&key.as_str());
                let served_mode = key == MODE
                    && value
                        .as_str()
                        .is_some_and(|mode| api.served_modes().contains(&mode));
                let read = api.model_info().contains(&key.as_str());
                (!off && !served_mode && !read).then_some(key)
            }),
            &HONORED_MODEL_INFO,
        ))
        .chain((*blocked == Some(true)).then(|| "model_list.blocked".into()))
        .chain(
            (model_info.get(BLOCKED) == Some(&litellm_config::Value::Bool(true)))
                .then(|| "model_list.model_info.blocked".into()),
        )
        .chain(unknown("model_list.", additional_fields))
        .collect()
}

#[cfg(test)]
mod tests {
    use litellm_config::Config;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::admit::Deployed;

    const TAG_REGEX: &str = "model_list.litellm_params.tag_regex";
    const GROUPS: [&str; 4] = ["claude", "backup", "last", "other"];
    const DEPLOYMENT: &str = "    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\n";

    fn refusal_for(admit: &Admit, name: &str) -> Option<String> {
        let fields = json!({"model": name, "messages": []});
        model(admit, Api::Messages, fields.as_object().unwrap(), None)
            .map(|reason| reason.over.into())
    }

    fn anthropic(groups: &[&str]) -> Vec<Deployed> {
        groups
            .iter()
            .map(|group| ((*group).to_owned(), Ok(LlmProviders::Anthropic)))
            .collect()
    }

    /// Four groups of one deployment each, where only `backup` sets something the Rust app
    /// does not honor.
    fn backup_tagged(router_settings: &str) -> Admit {
        let models: String = GROUPS
            .iter()
            .map(|group| {
                let unhonored = if *group == "backup" {
                    "      tag_regex: ['^paid']\n"
                } else {
                    ""
                };
                format!("  - model_name: {group}\n{DEPLOYMENT}{unhonored}")
            })
            .collect();
        let config = Config::from_yaml(&format!(
            "model_list:\n{models}router_settings:\n{router_settings}"
        ))
        .unwrap();
        Admit::over(&config, anthropic(&GROUPS))
    }

    fn one_deployment(written: &str, deployed: Vec<Deployed>) -> Option<String> {
        let config =
            Config::from_yaml(&format!("model_list:\n  - model_name: claude\n{written}")).unwrap();
        refusal_for(&Admit::over(&config, deployed), "claude")
    }

    #[rstest]
    fn a_group_with_an_unhonored_deployment_is_named_and_no_other_group_is() {
        let admit = backup_tagged("  num_retries: 1\n");

        assert_eq!(
            GROUPS.map(|group| refusal_for(&admit, group)),
            [None, Some(TAG_REGEX.to_owned()), None, None]
        );
    }

    #[rstest]
    #[case::a_fallback("  fallbacks:\n    - claude: [backup]\n", "claude")]
    #[case::a_fallback_of_a_fallback(
        "  fallbacks:\n    - claude: [last]\n    - last: [backup]\n",
        "claude"
    )]
    #[case::a_context_window_fallback(
        "  context_window_fallbacks:\n    - claude: [backup]\n",
        "claude"
    )]
    #[case::a_default_fallback("  default_fallbacks: [backup]\n", "other")]
    #[case::a_fallback_of_every_group("  fallbacks:\n    - \"*\": [backup]\n", "other")]
    #[case::a_fallback_to_an_alias(
        "  fallbacks:\n    - claude: [spare]\n  model_group_alias:\n    spare: backup\n",
        "claude"
    )]
    #[case::a_bare_name_which_is_a_fallback_of_every_group("  fallbacks: [backup]\n", "other")]
    #[case::a_fallback_of_the_alias_asked_for(
        "  fallbacks:\n    - sonnet: [backup]\n  model_group_alias:\n    sonnet: claude\n",
        "sonnet"
    )]
    fn a_group_that_can_fall_back_to_a_named_one_is_named_too(
        #[case] router_settings: &str,
        #[case] model_name: &str,
    ) {
        assert_eq!(
            refusal_for(&backup_tagged(router_settings), model_name),
            Some(format!("router_settings fallback to backup: {TAG_REGEX}"))
        );
    }

    #[rstest]
    fn a_fallback_to_a_group_the_config_does_not_hold_is_named() {
        let admit = backup_tagged("  fallbacks:\n    - claude: [nowhere]\n");

        assert_eq!(
            refusal_for(&admit, "claude").as_deref(),
            Some("router_settings fallback to nowhere")
        );
    }

    #[rstest]
    fn a_fallback_to_a_served_group_keeps_its_group() {
        let admit = backup_tagged("  fallbacks:\n    - claude: [other]\n");

        assert_eq!(refusal_for(&admit, "claude"), None);
    }

    #[rstest]
    #[case::a_strategy_the_host_picks_by(
        "  routing_strategy: least-busy\n",
        "other",
        "router_settings.routing_strategy"
    )]
    #[case::health_check_routing(
        "  enable_health_check_routing: true\n",
        "other",
        "router_settings.enable_health_check_routing"
    )]
    #[case::a_context_window_fallback_written_as_a_dict(
        "  context_window_fallbacks:\n    - other: [{model: last}]\n",
        "other",
        "router_settings.context_window_fallbacks"
    )]
    #[case::behind_a_fallback(
        "  routing_groups:\n    - group_name: pool\n      models: [last]\n      routing_strategy: least-busy\n  fallbacks:\n    - other: [last]\n",
        "other",
        "router_settings fallback to last: router_settings.routing_groups"
    )]
    fn a_host_step_the_rust_host_does_not_answer_names_each_group_that_reaches_it(
        #[case] router_settings: &str,
        #[case] model_name: &str,
        #[case] over: &str,
    ) {
        assert_eq!(
            refusal_for(&backup_tagged(router_settings), model_name).as_deref(),
            Some(over)
        );
    }

    #[rstest]
    fn a_fallback_written_as_a_dict_leaves_every_other_group_rust() {
        let admit = backup_tagged("  fallbacks:\n    - claude: [{model: other, temperature: 0}]\n");

        assert_eq!(
            ["claude", "other", "last"].map(|group| refusal_for(&admit, group)),
            [Some("router_settings.fallbacks".to_owned()), None, None]
        );
    }

    #[rstest]
    #[case::a_name("  model_group_alias:\n    sonnet: claude\n", None)]
    #[case::a_hidden_alias(
        "  model_group_alias:\n    sonnet: {model: claude, hidden: true}\n",
        None
    )]
    #[case::of_a_named_group("  model_group_alias:\n    sonnet: backup\n", Some(TAG_REGEX))]
    fn an_alias_is_judged_as_the_group_it_names(
        #[case] router_settings: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(
            refusal_for(&backup_tagged(router_settings), "sonnet").as_deref(),
            over
        );
    }

    #[rstest]
    #[case::another_name("gpt")]
    #[case::a_pattern("anthropic/claude-haiku-5-5")]
    #[case::an_alias_of_no_group("lost")]
    #[case::an_alias_without_a_model("unread")]
    fn a_model_the_config_does_not_name_is_unknown(#[case] model_name: &str) {
        let aliases = "  model_group_alias:\n    lost: nowhere\n    unread: {hidden: true}\n";

        assert_eq!(
            refusal_for(&backup_tagged(aliases), model_name).as_deref(),
            Some("unknown_model")
        );
    }

    #[rstest]
    #[case::a_typed_param("      max_retries: 2\n", "model_list.litellm_params.max_retries")]
    #[case::a_param_the_router_does_not_read(
        "      mock_response: hello\n",
        "model_list.litellm_params.mock_response"
    )]
    #[case::an_api_base_without_a_scheme(
        "      api_base: api.anthropic.com\n",
        "model_list.litellm_params.api_base"
    )]
    #[case::an_api_base_with_credentials(
        "      api_base: https://user:secret@api.anthropic.com\n",
        "model_list.litellm_params.api_base"
    )]
    #[case::an_api_base_with_an_unreadable_port(
        "      api_base: https://api.anthropic.com:port\n",
        "model_list.litellm_params.api_base"
    )]
    #[case::no_timeout_at_all("      timeout: 0\n", "model_list.litellm_params.timeout")]
    #[case::no_stream_timeout_at_all(
        "      stream_timeout: -1\n",
        "model_list.litellm_params.stream_timeout"
    )]
    #[case::no_request_timeout_at_all(
        "      request_timeout: 0\n",
        "model_list.litellm_params.request_timeout"
    )]
    #[case::a_request_timeout_as_text(
        "      request_timeout: \"30\"\n",
        "model_list.litellm_params.request_timeout"
    )]
    #[case::model_info_beyond_the_id(
        "    model_info:\n      id: claude-a\n      ptu_count: 1\n",
        "model_list.model_info.ptu_count"
    )]
    #[case::an_unknown_model_key("    guardrails: [pii]\n", "model_list.guardrails")]
    fn a_deployment_the_rust_app_does_not_honor_names_its_group(
        #[case] written: &str,
        #[case] over: &str,
    ) {
        assert_eq!(
            one_deployment(&format!("{DEPLOYMENT}{written}"), anthropic(&["claude"])).as_deref(),
            Some(over)
        );
    }

    #[rstest]
    fn a_deployment_honoring_every_param_keeps_its_group() {
        let written = "      api_base: https://api.anthropic.com\n      rpm: 300\n      weight: 2\n      timeout: 30\n      request_timeout: 2.5\n      additional_drop_params: [metadata.user_id]\n      tags: [paid]\n    model_info:\n      id: claude-a\n      access_groups: [haiku]\n";

        assert_eq!(
            one_deployment(&format!("{DEPLOYMENT}{written}"), anthropic(&["claude"])),
            None
        );
    }

    #[rstest]
    fn a_deployment_without_a_key_names_its_group() {
        let written = "    litellm_params:\n      model: azure_ai/claude-haiku-5-5\n      tenant_id: tenant\n";

        assert_eq!(
            one_deployment(written, anthropic(&["claude"])).as_deref(),
            Some("model_list.litellm_params.api_key unset")
        );
    }

    #[rstest]
    #[case::vertex_ai(
        "    litellm_params:\n      model: vertex_ai/claude-opus-5-5\n      vertex_project: project\n      vertex_location: us-east5\n"
    )]
    #[case::bedrock(
        "    litellm_params:\n      model: bedrock/us.anthropic.claude-opus-5-5-v1:0\n      aws_region_name: us-west-2\n"
    )]
    #[case::bedrock_mantle(
        "    litellm_params:\n      model: bedrock_mantle/anthropic.claude-opus-5-5\n      aws_role_name: arn:aws:iam::000000000000:role/mantle\n"
    )]
    #[case::provider_named_apart(
        "    litellm_params:\n      model: claude-opus-5-5\n      custom_llm_provider: vertex_ai\n"
    )]
    fn a_cloud_deployment_signs_without_a_key(#[case] written: &str) {
        assert_eq!(one_deployment(written, anthropic(&["claude"])), None);
    }

    #[rstest]
    #[case::off_the_list(
        Ok(LlmProviders::Openai),
        Some("model_list.litellm_params.model of provider openai")
    )]
    #[case::one_the_gateway_cannot_name(
        Err("sagemaker".to_owned()),
        Some("model_list.litellm_params.model of provider sagemaker")
    )]
    #[case::on_the_list(Ok(LlmProviders::AzureAi), None)]
    fn a_provider_the_rust_route_was_not_compared_on_names_its_group(
        #[case] provider: Result<LlmProviders, String>,
        #[case] over: Option<&str>,
    ) {
        let deployed = vec![
            ("claude".to_owned(), Ok(LlmProviders::Anthropic)),
            ("claude".to_owned(), provider),
        ];

        assert_eq!(one_deployment(DEPLOYMENT, deployed).as_deref(), over);
    }

    fn decisions_refusal(written: &str) -> Option<String> {
        let config =
            Config::from_yaml(&format!("model_list:\n  - model_name: judge\n{written}")).unwrap();
        let fields = json!({"model": "judge", "input": "s", "questions": []});
        model(
            &Admit::over(&config, Vec::new()),
            Api::Decisions,
            fields.as_object().unwrap(),
            None,
        )
        .map(|reason| reason.over.into())
    }

    #[rstest]
    #[case::a_ported_provider_without_a_key(
        "    litellm_params:\n      model: hosted_vllm/judge-1\n      api_base: http://vllm:8000\n",
        None
    )]
    #[case::a_provider_named_apart(
        "    litellm_params:\n      model: judge-1\n      custom_llm_provider: openai\n      api_key: provider-key\n",
        None
    )]
    #[case::an_openai_deployment_without_a_key(
        "    litellm_params:\n      model: openai/luna\n",
        Some("model_list.litellm_params.api_key unset")
    )]
    #[case::a_header_that_is_no_text(
        "    litellm_params:\n      model: hosted_vllm/judge-1\n      extra_headers: {x-a: 123}\n",
        Some("model_list.litellm_params.extra_headers")
    )]
    #[case::a_key_that_names_an_oidc_token(
        "    litellm_params:\n      model: openai/luna\n      api_key: oidc/env/DECISIONS_TOKEN\n",
        Some("model_list.litellm_params.api_key")
    )]
    #[case::the_decisions_params_and_flags(
        "    litellm_params:\n      model: openai/luna\n      api_key: provider-key\n      safety_identifier: u\n      extra_headers: {x-a: b}\n    model_info:\n      mode: decisions\n      supports_box_questions: true\n",
        None
    )]
    #[case::a_provider_the_route_declines(
        "    litellm_params:\n      model: ollama_chat/judge-1\n",
        Some("model_list.litellm_params.model of provider ollama_chat")
    )]
    #[case::a_typesafe_deployment_with_a_key(
        "    litellm_params:\n      model: typesafe/judge-ts\n      api_key: provider-key\n",
        None
    )]
    #[case::an_azure_deployment_without_a_key(
        "    litellm_params:\n      model: azure/judge\n      api_base: https://example.openai.azure.com\n",
        Some("model_list.litellm_params.api_key unset")
    )]
    #[case::a_databricks_deployment_without_a_key(
        "    litellm_params:\n      model: databricks/judge\n      api_base: https://example.cloud.databricks.com/serving-endpoints\n",
        Some("model_list.litellm_params.api_key unset")
    )]
    #[case::a_strands_decider_deployment_without_a_key(
        "    litellm_params:\n      model: strands_decider/judge\n      api_base: https://decider.example.com\n",
        Some("model_list.litellm_params.api_key unset")
    )]
    #[case::a_model_no_provider_names(
        "    litellm_params:\n      model: judge-1\n",
        Some("model_list.litellm_params.model of provider openai")
    )]
    #[case::a_chat_mode(
        "    litellm_params:\n      model: openai/luna\n      api_key: provider-key\n    model_info:\n      mode: chat\n",
        Some("model_list.model_info.mode")
    )]
    #[case::a_messages_param(
        "    litellm_params:\n      model: openai/luna\n      api_key: provider-key\n      additional_drop_params: [audio]\n",
        Some("model_list.litellm_params.additional_drop_params")
    )]
    fn a_decisions_group_is_served_only_where_the_rust_route_serves_each_deployment(
        #[case] written: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(decisions_refusal(written).as_deref(), over);
    }

    #[rstest]
    fn a_decisions_group_under_pre_call_checks_is_named() {
        let routed = "    litellm_params:\n      model: openai/luna\n      api_key: provider-key\n    model_info:\n      max_input_tokens: 1000\nrouter_settings:\n  enable_pre_call_checks: true\n";

        assert_eq!(
            decisions_refusal(routed).as_deref(),
            Some("router_settings.enable_pre_call_checks")
        );
    }
}
