//! The `spend_log_input` field of a call the gateway served or failed, worked out by `fields.rs`
//! the way `rust_spend_log_inputs.py` builds it for the proxy: who the call is charged to, what
//! kind of call it was, and the row builder's input document for its one spend log row.
//!
//! The fields the document leaves at their defaults, and why each default holds, are noted where
//! they are left out or set. It builds no logging payload yet, so the row reads the call from the
//! request's metadata and kwargs the way Python's builder does for a call that logged none.

use std::{sync::LazyLock, time::SystemTime};

use jiff::{Timestamp, tz::TimeZone};
use litellm_gateway_inference::{
    CallType, ServedCall,
    record::{CallFailure, Charged, unix},
};
use litellm_host::interceptors::Cost;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_redaction::SecretRedactor;
use litellm_router_core::Deployment;
use litellm_standard_logging::LoggedErrorInformation;
use serde::Serialize;

use super::{payloads::MINIMUM_CUSTOM_KEY_LENGTH, standard_logging};

/// Python's `redact_string`, over what a failure row's `error_information` logs of the error.
static REDACTOR: LazyLock<SecretRedactor> =
    LazyLock::new(|| SecretRedactor::new(MINIMUM_CUSTOM_KEY_LENGTH));

/// `cache_key` of a call no cached answer served.
const CACHE_OFF: &str = "Cache OFF";

/// `SpendLogInput::Success`, as the spend log callback reads it.
///
/// The fields it leaves out are read at their defaults, each held by what the gateway serves:
/// - `settings`: `Settings::default()`. Every key behind it (`disable_spend_logs`,
///   `disable_spend_updates`, `disable_error_logs`, `disable_responses_id_security`,
///   `turn_off_message_logging`, the row's redaction and length settings, a proxy `max_budget`,
///   `apply_search_free_tier`, `spend_logs_metadata_fields`) is not honored by the Rust gateway,
///   and `admit/checks/config.rs` sends any config that sets one to Python. The exception is
///   `store_prompts_in_spend_logs`, which admit lets through unless it or the
///   `STORE_PROMPTS_IN_SPEND_LOGS` variable turns prompt storage on, since its default is off. So
///   no prompt is stored, the row is written, and nothing is charged to a proxy budget. `BACKGROUND_INTERACTION_COST_POLLING_ENABLED` is a variable `Environment` does not
///   read, so admit cannot see it, but it only reaches background Responses jobs, which this
///   route never serves.
/// - `end_user_max_budget` and `window_resets`: none. `host/auth` and `admit` send to Python any
///   key with a team, owner, budget or access group, any JWT whose user, team or membership holds
///   a budget, and any end user whose row holds a budget, so no served caller has a budget window
///   or an end user that holds a budget.
/// - `batch_accounting`: false. `/v1/messages` is the only route served, and it runs no batch.
/// - `response` and `kwargs_response_cost`: none. The gateway builds no logging payload yet, and
///   the cost comes from `Field::Cost`, which the served attempt's settled cost fills.
///
/// `SpendLogInput::Failure` leaves the same `settings` at their defaults, for the same reason:
/// admit sends a config that sets `disable_error_logs` or `disable_pre_routing_error_logs` to
/// Python. Its other fields:
/// - `enrich`: true. The failure is never Python's `DBLookupDeadlineExceeded`, which `host/auth`
///   has no counterpart of.
/// - `track`: true, as `tracks_failure_spend` decides with default settings. The endpoint wrote
///   no failure row of its own, since the gateway has none; error logs are on; a pre-routing
///   rejection is skipped only with `disable_pre_routing_error_logs`; `/v1/messages` runs
///   inference checks, so its route is trackable; and it is no dashboard session info route.
/// - `window_resets`: none, as on success.
/// - `rows`: the one row of the call. Accepted differences: no failure is charged, where Python
///   prices a provider read timeout, a stream that broke part way or a total timeout that ran out, and
///   writes an `<id>-attempt-N` row for each earlier retry that timed out; and a failure whose
///   attempt settled its cost first costs nothing too. `fields.rs` answers `Field::Cost` with
///   `failure_row_response_cost: 0.0` for it and leaves `Field::BilledRetryAttempts` out.
#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SpendLogInput<'a> {
    Success {
        identity: Identity<'a>,
        call_type: &'static str,
        stream: bool,
        stream_complete: bool,
        row: RowRequest<'a>,
    },
    Failure {
        identity: Identity<'a>,
        enrich: bool,
        track: bool,
        rows: [RowRequest<'a>; 1],
    },
}

/// Who the call is charged to, from the proxy-stamped `user_api_key_*` metadata.
#[derive(Serialize)]
struct Identity<'a> {
    token: Option<&'a str>,
    user_id: Option<&'a str>,
    team_id: Option<&'a str>,
    org_id: Option<&'a str>,
    project_id: Option<&'a str>,
    end_user_id: Option<&'a str>,
    key_alias: Option<&'a str>,
}

/// The call's one row. It names no model access group to charge, since `host/auth` declines a
/// key that has one.
#[derive(Serialize)]
struct RowRequest<'a> {
    row: Row<'a>,
}

/// A time of the call as the row builder reads a Python `datetime`: `raw` is `isoformat()` of
/// the proxy's naive local time, `utc` the same instant in UTC with its offset. The gateway runs
/// in UTC, as the proxy's pods do.
#[derive(Serialize)]
struct Moment {
    raw: String,
    utc: String,
}

impl Moment {
    fn of(at: SystemTime) -> Option<Self> {
        let at = Timestamp::try_from(at).ok()?.to_zoned(TimeZone::UTC);
        let fraction = match at.subsec_nanosecond() / 1_000 {
            0 => String::new(),
            micros => format!(".{micros:06}"),
        };
        let raw = format!("{}{fraction}", at.strftime("%Y-%m-%dT%H:%M:%S"));
        Some(Self {
            utc: format!("{raw}+00:00"),
            raw,
        })
    }
}

/// The `user_api_key_*` and routing metadata the proxy stamps on a request, as far as a call the
/// Rust gateway serves has any.
#[derive(Serialize)]
struct Metadata<'a> {
    user_api_key: Option<&'a str>,
    user_api_key_hash: Option<&'a str>,
    user_api_key_alias: Option<&'a str>,
    user_api_key_user_id: Option<&'a str>,
    user_api_key_team_id: Option<&'a str>,
    user_api_key_team_alias: Option<&'a str>,
    user_api_key_org_id: Option<&'a str>,
    user_api_key_org_alias: Option<&'a str>,
    user_api_key_project_id: Option<&'a str>,
    user_api_key_project_alias: Option<&'a str>,
    user_api_key_end_user_id: Option<&'a str>,
    user_api_key_request_route: &'static str,
    model_group: &'a str,
    model_info: ModelInfo<'a>,
    /// The deployment's model, `None` for a call that failed before it was routed.
    deployment: Option<&'a str>,
    /// The deployment whose request the gateway put cache breakpoints on, which the savings
    /// report credits to the gateway.
    #[serde(skip_serializing_if = "Option::is_none")]
    litellm_gateway_injected_cache: Option<&'a str>,
    /// The tags Python logs and charges the call under. A served request names none of its own,
    /// since `admit` sends one that does to Python, so these are the tags of the deployments it
    /// was attempted on, which Python adds as it picks each one, and then its user agent's.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tags: Vec<String>,
    status: &'static str,
    /// The payload's `error_information`, which a failed call's row stores.
    #[serde(skip_serializing_if = "Option::is_none")]
    error_information: Option<LoggedErrorInformation>,
}

/// `_get_user_agent_tags`: the client the header names before a `/`, when it names one, and then
/// the header whole.
fn user_agent_tags(user_agent: &str) -> impl Iterator<Item = String> {
    let client = user_agent.split_once('/').map(|(client, _)| client);
    client
        .into_iter()
        .chain([user_agent])
        .map(|agent| format!("User-Agent: {agent}"))
}

#[derive(Serialize)]
struct ModelInfo<'a> {
    id: Option<&'a str>,
}

#[derive(Serialize)]
struct LitellmParams<'a> {
    api_base: Option<&'a str>,
    litellm_call_id: Option<&'a str>,
}

#[derive(Serialize)]
struct Kwargs<'a> {
    model: Option<&'a str>,
    custom_llm_provider: Option<&'a str>,
    litellm_call_id: Option<&'a str>,
    litellm_trace_id: &'a str,
}

/// The row builder's input (`spend_log_row_input`), without the `request_id` the callback reads
/// from `spend_log_id`.
#[derive(Serialize)]
struct Row<'a> {
    call_type: &'static str,
    cache_hit: bool,
    now: f64,
    fallback_session_id: String,
    start_time: Moment,
    end_time: Moment,
    completion_start_time: Moment,
    usage: Option<&'a ChatCompletionsUsage>,
    metadata: Metadata<'a>,
    litellm_params: LitellmParams<'a>,
    kwargs: Kwargs<'a>,
    cache_key: &'a str,
}

/// What a served call tells its spend log input.
pub(super) struct Served<'a> {
    pub(super) call_type: CallType,
    pub(super) route: &'static str,
    pub(super) charged: &'a Charged,
    pub(super) call_id: Option<&'a str>,
    /// The request's `litellm_trace_id`, which a row that names no session is grouped under.
    pub(super) trace_id: &'a str,
    pub(super) stream: bool,
    pub(super) start: SystemTime,
    pub(super) end: SystemTime,
    pub(super) provider: Option<&'a str>,
    pub(super) user_agent: Option<&'a str>,
    pub(super) deployment_tags: &'a [String],
    pub(super) call: &'a ServedCall,
    /// The key of the cached answer the call was served from.
    pub(super) cache_key: Option<&'a str>,
    /// The deployment whose request the gateway put cache breakpoints on.
    pub(super) injected_cache: Option<&'a str>,
}

/// The `user_api_key_*` metadata of a call charged to `charged`, on `route`.
fn charged_metadata<'a>(
    charged: &'a Charged,
    route: &'static str,
    model_group: &'a str,
    deployment: Option<&'a Deployment>,
    tags: Vec<String>,
    injected_cache: Option<&'a str>,
) -> Metadata<'a> {
    Metadata {
        user_api_key: charged.key_hash.as_deref(),
        user_api_key_hash: charged.key_hash.as_deref(),
        user_api_key_alias: charged.key_alias.as_deref(),
        user_api_key_user_id: charged.user_id.as_deref(),
        user_api_key_team_id: charged.team.as_ref().map(|team| team.id.as_str()),
        user_api_key_team_alias: charged.team.as_ref().and_then(|team| team.alias.as_deref()),
        user_api_key_org_id: charged.org.as_ref().map(|org| org.id.as_str()),
        user_api_key_org_alias: charged.org.as_ref().and_then(|org| org.alias.as_deref()),
        user_api_key_project_id: charged.project.as_ref().map(|project| project.id.as_str()),
        user_api_key_project_alias: charged
            .project
            .as_ref()
            .and_then(|project| project.alias.as_deref()),
        user_api_key_end_user_id: charged.end_user_id.as_deref(),
        user_api_key_request_route: route,
        model_group,
        model_info: ModelInfo {
            id: deployment.map(|deployment| deployment.id.as_str()),
        },
        deployment: deployment.map(|deployment| deployment.params.model.as_str()),
        litellm_gateway_injected_cache: injected_cache,
        tags,
        status: "success",
        error_information: None,
    }
}

/// The tags of the deployments a call was attempted on, then its user agent's.
fn tags(deployment_tags: &[String], user_agent: Option<&str>) -> Vec<String> {
    deployment_tags
        .iter()
        .cloned()
        .chain(user_agent.into_iter().flat_map(user_agent_tags))
        .collect()
}

fn identity(charged: &Charged) -> Identity<'_> {
    Identity {
        token: charged.key_hash.as_deref(),
        user_id: charged.user_id.as_deref(),
        team_id: charged.team.as_ref().map(|team| team.id.as_str()),
        org_id: charged.org.as_ref().map(|org| org.id.as_str()),
        project_id: charged.project.as_ref().map(|project| project.id.as_str()),
        end_user_id: charged.end_user_id.as_deref(),
        key_alias: charged.key_alias.as_deref(),
    }
}

/// The `spend_log_input` document of `served`.
pub(super) fn success(served: &Served<'_>) -> Option<serde_json::Value> {
    let deployment = &served.call.deployment;
    let now = SystemTime::now();
    let row = Row {
        call_type: served.call_type.into(),
        cache_hit: matches!(served.call.charge.cost, Some(Cost::CacheHit)),
        now: unix(now),
        fallback_session_id: uuid::Uuid::new_v4().to_string(),
        start_time: Moment::of(served.start)?,
        end_time: Moment::of(served.end)?,
        completion_start_time: Moment::of(served.call.first_event.unwrap_or(served.end))?,
        usage: served.call.charge.usage.as_ref(),
        metadata: charged_metadata(
            served.charged,
            served.route,
            &served.call.model_group,
            Some(deployment),
            tags(served.deployment_tags, served.user_agent),
            served.injected_cache,
        ),
        litellm_params: LitellmParams {
            api_base: deployment.params.api_base.as_deref(),
            litellm_call_id: served.call_id,
        },
        kwargs: Kwargs {
            model: Some(deployment.served_model().model),
            custom_llm_provider: served.provider,
            litellm_call_id: served.call_id,
            litellm_trace_id: served.trace_id,
        },
        cache_key: served.cache_key.unwrap_or(CACHE_OFF),
    };
    let input = SpendLogInput::Success {
        identity: identity(served.charged),
        call_type: served.call_type.into(),
        stream: served.stream,
        stream_complete: served.stream,
        row: RowRequest { row },
    };
    serde_json::to_value(input).ok()
}

/// What a failed call tells its spend log input.
pub(super) struct Failed<'a> {
    pub(super) call_type: CallType,
    pub(super) route: &'static str,
    pub(super) charged: &'a Charged,
    pub(super) call_id: Option<&'a str>,
    pub(super) trace_id: &'a str,
    pub(super) start: SystemTime,
    pub(super) end: SystemTime,
    /// The model the request named, which a call that was never routed is logged under.
    pub(super) model: Option<&'a str>,
    pub(super) user_agent: Option<&'a str>,
    pub(super) deployment_tags: &'a [String],
    /// The deployment the latest attempt ran on, `None` for a call refused before it was routed.
    pub(super) deployment: Option<&'a Deployment>,
    pub(super) injected_cache: Option<&'a str>,
    pub(super) failure: Option<&'a CallFailure>,
}

/// The `spend_log_input` document of `failed`: its one row is the success row of a call that
/// used nothing, its `status` `failure` and its metadata naming the error as the call's logging
/// payload does.
pub(super) fn failure(failed: &Failed<'_>) -> Option<serde_json::Value> {
    let deployment = failed.deployment;
    let served_model = deployment.map(Deployment::served_model);
    let now = SystemTime::now();
    let redact = |text: &str| REDACTOR.redact(text);
    let (error_information, _) = standard_logging::error(failed.failure, &redact);
    let row = Row {
        call_type: failed.call_type.into(),
        cache_hit: false,
        now: unix(now),
        fallback_session_id: uuid::Uuid::new_v4().to_string(),
        start_time: Moment::of(failed.start)?,
        end_time: Moment::of(failed.end)?,
        completion_start_time: Moment::of(failed.end)?,
        usage: None,
        metadata: Metadata {
            status: "failure",
            error_information: Some(error_information),
            ..charged_metadata(
                failed.charged,
                failed.route,
                deployment.map_or("", |deployment| deployment.model_name.as_str()),
                deployment,
                tags(failed.deployment_tags, failed.user_agent),
                failed.injected_cache,
            )
        },
        litellm_params: LitellmParams {
            api_base: deployment.and_then(|deployment| deployment.params.api_base.as_deref()),
            litellm_call_id: failed.call_id,
        },
        kwargs: Kwargs {
            model: served_model
                .as_ref()
                .map_or(failed.model, |served| Some(served.model)),
            custom_llm_provider: served_model.as_ref().and_then(|served| served.provider),
            litellm_call_id: failed.call_id,
            litellm_trace_id: failed.trace_id,
        },
        cache_key: CACHE_OFF,
    };
    let input = SpendLogInput::Failure {
        identity: identity(failed.charged),
        enrich: true,
        track: true,
        rows: [RowRequest { row }],
    };
    serde_json::to_value(input).ok()
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use litellm_callbacks_spend_log::SpendLogInput as Parsed;
    use litellm_gateway_auth_core::record::Label;
    use litellm_llms_types::formats::chat_completions::PromptTokensDetails;
    use litellm_redaction::TokenRedactor;
    use litellm_router_core::DeploymentSpec;
    use litellm_spend_log_row::{RowConfig, RowInput, SpendLogRowBuilder, SpendLogStatus};
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use litellm_gateway_inference::Charge;
    use litellm_standard_logging::{ExceptionClass, LoggedException};

    fn deployment() -> Arc<Deployment> {
        let spec = DeploymentSpec {
            model_name: "claude".into(),
            litellm_params: json!({"model": "anthropic/claude-haiku-5-5",
                "api_base": "https://api.anthropic.com", "api_key": "test-key"})
            .as_object()
            .cloned()
            .unwrap(),
            model_info: json!({"id": "claude-a"}).as_object().cloned().unwrap(),
            ..DeploymentSpec::default()
        };
        Arc::new(Deployment::from_spec(spec).unwrap())
    }

    fn at(seconds: u64, micros: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(seconds) + Duration::from_micros(micros)
    }

    fn call(first_event: Option<SystemTime>) -> ServedCall {
        ServedCall {
            model_group: "claude".to_owned(),
            deployment: deployment(),
            response_id: Some("msg_1".to_owned()),
            charge: Charge {
                usage: Some(ChatCompletionsUsage {
                    prompt_tokens: 108,
                    completion_tokens: 14,
                    total_tokens: 122,
                    prompt_tokens_details: Some(PromptTokensDetails {
                        cached_tokens: Some(100),
                        ..PromptTokensDetails::default()
                    }),
                    ..ChatCompletionsUsage::default()
                }),
                cost: None,
            },
            first_event,
        }
    }

    fn key() -> Charged {
        Charged {
            key_hash: Some("a".repeat(64)),
            key_alias: Some("ci".to_owned()),
            ..Charged::default()
        }
    }

    fn input(charged: &Charged, call: &ServedCall, stream: bool) -> Value {
        sent_by(None, charged, call, stream)
    }

    fn sent_by(
        user_agent: Option<&str>,
        charged: &Charged,
        call: &ServedCall,
        stream: bool,
    ) -> Value {
        tagged(&[], user_agent, charged, call, stream)
    }

    fn tagged(
        deployment_tags: &[String],
        user_agent: Option<&str>,
        charged: &Charged,
        call: &ServedCall,
        stream: bool,
    ) -> Value {
        served(
            deployment_tags,
            user_agent,
            charged,
            call,
            stream,
            None,
            None,
        )
    }

    fn served(
        deployment_tags: &[String],
        user_agent: Option<&str>,
        charged: &Charged,
        call: &ServedCall,
        stream: bool,
        cache_key: Option<&str>,
        injected_cache: Option<&str>,
    ) -> Value {
        success(&Served {
            call_type: CallType::AnthropicMessages,
            route: "/v1/messages",
            charged,
            call_id: Some("call-1"),
            trace_id: "trace-1",
            stream,
            start: at(1_795_000_000, 250_000),
            end: at(1_795_000_002, 0),
            provider: Some("anthropic"),
            user_agent,
            deployment_tags,
            call,
            cache_key,
            injected_cache,
        })
        .unwrap()
    }

    /// The row the spend log callback builds from `input`, under the id `spend_log_id` names.
    fn row(input: &Value) -> litellm_spend_log_row::SpendLogRow {
        let mut document = input["row"]["row"].clone();
        document["request_id"] = json!("msg_1");
        let builder = SpendLogRowBuilder::new(
            RowConfig::default(),
            Arc::new(TokenRedactor::new(0, vec![])),
        );
        builder
            .build_row(
                &RowInput::from_value(&litellm_python_compat::json::from_json(document)).unwrap(),
            )
            .unwrap()
    }

    #[rstest]
    #[case::a_provider_answer(None, None, false, "False", "Cache OFF")]
    #[case::a_cache_hit(Some(Cost::CacheHit), Some("hit-key"), true, "True", "hit-key")]
    fn a_cache_hit_is_logged_as_its_own_row_under_the_key_it_was_read_from(
        #[case] cost: Option<Cost>,
        #[case] hit_key: Option<&str>,
        #[case] own_row: bool,
        #[case] cache_hit: &str,
        #[case] cache_key: &str,
    ) {
        let charged = key();
        let call = ServedCall {
            charge: Charge {
                cost,
                ..call(None).charge
            },
            ..call(None)
        };

        let row = row(&served(&[], None, &charged, &call, false, hit_key, None));

        let named = match row.request_id.split_once("_cache_hit") {
            Some((answer, _)) => (answer, true),
            None => (row.request_id.as_str(), false),
        };
        assert_eq!(
            (named, row.cache_hit.as_str(), row.cache_key.as_str()),
            (("msg_1", own_row), cache_hit, cache_key)
        );
    }

    #[rstest]
    fn the_spend_log_callback_reads_a_served_calls_input_as_a_success() {
        let charged = key();
        let parsed: Parsed = serde_json::from_value(input(&charged, &call(None), false)).unwrap();
        let Parsed::Success(success) = parsed else {
            panic!("a served call is a success")
        };
        assert_eq!(
            (
                success.identity.token,
                success.identity.key_alias,
                success.call_type.as_deref(),
                success.stream,
                success.settings,
            ),
            (
                Some("a".repeat(64)),
                Some("ci".to_owned()),
                Some("anthropic_messages"),
                false,
                litellm_callbacks_spend_log::hook_input::Settings::default(),
            )
        );
    }

    #[rstest]
    #[case::a_complete_answer(None, "2026-11-18T11:06:42+00:00")]
    #[case::a_stream(Some(at(1_795_000_001, 5)), "2026-11-18T11:06:41.000005+00:00")]
    fn a_served_calls_row_names_its_key_deployment_tokens_and_times(
        #[case] first_event: Option<SystemTime>,
        #[case] completion_start: &str,
    ) {
        let charged = key();
        let row = row(&input(&charged, &call(first_event), first_event.is_some()));
        assert_eq!(
            (
                (
                    row.request_id.as_str(),
                    row.call_type.as_str(),
                    row.api_key.as_str(),
                    row.model.as_str(),
                    row.model_group.as_str(),
                    row.model_id.as_str(),
                    row.api_base.as_str(),
                    row.custom_llm_provider.as_str(),
                ),
                (row.prompt_tokens, row.completion_tokens, row.total_tokens),
                row.start_time.as_str(),
                row.end_time.as_str(),
                row.completion_start_time.as_deref(),
                row.request_duration_ms,
                row.litellm_call_id.as_deref(),
                row.session_id.as_deref(),
                row.status,
            ),
            (
                (
                    "msg_1",
                    "anthropic_messages",
                    "a".repeat(64).as_str(),
                    "anthropic/claude-haiku-5-5",
                    "claude",
                    "claude-a",
                    "https://api.anthropic.com",
                    "anthropic",
                ),
                (108, 14, 122),
                "2026-11-18T11:06:40.250000+00:00",
                "2026-11-18T11:06:42+00:00",
                Some(completion_start),
                Some(1750),
                Some("call-1"),
                Some("trace-1"),
                SpendLogStatus::Success,
            )
        );
    }

    #[rstest]
    #[case::that_sent_none(None, "[]")]
    #[case::that_names_a_client_and_its_version(
        Some("claude-cli/2.1.0 (external, cli)"),
        r#"["User-Agent: claude-cli", "User-Agent: claude-cli/2.1.0 (external, cli)"]"#
    )]
    #[case::that_names_only_a_client(Some("probe"), r#"["User-Agent: probe"]"#)]
    fn a_served_calls_row_is_tagged_with_its_user_agent(
        #[case] user_agent: Option<&str>,
        #[case] logged: &str,
    ) {
        let row = row(&sent_by(user_agent, &key(), &call(None), false));
        assert_eq!(row.request_tags, logged);
    }

    #[rstest]
    #[case::alone(None, r#"["down", "up"]"#)]
    #[case::before_its_user_agents(Some("probe"), r#"["down", "up", "User-Agent: probe"]"#)]
    fn a_served_calls_row_carries_the_tags_of_the_deployments_it_was_attempted_on(
        #[case] user_agent: Option<&str>,
        #[case] logged: &str,
    ) {
        let tags = ["down".to_owned(), "up".to_owned()];
        let row = row(&tagged(&tags, user_agent, &key(), &call(None), false));
        assert_eq!(row.request_tags, logged);
    }

    #[rstest]
    fn the_master_keys_row_is_logged_under_pythons_alias_for_it() {
        let charged = Charged {
            key_hash: Some("litellm_proxy_master_key".to_owned()),
            key_alias: None,
            user_id: Some("default_user_id".to_owned()),
            ..Charged::default()
        };
        let row = row(&input(&charged, &call(None), false));
        assert_eq!(
            (row.api_key.as_str(), row.user.as_str()),
            ("litellm_proxy_master_key", "default_user_id")
        );
    }

    #[rstest]
    fn a_call_is_logged_and_charged_under_the_team_org_project_and_end_user_it_names() {
        let charged = Charged {
            team: Some(Label {
                id: "t1".to_owned(),
                alias: Some("team one".to_owned()),
            }),
            org: Some(Label {
                id: "o1".to_owned(),
                alias: None,
            }),
            project: Some(Label {
                id: "p1".to_owned(),
                alias: None,
            }),
            end_user_id: Some("e1".to_owned()),
            ..key()
        };
        let input = input(&charged, &call(None), false);
        let Parsed::Success(success) = serde_json::from_value(input.clone()).unwrap() else {
            panic!("a served call is a success")
        };
        let row = row(&input);
        let metadata: Value = serde_json::from_str(&row.metadata).unwrap();
        assert_eq!(
            (
                (
                    success.identity.team_id.as_deref(),
                    success.identity.org_id.as_deref(),
                    success.identity.project_id.as_deref(),
                    success.identity.end_user_id.as_deref(),
                ),
                (
                    row.team_id.as_str(),
                    row.organization_id.as_str(),
                    row.end_user.as_str(),
                ),
                (
                    metadata["user_api_key_team_alias"].as_str(),
                    metadata["user_api_key_project_id"].as_str(),
                ),
            ),
            (
                (Some("t1"), Some("o1"), Some("p1"), Some("e1")),
                ("t1", "o1", "e1"),
                (Some("team one"), Some("p1")),
            )
        );
    }

    /// Python's savings report credits a row's caching to the gateway when this marker names
    /// the row's deployment (`marks_gateway_injection`).
    #[rstest]
    #[case::the_gateway_put_breakpoints_on_it(Some("claude-a"), Some("claude-a"))]
    #[case::the_gateway_put_none(None, None)]
    fn the_row_names_the_deployment_the_gateway_put_cache_breakpoints_on(
        #[case] injected_cache: Option<&str>,
        #[case] marker: Option<&str>,
    ) {
        let row = row(&served(
            &[],
            None,
            &key(),
            &call(None),
            false,
            None,
            injected_cache,
        ));
        let metadata: Value = serde_json::from_str(&row.metadata).unwrap();

        assert_eq!(
            (
                metadata["litellm_gateway_injected_cache"].as_str(),
                row.model_id.as_str()
            ),
            (marker, "claude-a")
        );
    }

    fn raised(class: ExceptionClass, code: &str, provider: &str, message: &str) -> CallFailure {
        CallFailure::Raised {
            exception: LoggedException {
                class,
                code: code.to_owned(),
                llm_provider: provider.to_owned(),
                message: message.to_owned(),
                provider_request_id: None,
                rate_limit_category: None,
                rate_limit_type: None,
                proxy_type: None,
                traceback: String::new(),
            },
            error_str: message.to_owned(),
            headers: Vec::new(),
        }
    }

    fn upstream_500() -> CallFailure {
        raised(
            ExceptionClass::InternalServer,
            "500",
            "anthropic",
            "the provider failed",
        )
    }

    fn failed_input(deployment: Option<&Deployment>, failure: &CallFailure) -> Value {
        super::failure(&Failed {
            call_type: CallType::AnthropicMessages,
            route: "/v1/messages",
            charged: &key(),
            call_id: Some("call-1"),
            trace_id: "trace-1",
            start: at(1_795_000_000, 250_000),
            end: at(1_795_000_002, 0),
            model: Some("claude"),
            user_agent: None,
            deployment_tags: &[],
            deployment,
            injected_cache: None,
            failure: Some(failure),
        })
        .unwrap()
    }

    /// The row the spend log callback builds from a failure's one row, under the call id.
    fn failure_row(input: &Value) -> litellm_spend_log_row::SpendLogRow {
        let rows = input["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        row(&json!({"row": rows[0]}))
    }

    #[rstest]
    fn the_spend_log_callback_reads_a_failed_calls_input_as_a_tracked_failure() {
        let deployment = deployment();
        let parsed: Parsed =
            serde_json::from_value(failed_input(Some(&deployment), &upstream_500())).unwrap();
        let Parsed::Failure(failure) = parsed else {
            panic!("a failed call is a failure")
        };
        assert_eq!(
            (
                failure.identity.token,
                failure.identity.key_alias,
                failure.enrich,
                failure.track,
                failure.window_resets,
                failure.rows.len(),
                failure.settings,
            ),
            (
                Some("a".repeat(64)),
                Some("ci".to_owned()),
                true,
                true,
                vec![],
                1,
                litellm_callbacks_spend_log::hook_input::Settings::default(),
            )
        );
    }

    #[rstest]
    fn a_routed_failures_row_names_the_deployment_and_the_error() {
        let deployment = deployment();
        let row = failure_row(&failed_input(Some(&deployment), &upstream_500()));
        let metadata: Value = serde_json::from_str(&row.metadata).unwrap();
        let error = &metadata["error_information"];
        assert_eq!(
            (
                (
                    row.model.as_str(),
                    row.model_group.as_str(),
                    row.model_id.as_str(),
                    row.api_base.as_str(),
                    row.custom_llm_provider.as_str(),
                ),
                (row.prompt_tokens, row.completion_tokens, row.total_tokens),
                row.completion_start_time.as_deref(),
                row.status,
                metadata["status"].clone(),
                (
                    error["error_code"].clone(),
                    error["error_class"].clone(),
                    error["llm_provider"].clone(),
                    error["error_message"].clone(),
                ),
            ),
            (
                (
                    "anthropic/claude-haiku-5-5",
                    "claude",
                    "claude-a",
                    "https://api.anthropic.com",
                    "anthropic",
                ),
                (0, 0, 0),
                Some("2026-11-18T11:06:42+00:00"),
                SpendLogStatus::Failure,
                json!("failure"),
                (
                    json!("500"),
                    json!("InternalServerError"),
                    json!("anthropic"),
                    json!("the provider failed"),
                ),
            )
        );
    }

    #[rstest]
    fn a_call_refused_before_routing_names_no_deployment() {
        let refused = raised(
            ExceptionClass::HttpException,
            "429",
            "",
            "429: too many requests",
        );
        let row = failure_row(&failed_input(None, &refused));
        let metadata: Value = serde_json::from_str(&row.metadata).unwrap();
        assert_eq!(
            (
                row.model.as_str(),
                row.model_group.as_str(),
                row.model_id.as_str(),
                row.api_base.as_str(),
                row.custom_llm_provider.as_str(),
                row.status,
                metadata["error_information"]["error_class"].clone(),
                metadata["error_information"]["llm_provider"].clone(),
            ),
            (
                "claude",
                "",
                "",
                "",
                "",
                SpendLogStatus::Failure,
                json!("HTTPException"),
                json!(""),
            )
        );
    }

    #[rstest]
    fn a_client_that_left_is_logged_as_the_disconnect_python_logs() {
        let deployment = deployment();
        let row = failure_row(&failed_input(
            Some(&deployment),
            &CallFailure::ClientDisconnected,
        ));
        let metadata: Value = serde_json::from_str(&row.metadata).unwrap();
        assert_eq!(
            (
                row.model_id.as_str(),
                row.status,
                metadata["error_information"].clone()
            ),
            (
                "claude-a",
                SpendLogStatus::Failure,
                json!({"error_code": "499", "error_message": "Client disconnected the request",
                    "error_class": "ClientDisconnected"}),
            )
        );
    }
}
