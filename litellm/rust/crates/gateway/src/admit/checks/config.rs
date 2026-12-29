//! The settings that reach every request. Each config section and `Environment` are taken apart
//! field by field, so a new field does not compile until it is honored (`field: _`) or named. A
//! key the config types do not name is always named.

use axum::http::request::Parts;
use litellm_config::{
    CacheSettings, Config, Environment, GeneralSettings, IsTrueFlag, LiteLlmSettings, McpServer,
    PriorityReservationSettings, RouterSettings, Unread, Value,
    db::switches::{DbObject, SupportedDbObjects},
};
use litellm_python_compat::lenient::Lenient;

use super::{
    Admit, Reason, Refused, elsewhere,
    fields::{IsSet, other},
};
use crate::admit::{Companion, PythonEnforced};
use crate::{
    StoredConfig,
    callbacks::{
        registration::{self, HostFact},
        s3_log,
    },
    services,
    stored::holds,
};

const STORE_MODEL_IN_DB: &str = "store_model_in_db";
/// The `LiteLLM_UISettings` row, named when it could not be read.
const UI_SETTINGS: &str = "ui_settings";
/// The `general_settings` keys the config types do not name that a request the Rust app serves is
/// shaped by, each honored. `always_include_stream_usage` only adds `stream_options`, which no
/// Messages call sends on. [`forwarded_mcp_headers`] reads `mcp_client_side_auth_header_name`.
/// [`elsewhere::general`] lists the ones no such request is.
const HONORED_GENERAL_SETTINGS: [&str; 4] = [
    "supported_db_objects",
    "encryption_algorithm",
    "always_include_stream_usage",
    MCP_CLIENT_SIDE_AUTH_HEADER,
];

/// The `general_settings` key that renames the header a client sends its MCP credential in, which
/// only a logged copy of a Messages call's headers is read for.
const MCP_CLIENT_SIDE_AUTH_HEADER: &str = "mcp_client_side_auth_header_name";

const LOGGING_SETTINGS: &str = "logging_settings";
/// `LogFacility`, but for `access`.
const QUIET_FACILITIES: [&str; 5] = ["database", "proxy", "router", "sdk", "server"];
/// `LogLevelName`.
const LOG_LEVELS: [&str; 5] = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"];

/// What the proxy gives each user it creates. Every other place it reads them is a management
/// route or the role of a user with none, which decides nothing on an inference route.
const NEW_USER_PARAMS: &str = "default_internal_user_params";

/// The `litellm_settings` keys a variable can fill, as `Config::with_environment` layers them.
/// `enable_anthropic_prompt_caching`, `reasoning_auto_summary` and `request_timeout` read their
/// variables as Python does, so none of them is here.
const LAYERED: [&str; 10] = [
    "litellm_settings.drop_params",
    "litellm_settings.modify_params",
    "litellm_settings.use_chat_completions_url_for_anthropic_messages",
    "litellm_settings.route_all_chat_openai_to_responses",
    "litellm_settings.gemini_live_defer_setup",
    "litellm_settings.anthropic_prompt_caching_ttl",
    "litellm_settings.model_cost_map_url",
    "litellm_settings.blog_posts_url",
    "litellm_settings.anthropic_beta_headers_url",
    "litellm_settings.autorouter_presets_url",
];

pub(super) fn settings(admit: &Admit, request: &Parts) -> Option<Reason> {
    match admit.stored {
        StoredConfig::Unavailable | StoredConfig::Unread => {
            return Some(Reason::new(Refused::DbConfigNotLoaded, STORE_MODEL_IN_DB));
        }
        StoredConfig::UiSettingsUnread => {
            return Some(Reason::new(Refused::DbConfigNotLoaded, UI_SETTINGS));
        }
        StoredConfig::Unused | StoredConfig::Loaded(_) => {}
    }
    let asked = match admit.config.general_settings.spend() {
        Ok(asked) => asked,
        Err(unread) => return Some(spend_setting(unread)),
    };
    if let Some(differs) = asked.differs_on(&admit.spend) {
        return Some(spend_setting(differs));
    }
    let buffered = asked.buffered
        && admit.companion == Companion::Python
        && matches!(request.uri.path(), "/messages" | "/v1/messages");
    unhonored_settings(&admit.config, &admit.environment, admit.companion, buffered)
        .chain(admit.unserved_exclusion.map(Box::from))
        .chain(stored_objects(admit))
        .chain(forwarded_mcp_headers(admit))
        .next()
        .map(|over| Reason::new(Refused::Settings, over))
}

/// A spend setting the running spend log writer does not carry out as the config writes it.
fn spend_setting(key: &str) -> Reason {
    Reason::new(Refused::Settings, format!("general_settings.{key}"))
}

/// Each kind of stored object the database holds that the proxy loads beside the stored config and
/// the Rust app does not read, unless `general_settings.supported_db_objects` leaves it out.
fn stored_objects(admit: &Admit) -> impl Iterator<Item = Box<str>> + '_ {
    let supported = SupportedDbObjects::of(&admit.config.general_settings);
    let held = match admit.stored {
        StoredConfig::Loaded(objects) => Some(objects),
        StoredConfig::Unused
        | StoredConfig::Unavailable
        | StoredConfig::Unread
        | StoredConfig::UiSettingsUnread => None,
    };
    <DbObject as strum::VariantArray>::VARIANTS
        .iter()
        .filter(move |object| {
            held.is_some_and(|objects| holds(objects, **object)) && supported.loads(**object)
        })
        .map(|object| {
            format!(
                "general_settings.supported_db_objects.{}",
                <&str>::from(*object)
            )
            .into()
        })
}

/// A callback that reads `HostFact::McpHeaderNames` while an MCP server forwards a caller's header
/// upstream, one of the config's or one stored, or one may in a database the gateway cannot read,
/// or while `general_settings` renames the header a client sends its MCP credential in. Python
/// drops such a header from the headers the callback logs and the Rust app does not know to.
/// `general_settings.supported_db_objects` can leave the stored servers out.
fn forwarded_mcp_headers(admit: &Admit) -> Option<Box<str>> {
    if !registration::reads(&admit.config, HostFact::McpHeaderNames) {
        return None;
    }
    let general = &admit.config.general_settings;
    if general
        .additional_fields
        .contains_key(MCP_CLIENT_SIDE_AUTH_HEADER)
    {
        return Some(format!("general_settings.{MCP_CLIENT_SIDE_AUTH_HEADER}").into());
    }
    if admit.config.mcp_servers.values().any(forwards_headers) {
        return Some("mcp_servers.extra_headers".into());
    }
    (admit.mcp_servers.forward_headers() && SupportedDbObjects::of(general).loads(DbObject::Mcp))
        .then(|| "LiteLLM_MCPServerTable.extra_headers".into())
}

/// The setting Python reads only where it sends a Messages request on.
pub(super) fn messages_only(config: &Config) -> Option<Box<str>> {
    let use_chat_completions_url_for_anthropic_messages = &config
        .litellm_settings
        .use_chat_completions_url_for_anthropic_messages;
    set!(
        "litellm_settings.",
        [],
        on: [use_chat_completions_url_for_anthropic_messages]
    )
    .map(|key| to_origin_name(config, key))
    .next()
}

/// Whether a server of `mcp_servers` forwards a caller's header upstream, `authorization` aside,
/// which Python drops from every logged copy anyway.
fn forwards_headers(server: &McpServer) -> bool {
    match server.unsupported.get("extra_headers") {
        None | Some(Value::Null) => false,
        Some(Value::Sequence(names)) => names.iter().any(|name| {
            !name
                .as_str()
                .is_some_and(|name| name.eq_ignore_ascii_case("authorization"))
        }),
        Some(_) => true,
    }
}

/// `logging_settings` sets the levels of the Python process's own logs, but a level for the
/// `access` facility, its own or the one every facility falls back to, has Python log a line for
/// each request, which it cannot for one it never sees. A block Python would refuse to start with
/// counts too.
fn starts_an_access_log(settings: &Value) -> bool {
    let is_level = |level: &Value| {
        level.as_str().is_some_and(|level| {
            LOG_LEVELS
                .iter()
                .any(|named| named.eq_ignore_ascii_case(level))
        })
    };
    let names_a_quiet_facility = |(facility, level): (&Value, &Value)| {
        facility
            .as_str()
            .is_some_and(|facility| QUIET_FACILITIES.contains(&facility))
            && is_level(level)
    };
    let is_quiet = |(key, value): (&Value, &Value)| match key.as_str() {
        Some("level") => value.is_null(),
        Some("facilities") => value
            .as_mapping()
            .is_some_and(|facilities| facilities.iter().all(names_a_quiet_facility)),
        _ => false,
    };
    match settings {
        Value::Null => false,
        Value::Mapping(settings) => !settings.iter().all(is_quiet),
        _ => true,
    }
}

fn unhonored_settings<'a>(
    config: &'a Config,
    environment: &Environment,
    companion: Companion,
    buffered: bool,
) -> impl Iterator<Item = Box<str>> + 'a {
    unread(config)
        .chain(variables(environment))
        .chain(general(config, companion, buffered))
        .chain(unenforced(config, companion))
        .chain(router(&config.router_settings))
        .chain(litellm(config))
        .chain(registration::unserved_callbacks(config))
        .chain(s3_log::python_hosted(config, environment))
        .chain(sections(config, companion))
}

/// A variable holding a word the key is not read from leaves the key unset here, where the proxy
/// reads some of those words its own way.
fn unread(config: &Config) -> impl Iterator<Item = Box<str>> + '_ {
    LAYERED
        .iter()
        .filter_map(|key| config.origins.unread(key))
        .map(Box::from)
}

/// The key as the variable that set it, when the environment did, so the reason names what to
/// change.
fn to_origin_name(config: &Config, key: Box<str>) -> Box<str> {
    config.origins.variable(&key).map_or(key, Box::from)
}

/// Names the environment variables the gateway cannot serve, among those the proxy reads that no config
/// key sets. A field bound as `field: _` is honored by the gateway, every other set field is unhandled. A
/// variable config.yaml can also set is judged once, as the key it fills.
fn variables(environment: &Environment) -> impl Iterator<Item = Box<str>> + use<> {
    let Environment {
        litellm_cors_origins: _,
        litellm_cors_allow_credentials: _,
        server_root_path: _,
        server_root_paths: _,
        max_decompressed_request_body_size_mb: _,
        max_request_body_decompression_ratio: _,
        max_decompressed_request_bodies_in_flight_mb: _,
        non_llm_connection_timeout: _,
        litellm_rate_limit_window_size: _,
        max_base64_length_for_logging: _,
        litellm_tpm_token_reservation_enabled: _,
        store_prompts_in_spend_logs,
        proxy_batch_write_at: _,
        spend_log_queue_max_bytes: _,
        spend_log_write_batch_max_bytes: _,
        spend_log_write_batch_max_rows: _,
        redis_transaction_buffer_max_len: _,
        redis_transaction_buffer_ttl_seconds: _,
        anthropic_messages_detached_stream_drain_timeout_seconds: _,
        anthropic_messages_max_detached_stream_drains: _,
        legacy_multi_instance_rate_limiting,
        use_aws_kms,
        litellm_ssl_ciphers,
        litellm_worker_startup_hooks,
        litellm_otel_v2,
        use_ddtrace,
        litellm_lens_url,
        litellm_telemetry_endpoint,
        litellm_max_streaming_duration_seconds,
        router_max_fallbacks,
        default_max_retries,
        default_allowed_fails,
        default_cooldown_time_seconds,
        default_cooldown_redis_read_interval_seconds: _,
        default_max_redis_batch_cache_size: _,
        litellm_local_model_cost_map: _,
        litellm_offline_mode: _,
        model_cost_map_min_model_count: _,
        model_cost_map_max_shrink_ratio: _,
        aws_region_name: _,
        default_batch_size: _,
        default_flush_interval_seconds: _,
        default_s3_batch_size: _,
        default_s3_flush_interval_seconds: _,
        default_s3_max_concurrent_uploads: _,
        default_s3_max_adaptive_concurrency: _,
        s3_upload_attempt_timeout_seconds: _,
        aws_web_identity_token: _,
        litellm_mcp_client_side_auth_header_name: _,
        litellm_forward_upstream: _,
        prometheus_multiproc_dir: _,
    } = environment;
    set!(
        "",
        [
            legacy_multi_instance_rate_limiting,
            use_aws_kms,
            litellm_ssl_ciphers,
            litellm_worker_startup_hooks,
            litellm_otel_v2,
            use_ddtrace,
            litellm_lens_url,
            litellm_telemetry_endpoint,
            litellm_max_streaming_duration_seconds,
            router_max_fallbacks,
            default_max_retries,
            default_allowed_fails,
            default_cooldown_time_seconds,
        ],
        on: [store_prompts_in_spend_logs]
    )
    .map(|field| field.to_uppercase().into())
}

/// Python fetches the cost map at import from `LITELLM_MODEL_COST_MAP_URL`, as the Rust app
/// does at boot, and reads `litellm_settings.model_cost_map_url` from config.yaml only on a reload.
fn set_by_its_variable(config: &Config) -> bool {
    config
        .origins
        .variable("litellm_settings.model_cost_map_url")
        .is_some()
}

/// The database settings are read as the proxy reads them, and what the proxy holds in its
/// database beyond keys is not checked here. `store_model_in_db` and `supported_db_objects` are
/// honored, since boot layers the stored config in, and [`find_settings`] checks what it could not
/// load. `coordination_redis` is the Redis `redis::plan` builds the coordination client from, as
/// the proxy does. `encryption_algorithm` only picks the format Python writes a secret in, and the at-rest
/// crate reads either format. The JWT settings shape only a caller whose token is a JWT, and the public routes only one
/// who sends no key. `allowed_ips`, `use_x_forwarded_for` and `allowed_routes` are
/// `middleware::request_allowlist`, and `head::forwarded_for` names the address the Rust app
/// cannot resolve as Python does. `user_header_name` and `user_header_mappings` are read by
/// `end_user`, and `head::end_user_header` names a request whose header only Python reads. The
/// settings that start the spend log cleanup jobs and the background health checks are
/// [`unenforced`], and the interval only tunes those jobs. `infer_model_from_keys` shapes the
/// model listing alone.
fn general(
    config: &Config,
    companion: Companion,
    buffered: bool,
) -> impl Iterator<Item = Box<str>> + '_ {
    let GeneralSettings {
        master_key: _,
        litellm_license: _,
        admission_queue_timeout_seconds: _,
        max_request_size_mb: _,
        database_connection_pool_limit: _,
        database_connection_timeout: _,
        database_connect_timeout: _,
        database_socket_timeout: _,
        database_max_idle_connection_lifetime: _,
        database_connection_pool_timeout: _,
        database_statement_timeout: _,
        database_lock_timeout: _,
        database_idle_in_transaction_session_timeout: _,
        database_disable_prepared_statements: _,
        proxy_config_reload_interval_seconds: _,
        proxy_batch_write_at,
        health_check_interval: _,
        health_check_concurrency: _,
        enable_public_model_hub: _,
        mcp_allowed_hosts: _,
        mcp_allowed_origins: _,
        public_routes: _,
        enable_jwt_auth: _,
        litellm_jwtauth: _,
        allow_user_auth: _,
        token_rate_limit_type: _,
        user_api_key_cache_ttl: _,
        user_api_key_cache_max_size: _,
        allowed_routes: _,
        use_x_forwarded_for: _,
        allowed_ips: _,
        disable_budget_reservation: _,
        completion_model,
        max_in_flight_requests_per_worker,
        max_queued_requests_per_worker,
        tracing,
        max_parallel_requests,
        global_max_parallel_requests,
        max_response_size_mb,
        background_health_checks: _,
        store_model_in_db: _,
        disable_error_logs,
        use_redis_transaction_buffer,
        use_spend_logs_ledger,
        disable_spend_logs,
        store_prompts_in_spend_logs,
        maximum_spend_logs_retention_period: _,
        maximum_spend_logs_retention_interval: _,
        maximum_autorouter_session_retention_period: _,
        maximum_health_check_retention_period: _,
        maximum_daily_tag_spend_retention_period: _,
        maximum_spend_logs_size: _,
        forward_client_headers_to_llm_api: _,
        cancel_on_disconnect,
        return_raw_model_name: _,
        infer_model_from_keys: _,
        dangerously_permit_weak_or_unset_master_key,
        plugins,
        coordination_redis: _,
        pass_through_endpoints,
        enable_oauth2_auth,
        enable_oauth2_proxy_auth,
        allow_requests_on_db_unavailable,
        allow_client_side_credentials,
        custom_auth,
        litellm_key_header_name,
        required_customer_headers,
        role_permissions,
        enforce_rbac,
        user_header_name: _,
        user_header_mappings: _,
        additional_fields,
        database_url: _,
    } = &config.general_settings;
    // `false` reads as unset: the gateway settles what it serves from deliveries either way.
    let ledger_written_off = use_spend_logs_ledger
        .as_ref()
        .is_some_and(|written| written.valid() == Some(&false));
    let supervised_search_tools = companion == Companion::Python
        && additional_fields
            .get("search_tools")
            .is_some_and(|value| value.is_sequence());
    set!(
        "general_settings.",
        [
            completion_model,
            max_in_flight_requests_per_worker,
            max_queued_requests_per_worker,
            tracing,
            max_parallel_requests,
            global_max_parallel_requests,
            disable_error_logs,
            plugins,
            enable_oauth2_auth,
            enable_oauth2_proxy_auth,
            allow_client_side_credentials,
            custom_auth,
            litellm_key_header_name,
            required_customer_headers,
            role_permissions,
            enforce_rbac,
        ],
        on: [
            cancel_on_disconnect,
            dangerously_permit_weak_or_unset_master_key,
        ],
        by: [
            allow_requests_on_db_unavailable => |on: &bool| *on && companion == Companion::Alone,
            proxy_batch_write_at => unschedulable,
            max_response_size_mb => refuses_every_answer,
            store_prompts_in_spend_logs => stores_prompts,
        ]
    )
    .chain(
        set!("general_settings.", [pass_through_endpoints])
            .filter(move |_| companion == Companion::Alone),
    )
    .chain(
        set!(
            "general_settings.",
            [disable_spend_logs, use_redis_transaction_buffer]
        )
        .filter(move |_| !buffered),
    )
    .chain(
        set!("general_settings.", [use_spend_logs_ledger])
            .filter(move |_| !buffered && !ledger_written_off),
    )
    .chain(other(
        "general_settings.",
        additional_fields
            .keys()
            .filter(move |key| !supervised_search_tools || key.as_str() != "search_tools")
            .filter(|key| !elsewhere::general(key)),
        &HONORED_GENERAL_SETTINGS,
    ))
    .map(|key| to_origin_name(config, key))
}

/// The settings only the Python proxy enforces, which nothing enforces without it.
fn unenforced(config: &Config, companion: Companion) -> impl Iterator<Item = Box<str>> + '_ {
    PythonEnforced::set_in(config)
        .filter(move |_| companion == Companion::Alone)
        .map(|setting| <&str>::from(setting).into())
}

/// A `proxy_batch_write_at` Python cannot schedule: `null`, which fails its startup, or a negative
/// or non-finite number of seconds.
fn unschedulable(set: &Option<Option<f64>>) -> bool {
    set.is_some_and(|seconds| seconds.and_then(crate::periodic::schedulable).is_none())
}

/// Python measures a Messages answer by `sys.getsizeof` of the dict that holds it, which counts the
/// dict and none of its values, so an answer is never as large as a megabyte and only a limit of
/// zero refuses one.
fn refuses_every_answer(limit: &Option<u64>) -> bool {
    *limit == Some(0)
}

/// Python stores prompts only for a `general_settings` value of `True` or `"true"` in any case, which
/// the lax flag reads as on too. Any other value leaves it to `STORE_PROMPTS_IN_SPEND_LOGS`.
fn stores_prompts(value: &Option<Option<bool>>) -> bool {
    *value == Some(Some(true))
}

/// The settings router-core never reads. It reads every other one as Python's router does, and
/// `model` names the ones it serves through a host step the Rust host does not answer, for the
/// groups a request reaches.
/// `optional_pre_call_checks` is honored when it names only the checks it runs itself.
fn router(settings: &RouterSettings) -> impl Iterator<Item = Box<str>> + '_ {
    let RouterSettings {
        routing_strategy: _,
        routing_groups: _,
        retry_policy: _,
        model_group_retry_policy: _,
        allowed_fails_policy: _,
        model_group_affinity_config: _,
        allowed_fails: _,
        cooldown_time: _,
        disable_cooldowns: _,
        num_retries: _,
        timeout: _,
        request_timeout: _,
        retry_after: _,
        fallbacks: _,
        context_window_fallbacks: _,
        content_policy_fallbacks: _,
        default_fallbacks: _,
        max_fallbacks: _,
        model_group_alias: _,
        enable_pre_call_checks: _,
        enable_weighted_failover: _,
        enable_cross_model_group_collision_check: _,
        enable_health_check_routing: _,
        fallback_on_unsupported_params: _,
        enable_tag_filtering,
        optional_pre_call_checks,
        routing_strategy_args,
        max_retries,
        weights,
        tag_routing_prefix,
        redis: _,
        additional_fields,
    } = settings;
    set!(
        "router_settings.",
        [
            routing_strategy_args,
            max_retries,
            weights,
            tag_routing_prefix,
        ],
        on: [enable_tag_filtering],
        by: [optional_pre_call_checks => super::router::checked_by_the_host]
    )
    .chain(other("router_settings.", additional_fields.keys(), &[]))
}

/// A `request_timeout` the Rust call reads otherwise than Python. Python fails every call on
/// text `float()` refuses and keeps zero as a timeout, where the Rust call keeps neither. And
/// the Rust router takes `router_settings.request_timeout` as a timeout of its own, where the
/// Python router derives that value from this setting instead.
fn unkept(config: &Config) -> bool {
    config.litellm_settings.request_timeout.is_some()
        && (crate::boot::request_timeout(&config.litellm_settings).is_none()
            || config.router_settings.request_timeout.is_some())
}

/// A router default written as something other than its type, which Python's router coerces or
/// raises on.
fn is_malformed<T>(setting: &Option<Lenient<T>>) -> bool {
    setting
        .as_ref()
        .is_some_and(|written| written.valid().is_none())
}

/// Whether signing in can create a user, whom Python gives the `default_internal_user_params`.
fn creates_users(general: &GeneralSettings) -> bool {
    general.enable_jwt_auth
        && general
            .litellm_jwtauth
            .as_ref()
            .is_some_and(|jwt| jwt.user_id_upsert)
}

/// A per-model limit that borrows a model's idle capacity, which the dynamic rate limiter holds
/// tokens for before the call. The Rust app serves no caller that holds one.
fn borrows(settings: &Option<PriorityReservationSettings>) -> bool {
    settings.as_ref().is_some_and(|settings| {
        !settings
            .model_limit_borrowing_config
            .borrow_idle_capacity
            .is_empty()
    })
}

/// `drop_params` and `reasoning_auto_summary` are honored whichever of the config and its
/// variable set them, `include_cost_in_streaming_usage` as the config sets it, `request_timeout`
/// unless it is [`unkept`], the retry counts and fallback lists as `boot::router_config` layers
/// them under `router_settings`, `modify_params` unless a response cache keys the answer, and `use_chat_completions_url_for_anthropic_messages` is
/// [`messages_only`]. The three callback lists are left to [`registration::unserved`]. The
/// dynamic rate limiter reads
/// `priority_reservation` and its settings, and the `s3_callback_params` of `s3_v2` are honored
/// unless [`s3_log::python_hosted`] names them. The Prometheus logger reads
/// `prometheus_emit_stream_label` unless it is written as a value `lax_bool` reads as on and the
/// proxy's `is True` as off, where the two would label the same requests differently, and
/// `callbacks::payloads` reads `turn_off_message_logging` and `strip_base64_files_from_logs` under
/// the same condition.
/// `default_internal_user_params` is named only when a call can create a user. The others the Rust
/// app does not read only shape another route or the UI, as [`elsewhere::litellm`] lists.
fn litellm(config: &Config) -> impl Iterator<Item = Box<str>> + '_ {
    let LiteLlmSettings {
        ssl_verify: _,
        ssl_certificate: _,
        ssl_security_level: _,
        ssl_ecdh_curve: _,
        force_ipv4: _,
        http2: _,
        aiohttp_trust_env: _,
        disable_aiohttp_trust_env: _,
        disable_aiohttp_transport: _,
        drop_params: _,
        include_cost_in_streaming_usage: _,
        reasoning_auto_summary: _,
        json_logs: _,
        set_verbose: _,
        require_auth_for_metrics_endpoint: _,
        prometheus_emit_stream_label,
        turn_off_message_logging,
        prometheus_initialize_budget_metrics,
        prometheus_exclude_metrics: _,
        prometheus_exclude_labels: _,
        enable_redis_auth_cache: _,
        store_audit_logs: _,
        strip_base64_files_from_logs,
        use_chat_completions_url_for_anthropic_messages: _,
        route_all_chat_openai_to_responses: _,
        gemini_live_defer_setup: _,
        return_response_headers: _,
        blog_posts_url: _,
        autorouter_presets_url: _,
        priority_reservation: _,
        priority_reservation_settings,
        cost_discount_config: _,
        modify_params,
        enable_anthropic_prompt_caching: _,
        request_timeout,
        num_retries,
        max_fallbacks,
        allowed_fails,
        fallbacks,
        context_window_fallbacks,
        content_policy_fallbacks,
        default_fallbacks,
        cache: _,
        cache_params: _,
        callbacks: _,
        success_callback: _,
        failure_callback: _,
        service_callback,
        anthropic_prompt_caching_ttl: _,
        model_cost_map_url,
        anthropic_beta_headers_url,
        additional_fields,
    } = &config.litellm_settings;
    set!(
        "litellm_settings.",
        [
            anthropic_beta_headers_url,
        ],
        by: [
            priority_reservation_settings => borrows,
            request_timeout => |_| unkept(config),
            num_retries => is_malformed,
            max_fallbacks => is_malformed,
            allowed_fails => is_malformed,
            fallbacks => is_malformed,
            context_window_fallbacks => is_malformed,
            content_policy_fallbacks => is_malformed,
            default_fallbacks => is_malformed,
            model_cost_map_url => |url: &Option<_>| url.is_some() && !set_by_its_variable(config),
            prometheus_initialize_budget_metrics => |flag: &Option<Lenient<bool>>| {
                flag.as_ref().is_some_and(|value| value.valid() != Some(&false))
            },
            strip_base64_files_from_logs => |flag: &Option<IsTrueFlag>| {
                flag.is_some_and(IsTrueFlag::is_on_only_by_lax_bool)
            },
            prometheus_emit_stream_label => |flag: &Option<IsTrueFlag>| {
                flag.is_some_and(IsTrueFlag::is_on_only_by_lax_bool)
            },
            modify_params => |flag: &Option<IsTrueFlag>| {
                flag.is_some_and(|flag| {
                    flag.is_on_only_by_lax_bool()
                        || flag.is_on() && response_cache_is_set(&config.litellm_settings)
                })
            },
            turn_off_message_logging => |flag: &Option<IsTrueFlag>| {
                flag.is_some_and(IsTrueFlag::is_on_only_by_lax_bool)
            },
            service_callback => |callbacks: &Option<Value>| {
                callbacks.is_some() && !services::is_prometheus_system_alone(callbacks.as_ref())
            }
        ]
    )
    .chain(response_cache(&config.litellm_settings))
    .chain(other(
        "litellm_settings.",
        additional_fields
            .keys()
            .filter(|key| !elsewhere::litellm(key))
            .filter(|key| *key != NEW_USER_PARAMS || creates_users(&config.general_settings)),
        &[s3_log::PARAMS],
    ))
    .map(|key| to_origin_name(config, key))
}

/// Python keys a cached answer by the `max_tokens` the client sent, before `modify_params` lowers
/// it, and the Rust app by the one it sends.
fn response_cache_is_set(settings: &LiteLlmSettings) -> bool {
    settings.response_cache().is_some()
}

/// A `type: redis` cache, which `cache: true` alone is too, and a `type: local` one are served by
/// `redis::response_caching`, unless a value in `cache_params` is not read as `litellm.Cache`
/// reads it. Any other cache type is Python's.
fn response_cache(settings: &LiteLlmSettings) -> Option<Box<str>> {
    let read = match &*settings.response_cache()? {
        CacheSettings::Redis(redis) => redis.response_cache(),
        CacheSettings::Local(local) => local.response_cache(),
        CacheSettings::Other(_) => return Some("litellm_settings.cache_params".into()),
    };
    read.err()
        .map(|Unread(key)| format!("litellm_settings.cache_params.{key}").into())
}

/// The sections that only set up routes Python serves are honored beside it and refused without it,
/// since nothing would serve them. `sandbox_tools` is read by the code interpreter callback alone,
/// which is refused over its own name. `assistant_settings` only logs a warning, since its routes
/// are gone. A callback that logs headers refuses `mcp_servers` in [`forwarded_mcp_headers`].
fn sections(config: &Config, companion: Companion) -> impl Iterator<Item = Box<str>> + '_ {
    let Config {
        model_list: _,
        general_settings: _,
        router_settings: _,
        litellm_settings: _,
        environment_variables: _,
        include: _,
        origins: _,
        callback_settings,
        assistant_settings: _,
        default_vertex_config,
        mcp_servers,
        credential_list: _,
        unfilled_credentials: _,
        guardrails,
        prompts,
        sandbox_tools,
        search_tools,
        files_settings,
        finetune_settings,
        mcp_tools,
        vector_store_registry,
        worker_registry,
        agents,
        agent_list,
        policies,
        policy_attachments,
        additional_fields,
    } = config;
    set!(
        "",
        [
            callback_settings,
            guardrails,
            prompts,
            vector_store_registry,
            agents,
            agent_list,
            policies,
            policy_attachments,
        ]
    )
    .chain(
        set!(
            "",
            [
                default_vertex_config,
                mcp_servers,
                sandbox_tools,
                search_tools,
                files_settings,
                finetune_settings,
                mcp_tools,
                worker_registry,
            ]
        )
        .filter(move |_| companion == Companion::Alone),
    )
    .chain(other(
        "",
        additional_fields
            .iter()
            .filter(|(key, written)| {
                key.as_str() != LOGGING_SETTINGS || starts_an_access_log(written)
            })
            .map(|(key, _)| key),
        &[],
    ))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::McpServers;

    fn found(config: &Config) -> Vec<String> {
        unhonored_settings(config, &Environment::default(), Companion::Python, false)
            .map(String::from)
            .collect()
    }

    fn written(yaml: &str) -> Vec<String> {
        found(&Config::from_yaml(yaml).unwrap())
    }

    #[rstest]
    #[case::messages("/v1/messages", "", true)]
    #[case::alias("/messages", "", true)]
    #[case::other_endpoint("/v1/responses", "", false)]
    #[case::ledger_written_off("/v1/messages", "  use_spend_logs_ledger: false", true)]
    #[case::unsupported_ledger_value("/v1/messages", "  use_spend_logs_ledger: 'false'", false)]
    #[case::unsupported_log_value("/v1/messages", "  disable_spend_logs: null", false)]
    #[case::other_setting("/v1/messages", "  custom_auth: my.auth", false)]
    fn buffered_accounting_only_admits_messages_the_writer_can_handle(
        #[case] path: &str,
        #[case] extra: &str,
        #[case] admitted: bool,
    ) {
        let yaml = format!("general_settings:\n  use_redis_transaction_buffer: true\n{extra}");
        let config = Config::from_yaml(&yaml).unwrap();
        let admit = Admit {
            spend: config.general_settings.spend().unwrap_or_default(),
            companion: Companion::Python,
            ..Admit::over(&config, vec![])
        };
        let (request, ()) = axum::http::Request::builder()
            .uri(path)
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(settings(&admit, &request).is_none(), admitted);
    }

    #[rstest]
    #[case::unset("{}", true)]
    #[case::written_off("{use_spend_logs_ledger: false}", true)]
    #[case::written_on("{use_spend_logs_ledger: true}", false)]
    fn an_unbuffered_ledger_flag_written_off_reads_as_unset(
        #[case] asked: &str,
        #[case] admitted: bool,
    ) {
        let config = Config::from_yaml(&format!("general_settings: {asked}")).unwrap();
        let admit = Admit {
            spend: config.general_settings.spend().unwrap(),
            companion: Companion::Python,
            ..Admit::over(&config, vec![])
        };
        let (request, ()) = axum::http::Request::post("/v1/messages")
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(settings(&admit, &request).is_none(), admitted);
    }

    #[rstest]
    #[case::unread_ledger_flag(
        "{use_redis_transaction_buffer: true, use_spend_logs_ledger: 'false'}",
        "{use_redis_transaction_buffer: true}",
        "general_settings.use_spend_logs_ledger"
    )]
    #[case::buffer_the_writer_lacks(
        "{use_redis_transaction_buffer: true}",
        "{}",
        "general_settings.use_redis_transaction_buffer"
    )]
    #[case::logs_turned_off_by_a_reload(
        "{use_redis_transaction_buffer: true, disable_spend_logs: true}",
        "{use_redis_transaction_buffer: true}",
        "general_settings.disable_spend_logs"
    )]
    fn a_spend_setting_the_writer_does_not_carry_out_is_refused_by_its_own_key(
        #[case] asked: &str,
        #[case] running: &str,
        #[case] over: &str,
    ) {
        let config = Config::from_yaml(&format!("general_settings: {asked}")).unwrap();
        let running = Config::from_yaml(&format!("general_settings: {running}")).unwrap();
        let admit = Admit {
            spend: running.general_settings.spend().unwrap(),
            companion: Companion::Python,
            ..Admit::over(&config, vec![])
        };
        let (request, ()) = axum::http::Request::post("/v1/messages")
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(
            settings(&admit, &request),
            Some(Reason::new(Refused::Settings, over))
        );
    }

    #[rstest]
    #[case::s3_v2_beside_a_forwarding_server(
        "litellm_settings:\n  callbacks: [s3_v2]\n",
        McpServers::with_forwards_headers(true),
        Some("LiteLLM_MCPServerTable.extra_headers")
    )]
    #[case::s3_v2_beside_servers_forwarding_nothing(
        "litellm_settings:\n  callbacks: [s3_v2]\n",
        McpServers::with_forwards_headers(false),
        None
    )]
    #[case::s3_v2_over_a_database_the_gateway_cannot_read(
        "litellm_settings:\n  callbacks: [s3_v2]\n",
        McpServers::unread(),
        Some("LiteLLM_MCPServerTable.extra_headers")
    )]
    #[case::s3_v2_with_no_database(
        "litellm_settings:\n  callbacks: [s3_v2]\n",
        McpServers::default(),
        None
    )]
    #[case::no_s3_v2("model_list: []\n", McpServers::with_forwards_headers(true), None)]
    #[case::stored_servers_left_out(
        "litellm_settings:\n  callbacks: [s3_v2]\ngeneral_settings:\n  supported_db_objects: [models]\n",
        McpServers::with_forwards_headers(true),
        None
    )]
    #[case::s3_v2_beside_a_config_server_forwarding_a_header(
        "litellm_settings: {callbacks: [s3_v2]}\nmcp_servers: {docs: {url: https://mcp.example}, code: {url: https://mcp.example, extra_headers: [Authorization, x-code-token]}}\n",
        McpServers::default(),
        Some("mcp_servers.extra_headers")
    )]
    #[case::s3_v2_beside_a_config_server_with_headers_it_does_not_list(
        "litellm_settings: {callbacks: [s3_v2]}\nmcp_servers: {code: {url: https://mcp.example, extra_headers: x-code-token}}\n",
        McpServers::default(),
        Some("mcp_servers.extra_headers")
    )]
    #[case::s3_v2_beside_a_config_server_forwarding_authorization(
        "litellm_settings: {callbacks: [s3_v2]}\nmcp_servers: {code: {url: https://mcp.example, extra_headers: [Authorization]}, docs: {url: https://mcp.example, extra_headers: null}}\n",
        McpServers::default(),
        None
    )]
    #[case::a_config_server_forwarding_a_header_nothing_logs(
        "mcp_servers: {code: {url: https://mcp.example, extra_headers: [x-code-token]}}\n",
        McpServers::default(),
        None
    )]
    #[case::s3_v2_beside_a_renamed_mcp_credential_header(
        "litellm_settings: {callbacks: [s3_v2]}\ngeneral_settings: {mcp_client_side_auth_header_name: x-tool-token}\n",
        McpServers::default(),
        Some("general_settings.mcp_client_side_auth_header_name")
    )]
    #[case::a_renamed_mcp_credential_header_nothing_logs(
        "general_settings: {mcp_client_side_auth_header_name: x-tool-token}\n",
        McpServers::default(),
        None
    )]
    fn a_header_that_is_an_mcp_credential_sends_s3_v2_to_python(
        #[case] yaml: &str,
        #[case] mcp_servers: McpServers,
        #[case] over: Option<&str>,
    ) {
        let admit = Admit {
            mcp_servers,
            ..Admit::over(&Config::from_yaml(yaml).unwrap(), vec![])
        };
        assert_eq!(forwarded_mcp_headers(&admit).as_deref(), over);
    }

    #[rstest]
    #[case::a_typed_setting(
        "general_settings:\n  custom_auth: my.auth\n",
        "general_settings.custom_auth"
    )]
    #[case::required_customer_headers(
        "general_settings:\n  required_customer_headers: [X-Tenant-ID]\n",
        "general_settings.required_customer_headers"
    )]
    #[case::proxy_batch_write_at_is_null(
        "general_settings:\n  proxy_batch_write_at: null\n",
        "general_settings.proxy_batch_write_at"
    )]
    #[case::proxy_batch_write_at_is_negative(
        "general_settings:\n  proxy_batch_write_at: -1\n",
        "general_settings.proxy_batch_write_at"
    )]
    #[case::proxy_batch_write_at_is_infinite(
        "general_settings:\n  proxy_batch_write_at: .inf\n",
        "general_settings.proxy_batch_write_at"
    )]
    #[case::disable_error_logs_is_false(
        "general_settings:\n  disable_error_logs: false\n",
        "general_settings.disable_error_logs"
    )]
    #[case::disable_error_logs_is_false_text(
        "general_settings:\n  disable_error_logs: \"false\"\n",
        "general_settings.disable_error_logs"
    )]
    #[case::disable_error_logs_is_invalid_text(
        "general_settings:\n  disable_error_logs: \"invalid\"\n",
        "general_settings.disable_error_logs"
    )]
    #[case::store_prompts_in_spend_logs_is_true_text(
        "general_settings:\n  store_prompts_in_spend_logs: \"TRUE\"\n",
        "general_settings.store_prompts_in_spend_logs"
    )]
    #[case::store_prompts_in_spend_logs_is_one(
        "general_settings:\n  store_prompts_in_spend_logs: 1\n",
        "general_settings.store_prompts_in_spend_logs"
    )]
    #[case::prometheus_emit_stream_label_is_true_text(
        "litellm_settings:\n  prometheus_emit_stream_label: \"true\"\n",
        "litellm_settings.prometheus_emit_stream_label"
    )]
    #[case::turn_off_message_logging_is_text(
        "litellm_settings:\n  turn_off_message_logging: \"true\"\n",
        "litellm_settings.turn_off_message_logging"
    )]
    #[case::prometheus_emit_stream_label_is_one(
        "litellm_settings:\n  prometheus_emit_stream_label: 1\n",
        "litellm_settings.prometheus_emit_stream_label"
    )]
    #[case::metrics_pushed_over_otlp(
        "litellm_settings:\n  prometheus_metrics_export_mode: otlp\n",
        "litellm_settings.prometheus_metrics_export_mode"
    )]
    #[case::metrics_pushed_and_scraped(
        "litellm_settings:\n  prometheus_metrics_export_mode: both\n",
        "litellm_settings.prometheus_metrics_export_mode"
    )]
    #[case::use_redis_transaction_buffer_is_false(
        "general_settings:\n  use_redis_transaction_buffer: false\n",
        "general_settings.use_redis_transaction_buffer"
    )]
    #[case::use_redis_transaction_buffer_is_true_text(
        "general_settings:\n  use_redis_transaction_buffer: \"yes\"\n",
        "general_settings.use_redis_transaction_buffer"
    )]
    #[case::use_redis_transaction_buffer_is_invalid_text(
        "general_settings:\n  use_redis_transaction_buffer: \"invalid\"\n",
        "general_settings.use_redis_transaction_buffer"
    )]
    #[case::use_redis_transaction_buffer_is_null(
        "general_settings:\n  use_redis_transaction_buffer: null\n",
        "general_settings.use_redis_transaction_buffer"
    )]
    #[case::a_flag_the_proxy_defaults_off(
        "general_settings:\n  cancel_on_disconnect: true\n",
        "general_settings.cancel_on_disconnect"
    )]
    #[case::forwarding_provider_auth_headers_beside_client_headers(
        "general_settings:\n  forward_client_headers_to_llm_api: true\n  forward_llm_provider_auth_headers: true\n",
        "general_settings.forward_llm_provider_auth_headers"
    )]
    #[case::forwarding_provider_auth_headers_from_litellm_settings(
        "general_settings:\n  forward_client_headers_to_llm_api: true\nlitellm_settings:\n  forward_llm_provider_auth_headers: true\n",
        "litellm_settings.forward_llm_provider_auth_headers"
    )]
    #[case::a_custom_litellm_key_header_beside_client_headers(
        "general_settings:\n  forward_client_headers_to_llm_api: true\n  litellm_key_header_name: x-my-key\n",
        "general_settings.litellm_key_header_name"
    )]
    #[case::user_information_headers_beside_client_headers(
        "general_settings:\n  forward_client_headers_to_llm_api: true\nlitellm_settings:\n  add_user_information_to_llm_headers: true\n",
        "litellm_settings.add_user_information_to_llm_headers"
    )]
    #[case::client_headers_forwarded_by_model_group(
        "litellm_settings:\n  model_group_settings:\n    forward_client_headers_to_llm_api: [claude]\n",
        "litellm_settings.model_group_settings"
    )]
    #[case::a_response_size_limit_of_zero(
        "general_settings:\n  max_response_size_mb: 0\n",
        "general_settings.max_response_size_mb"
    )]
    #[case::strip_base64_files_from_logs_is_text(
        "litellm_settings:\n  strip_base64_files_from_logs: \"true\"\n",
        "litellm_settings.strip_base64_files_from_logs"
    )]
    #[case::a_flag_the_config_spells_as_text(
        "litellm_settings:\n  modify_params: \"true\"\n",
        "litellm_settings.modify_params"
    )]
    #[case::modify_params_beside_a_response_cache(
        "litellm_settings:\n  modify_params: true\n  cache: true\n  cache_params: {type: redis, host: localhost, port: 6379}\n",
        "litellm_settings.modify_params"
    )]
    #[case::a_key_the_config_types_do_not_name(
        "router_settings:\n  provider_budget_config: {}\n",
        "router_settings.provider_budget_config"
    )]
    #[case::the_pass_through_timeout_a_messages_call_falls_back_to(
        "general_settings:\n  pass_through_request_timeout: 30\n",
        "general_settings.pass_through_request_timeout"
    )]
    #[case::an_unknown_general_setting_beside_the_encryption_algorithm(
        "general_settings:\n  encryption_algorithm: aes-256-gcm\n  future_setting: true\n",
        "general_settings.future_setting"
    )]
    #[case::a_safeguards_classifier_the_proxy_runs(
        "general_settings:\n  safeguards_classifier_model: gpt-classifier\n",
        "general_settings.safeguards_classifier_model"
    )]
    #[case::a_pre_call_check_the_host_runs(
        "router_settings:\n  optional_pre_call_checks: [enforce_model_rate_limits, prompt_caching]\n",
        "router_settings.optional_pre_call_checks"
    )]
    #[case::a_default_end_user_budget(
        "litellm_settings:\n  max_end_user_budget_id: b-1\n",
        "litellm_settings.max_end_user_budget_id"
    )]
    #[case::end_users_checked_against_the_database(
        "litellm_settings:\n  validate_end_user_id_in_db: true\n",
        "litellm_settings.validate_end_user_id_in_db"
    )]
    #[case::end_user_cost_tracking_turned_off(
        "litellm_settings:\n  disable_end_user_cost_tracking: true\n",
        "litellm_settings.disable_end_user_cost_tracking"
    )]
    #[case::a_section_the_config_types_do_not_name("future_section: {}\n", "future_section")]
    #[case::an_access_log_level(
        "logging_settings: {facilities: {access: INFO}}\n",
        "logging_settings"
    )]
    #[case::a_level_the_access_log_falls_back_to(
        "logging_settings: {level: WARNING}\n",
        "logging_settings"
    )]
    #[case::a_log_facility_there_is_none_of(
        "logging_settings: {facilities: {audit: INFO}}\n",
        "logging_settings"
    )]
    #[case::a_log_level_there_is_none_of(
        "logging_settings: {facilities: {proxy: TRACE}}\n",
        "logging_settings"
    )]
    #[case::a_logging_setting_there_is_none_of(
        "logging_settings: {format: json}\n",
        "logging_settings"
    )]
    #[case::log_facilities_written_with_no_value(
        "logging_settings: {facilities: null}\n",
        "logging_settings"
    )]
    #[case::logging_settings_that_are_no_mapping("logging_settings: DEBUG\n", "logging_settings")]
    #[case::vector_stores_refused_until_granted(
        "general_settings: {vector_store_deny_by_default: true}\n",
        "general_settings.vector_store_deny_by_default"
    )]
    #[case::an_openai_org_header_passed_on(
        "general_settings: {forward_openai_org_id: true}\n",
        "general_settings.forward_openai_org_id"
    )]
    #[case::a_callback_beside_the_dynamic_rate_limiter(
        "litellm_settings:\n  callbacks: [dynamic_rate_limiter_v3, langfuse]\n",
        "litellm_settings.callbacks"
    )]
    #[case::a_callback_beside_s3_v2(
        "litellm_settings:\n  callbacks: [s3_v2, langfuse]\n",
        "litellm_settings.callbacks"
    )]
    #[case::s3_v2_stripping_base64_files(
        "litellm_settings:\n  callbacks: [s3_v2]\n  s3_callback_params:\n    s3_bucket_name: logs\n    s3_strip_base64_files: true\n",
        "litellm_settings.s3_callback_params.s3_strip_base64_files"
    )]
    #[case::s3_v2_with_a_web_identity_token(
        "litellm_settings:\n  callbacks: [s3_v2]\n  s3_callback_params:\n    s3_aws_web_identity_token: oidc/google/aud\n",
        "litellm_settings.s3_callback_params.s3_aws_web_identity_token"
    )]
    #[case::s3_v2_verifying_tls_its_own_way(
        "litellm_settings:\n  callbacks: [s3_v2]\n  s3_callback_params:\n    s3_verify: /etc/ca.pem\n",
        "litellm_settings.s3_callback_params.s3_verify"
    )]
    #[case::s3_v2_with_params_that_are_no_mapping(
        "litellm_settings:\n  callbacks: [s3_v2]\n  s3_callback_params: logs\n",
        "litellm_settings.s3_callback_params"
    )]
    #[case::a_request_timeout_float_refuses(
        "litellm_settings:\n  request_timeout: soon\n",
        "litellm_settings.request_timeout"
    )]
    #[case::no_request_timeout_at_all(
        "litellm_settings:\n  request_timeout: 0\n",
        "litellm_settings.request_timeout"
    )]
    #[case::a_request_timeout_beside_the_routers_request_timeout(
        "litellm_settings:\n  request_timeout: 30\nrouter_settings:\n  request_timeout: 10\n",
        "litellm_settings.request_timeout"
    )]
    fn a_setting_the_rust_app_does_not_honor_is_named(#[case] yaml: &str, #[case] setting: &str) {
        assert_eq!(written(yaml), [setting]);
    }

    #[rstest]
    fn new_general_settings_fields_default_to_honored_absence() {
        assert_eq!(written("general_settings: {}\n"), Vec::<String>::new());
    }

    #[rstest]
    #[case::reasoning_auto_summary_as_text(
        "litellm_settings:\n  reasoning_auto_summary: \"false\"\n"
    )]
    #[case::a_request_timeout("litellm_settings:\n  request_timeout: 30\n")]
    #[case::a_request_timeout_as_text("litellm_settings:\n  request_timeout: \"2.5\"\n")]
    #[case::the_routers_timeout_alone("router_settings:\n  timeout: 10\n")]
    #[case::a_request_timeout_beside_the_routers_timeout(
        "litellm_settings:\n  request_timeout: 30\nrouter_settings:\n  timeout: 10\n"
    )]
    #[case::client_headers_forwarded(
        "general_settings:\n  forward_client_headers_to_llm_api: true\n"
    )]
    #[case::client_headers_left_unforwarded(
        "general_settings:\n  forward_client_headers_to_llm_api: false\n"
    )]
    #[case::response_headers_on("litellm_settings:\n  return_response_headers: true\n")]
    #[case::response_headers_off("litellm_settings:\n  return_response_headers: false\n")]
    #[case::response_headers_on_as_text("litellm_settings:\n  return_response_headers: \"True\"\n")]
    #[case::response_headers_off_as_text(
        "litellm_settings:\n  return_response_headers: \"false\"\n"
    )]
    #[case::s3_v2_alone("litellm_settings:\n  callbacks: [s3_v2]\n")]
    #[case::s3_v2_beside_the_dynamic_rate_limiter(
        "litellm_settings:\n  callbacks: [dynamic_rate_limiter_v3, s3_v2]\n"
    )]
    #[case::s3_v2_with_the_params_its_sink_reads(
        "litellm_settings:\n  callbacks: [s3_v2]\n  s3_callback_params:\n    s3_bucket_name: logs\n    s3_region_name: us-east-1\n    s3_path: team\n    s3_use_key_prefix: true\n    s3_log_prompts_only: true\n    s3_partition_granularity: hour\n"
    )]
    fn a_messages_setting_the_rust_call_reads_as_python_does_is_not_named(#[case] yaml: &str) {
        assert_eq!(written(yaml), Vec::<String>::new());
    }

    #[rstest]
    #[case::quiet_facilities(
        "logging_settings: {level: null, facilities: {proxy: debug, database: ERROR, router: INFO, sdk: WARNING, server: Critical}}\n"
    )]
    #[case::no_facilities("logging_settings: {facilities: {}}\n")]
    #[case::nothing("logging_settings: {}\n")]
    #[case::no_value("logging_settings:\n")]
    fn log_levels_that_start_no_access_log_are_not_named(#[case] yaml: &str) {
        assert_eq!(written(yaml), Vec::<String>::new());
    }

    #[rstest]
    #[case::beside_python(Companion::Python, vec![])]
    #[case::alone(Companion::Alone, vec!["general_settings.ldap_sync"])]
    fn the_ldap_sync_is_named_only_without_python_to_run_it(
        #[case] companion: Companion,
        #[case] named: Vec<&str>,
    ) {
        let config = Config::from_yaml("general_settings: {ldap_sync: {enabled: true}}\n").unwrap();

        assert_eq!(
            unhonored_settings(&config, &Environment::default(), companion, false)
                .map(String::from)
                .collect::<Vec<_>>(),
            named
        );
    }

    #[rstest]
    #[case::whole_seconds("60")]
    #[case::fractional_seconds("0.5")]
    #[case::zero("0")]
    fn a_batch_write_interval_python_schedules_is_not_named(#[case] seconds: &str) {
        assert_eq!(
            written(&format!(
                "general_settings:\n  proxy_batch_write_at: {seconds}\n"
            )),
            Vec::<String>::new()
        );
    }

    #[rstest]
    fn a_flag_written_off_is_not_named() {
        let yaml = "litellm_settings:\n  cache: false\n  modify_params: false\n  strip_base64_files_from_logs: false\n  use_chat_completions_url_for_anthropic_messages: false\n  prometheus_emit_stream_label: \"false\"\ngeneral_settings:\n  enable_oauth2_auth: false\n  enforce_rbac: false\n  cancel_on_disconnect: false\n  return_raw_model_name: false\n";

        assert_eq!(
            (
                written(yaml),
                messages_only(&Config::from_yaml(yaml).unwrap())
            ),
            (vec![], None)
        );
    }

    #[rstest]
    #[case::false_("false")]
    #[case::false_text("\"false\"")]
    #[case::zero("0")]
    #[case::null("null")]
    #[case::a_word_that_is_no_flag("\"maybe\"")]
    fn prompts_kept_out_of_spend_logs_are_honored(#[case] value: &str) {
        assert_eq!(
            written(&format!(
                "general_settings:\n  store_prompts_in_spend_logs: {value}\n"
            )),
            Vec::<String>::new()
        );
    }

    #[rstest]
    #[case::on("true", vec!["STORE_PROMPTS_IN_SPEND_LOGS"])]
    #[case::on_as_any_case(" True ", vec!["STORE_PROMPTS_IN_SPEND_LOGS"])]
    #[case::off("false", vec![])]
    fn the_prompt_storage_variable_is_named_when_on(
        #[case] value: &'static str,
        #[case] named: Vec<&str>,
    ) {
        let lookup =
            move |name: &str| (name == "STORE_PROMPTS_IN_SPEND_LOGS").then(|| value.to_owned());
        let config =
            Config::from_yaml("general_settings:\n  store_prompts_in_spend_logs: false\n").unwrap();

        assert_eq!(
            unhonored_settings(
                &config,
                &Environment::read(&lookup).unwrap(),
                Companion::Python,
                false,
            )
            .map(String::from)
            .collect::<Vec<_>>(),
            named
        );
    }

    #[rstest]
    #[case::aes_256_gcm("aes-256-gcm")]
    #[case::xsalsa20_poly1305("xsalsa20-poly1305")]
    fn the_encryption_algorithm_python_writes_with_is_honored(#[case] algorithm: &str) {
        assert_eq!(
            written(&format!(
                "general_settings:\n  encryption_algorithm: {algorithm}\n"
            )),
            Vec::<String>::new()
        );
    }

    #[rstest]
    #[case::search("search_tools: [{search_tool_name: docs}]", "search_tools")]
    #[case::mcp_servers("mcp_servers: {docs: {url: https://mcp.example}}", "mcp_servers")]
    #[case::mcp_tools("mcp_tools: [{name: clock}]", "mcp_tools")]
    #[case::sandbox_tools("sandbox_tools: [{sandbox_tool_name: py}]", "sandbox_tools")]
    #[case::files("files_settings: [{custom_llm_provider: openai}]", "files_settings")]
    #[case::fine_tuning(
        "finetune_settings: [{custom_llm_provider: openai}]",
        "finetune_settings"
    )]
    #[case::vertex_pass_through(
        "default_vertex_config: {vertex_project: p}",
        "default_vertex_config"
    )]
    #[case::workers("worker_registry: [{worker_id: w}]", "worker_registry")]
    #[case::pass_through(
        "general_settings: {pass_through_endpoints: [{path: /external, target: https://upstream.invalid}]}",
        "general_settings.pass_through_endpoints"
    )]
    fn standalone_refuses_registrations_served_by_python(#[case] yaml: &str, #[case] name: &str) {
        let config = Config::from_yaml(yaml).unwrap();
        let admit = Admit::over(&config, vec![]);
        let (request, _) = axum::http::Request::post("/v1/messages")
            .body(())
            .unwrap()
            .into_parts();
        assert_eq!(
            settings(&admit, &request),
            Some(Reason::new(Refused::Settings, name))
        );
    }

    #[rstest]
    fn a_setting_the_proxy_reads_only_for_messages_is_named_only_for_that_route() {
        let config = Config::from_yaml(
            "litellm_settings:\n  use_chat_completions_url_for_anthropic_messages: true\n",
        )
        .unwrap();

        assert_eq!(
            (found(&config), messages_only(&config).as_deref()),
            (
                vec![],
                Some("litellm_settings.use_chat_completions_url_for_anthropic_messages")
            )
        );
    }

    fn set_by(variable: &'static str, value: &'static str) -> Config {
        let lookup = move |name: &str| (name == variable).then(|| value.to_owned());
        Config::default()
            .with_environment(&lookup)
            .with_process_environment(&lookup)
    }

    #[rstest]
    fn a_setting_the_environment_set_is_named_by_its_variable() {
        let variable = "LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES";
        assert_eq!(
            messages_only(&set_by(variable, "true")).as_deref(),
            Some(variable)
        );
    }

    #[rstest]
    #[case::drop_params("LITELLM_DROP_PARAMS")]
    #[case::modify_params("LITELLM_MODIFY_PARAMS")]
    fn a_setting_the_rust_app_honors_is_honored_when_the_environment_set_it(
        #[case] variable: &'static str,
    ) {
        assert_eq!(found(&set_by(variable, "true")), Vec::<String>::new());
    }

    #[rstest]
    #[case::reasoning_auto_summary("LITELLM_REASONING_AUTO_SUMMARY", "yes", None)]
    #[case::a_request_timeout("REQUEST_TIMEOUT", "30", None)]
    #[case::a_request_timeout_float_refuses("REQUEST_TIMEOUT", "soon", None)]
    #[case::no_request_timeout_at_all("REQUEST_TIMEOUT", "0", Some("REQUEST_TIMEOUT"))]
    fn a_messages_setting_its_variable_set_is_named_by_it_only_where_the_rust_call_differs(
        #[case] variable: &'static str,
        #[case] value: &'static str,
        #[case] named: Option<&str>,
    ) {
        assert_eq!(
            found(&set_by(variable, value)),
            named.into_iter().collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::by_its_variable(
        set_by("LITELLM_MODEL_COST_MAP_URL", "https://cost-map.test/map.json"),
        &[]
    )]
    #[case::in_the_config(
        Config::from_yaml("litellm_settings:\n  model_cost_map_url: https://cost-map.test/map.json\n")
            .unwrap(),
        &["litellm_settings.model_cost_map_url"]
    )]
    fn the_cost_map_url_is_honored_only_where_the_proxy_fetches_at_boot_from(
        #[case] config: Config,
        #[case] named: &[&str],
    ) {
        assert_eq!(found(&config), named);
    }

    const PYTHON_ENFORCED: &str = "general_settings:\n  maximum_spend_logs_retention_period: 0\n  \
                                   maximum_spend_logs_retention_interval: 1d\n";

    const NOTHING_TO_ENFORCE: &str = "general_settings:\n  maximum_spend_logs_retention_interval: 1d\n  \
                                      maximum_spend_logs_cleanup_cron: 0 3 * * *\n  \
                                      maximum_spend_logs_cleanup_target_size: 5GB\n\
                                      litellm_settings:\n  store_audit_logs: true\n";

    #[rstest]
    #[case::beside_python(Companion::Python, PYTHON_ENFORCED, vec![])]
    #[case::alone(
        Companion::Alone,
        PYTHON_ENFORCED,
        vec!["general_settings.maximum_spend_logs_retention_period"]
    )]
    #[case::alone_with_nothing_to_enforce(Companion::Alone, NOTHING_TO_ENFORCE, vec![])]
    fn settings_python_enforces_are_named_only_without_python_to_enforce_them(
        #[case] companion: Companion,
        #[case] yaml: &str,
        #[case] named: Vec<&str>,
    ) {
        assert_eq!(
            unhonored_settings(
                &Config::from_yaml(yaml).unwrap(),
                &Environment::default(),
                companion,
                false,
            )
            .map(String::from)
            .collect::<Vec<_>>(),
            named
        );
    }

    #[rstest]
    fn a_variable_holding_a_word_that_is_no_flag_is_named() {
        assert_eq!(
            found(&set_by("LITELLM_DROP_PARAMS", "maybe")),
            ["LITELLM_DROP_PARAMS"]
        );
    }

    #[rstest]
    #[case::for_s3_v2("litellm_settings:\n  callbacks: [s3_v2]\n", vec!["AWS_WEB_IDENTITY_TOKEN"])]
    #[case::without_s3_v2("model_list: []\n", vec![])]
    fn a_web_identity_token_in_the_environment_sends_only_s3_v2_to_python(
        #[case] yaml: &str,
        #[case] named: Vec<&str>,
    ) {
        let environment = Environment {
            aws_web_identity_token: Some("oidc/google/aud".into()),
            ..Environment::default()
        };

        assert_eq!(
            unhonored_settings(
                &Config::from_yaml(yaml).unwrap(),
                &environment,
                Companion::Python,
                false,
            )
            .map(String::from)
            .collect::<Vec<_>>(),
            named
        );
    }

    #[rstest]
    fn a_variable_no_config_key_sets_is_named_as_the_variable() {
        let environment = Environment {
            use_aws_kms: Some("1".into()),
            ..Environment::default()
        };

        assert_eq!(
            variables(&environment)
                .map(String::from)
                .collect::<Vec<_>>(),
            ["USE_AWS_KMS"]
        );
    }
}
