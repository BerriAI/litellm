//! What a request is and carries outside its body.

use axum::http::{
    HeaderMap, Method,
    header::{CONTENT_TYPE, USER_AGENT},
    request::Parts,
};
use litellm_config::{LiteLlmSettings, PassThroughEndpoint};
use litellm_gateway_auth::LITELLM_API_KEY;
use litellm_gateway_inference::{
    call_controls::{self, NUM_RETRIES_HEADER, STREAM_TIMEOUT_HEADER, TIMEOUT_HEADER},
    client_headers,
    messages::INCLUDE_COST_HEADER,
    record::{
        self, MESSAGE_REDACTION_HEADER, SESSION_HEADER, SPEND_LOGS_METADATA_HEADER,
        SpendLogsMetadata, TRACE_HEADER,
    },
};

use super::{
    Admit, Reason, Refused,
    config::messages_only,
    end_user::{self, CUSTOMER_HEADERS},
};
use crate::callbacks::{
    prometheus,
    registration::{self, HostFact},
};
use crate::middleware::{decompression, root_path};

const MESSAGES: &str = "/v1/messages";
const CALL_ID: &str = "x-litellm-call-id";
/// The one proxy header the auth core reads, so the caller check decides on it.
pub(super) const TEAM_HEADER: &str = "x-litellm-team-id";
/// `TOTAL_TIMEOUT_HEADER`, which the body check decides on, since only a streamed call may carry it.
pub(super) const TOTAL_TIMEOUT_HEADER: &str = "x-litellm-total-timeout";
/// The headers beside which `x-litellm-api-key` leaves a request to Python. Each can carry the
/// caller's own credential for the provider then, which Python may send on.
const OTHER_CREDENTIAL_HEADERS: [&str; 5] = [
    "authorization",
    "api-key",
    "x-api-key",
    "x-goog-api-key",
    "ocp-apim-subscription-key",
];
/// The proxy headers the Rust call reads as Python does.
const SERVED_PROXY_HEADERS: [&str; 12] = [
    CALL_ID,
    TEAM_HEADER,
    INCLUDE_COST_HEADER,
    TIMEOUT_HEADER,
    STREAM_TIMEOUT_HEADER,
    NUM_RETRIES_HEADER,
    TRACE_HEADER,
    SESSION_HEADER,
    SPEND_LOGS_METADATA_HEADER,
    MESSAGE_REDACTION_HEADER,
    TOTAL_TIMEOUT_HEADER,
    LITELLM_API_KEY,
];
const NOT_JSON: [&str; 4] = [
    "application/x-www-form-urlencoded",
    "multipart/form-data",
    "application/x-protobuf",
    "application/protobuf",
];
/// The scheme of a signed AWS request, which Python looks for a key inside.
const AWS_SIGNATURE: &str = "AWS4-HMAC-SHA256";
const FORWARDED_FOR: &str = "x-forwarded-for";
const CLAUDE_CODE: [&str; 2] = ["claude-cli/", "claude-code/"];

pub(crate) fn is_messages(request: &Parts) -> bool {
    request.method == Method::POST && request.uri.path() == MESSAGES
}

pub(super) fn route(admit: &Admit, request: &Parts) -> Option<Reason> {
    let path = request.uri.path();
    // With `SERVER_ROOT_PATH=/v1`, both apps route `/v1/messages` as `/messages`.
    let root_path_takes_off_v1 =
        root_path::Settings::from_environment(&admit.environment).route(path) != path;
    if !is_messages(request) || root_path_takes_off_v1 {
        return Some(Reason::new(Refused::Route, "unserved_route"));
    }
    if admit
        .config
        .general_settings
        .pass_through_endpoints
        .iter()
        .flatten()
        .any(overlaps_messages)
    {
        return Some(Reason::new(
            Refused::Settings,
            "general_settings.pass_through_endpoints",
        ));
    }
    messages_only(&admit.config).map(|over| Reason::new(Refused::Settings, over))
}

/// Python also looks up auth by path alone, before dispatching by method or checking the target.
fn overlaps_messages(endpoint: &PassThroughEndpoint) -> bool {
    if endpoint.path.matches(MESSAGES) {
        return true;
    }
    endpoint.include_subpath
        && MESSAGES.match_indices('/').any(|(slash, _)| {
            endpoint.path.matches(&MESSAGES[..slash]) || endpoint.path.matches(&MESSAGES[..=slash])
        })
}

/// With `use_x_forwarded_for` off, the client's address is the one Python's server resolved, which
/// reads `x-forwarded-for` from a peer the operator trusts, and the Rust app does not know that
/// trust. So a request that sends the header is left to Python when its address decides
/// anything: the address `allowed_ips` checks, or the one a callback that reads
/// `HostFact::TrustedClientAddress` logs.
pub(super) fn forwarded_for(admit: &Admit, request: &Parts) -> Option<Reason> {
    if !is_forwarded_untrusted(admit, request) {
        return None;
    }
    if admit.allowlists.client_addresses.reads_address() {
        return Some(allowed_ips_reason());
    }
    registration::reads(&admit.config, HostFact::TrustedClientAddress)
        .then(|| Reason::new(Refused::Headers, "litellm_settings.callbacks"))
}

/// Whether `request` sends `x-forwarded-for` while `use_x_forwarded_for` is off, so the address
/// Python reads is one its server resolved from a peer the gateway does not know it trusts.
fn is_forwarded_untrusted(admit: &Admit, request: &Parts) -> bool {
    !admit.config.general_settings.use_x_forwarded_for
        && request.headers.contains_key(FORWARDED_FOR)
}

fn allowed_ips_reason() -> Reason {
    Reason::new(Refused::Headers, "general_settings.allowed_ips")
}

/// In front of Python a scrape of `/metrics` goes to Python, which merges what every process,
/// this one included, wrote to `PROMETHEUS_MULTIPROC_DIR`.
pub(super) fn scrape(admit: &Admit, _request: &Parts) -> Option<Reason> {
    admit
        .environment
        .is_in_front_of_python()
        .then(|| Reason::new(Refused::Route, "/metrics"))
}

/// `PrometheusAuthMiddleware` checks a scrape it authenticates against `allowed_ips` first, so one
/// whose address Python would resolve from `x-forwarded-for` is left to Python while that
/// allowlist reads the address, as [`forwarded_for`] leaves a call. A scrape the config opens to
/// everyone is checked against no allowlist.
pub(super) fn scrape_forwarded_for(admit: &Admit, request: &Parts) -> Option<Reason> {
    (!prometheus::is_open(&admit.config)
        && is_forwarded_untrusted(admit, request)
        && admit.allowlists.client_addresses.reads_address())
    .then(allowed_ips_reason)
}

pub(super) fn headers(admit: &Admit, request: &Parts) -> Option<Reason> {
    let headers = &request.headers;
    let query = request.uri.query().unwrap_or_default();
    [
        (
            "proxy_header",
            headers.keys().map(|name| name.as_str()).any(|name| {
                name.starts_with("x-litellm-")
                    && !SERVED_PROXY_HEADERS.contains(&name)
                    && !CUSTOMER_HEADERS.contains(&name)
            }),
        ),
        (
            TEAM_HEADER,
            headers
                .get(TEAM_HEADER)
                .is_some_and(|team| team.to_str().is_err()),
        ),
        (LITELLM_API_KEY, holds_unread_litellm_key(headers)),
        (
            "customer_header",
            CUSTOMER_HEADERS
                .iter()
                .filter_map(|name| headers.get(*name))
                .any(|customer| customer.to_str().is_err()),
        ),
        (
            "call_controls",
            call_controls::unread_header(headers).is_some(),
        ),
        ("trace_id", record::holds_unread_trace(headers)),
        (
            SPEND_LOGS_METADATA_HEADER,
            SpendLogsMetadata::of(headers) == SpendLogsMetadata::Unread,
        ),
        ("content_encoding", decompression::leaves_encoded(headers)),
        (
            "content_type",
            text(headers, CONTENT_TYPE).is_some_and(is_no_json),
        ),
        (
            "query",
            query
                .split('&')
                .filter(|pair| !pair.is_empty())
                .any(|pair| pair.split('=').next() != Some("beta")),
        ),
        (
            "litellm_settings.drop_params unset",
            text(headers, USER_AGENT).is_some_and(is_coding_agent)
                && defaults_differ_for_a_coding_agent(&admit.config.litellm_settings),
        ),
    ]
    .into_iter()
    .find(|(_, found)| *found)
    .map(|(over, _)| Reason::new(Refused::Headers, over))
}

/// Whether `headers` hold an `x-litellm-api-key` beside another credential, or one the extractor
/// does not read as `_get_bearer_token_or_received_api_key` does: only a token, alone or after
/// `Bearer `, is read the same.
fn holds_unread_litellm_key(headers: &HeaderMap) -> bool {
    let mut keys = headers.get_all(LITELLM_API_KEY).iter();
    let Some(key) = keys.next() else {
        return false;
    };
    let is_read = key.to_str().is_ok_and(|key| {
        let token = key.strip_prefix("Bearer ").unwrap_or(key);
        !token.is_empty()
            && !token.contains(char::is_whitespace)
            && !token.starts_with(AWS_SIGNATURE)
    });
    !is_read
        || keys.next().is_some()
        || OTHER_CREDENTIAL_HEADERS
            .iter()
            .any(|name| headers.contains_key(*name))
}

/// With `forward_client_headers_to_llm_api` on, a header the call would forward holding a value
/// Python cannot encode, which fails the call in Python.
pub(super) fn unsendable_forwarded_header(admit: &Admit, request: &Parts) -> Option<Reason> {
    (admit
        .config
        .general_settings
        .forward_client_headers_to_llm_api
        == Some(true)
        && client_headers::holds_unsendable(&request.headers))
    .then(|| {
        Reason::new(
            Refused::Headers,
            "general_settings.forward_client_headers_to_llm_api",
        )
    })
}

/// A header `general_settings` reads a user from that the Rust app does not read as Python does.
pub(super) fn end_user_header(admit: &Admit, request: &Parts) -> Option<Reason> {
    end_user::unread_header(&admit.config.general_settings, &request.headers)
        .map(|over| Reason::new(Refused::Headers, over))
}

fn text(headers: &HeaderMap, name: impl axum::http::header::AsHeaderName) -> Option<&str> {
    headers.get(name)?.to_str().ok()
}

/// Whether the proxy reads a body of `content_type` as a form or as bytes. It reads any other as
/// JSON, whatever its label says (`request_body_kind`).
fn is_no_json(content_type: &str) -> bool {
    let essence = content_type.split(';').next().unwrap_or_default().trim();
    NOT_JSON
        .iter()
        .any(|label| essence.eq_ignore_ascii_case(label))
}

/// Claude Code or Codex, for which the proxy turns `drop_params` on.
fn is_coding_agent(user_agent: &str) -> bool {
    let codex = user_agent.split_at_checked(5).is_some_and(|(name, rest)| {
        name.eq_ignore_ascii_case("codex") && rest.starts_with(['-', '_', ' ', '/'])
    });
    codex
        || CLAUDE_CODE
            .iter()
            .any(|prefix| user_agent.starts_with(prefix))
}

/// The proxy turns `drop_params` on for a coding agent unless the setting is set, and the Rust
/// app only reads the setting.
fn defaults_differ_for_a_coding_agent(settings: &LiteLlmSettings) -> bool {
    settings.drop_params.is_none()
}

#[cfg(test)]
mod tests {
    use axum::http::Request;
    use litellm_config::Config;
    use rstest::rstest;

    use super::*;

    const DROP_PARAMS: &str = "litellm_settings:\n  drop_params: true\n";

    fn head(yaml: &str, method: Method, uri: &str, sent: &[(&str, &str)]) -> Option<String> {
        let admit = Admit::over(&Config::from_yaml(yaml).unwrap(), vec![]);
        let request = sent
            .iter()
            .fold(
                Request::builder().method(method).uri(uri),
                |request, (name, value)| request.header(*name, *value),
            )
            .body(())
            .unwrap()
            .into_parts()
            .0;
        let checks: [fn(&Admit, &Parts) -> Option<Reason>; 3] =
            [route, headers, unsendable_forwarded_header];
        checks
            .iter()
            .find_map(|check| check(&admit, &request))
            .map(|reason| reason.over.into())
    }

    fn messages(yaml: &str, uri: &str, sent: &[(&str, &str)]) -> Option<String> {
        head(yaml, Method::POST, uri, sent)
    }

    #[test]
    fn a_team_header_that_is_not_ascii_stays_with_python() {
        assert_eq!(
            messages(DROP_PARAMS, MESSAGES, &[(TEAM_HEADER, "équipe")]).as_deref(),
            Some(TEAM_HEADER)
        );
    }

    #[rstest]
    #[case::alone(&[("x-litellm-api-key", "gateway-key")], None)]
    #[case::as_a_bearer(&[("x-litellm-api-key", "Bearer gateway-key")], None)]
    #[case::empty(&[("x-litellm-api-key", "")], Some(LITELLM_API_KEY))]
    #[case::another_scheme(&[("x-litellm-api-key", "Basic gateway-key")], Some(LITELLM_API_KEY))]
    #[case::a_lowercase_bearer(&[("x-litellm-api-key", "bearer gateway-key")], Some(LITELLM_API_KEY))]
    #[case::a_signature(&[("x-litellm-api-key", "AWS4-HMAC-SHA256,Credential=gateway-key")], Some(LITELLM_API_KEY))]
    #[case::twice(&[("x-litellm-api-key", "gateway-key"), ("x-litellm-api-key", "gateway-key")], Some(LITELLM_API_KEY))]
    #[case::not_ascii(&[("x-litellm-api-key", "clé")], Some(LITELLM_API_KEY))]
    fn the_proxys_key_header_is_served_with_a_plain_token(
        #[case] sent: &[(&str, &str)],
        #[case] over: Option<&str>,
    ) {
        assert_eq!(messages(DROP_PARAMS, MESSAGES, sent).as_deref(), over);
    }

    #[rstest]
    fn the_proxys_key_header_beside_another_credential_stays_with_python(
        #[values(
            "authorization",
            "api-key",
            "x-api-key",
            "x-goog-api-key",
            "ocp-apim-subscription-key"
        )]
        name: &str,
    ) {
        assert_eq!(
            messages(
                DROP_PARAMS,
                MESSAGES,
                &[("x-litellm-api-key", "gateway-key"), (name, "")]
            )
            .as_deref(),
            Some(LITELLM_API_KEY)
        );
    }

    #[rstest]
    #[case::ascii("eu-1", None)]
    #[case::not_ascii("équipe", Some("customer_header"))]
    fn a_customer_header_is_served_as_ascii(
        #[case] customer: &str,
        #[case] over: Option<&str>,
        #[values("x-litellm-customer-id", "x-litellm-end-user-id")] name: &str,
    ) {
        assert_eq!(
            messages(DROP_PARAMS, MESSAGES, &[(name, customer)]).as_deref(),
            over
        );
    }

    #[rstest]
    #[case::a_longer_path(Method::POST, "/v1/messages/count_tokens")]
    #[case::another_method(Method::GET, "/v1/messages")]
    fn only_the_exact_route_is_served(#[case] method: Method, #[case] uri: &str) {
        assert_eq!(
            head(DROP_PARAMS, method, uri, &[]).as_deref(),
            Some("unserved_route")
        );
    }

    const FORWARDING: &str = "general_settings:\n  forward_client_headers_to_llm_api: true\n";

    #[rstest]
    #[case::a_forwarded_header(
        FORWARDING,
        "x-app",
        Some("general_settings.forward_client_headers_to_llm_api")
    )]
    #[case::the_anthropic_beta(
        FORWARDING,
        "anthropic-beta",
        Some("general_settings.forward_client_headers_to_llm_api")
    )]
    #[case::forwarding_off(
        "general_settings:\n  forward_client_headers_to_llm_api: false\n",
        "x-app",
        None
    )]
    #[case::a_header_never_forwarded(FORWARDING, "x-stainless-os", None)]
    #[case::a_credential_never_forwarded(FORWARDING, "x-api-key", None)]
    fn a_forwarded_header_python_cannot_encode_stays_with_python(
        #[case] yaml: &str,
        #[case] name: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(messages(yaml, MESSAGES, &[(name, "café")]).as_deref(), over);
    }

    #[rstest]
    fn a_forwarded_ascii_header_is_served() {
        assert_eq!(messages(FORWARDING, MESSAGES, &[("x-app", "cli")]), None);
    }

    #[rstest]
    #[case::json_with_a_charset(&[("content-type", "Application/JSON; charset=utf-8")])]
    #[case::the_call_id(&[("x-litellm-call-id", "abc")])]
    #[case::the_stream_cost_header(&[("x-litellm-include-cost-in-streaming-usage", "true")])]
    #[case::a_session_of_another_client(&[("x-claude-code-session-id", "0af404e1")])]
    fn a_header_only_the_client_reads_is_not_named(#[case] sent: &[(&str, &str)]) {
        assert_eq!(messages(DROP_PARAMS, "/v1/messages", sent), None);
    }

    #[rstest]
    #[case::a_form("application/x-www-form-urlencoded", Some("content_type"))]
    #[case::a_multipart_form("Multipart/Form-Data; boundary=b", Some("content_type"))]
    #[case::protobuf("application/x-protobuf", Some("content_type"))]
    #[case::plain_text("text/plain", None)]
    #[case::another_json("application/vnd.api+json", None)]
    fn only_a_body_python_reads_as_no_json_is_named(
        #[case] content_type: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(
            messages(
                DROP_PARAMS,
                "/v1/messages",
                &[("content-type", content_type)]
            )
            .as_deref(),
            over
        );
    }

    #[rstest]
    #[case::gzip("gzip", None)]
    #[case::zstd("zstd", None)]
    #[case::one_python_does_not_decode("br", Some("content_encoding"))]
    #[case::two_codings("gzip, br", Some("content_encoding"))]
    fn only_a_coding_python_does_not_decode_is_named(
        #[case] encoding: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(
            messages(
                DROP_PARAMS,
                "/v1/messages",
                &[("content-encoding", encoding)]
            )
            .as_deref(),
            over
        );
    }

    #[rstest]
    #[case::beta_alone("/v1/messages?beta=true", None)]
    #[case::beside_beta("/v1/messages?beta=true&api-version=2024-06-01", Some("query"))]
    fn only_the_beta_query_parameter_is_served(#[case] uri: &str, #[case] over: Option<&str>) {
        assert_eq!(messages(DROP_PARAMS, uri, &[]).as_deref(), over);
    }

    #[rstest]
    #[case::claude_codes_own_fetch("claude-code/2.1.0", true)]
    #[case::codex_in_any_case("Codex_cli_rs/0.40.0", true)]
    #[case::a_name_that_only_starts_like_codex("codexa/1.0", false)]
    #[case::codex_alone("codex", false)]
    #[case::claude_code_later_in_the_value("agent claude-cli/2.1.0", false)]
    fn a_coding_agent_is_matched_as_the_proxy_matches_it(
        #[case] user_agent: &str,
        #[case] matched: bool,
    ) {
        assert_eq!(
            messages("", "/v1/messages", &[("user-agent", user_agent)]).is_some(),
            matched
        );
    }

    #[rstest]
    #[case::a_word_that_is_no_flag("litellm_settings:\n  drop_params: maybe\n", true)]
    #[case::text_that_reads_as_on("litellm_settings:\n  drop_params: \"yes\"\n", false)]
    #[case::off("litellm_settings:\n  drop_params: false\n", false)]
    fn drop_params_keeps_a_coding_agent_only_when_it_reads_as_a_flag(
        #[case] yaml: &str,
        #[case] named: bool,
    ) {
        let agent = [("user-agent", "claude-cli/2.1.0")];

        assert_eq!(messages(yaml, "/v1/messages", &agent).is_some(), named);
    }

    #[rstest]
    #[case::allowed_ips(
        "general_settings:\n  allowed_ips: [10.0.0.1]\n",
        true,
        Some("general_settings.allowed_ips")
    )]
    #[case::s3_v2_logging_the_requester(
        "litellm_settings:\n  callbacks: [s3_v2]\n",
        true,
        Some("litellm_settings.callbacks")
    )]
    #[case::s3_v2_without_the_header("litellm_settings:\n  callbacks: [s3_v2]\n", false, None)]
    #[case::s3_v2_reading_the_header_itself(
        "general_settings:\n  use_x_forwarded_for: true\nlitellm_settings:\n  callbacks: [s3_v2]\n",
        true,
        None
    )]
    #[case::nothing_reads_the_address(DROP_PARAMS, true, None)]
    fn a_forwarded_address_only_python_resolves_is_left_to_python_where_it_decides_anything(
        #[case] yaml: &str,
        #[case] forwarded: bool,
        #[case] expected: Option<&str>,
    ) {
        let admit = Admit::over(&Config::from_yaml(yaml).unwrap(), vec![]);
        let request = Request::post(MESSAGES);
        let request = match forwarded {
            true => request.header(FORWARDED_FOR, "203.0.113.9"),
            false => request,
        };
        let request = request.body(()).unwrap().into_parts().0;
        assert_eq!(
            forwarded_for(&admit, &request).map(|reason| reason.over),
            expected.map(Box::from)
        );
    }
}
