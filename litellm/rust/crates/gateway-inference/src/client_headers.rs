//! The client headers the Python proxy sends on to the provider when
//! `general_settings.forward_client_headers_to_llm_api` is `true`: what `clean_headers` and
//! `_strip_untrusted_request_header_controls` leave of the request's headers, as
//! `LiteLLMProxyRequestSetup._get_forwardable_headers` then filters them. This is the rule for a
//! proxy with `forward_llm_provider_auth_headers`, `litellm_key_header_name` and
//! `add_user_information_to_llm_headers` unset, the only one `admit` lets the gateway serve.
//! `tests/fixtures/forwarded_client_headers.json`, which a Python unit test writes from those
//! functions, pins both drop lists and what each request it holds forwards.

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value};
use strum::VariantArray;

const FORWARDED_PREFIX: &str = "x-";
const STAINLESS_PREFIX: &str = "x-stainless";
const ANTHROPIC_BETA_PREFIX: &str = "anthropic-beta";

/// `SpecialHeaders`, lowercased as `_SPECIAL_HEADERS_CACHE` holds them. Each carries a caller's
/// credential, so none is ever forwarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, VariantArray, strum::IntoStaticStr)]
pub enum SpecialHeader {
    #[strum(serialize = "authorization")]
    OpenaiAuthorization,
    #[strum(serialize = "api-key")]
    AzureAuthorization,
    #[strum(serialize = "x-api-key")]
    AnthropicAuthorization,
    #[strum(serialize = "x-goog-api-key")]
    GoogleAiStudioAuthorization,
    #[strum(serialize = "ocp-apim-subscription-key")]
    AzureApimAuthorization,
    #[strum(serialize = "x-litellm-api-key")]
    CustomLitellmApiKey,
    #[strum(serialize = "x-litellm-claude-connection-token")]
    ClaudeConnection,
    #[strum(serialize = "x-mcp-auth")]
    McpAuth,
    #[strum(serialize = "x-mcp-servers")]
    McpServers,
    #[strum(serialize = "x-mcp-access-groups")]
    McpAccessGroups,
}

/// `UNTRUSTED_REQUEST_HEADER_CONTROL_FIELDS`. Python keeps one when the key or team metadata
/// allows the client opt-out, and drops it otherwise. It is always dropped here, which forwards
/// the same headers while no entry is forwardable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, VariantArray, strum::IntoStaticStr)]
pub enum UntrustedRequestHeaderControl {
    #[strum(serialize = "litellm-disable-message-redaction")]
    DisableMessageRedaction,
}

/// What the call forwards of `headers`, each header by its last value as the dict Python builds
/// holds it, or `None` when it forwards nothing, as Python then sets no `headers`.
pub fn forwarded(headers: &HeaderMap) -> Option<Map<String, Value>> {
    let forwarded: Map<String, Value> = forwardable(headers)
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), Value::from(value.to_str().ok()?)))
        })
        .collect();
    (!forwarded.is_empty()).then_some(forwarded)
}

/// Whether a header the call would forward holds a value that is not visible ASCII. Python fails
/// such a call when it encodes the header, where [`forwarded`] would leave the header out.
pub fn holds_unsendable(headers: &HeaderMap) -> bool {
    forwardable(headers).any(|(_, value)| value.to_str().is_err())
}

fn forwardable(headers: &HeaderMap) -> impl Iterator<Item = (&HeaderName, &HeaderValue)> {
    headers
        .keys()
        .filter(|name| is_forwardable(name.as_str()))
        .filter_map(|name| Some((name, headers.get_all(name).iter().next_back()?)))
}

/// `name` as the lowercase name the proxy reads a header by.
fn is_forwardable(name: &str) -> bool {
    !is_dropped(name)
        && ((name.starts_with(FORWARDED_PREFIX) && !name.starts_with(STAINLESS_PREFIX))
            || name.starts_with(ANTHROPIC_BETA_PREFIX))
}

fn is_dropped(name: &str) -> bool {
    SpecialHeader::VARIANTS
        .iter()
        .map(|header| <&str>::from(*header))
        .chain(
            UntrustedRequestHeaderControl::VARIANTS
                .iter()
                .map(|header| <&str>::from(*header)),
        )
        .any(|dropped| dropped == name)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use axum::http::{HeaderName, HeaderValue};
    use rstest::rstest;
    use serde::Deserialize;

    use super::*;

    const FIXTURE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/forwarded_client_headers.json"
    ));

    #[derive(Deserialize)]
    struct Fixture {
        special_headers: BTreeSet<String>,
        untrusted_request_header_controls: BTreeSet<String>,
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        request: Vec<(String, String)>,
        forwarded: Map<String, Value>,
    }

    fn fixture() -> Fixture {
        serde_json::from_str(FIXTURE).unwrap()
    }

    fn names<T: Copy + Into<&'static str>>(variants: &[T]) -> BTreeSet<String> {
        variants
            .iter()
            .map(|variant| (*variant).into().to_owned())
            .collect()
    }

    fn sent(request: &[(&str, &str)]) -> HeaderMap {
        request
            .iter()
            .map(|(name, value)| {
                (
                    HeaderName::from_bytes(name.as_bytes()).unwrap(),
                    HeaderValue::from_str(value).unwrap(),
                )
            })
            .collect()
    }

    #[rstest]
    fn the_credential_headers_match_pythons_special_headers() {
        assert_eq!(names(SpecialHeader::VARIANTS), fixture().special_headers);
    }

    #[rstest]
    fn the_control_headers_match_pythons_untrusted_request_header_controls() {
        assert_eq!(
            names(UntrustedRequestHeaderControl::VARIANTS),
            fixture().untrusted_request_header_controls
        );
    }

    #[rstest]
    fn each_request_python_forwarded_forwards_the_same_headers() {
        for case in fixture().cases {
            let headers = case
                .request
                .iter()
                .map(|(name, value)| (name.as_str(), value.as_str()))
                .collect::<Vec<_>>();
            assert_eq!(
                forwarded(&sent(&headers)).unwrap_or_default(),
                case.forwarded,
                "{}",
                case.name
            );
        }
    }

    #[rstest]
    fn no_credential_header_is_forwarded_in_any_spelling(
        #[values(
            "Authorization",
            "AUTHORIZATION",
            "API-Key",
            "api-KEY",
            "x-api-key",
            "X-Api-Key",
            "X-API-KEY",
            "x-goog-api-key",
            "X-Goog-Api-Key",
            "Ocp-Apim-Subscription-Key",
            "OCP-APIM-SUBSCRIPTION-KEY",
            "x-litellm-api-key",
            "X-LiteLLM-API-Key",
            "x-mcp-auth",
            "X-MCP-Auth",
            "x-mcp-servers",
            "X-Mcp-Servers",
            "x-mcp-access-groups",
            "X-MCP-ACCESS-GROUPS",
            "litellm-disable-message-redaction",
            "LiteLLM-Disable-Message-Redaction"
        )]
        name: &str,
        #[values(
            "Bearer sk-litellm-caller-key",
            "sk-ant-oat01-token",
            "Bearer sk-ant-oat01-token"
        )]
        value: &str,
    ) {
        assert_eq!(
            forwarded(&sent(&[(name, value), ("x-app", "cli")])),
            Some(Map::from_iter([("x-app".into(), Value::from("cli"))]))
        );
    }

    #[rstest]
    #[case::an_x_header("X-App", Some("x-app"))]
    #[case::the_claude_code_session("x-claude-code-session-id", Some("x-claude-code-session-id"))]
    #[case::a_proxy_call_id("x-litellm-call-id", Some("x-litellm-call-id"))]
    #[case::the_anthropic_beta("Anthropic-Beta", Some("anthropic-beta"))]
    #[case::a_name_under_the_anthropic_beta("anthropic-beta-extra", Some("anthropic-beta-extra"))]
    #[case::a_stainless_header("X-Stainless-OS", None)]
    #[case::the_stainless_prefix_alone("x-stainless", None)]
    #[case::a_name_running_on_from_the_stainless_prefix("x-stainlessly", None)]
    #[case::the_anthropic_version("anthropic-version", None)]
    #[case::a_name_without_the_x_dash("xapp", None)]
    #[case::the_user_agent("user-agent", None)]
    fn only_x_headers_beside_stainless_ones_and_the_anthropic_beta_are_forwarded(
        #[case] name: &str,
        #[case] kept: Option<&str>,
    ) {
        assert_eq!(
            forwarded(&sent(&[(name, "value")])),
            kept.map(|kept| Map::from_iter([(kept.to_owned(), Value::from("value"))]))
        );
    }

    #[rstest]
    #[case::the_last_of_a_repeated_header(&[("x-app", "first"), ("x-app", "last")], Some("last"))]
    #[case::a_last_value_that_is_not_text_drops_the_header(
        &[("x-app", "first"), ("x-app", "café")],
        None
    )]
    fn a_header_is_forwarded_by_its_last_value(
        #[case] request: &[(&str, &str)],
        #[case] value: Option<&str>,
    ) {
        assert_eq!(
            forwarded(&sent(request)),
            value.map(|value| Map::from_iter([("x-app".to_owned(), Value::from(value))]))
        );
    }

    #[rstest]
    #[case::a_forwarded_header_python_cannot_encode(&[("x-app", "café")], true)]
    #[case::a_repeated_header_ending_on_text(&[("x-app", "café"), ("x-app", "cli")], false)]
    #[case::a_header_never_forwarded(&[("user-agent", "café")], false)]
    #[case::a_credential(&[("x-api-key", "café")], false)]
    #[case::ascii_text(&[("x-app", "cli")], false)]
    fn a_forwarded_value_that_is_not_ascii_text_is_unsendable(
        #[case] request: &[(&str, &str)],
        #[case] unsendable: bool,
    ) {
        assert_eq!(holds_unsendable(&sent(request)), unsendable);
    }
}
