//! What the logging payload reads of the request itself, taken as it comes in on its route, since
//! the route consumes the request and only its record lasts until the payload is built.

use std::{collections::BTreeMap, net::SocketAddr};

use axum::{
    extract::{ConnectInfo, Request},
    http::{Extensions, HeaderMap, HeaderName, HeaderValue, header::USER_AGENT},
};
use litellm_gateway_auth_core::client_address::{Origin, peer_address};
use litellm_python_compat::unicode::decode_latin1;
use serde_json::{Map, Value};

const FORWARDED_FOR: &str = "x-forwarded-for";
const CALL_ID: &str = "x-litellm-call-id";
pub const SPEND_LOGS_METADATA_HEADER: &str = "x-litellm-spend-logs-metadata";
/// The key of the header's object the proxy strips from what a caller sends.
const PREFIX_BLOCK_HASHES: &str = "prefix_block_hashes";
static CALL_ID_HEADER: HeaderName = HeaderName::from_static(CALL_ID);

/// Every `x-litellm-call-id` value the client sent, in order, before the gateway kept, replaced or
/// added one, which the call id layer puts in the request's extensions. Python logs and forwards
/// the headers as the client sent them, so the facts read these in place of the header the
/// request now carries.
#[derive(Clone, Debug, Default)]
pub struct SentCallId(pub Vec<HeaderValue>);

/// The request facts Python's proxy stamps on a request's metadata in
/// `add_litellm_data_to_request`, and the ones `get_standard_logging_object_payload` reads of
/// `proxy_server_request["headers"]`. `Debug` hides the custom headers, which a caller can put a
/// credential in.
#[derive(Clone, Default, PartialEq, Eq, veil::Redact)]
pub struct RequestFacts {
    /// `requester_ip_address`: `get_request_ip_address`, the `x-forwarded-for` header whole when
    /// `use_x_forwarded_for` is on and the request sent one, else the client's TCP peer, `""`
    /// without one.
    pub requester_ip_address: String,
    /// `user_agent`: the request's first `User-Agent`, `""` without one.
    pub user_agent: String,
    /// The `User-Agent:` request tags, `StandardLoggingPayloadSetup._get_user_agent_tags`.
    pub user_agent_tags: Vec<String>,
    /// `requester_custom_headers`, as the enterprise metadata sets it.
    #[redact(with = "[REDACTED]")]
    pub requester_custom_headers: Option<BTreeMap<String, String>>,
    /// The `used_client_oauth_token` the proxy stamps from the headers, before
    /// `resolve_used_client_oauth_token` reads it against the served provider.
    pub client_sent_oauth_token: bool,
    /// `spend_logs_metadata`, the object the caller logs its call with. `Debug` hides it, since a
    /// caller can put anything in it.
    #[redact(with = "[REDACTED]")]
    pub spend_logs_metadata: Option<Map<String, Value>>,
    /// Whether the request's own header asks for its logs without prompts and answers, whatever the
    /// proxy's setting. Python drops the header that asks to keep them, except for a key or team
    /// whose metadata allows it, which `admit` leaves to Python.
    pub asks_for_redaction: bool,
}

/// What a request's `x-litellm-spend-logs-metadata` holds.
#[derive(Clone, PartialEq, Eq, veil::Redact)]
pub enum SpendLogsMetadata {
    Unset,
    Logged(#[redact(with = "[REDACTED]")] Map<String, Value>),
    /// Anything but one JSON object, which the proxy reads its own way.
    Unread,
}

impl SpendLogsMetadata {
    pub fn of(headers: &HeaderMap) -> Self {
        let mut values = headers.get_all(SPEND_LOGS_METADATA_HEADER).iter();
        match (values.next(), values.next()) {
            (None, _) => Self::Unset,
            (Some(value), None) => value
                .to_str()
                .ok()
                .and_then(|text| serde_json::from_str::<Map<String, Value>>(text).ok())
                .filter(|metadata| !metadata.contains_key(PREFIX_BLOCK_HASHES))
                .map_or(Self::Unread, Self::Logged),
            (Some(_), Some(_)) => Self::Unread,
        }
    }
}

impl RequestFacts {
    /// The facts of `request`, whose serving loop puts the client's socket in its extensions as
    /// axum's `ConnectInfo`, read under `general_settings.use_x_forwarded_for`. A header value
    /// that is not visible ASCII is left out.
    pub(crate) fn of(request: &Request, use_x_forwarded_for: bool) -> Self {
        let headers = sent_headers(request);
        Self {
            requester_ip_address: requester_ip_address(request, use_x_forwarded_for),
            user_agent: request
                .headers()
                .get(USER_AGENT)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default()
                .to_owned(),
            user_agent_tags: litellm_standard_logging::user_agent_tags(&headers),
            requester_custom_headers: litellm_standard_logging::requester_custom_headers(&headers),
            client_sent_oauth_token: litellm_standard_logging::client_sent_oauth_token(&headers),
            spend_logs_metadata: match SpendLogsMetadata::of(request.headers()) {
                SpendLogsMetadata::Logged(metadata) => Some(metadata),
                SpendLogsMetadata::Unset | SpendLogsMetadata::Unread => None,
            },
            asks_for_redaction: ENABLE_MESSAGE_REDACTION
                .iter()
                .flat_map(|name| request.headers().get_all(*name))
                .any(|value| !value.is_empty()),
        }
    }
}

/// The spelling of [`ENABLE_MESSAGE_REDACTION`] that is one of the proxy's own headers.
pub const MESSAGE_REDACTION_HEADER: &str = "x-litellm-enable-message-redaction";

/// The headers that take a request's prompt and answer out of its logs
/// (`MESSAGE_REDACTION_ENABLE_HEADERS`).
const ENABLE_MESSAGE_REDACTION: [&str; 2] =
    ["litellm-enable-message-redaction", MESSAGE_REDACTION_HEADER];

/// The visible ASCII headers of `request` as its client sent them.
fn sent_headers(request: &Request) -> Vec<(String, String)> {
    as_sent(request.headers(), request.extensions())
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect()
}

/// `headers` as the client sent them: the `x-litellm-call-id` the call id layer kept, replaced or
/// added is swapped back for the ones the client sent, and dropped when it sent none.
pub(crate) fn as_sent<'a>(
    headers: &'a HeaderMap,
    extensions: &'a Extensions,
) -> impl Iterator<Item = (&'a HeaderName, &'a HeaderValue)> {
    let sent = extensions.get::<SentCallId>();
    headers
        .iter()
        .filter(move |(name, _)| sent.is_none() || *name != CALL_ID_HEADER)
        .chain(
            sent.into_iter()
                .flat_map(|SentCallId(sent)| sent.iter().map(|value| (&CALL_ID_HEADER, value))),
        )
}

/// `_get_request_ip_address`, which `add_litellm_data_to_request` stamps as the requester's
/// address.
fn requester_ip_address(request: &Request, use_x_forwarded_for: bool) -> String {
    let peer = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(peer)| peer_address(*peer));
    let forwarded_for = request
        .headers()
        .get(FORWARDED_FOR)
        .map(|value| decode_latin1(value.as_bytes()));
    Origin {
        peer: peer.as_deref(),
        forwarded_for: forwarded_for.as_deref(),
    }
    .address(use_x_forwarded_for)
    .to_owned()
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    use axum::body::Body;
    use rstest::rstest;

    use super::*;

    fn request(peer: Option<IpAddr>, sent: &[(&str, &str)]) -> Request {
        let request = sent
            .iter()
            .fold(Request::post("/v1/messages"), |request, (name, value)| {
                request.header(*name, *value)
            });
        let request = match peer {
            Some(ip) => request.extension(ConnectInfo(SocketAddr::new(ip, 51234))),
            None => request,
        };
        request.body(Body::empty()).unwrap()
    }

    #[rstest]
    #[case::ipv4(Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7))), "10.0.0.7")]
    #[case::ipv6(Some(IpAddr::V6(Ipv6Addr::LOCALHOST)), "::1")]
    #[case::no_socket(None, "")]
    fn the_requester_is_the_peer_without_its_port(
        #[case] peer: Option<IpAddr>,
        #[case] address: &str,
    ) {
        assert_eq!(
            RequestFacts::of(&request(peer, &[]), false).requester_ip_address,
            address
        );
    }

    #[rstest]
    #[case::read_when_on(true, "203.0.113.9, 10.0.0.1")]
    #[case::ignored_when_off(false, "10.0.0.7")]
    fn a_forwarded_address_is_the_requester_only_under_use_x_forwarded_for(
        #[case] use_x_forwarded_for: bool,
        #[case] address: &str,
    ) {
        let sent = request(
            Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7))),
            &[("x-forwarded-for", "203.0.113.9, 10.0.0.1")],
        );
        assert_eq!(
            RequestFacts::of(&sent, use_x_forwarded_for).requester_ip_address,
            address
        );
    }

    #[rstest]
    #[case::an_object(&[r#"{"job": "nightly"}"#], Some(r#"{"job":"nightly"}"#))]
    #[case::no_header(&[], None)]
    #[case::no_object(&["[1]"], None)]
    #[case::sent_twice(&["{}", "{}"], None)]
    fn the_spend_log_metadata_is_the_one_object_the_header_holds(
        #[case] values: &[&str],
        #[case] held: Option<&str>,
    ) {
        let sent: Vec<_> = values
            .iter()
            .map(|value| (SPEND_LOGS_METADATA_HEADER, *value))
            .collect();
        let facts = RequestFacts::of(&request(None, &sent), false);
        assert_eq!(
            facts
                .spend_logs_metadata
                .map(|metadata| Value::Object(metadata).to_string())
                .as_deref(),
            held
        );
    }

    #[rstest]
    fn the_user_agent_is_the_first_and_its_tags_read_the_last() {
        let facts = RequestFacts::of(
            &request(
                None,
                &[
                    ("user-agent", "claude-cli/2.1.0"),
                    ("user-agent", "curl/8.0"),
                ],
            ),
            false,
        );
        assert_eq!(
            (facts.user_agent.as_str(), facts.user_agent_tags),
            (
                "claude-cli/2.1.0",
                vec![
                    "User-Agent: curl".to_owned(),
                    "User-Agent: curl/8.0".to_owned()
                ]
            )
        );
    }

    #[rstest]
    fn a_request_without_headers_names_no_user_agent() {
        let facts = RequestFacts::of(&request(None, &[]), false);
        assert_eq!(
            (
                facts.user_agent.as_str(),
                facts.user_agent_tags.len(),
                facts.requester_custom_headers,
                facts.client_sent_oauth_token
            ),
            ("", 0, None, false)
        );
    }

    #[rstest]
    #[case::sent_and_kept(&["call-1"], Some("call-1"), Some("call-1"))]
    #[case::added_by_the_gateway(&[], Some("generated"), None)]
    #[case::replaced_by_the_gateway(&[""], Some("generated"), Some(""))]
    #[case::repeated(&["first", "last"], Some("first"), Some("last"))]
    #[case::read_without_the_layer(&[], None, None)]
    fn the_call_id_is_logged_as_the_client_sent_it(
        #[case] sent: &[&str],
        #[case] carried: Option<&str>,
        #[case] logged: Option<&str>,
    ) {
        let mut request = request(None, &[("x-team", "ops")]);
        if let Some(carried) = carried {
            request
                .headers_mut()
                .insert(CALL_ID, carried.parse().unwrap());
            request.extensions_mut().insert(SentCallId(
                sent.iter().map(|value| value.parse().unwrap()).collect(),
            ));
        }
        let custom = RequestFacts::of(&request, false)
            .requester_custom_headers
            .unwrap();
        assert_eq!(
            (
                custom.get(CALL_ID).map(String::as_str),
                custom.get("x-team").map(String::as_str)
            ),
            (logged, Some("ops"))
        );
    }

    #[rstest]
    fn debug_hides_the_custom_headers() {
        let facts = RequestFacts::of(
            &request(None, &[("x-team-token", "credential-value")]),
            false,
        );
        let debug = format!("{facts:?}");
        assert!(!debug.contains("credential-value") && debug.contains("[REDACTED]"));
    }

    #[rstest]
    #[case::neither(&[], false)]
    #[case::enabled(&[("litellm-enable-message-redaction", "true")], true)]
    #[case::enabled_by_the_proxys_own_spelling(&[("x-litellm-enable-message-redaction", "true")], true)]
    #[case::enabled_by_either(
        &[("litellm-enable-message-redaction", ""), ("x-litellm-enable-message-redaction", "0")],
        true
    )]
    #[case::any_text_enables_it(&[("Litellm-Enable-Message-Redaction", "false")], true)]
    #[case::text_that_is_not_ascii_enables_it(&[("x-litellm-enable-message-redaction", "é")], true)]
    #[case::empty_text_does_not(&[("litellm-enable-message-redaction", "")], false)]
    #[case::a_caller_cannot_opt_out(
        &[("litellm-enable-message-redaction", "true"), ("litellm-disable-message-redaction", "1")],
        true
    )]
    fn a_request_header_takes_its_messages_out_of_the_logs(
        #[case] sent: &[(&str, &str)],
        #[case] expected: bool,
    ) {
        assert_eq!(
            RequestFacts::of(&request(None, sent), false).asks_for_redaction,
            expected
        );
    }
}
