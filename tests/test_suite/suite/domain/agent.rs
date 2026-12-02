use std::collections::BTreeSet;

use litellm_domain::ids::AgentId;
use litellm_domain::money::{Money, MoneyError, UnitPrice};
use litellm_domain::platform::agent::access::{
    AccessSet, AgentIdentityStatus, ManagedAgent, NarrowHeaders, Restriction, agent_access,
    managed_agent_allowed,
};
use litellm_domain::platform::agent::card::{
    convert_0_3_to_1_0, convert_1_0_to_0_3, rewrite_url, rpc_endpoint, served,
};
use litellm_domain::platform::agent::headers::{AgentCfg, CallerFacts, outbound};
use litellm_domain::platform::agent::kill_switch::{
    KillOutcome, RESPONSE_BODY_MAX_CHARS, outcome, truncate,
};
use litellm_domain::platform::agent::price::{
    AgentPrice, Estimate, cost, estimate_tokens, upper_bound,
};
use litellm_domain::platform::agent::record::CardVersion;
use litellm_domain::platform::agent::rpc::{
    ALL_METHODS, ErrorCode, Method, error_body, from_wire, parse_request, push_url_ok,
};
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;
use url::Url;

fn agent_id(n: u128) -> AgentId {
    AgentId::new(Ulid::from_parts(1_793_491_200_000, n))
}

fn ids(ns: &[u128]) -> BTreeSet<AgentId> {
    ns.iter().copied().map(agent_id).collect()
}

fn only(ns: &[u128]) -> Restriction {
    Restriction::Restricted(ids(ns))
}

fn no_headers() -> NarrowHeaders {
    NarrowHeaders::default()
}

#[test]
fn access_intersection_when_both_sides_are_restricted() {
    let cases: [(&[u128], &[u128], &[u128]); 3] = [
        (&[1, 2], &[2, 3], &[2]),
        (&[1], &[2], &[]),
        (&[1, 2], &[1, 2], &[1, 2]),
    ];
    for (key, team, expected) in cases {
        assert_eq!(
            agent_access(only(key), only(team), false, &no_headers()),
            AccessSet::Only(ids(expected)),
            "{key:?} {team:?}"
        );
    }
}

#[test]
fn access_takes_the_only_restricted_side() {
    assert_eq!(
        agent_access(only(&[1]), Restriction::Unrestricted, false, &no_headers()),
        AccessSet::Only(ids(&[1]))
    );
    assert_eq!(
        agent_access(Restriction::Unrestricted, only(&[2]), false, &no_headers()),
        AccessSet::Only(ids(&[2]))
    );
    assert_eq!(
        agent_access(
            Restriction::Unrestricted,
            Restriction::Unrestricted,
            false,
            &no_headers()
        ),
        AccessSet::All
    );
}

#[test]
fn default_deny_turns_unrestricted_into_deny_all() {
    let denied = agent_access(
        Restriction::Unrestricted,
        Restriction::Unrestricted,
        true,
        &no_headers(),
    );
    assert_eq!(denied, AccessSet::Only(BTreeSet::new()));
    assert!(!denied.allows(&agent_id(1)));

    assert_eq!(
        agent_access(only(&[1]), Restriction::Unrestricted, true, &no_headers()),
        AccessSet::Only(ids(&[1])),
        "an explicit grant survives default deny"
    );
}

#[test]
fn default_deny_is_not_lifted_by_the_echoed_caller() {
    let headers = NarrowHeaders {
        user: None,
        team: Some(only(&[7])),
    };
    assert_eq!(
        agent_access(
            Restriction::Unrestricted,
            Restriction::Unrestricted,
            true,
            &headers
        ),
        AccessSet::Only(BTreeSet::new())
    );
}

#[test]
fn agent_key_headers_can_only_narrow() {
    let cases: [(Restriction, NarrowHeaders, AccessSet); 6] = [
        (
            only(&[1, 2]),
            NarrowHeaders {
                user: None,
                team: Some(only(&[2, 3])),
            },
            AccessSet::Only(ids(&[2])),
        ),
        (
            only(&[1, 2, 3, 4]),
            NarrowHeaders {
                user: Some(only(&[1, 2, 3]).clone()),
                team: Some(only(&[2, 3, 4])),
            },
            AccessSet::Only(ids(&[2, 3])),
        ),
        (
            only(&[1]),
            NarrowHeaders {
                user: Some(Restriction::Unrestricted),
                team: Some(Restriction::Unrestricted),
            },
            AccessSet::Only(ids(&[1])),
        ),
        (
            only(&[1]),
            NarrowHeaders {
                user: None,
                team: Some(only(&[1, 9])),
            },
            AccessSet::Only(ids(&[1])),
        ),
        (
            Restriction::Unrestricted,
            NarrowHeaders {
                user: Some(only(&[5])),
                team: None,
            },
            AccessSet::Only(ids(&[5])),
        ),
        (
            Restriction::Unrestricted,
            NarrowHeaders::default(),
            AccessSet::All,
        ),
    ];
    for (own, headers, expected) in cases {
        assert_eq!(
            agent_access(own.clone(), Restriction::Unrestricted, false, &headers),
            expected,
            "{own:?} {headers:?}"
        );
    }
}

#[test]
fn there_is_no_fail_open_branch_on_missing_data() {
    let deny = AccessSet::Only(BTreeSet::new());
    for default_deny in [false, true] {
        let missing_key = agent_access(
            Restriction::Unavailable,
            Restriction::Unrestricted,
            default_deny,
            &no_headers(),
        );
        let missing_team = agent_access(
            Restriction::Unrestricted,
            Restriction::Unavailable,
            default_deny,
            &no_headers(),
        );
        let missing_team_with_grants = agent_access(
            only(&[1]),
            Restriction::Unavailable,
            default_deny,
            &no_headers(),
        );
        let missing_user_header = agent_access(
            Restriction::Unrestricted,
            Restriction::Unrestricted,
            false,
            &NarrowHeaders {
                user: Some(Restriction::Unavailable),
                team: None,
            },
        );
        let missing_team_header = agent_access(
            only(&[1]),
            Restriction::Unrestricted,
            false,
            &NarrowHeaders {
                user: None,
                team: Some(Restriction::Unavailable),
            },
        );
        for result in [
            missing_key,
            missing_team,
            missing_team_with_grants,
            missing_user_header,
            missing_team_header,
        ] {
            assert_eq!(result, deny, "default_deny={default_deny}");
        }
    }
}

#[test]
fn managed_agent_needs_enabled_identity_and_explicit_grant() {
    let target = agent_id(1);
    let active = AgentIdentityStatus { active: true };
    let inactive = AgentIdentityStatus { active: false };
    let granted = ids(&[1]);
    let other_grant = ids(&[2]);
    let none = BTreeSet::new();
    for enabled in [true, false] {
        let agent = ManagedAgent {
            id: target,
            enabled,
        };
        for (identity, label) in [
            (Some(&active), "active"),
            (Some(&inactive), "inactive"),
            (None, "missing"),
        ] {
            for (grants, grant_label) in [
                (&granted, "granted"),
                (&other_grant, "other"),
                (&none, "none"),
            ] {
                let expected = enabled && label == "active" && grant_label == "granted";
                assert_eq!(
                    managed_agent_allowed(&agent, identity, grants),
                    expected,
                    "enabled={enabled} identity={label} grants={grant_label}"
                );
            }
        }
    }
}

fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

fn agent_cfg(passthrough: &[&str], statics: &[(&str, &str)]) -> AgentCfg {
    AgentCfg {
        id: agent_id(42),
        name: "Billing-Bot".to_owned(),
        static_headers: pairs(statics),
        passthrough_headers: passthrough.iter().map(|name| (*name).to_owned()).collect(),
    }
}

fn caller(user: Option<&str>, team: Option<&str>, trace: Option<&str>) -> CallerFacts {
    CallerFacts {
        user_id: user.map(str::to_owned),
        team_id: team.map(str::to_owned),
        trace_id: trace.map(str::to_owned),
    }
}

fn sorted(mut headers: Vec<(String, String)>) -> Vec<(String, String)> {
    headers.sort();
    headers
}

#[test]
fn client_x_litellm_headers_are_dropped_and_identity_headers_are_gateway_set() {
    let agent = agent_cfg(
        &["X-LiteLLM-User-Id", "X-LiteLLM-Custom", "X-Keep"],
        &[("x-litellm-static", "s"), ("X-Static", "ok")],
    );
    let alias = format!(
        "x-a2a-{}-x-litellm-team-id",
        agent_id(42).to_string().to_lowercase()
    );
    let client = pairs(&[
        ("x-litellm-user-id", "forged-user"),
        ("X-LiteLLM-Team-Id", "forged-team"),
        ("X-LiteLLM-Custom", "c"),
        (&alias, "forged-team-2"),
        ("x-keep", "kept"),
    ]);
    let out = outbound(
        &agent,
        &client,
        &caller(Some("real-user"), Some("real-team"), Some("trace-1")),
    );
    assert_eq!(
        sorted(out),
        sorted(pairs(&[
            ("X-Keep", "kept"),
            ("X-Static", "ok"),
            ("X-LiteLLM-User-Id", "real-user"),
            ("X-LiteLLM-Team-Id", "real-team"),
            ("X-LiteLLM-Trace-Id", "trace-1"),
        ]))
    );
}

#[test]
fn identity_headers_are_left_out_when_the_caller_has_none() {
    let agent = agent_cfg(&[], &[]);
    let client = pairs(&[("X-LiteLLM-User-Id", "forged")]);
    assert!(outbound(&agent, &client, &caller(None, None, None)).is_empty());
    assert!(outbound(&agent, &client, &caller(Some(""), Some(""), Some(""))).is_empty());
    let only_trace = outbound(&agent, &[], &caller(None, None, Some("t")));
    assert_eq!(only_trace, pairs(&[("X-LiteLLM-Trace-Id", "t")]));
}

#[test]
fn authorization_and_cookie_never_forwarded() {
    let agent = agent_cfg(
        &["Authorization", "Cookie", "authorization"],
        &[("Authorization", "Bearer admin-backend-token")],
    );
    let alias = format!("x-a2a-{}-authorization", "billing-bot");
    let cookie_alias = format!("x-a2a-{}-cookie", "billing-bot");
    let client = pairs(&[
        ("Authorization", "Bearer caller-key"),
        ("Cookie", "session=1"),
        (&alias, "Bearer smuggled"),
        (&cookie_alias, "session=2"),
    ]);
    let out = outbound(&agent, &client, &caller(None, None, None));
    assert_eq!(
        out,
        pairs(&[("Authorization", "Bearer admin-backend-token")]),
        "only the admin-configured static credential reaches the agent"
    );

    let no_static = agent_cfg(&["Authorization", "Cookie"], &[]);
    assert!(outbound(&no_static, &client, &caller(None, None, None)).is_empty());
}

#[test]
fn convention_header_only_for_declared_passthrough() {
    let agent = agent_cfg(&["X-Tenant"], &[]);
    let by_id = format!("X-A2A-{}-X-TENANT", agent_id(42));
    let client = pairs(&[
        ("x-a2a-billing-bot-x-tenant", "from-name"),
        ("x-a2a-billing-bot-x-undeclared", "no"),
        ("x-a2a-someone-else-x-tenant", "no"),
        ("x-a2a-billing-bot-", "no"),
    ]);
    assert_eq!(
        outbound(&agent, &client, &caller(None, None, None)),
        pairs(&[("X-Tenant", "from-name")])
    );

    let client = pairs(&[(&by_id, "from-id")]);
    assert_eq!(
        outbound(&agent, &client, &caller(None, None, None)),
        pairs(&[("X-Tenant", "from-id")])
    );

    let nothing_declared = agent_cfg(&[], &[]);
    let client = pairs(&[("x-a2a-billing-bot-x-tenant", "v")]);
    assert!(outbound(&nothing_declared, &client, &caller(None, None, None)).is_empty());
}

#[test]
fn static_headers_override_client_headers_case_insensitively() {
    let agent = agent_cfg(&["x-region", "X-Plain"], &[("X-REGION", "eu")]);
    let client = pairs(&[("X-Region", "us"), ("x-plain", "p")]);
    assert_eq!(
        sorted(outbound(&agent, &client, &caller(None, None, None))),
        sorted(pairs(&[("X-REGION", "eu"), ("X-Plain", "p")]))
    );
}

#[test]
fn client_header_values_with_line_breaks_are_not_forwarded() {
    let agent = agent_cfg(&["X-A", "X-B"], &[]);
    let client = pairs(&[("X-A", "ok\r\nX-Injected: 1"), ("X-B", "fine")]);
    assert_eq!(
        outbound(&agent, &client, &caller(None, None, None)),
        pairs(&[("X-B", "fine")])
    );
}

fn card_03() -> serde_json::Value {
    json!({
        "protocolVersion": "0.3",
        "name": "Billing Bot",
        "description": "answers billing questions",
        "version": "2.1.0",
        "url": "https://backend.internal/a2a",
        "preferredTransport": "JSONRPC",
        "additionalInterfaces": [{"url": "https://backend.internal/grpc", "transport": "GRPC"}],
        "supportsAuthenticatedExtendedCard": true,
        "capabilities": {"streaming": true},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [{"id": "chat", "name": "Chat", "description": "d", "tags": ["chat"]}],
        "provider": {"organization": "Acme", "url": "https://acme.test"}
    })
}

const DECLARED_FIELDS: [&str; 8] = [
    "name",
    "description",
    "version",
    "capabilities",
    "defaultInputModes",
    "defaultOutputModes",
    "skills",
    "provider",
];

#[test]
fn card_conversion_roundtrip_keeps_declared_fields() {
    let original = card_03();
    let up = convert_0_3_to_1_0(&original);
    assert_eq!(up["protocolVersion"], "1.0");
    assert_eq!(
        up["supportedInterfaces"],
        json!([
            {"url": "https://backend.internal/a2a", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"},
            {"url": "https://backend.internal/grpc", "protocolBinding": "GRPC", "protocolVersion": "1.0"}
        ])
    );
    assert_eq!(up["capabilities"]["extendedAgentCard"], true);
    assert_eq!(up["capabilities"]["streaming"], true);
    for removed in [
        "url",
        "preferredTransport",
        "additionalInterfaces",
        "supportsAuthenticatedExtendedCard",
    ] {
        assert!(up.get(removed).is_none(), "{removed} is not a 1.0 field");
    }

    let down = convert_1_0_to_0_3(&up);
    assert_eq!(down["protocolVersion"], "0.3");
    assert_eq!(down["url"], original["url"]);
    assert_eq!(down["preferredTransport"], original["preferredTransport"]);
    assert_eq!(
        down["supportsAuthenticatedExtendedCard"],
        original["supportsAuthenticatedExtendedCard"]
    );
    assert_eq!(down["capabilities"], json!({"streaming": true}));
    for field in DECLARED_FIELDS {
        if field != "capabilities" {
            assert_eq!(down[field], original[field], "{field}");
        }
        assert_eq!(up[field].is_null(), original[field].is_null(), "{field}");
    }
}

#[test]
fn lowering_a_card_never_re_exposes_additional_interfaces() {
    let card = json!({
        "protocolVersion": "1.0",
        "name": "n",
        "supportedInterfaces": [{"url": "https://gw/a2a/x", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
        "additionalInterfaces": [{"url": "https://backend.internal/grpc", "transport": "GRPC"}]
    });
    let down = convert_1_0_to_0_3(&card);
    assert!(down.get("additionalInterfaces").is_none());
    assert!(down.get("supportedInterfaces").is_none());
    assert_eq!(down["url"], "https://gw/a2a/x");
}

#[test]
fn raising_a_card_keeps_interfaces_it_already_declares() {
    let card = json!({
        "protocolVersion": "0.3",
        "name": "n",
        "url": "https://backend.internal/a2a",
        "supportedInterfaces": [{"url": "https://gw/a2a/x", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]
    });
    let up = convert_0_3_to_1_0(&card);
    assert_eq!(up["supportedInterfaces"], card["supportedInterfaces"]);
    assert!(up.get("url").is_none());
}

#[test]
fn conversion_leaves_a_card_without_endpoint_or_extended_flag_unchanged_apart_from_version() {
    let card = json!({"name": "n", "skills": []});
    let up = convert_0_3_to_1_0(&card);
    assert_eq!(
        up,
        json!({"name": "n", "skills": [], "protocolVersion": "1.0"})
    );
    let down = convert_1_0_to_0_3(&up);
    assert_eq!(
        down,
        json!({"name": "n", "skills": [], "protocolVersion": "0.3"})
    );
    assert_eq!(
        convert_0_3_to_1_0(&json!("not an object")),
        json!("not an object")
    );
    assert_eq!(convert_1_0_to_0_3(&json!(7)), json!(7));
}

#[test]
fn rewrite_url_points_every_declared_endpoint_at_the_gateway() {
    let up = convert_0_3_to_1_0(&card_03());
    let rewritten = rewrite_url(&up, "https://gw.example/a2a/agent-1");
    assert_eq!(rewritten["url"], "https://gw.example/a2a/agent-1");
    assert_eq!(
        rewritten["supportedInterfaces"][0]["url"],
        "https://gw.example/a2a/agent-1"
    );
    assert_eq!(
        rewritten["supportedInterfaces"][1]["url"], "https://backend.internal/grpc",
        "only the first interface is the gateway entrypoint"
    );
    assert_eq!(
        rewrite_url(&card_03(), "https://gw.example/a2a/agent-1")["url"],
        "https://gw.example/a2a/agent-1"
    );
}

const METHOD_TABLE: [(&str, &str); 11] = [
    ("SendMessage", "message/send"),
    ("SendStreamingMessage", "message/stream"),
    ("GetTask", "tasks/get"),
    ("ListTasks", "tasks/list"),
    ("CancelTask", "tasks/cancel"),
    ("SubscribeToTask", "tasks/resubscribe"),
    (
        "CreateTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/set",
    ),
    (
        "GetTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/get",
    ),
    (
        "ListTaskPushNotificationConfigs",
        "tasks/pushNotificationConfig/list",
    ),
    (
        "DeleteTaskPushNotificationConfig",
        "tasks/pushNotificationConfig/delete",
    ),
    ("GetExtendedAgentCard", "agent/getAuthenticatedExtendedCard"),
];

#[test]
fn method_name_mapping_table_is_complete() {
    let mut seen = BTreeSet::new();
    for (pascal, wire) in METHOD_TABLE {
        let from_pascal = from_wire(pascal).expect(pascal);
        let from_slash = from_wire(wire).expect(wire);
        assert_eq!(from_pascal, from_slash, "{pascal} {wire}");
        assert_eq!(from_slash.wire_name(), wire);
        assert_eq!(from_slash.pascal_name(), pascal);
        seen.insert(wire);
    }
    assert_eq!(seen.len(), 11);
    assert_eq!(ALL_METHODS.len(), 11);
    for method in ALL_METHODS {
        assert!(
            METHOD_TABLE
                .iter()
                .any(|(_, wire)| *wire == method.wire_name()),
            "{method:?} is missing from the table"
        );
    }
    for unknown in [
        "",
        "message/other",
        "sendmessage",
        "Message/Send",
        "tasks/",
        "SendMessages",
    ] {
        assert_eq!(from_wire(unknown), None, "{unknown:?}");
    }
    assert_eq!(from_wire("message/send"), Some(Method::MessageSend));
}

#[test]
fn jsonrpc_error_code_table() {
    let table = [
        (ErrorCode::InvalidRequest, -32600),
        (ErrorCode::MethodNotFound, -32601),
        (ErrorCode::InvalidParams, -32602),
        (ErrorCode::Internal, -32603),
        (ErrorCode::Server, -32000),
    ];
    for (code, value) in table {
        assert_eq!(code.code(), value, "{code:?}");
    }
}

#[test]
fn push_url_requires_https() {
    let cases = [
        ("https://hooks.example.com/cb", true),
        ("https://hooks.example.com:8443/cb?x=1", true),
        ("http://hooks.example.com/cb", false),
        ("ftp://hooks.example.com/cb", false),
        ("wss://hooks.example.com/cb", false),
        ("https://127.0.0.1/cb", false),
        ("https://[::1]/cb", false),
        ("https://10.1.2.3/cb", false),
        ("https://169.254.169.254/latest/meta-data", false),
        ("https://localhost/cb", false),
        ("https://svc.localhost/cb", false),
    ];
    for (raw, expected) in cases {
        let url = Url::parse(raw).expect(raw);
        assert_eq!(push_url_ok(&url), expected, "{raw}");
    }
}

fn price(per_query: Option<&str>, input: Option<&str>, output: Option<&str>) -> AgentPrice {
    let unit =
        |raw: Option<&str>| raw.map(|raw| UnitPrice::new(raw.parse().expect(raw)).expect(raw));
    AgentPrice {
        cost_per_query: unit(per_query),
        input_cost_per_token: unit(input),
        output_cost_per_token: unit(output),
    }
}

fn est(input_tokens: u64, output_tokens: u64) -> Estimate {
    Estimate {
        input_tokens,
        output_tokens,
    }
}

fn dec(raw: &str) -> Decimal {
    raw.parse().expect(raw)
}

#[test]
fn cost_priority_custom_then_per_query_then_token_then_zero() {
    let full = price(Some("0.5"), Some("0.001"), Some("0.002"));
    let usage = est(1000, 500);

    assert_eq!(
        cost(&full, Some(dec("9")), &usage),
        Ok(Money::new(dec("9")))
    );
    assert_eq!(
        cost(&full, Some(Decimal::ZERO), &usage),
        Ok(Money::ZERO),
        "a custom zero is a cost, not an absent one"
    );
    assert_eq!(cost(&full, None, &usage), Ok(Money::new(dec("0.5"))));

    let tokens = price(None, Some("0.001"), Some("0.002"));
    assert_eq!(cost(&tokens, None, &usage), Ok(Money::new(dec("2.000"))));

    let input_only = price(None, Some("0.001"), None);
    assert_eq!(
        cost(&input_only, None, &usage),
        Ok(Money::new(dec("1.000")))
    );
    let output_only = price(None, None, Some("0.002"));
    assert_eq!(
        cost(&output_only, None, &usage),
        Ok(Money::new(dec("1.000")))
    );

    assert_eq!(
        cost(&price(None, None, None), None, &usage),
        Ok(Money::ZERO)
    );
    assert_eq!(
        cost(&price(Some("0"), Some("1"), Some("1")), None, &usage),
        Ok(Money::ZERO),
        "a per-query price of zero still outranks token prices"
    );
}

#[test]
fn a_negative_custom_cost_is_never_a_credit() {
    assert_eq!(
        cost(&price(None, None, None), Some(dec("-3")), &est(0, 0)),
        Ok(Money::ZERO)
    );
}

#[test]
fn token_cost_overflow_is_an_error_not_a_wrapped_value() {
    let huge = AgentPrice {
        cost_per_query: None,
        input_cost_per_token: Some(UnitPrice::new(Decimal::MAX).expect("non-negative")),
        output_cost_per_token: None,
    };
    assert_eq!(cost(&huge, None, &est(2, 0)), Err(MoneyError::Overflow));
}

#[test]
fn kill_switch_status_mapping_and_2000_char_truncation() {
    let table = [
        (true, Some(200), KillOutcome::Ok200),
        (true, Some(204), KillOutcome::Ok200),
        (true, Some(299), KillOutcome::Ok200),
        (true, Some(199), KillOutcome::BadGateway502),
        (true, Some(300), KillOutcome::BadGateway502),
        (true, Some(302), KillOutcome::BadGateway502),
        (true, Some(404), KillOutcome::BadGateway502),
        (true, Some(500), KillOutcome::BadGateway502),
        (true, None, KillOutcome::BadGateway502),
        (false, None, KillOutcome::Unconfigured400),
        (false, Some(200), KillOutcome::Unconfigured400),
    ];
    for (configured, status, expected) in table {
        assert_eq!(
            outcome(configured, status),
            expected,
            "{configured} {status:?}"
        );
    }
    assert_eq!(
        [
            KillOutcome::Ok200,
            KillOutcome::BadGateway502,
            KillOutcome::Unconfigured400
        ]
        .map(|outcome| outcome.status()),
        [200, 502, 400]
    );

    assert_eq!(RESPONSE_BODY_MAX_CHARS, 2000);
    let ascii = "a".repeat(2500);
    assert_eq!(
        truncate(&ascii, RESPONSE_BODY_MAX_CHARS).chars().count(),
        2000
    );
    let multibyte = "é".repeat(2500);
    let cut = truncate(&multibyte, RESPONSE_BODY_MAX_CHARS);
    assert_eq!(cut.chars().count(), 2000);
    assert!(multibyte.starts_with(cut));
    let exact = "b".repeat(2000);
    assert_eq!(truncate(&exact, RESPONSE_BODY_MAX_CHARS), exact);
    assert_eq!(truncate("short", RESPONSE_BODY_MAX_CHARS), "short");
    assert_eq!(truncate("anything", 0), "");
}

#[test]
fn rpc_endpoint_follows_a_card_on_the_registered_origin() {
    let backend = Url::parse("https://agents.example.com/a2a/x").unwrap();
    let card = json!({"url": "https://agents.example.com/a2a/x/v2"});
    assert_eq!(
        rpc_endpoint(&backend, &card).as_str(),
        "https://agents.example.com/a2a/x/v2"
    );
    let card = json!({"supportedInterfaces": [{"url": "https://agents.example.com/rpc"}]});
    assert_eq!(
        rpc_endpoint(&backend, &card).as_str(),
        "https://agents.example.com/rpc"
    );
}

#[test]
fn rpc_endpoint_ignores_a_card_that_names_another_origin() {
    let backend = Url::parse("https://agents.example.com/a2a/x").unwrap();
    for declared in [
        "http://localhost:8000/",
        "http://0.0.0.0:8001/",
        "https://elsewhere.example.net/a2a/x",
        "http://agents.example.com/a2a/x",
        "https://agents.example.com:8443/a2a/x",
        "not a url",
    ] {
        let card = json!({"url": declared});
        assert_eq!(rpc_endpoint(&backend, &card), backend, "{declared}");
    }
    assert_eq!(rpc_endpoint(&backend, &json!({})), backend);
}

fn backend_card() -> serde_json::Value {
    json!({
        "name": "planner",
        "url": "http://backend.internal/rpc",
        "preferredTransport": "JSONRPC",
        "additionalInterfaces": [{"url": "http://backend.internal/grpc", "transport": "GRPC"}],
        "supportedInterfaces": [
            {"url": "http://backend.internal/rpc", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"},
            {"url": "http://backend.internal/other", "protocolBinding": "HTTP+JSON", "protocolVersion": "1.0"}
        ],
        "supportsAuthenticatedExtendedCard": true,
        "skills": [{"id": "plan", "name": "Plan"}]
    })
}

#[test]
fn a_served_card_names_the_gateway_and_no_backend_address_in_either_version() {
    let gateway = "https://gw.example.com/a2a/planner";
    for version in [CardVersion::V0_3, CardVersion::V1_0] {
        let card = served(&backend_card(), gateway, version);
        assert!(
            !card.to_string().contains("backend.internal"),
            "{version:?}: {card}"
        );
        assert_eq!(card["skills"][0]["id"], "plan", "other fields stay");
    }
    let v03 = served(&backend_card(), gateway, CardVersion::V0_3);
    assert_eq!(v03["url"], gateway);
    assert_eq!(v03["protocolVersion"], "0.3");
    let v10 = served(&backend_card(), gateway, CardVersion::V1_0);
    assert_eq!(v10["supportedInterfaces"].as_array().unwrap().len(), 1);
    assert_eq!(v10["supportedInterfaces"][0]["url"], gateway);
    assert_eq!(v10["protocolVersion"], "1.0");
    let bare = served(&json!({"name": "x"}), gateway, CardVersion::V1_0);
    assert_eq!(bare["supportedInterfaces"][0]["url"], gateway);
}

#[test]
fn rpc_requests_are_read_with_their_method_aliases_and_refused_with_the_rpc_codes() {
    let ok = parse_request(
        &json!({"jsonrpc": "2.0", "id": "a", "method": "SendMessage",
        "params": {"message": {"role": "user"}}}),
    )
    .unwrap();
    assert_eq!((ok.method, ok.id), (Method::MessageSend, json!("a")));

    let refusal = |body: serde_json::Value| parse_request(&body).unwrap_err();
    let wrong_version = refusal(json!({"jsonrpc": "1.0", "id": 3, "method": "message/send"}));
    assert_eq!(
        (wrong_version.code, wrong_version.id),
        (ErrorCode::InvalidRequest, json!(3))
    );
    assert_eq!(refusal(json!([1])).code, ErrorCode::InvalidRequest);
    let unknown = refusal(json!({"jsonrpc": "2.0", "id": 1, "method": "no/such\nname"}));
    assert_eq!(unknown.code, ErrorCode::MethodNotFound);
    assert!(!unknown.message.contains('\n'));
    let missing = refusal(json!({"jsonrpc": "2.0", "id": 1}));
    assert_eq!(missing.code, ErrorCode::MethodNotFound);
    for params in [json!([]), json!("x"), json!({})] {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": "message/stream", "params": params});
        assert_eq!(refusal(body).code, ErrorCode::InvalidParams);
    }
    let odd_id = refusal(json!({"jsonrpc": "2.0", "id": {"a": 1}, "method": "x"}));
    assert_eq!(odd_id.id, json!(null));
    let rendered = error_body(&json!(9), ErrorCode::Server, "Agent not found");
    assert_eq!(rendered["error"]["code"], -32000);
    assert_eq!(rendered["jsonrpc"], "2.0");
}

#[test]
fn push_configuration_urls_must_be_https_and_public_wherever_they_sit() {
    let set = |params: serde_json::Value| {
        parse_request(&json!({"jsonrpc": "2.0", "id": 1,
            "method": "tasks/pushNotificationConfig/set", "params": params}))
    };
    assert!(set(json!({"pushNotificationConfig": {"url": "https://hooks.example.com/x"}})).is_ok());
    assert!(set(json!({"taskId": "t"})).is_ok());
    for params in [
        json!({"pushNotificationConfig": {"url": "http://hooks.example.com/x"}}),
        json!({"url": "http://hooks.example.com/x"}),
        json!({"taskPushNotificationConfig": {"url": "https://127.0.0.1/x"}}),
        json!({"pushNotificationConfig": {"url": "https://localhost/x"}}),
        json!({"pushNotificationConfig": {"url": 7}}),
        json!({"pushNotificationConfig": "https://hooks.example.com/x"}),
        json!({"pushNotificationConfig": {"url": "nonsense"}}),
        json!({"config": {"url": "http://hooks.example.com/x"}}),
        json!({"config": {"pushNotificationConfig": {"url": "http://hooks.example.com/x"}}}),
        json!({"config": {"pushNotificationConfig": {"url": "https://169.254.169.254/x"}}}),
        json!({"configs": [{"url": "https://localhost/x"}]}),
        json!({"a": {"authentication": {"url": 3}}}),
    ] {
        let failure = set(params.clone()).unwrap_err();
        assert_eq!(failure.code, ErrorCode::InvalidParams, "{params}");
    }
    assert!(
        set(json!({"config": {"pushNotificationConfig": {"url": "https://hooks.example.com/x"}}}))
            .is_ok()
    );
    let nest = |levels: usize| {
        (0..levels).fold(
            json!({"url": "https://hooks.example.com/x"}),
            |inner, _| json!({"n": inner}),
        )
    };
    assert!(set(nest(10)).is_ok());
    let too_deep = set(nest(40)).unwrap_err();
    assert_eq!(
        too_deep.code,
        ErrorCode::InvalidParams,
        "a configuration nested past the limit is refused, not skipped"
    );
    let other = parse_request(&json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/get",
        "params": {"url": "http://not-checked.example.com"}}));
    assert!(
        other.is_ok(),
        "only a push configuration carries callback urls"
    );
}

#[test]
fn the_upper_bound_of_a_call_is_its_flat_price_or_its_token_prices_at_the_output_cap() {
    let unit = |text: &str| UnitPrice::new(text.parse::<Decimal>().unwrap()).unwrap();
    let money = |text: &str| Money::new(text.parse::<Decimal>().unwrap());
    let flat = AgentPrice {
        cost_per_query: Some(unit("0.25")),
        output_cost_per_token: Some(unit("0.5")),
        ..AgentPrice::default()
    };
    assert_eq!(upper_bound(&flat, 100, None), Ok(Some(money("0.25"))));
    let tokens = AgentPrice {
        input_cost_per_token: Some(unit("0.001")),
        output_cost_per_token: Some(unit("0.002")),
        ..AgentPrice::default()
    };
    assert_eq!(upper_bound(&tokens, 100, Some(10)), Ok(Some(money("0.12"))));
    assert_eq!(
        upper_bound(&tokens, 100, None),
        Ok(None),
        "no cap, no bound"
    );
    let input_only = AgentPrice {
        input_cost_per_token: Some(unit("0.001")),
        ..AgentPrice::default()
    };
    assert_eq!(upper_bound(&input_only, 100, None), Ok(Some(money("0.1"))));
    assert_eq!(
        upper_bound(&AgentPrice::default(), 100, None),
        Ok(Some(Money::ZERO))
    );
}

#[test]
fn token_estimates_count_characters_four_to_a_token() {
    assert_eq!(estimate_tokens(""), 0);
    assert_eq!(estimate_tokens("abcd"), 1);
    assert_eq!(estimate_tokens("abcde"), 2);
    assert_eq!(
        estimate_tokens("\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}"),
        3,
        "characters, not bytes"
    );
}

#[test]
fn a_push_configuration_inside_a_message_request_is_checked_and_message_urls_are_not() {
    let send = |method: &str, params: serde_json::Value| {
        parse_request(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
    };
    let message = |extra: serde_json::Value| {
        let mut params = json!({"message": {"role": "user", "parts": [
            {"kind": "file", "file": {"uri": "http://files.example.com/a.png", "url": "http://x.example.com/"}},
            {"kind": "data", "data": {"url": "http://data.example.com/"}}]}});
        params
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        params
    };
    for method in ["message/send", "message/stream"] {
        assert!(
            send(method, message(json!({}))).is_ok(),
            "urls in message parts are data"
        );
        let ok = json!({"configuration": {"pushNotificationConfig": {"url": "https://hooks.example.com/x"}}});
        assert!(send(method, message(ok)).is_ok());
        for bad in [
            json!({"configuration": {"pushNotificationConfig": {"url": "http://hooks.example.com/x"}}}),
            json!({"configuration": {"pushNotificationConfig": {"url": "https://169.254.169.254/x"}}}),
            json!({"configuration": {"taskPushNotificationConfig": {"url": "https://localhost/x"}}}),
            json!({"configuration": {"pushNotificationConfig": {"url": 5}}}),
            json!({"configuration": {"pushNotificationConfig": "https://hooks.example.com/x"}}),
            json!({"pushNotificationConfig": {"url": "http://hooks.example.com/x"}}),
            json!({"configuration": {"pushNotification": {"url": "http://hooks.example.com/x"}}}),
            json!({"configuration": {"pushNotificationConfig": {"authentication": {"url": "http://hooks.example.com/x"}}}}),
        ] {
            let failure = send(method, message(bad.clone())).unwrap_err();
            assert_eq!(failure.code, ErrorCode::InvalidParams, "{method} {bad}");
        }
    }
}

#[test]
fn the_billing_agent_is_the_actor_when_there_is_one_else_the_target() {
    use litellm_domain::usage::event::AgentAttribution;
    let (a, b) = (agent_id(1), agent_id(2));
    assert_eq!(
        AgentAttribution {
            actor: Some(a),
            target: Some(b)
        }
        .billing(),
        Some(a)
    );
    assert_eq!(
        AgentAttribution {
            actor: None,
            target: Some(b)
        }
        .billing(),
        Some(b)
    );
    assert_eq!(AgentAttribution::default().billing(), None);
}
