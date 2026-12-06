//! A.3.13 rows whose honoured effect is observable without a provider: the request's cache
//! controls, the keyed controls that select an answer, the bypass flags, the header-only hints,
//! the legacy headers' successors, and the request fallback list under the group's opt-in.

use std::num::NonZeroU32;

use litellm_app::error::AppError;
use litellm_app::inference::controls::{bypass, cache_controls, keyed_controls};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::rules::GroupFlag;
use litellm_domain::controls::{ControlError, parse_controls};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::rig::{Rig, base_of, chat, closed_port};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn parsed(litellm: Value) -> litellm_domain::controls::RequestControls {
    parse_controls(&[], Some(&litellm)).unwrap()
}

fn with_headers(
    pairs: &[(&str, &str)],
) -> Result<litellm_domain::controls::RequestControls, ControlError> {
    let headers: Vec<(String, String)> = pairs
        .iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect();
    parse_controls(&headers, None)
}

#[test]
fn cache_rows_map_to_the_cache_controls_the_cache_honours() {
    let none = cache_controls(&parsed(json!({})));
    assert!(!none.no_cache && !none.no_store && none.ttl.is_none() && none.max_age.is_none());
    let no_cache = cache_controls(&parsed(json!({"cache": {"no_cache": true}})));
    assert!(no_cache.no_cache && !no_cache.no_store, "cache.no-cache");
    let no_store = cache_controls(&parsed(json!({"cache": {"no_store": true}})));
    assert!(no_store.no_store && !no_store.no_cache, "cache.no-store");
    let ttl = cache_controls(&parsed(json!({"cache": {"ttl": 60}})));
    assert_eq!(ttl.ttl, NonZeroU32::new(60), "cache.ttl");
    let max_age = cache_controls(&parsed(json!({"cache": {"max_age": 30}})));
    assert_eq!(max_age.max_age, NonZeroU32::new(30), "cache.s-maxage");
    assert!(!max_age.no_cache);
    let zero_age = cache_controls(&parsed(json!({"cache": {"max_age": 0}})));
    assert!(
        zero_age.no_cache && zero_age.max_age.is_none(),
        "an age of 0 accepts no entry"
    );
    let off = cache_controls(&parsed(
        json!({"cache": {"no_cache": true, "no_store": true}}),
    ));
    assert!(
        off.no_cache && off.no_store,
        "caching: false is no_cache plus no_store"
    );
}

#[test]
fn cache_namespace_is_rejected_and_caching_names_its_successor() {
    assert_eq!(
        parse_controls(&[], Some(&json!({"cache": {"namespace": "x"}}))),
        Err(ControlError::Rejected {
            name: "cache.namespace".to_owned()
        })
    );
    assert_eq!(
        parse_controls(&[], Some(&json!({"caching": true}))),
        Err(ControlError::Unknown {
            name: "caching".to_owned(),
            replacement: Some("litellm.cache")
        })
    );
}

#[test]
fn bypass_flags_follow_credentials_mock_and_fault_injection() {
    let plain = bypass(&parsed(json!({"tags": ["t"]})));
    assert!(!plain.credentials && !plain.mock && !plain.fault_injection);
    assert!(bypass(&parsed(json!({"credentials": {"api_key": "k"}}))).credentials);
    assert!(bypass(&parsed(json!({"mock": {"response": "x"}}))).mock);
    assert!(
        bypass(&parsed(
            json!({"fault_injection": {"kind": "rate_limit", "attempts": 1}})
        ))
        .fault_injection
    );
}

#[test]
fn result_selecting_controls_are_part_of_the_cache_key() {
    let controls = parsed(json!({
        "drop_params": true,
        "drop": ["logit_bias"],
        "upstream_headers": {"openai-beta": "x"},
        "response": {"merge_reasoning": true, "signature_in_tool_call_id": false, "validate_json_schema": true},
        "search_tool": "s",
        "region": "eu",
        "tags": ["a"]
    }));
    let keyed = keyed_controls(&controls, BTreeMap::new());
    assert_eq!(keyed.drop_params, Some(true));
    assert_eq!(keyed.drop, vec!["logit_bias".to_owned()]);
    assert_eq!(
        keyed
            .upstream_headers
            .get("openai-beta")
            .map(String::as_str),
        Some("x")
    );
    assert_eq!(keyed.response.get("merge_reasoning"), Some(&json!(true)));
    assert_eq!(
        keyed.response.get("signature_in_tool_call_id"),
        Some(&json!(false))
    );
    assert_eq!(
        keyed.response.get("validate_json_schema"),
        Some(&json!(true))
    );
    assert_eq!(keyed.search_tool.as_deref(), Some("s"));
    assert_eq!(keyed.region.as_deref(), Some("eu"));
    assert_eq!(keyed.tags, vec!["a".to_owned()]);
    let other = keyed_controls(&parsed(json!({"region": "us"})), BTreeMap::new());
    assert_ne!(other, keyed, "a different control is a different key");
}

#[test]
fn header_only_hints_are_parsed_and_semantic_filter_headers_are_keyed() {
    let controls = with_headers(&[
        ("x-litellm-min-quality-tier", "2"),
        ("x-litellm-adaptive-router-model", "m"),
        ("x-litellm-agent-id", "agent-1"),
        ("x-litellm-semantic-filter", "on"),
        ("x-litellm-semantic-filter-tools", "a,b"),
    ])
    .unwrap();
    assert_eq!(controls.headers.min_quality_tier.as_deref(), Some("2"));
    assert_eq!(controls.headers.adaptive_router_model.as_deref(), Some("m"));
    assert_eq!(controls.headers.agent_id.as_deref(), Some("agent-1"));
    assert_eq!(controls.headers.semantic_filter.as_deref(), Some("on"));
    assert_eq!(controls.headers.semantic_filter_tools, vec!["a", "b"]);
    let keyed = keyed_controls(&controls, BTreeMap::new());
    assert_eq!(
        keyed
            .semantic_filter
            .get("semantic_filter")
            .map(String::as_str),
        Some("on")
    );
    assert_eq!(
        keyed
            .semantic_filter
            .get("semantic_filter_tools")
            .map(String::as_str),
        Some("a,b")
    );
    assert_eq!(keyed.min_quality_tier.as_deref(), Some("2"));
}

#[test]
fn headers_other_components_own_are_not_controls_and_legacy_headers_name_their_successor() {
    for owned in ["x-litellm-api-key", "x-litellm-trace-id"] {
        let controls = with_headers(&[(owned, "v")]).unwrap();
        assert_eq!(controls, parse_controls(&[], None).unwrap(), "{owned}");
    }
    for (legacy, successor) in [
        ("x-litellm-spend-logs-metadata", "litellm.spend_metadata"),
        (
            "x-litellm-enable-message-redaction",
            "litellm.logging.redact",
        ),
        ("x-litellm-customer-id", "x-litellm-end-user-id"),
        (
            "x-litellm-disable-callbacks",
            "x-litellm-disable-integrations",
        ),
    ] {
        assert_eq!(
            with_headers(&[(legacy, "v")]),
            Err(ControlError::Unknown {
                name: legacy.to_owned(),
                replacement: Some(successor)
            }),
            "{legacy}"
        );
    }
}

#[test]
fn end_user_and_spend_metadata_are_open_controls_with_their_limits() {
    assert_eq!(
        with_headers(&[("x-litellm-end-user-id", "u1")])
            .unwrap()
            .end_user
            .as_deref(),
        Some("u1")
    );
    assert_eq!(
        parsed(json!({"end_user": "u2"})).end_user.as_deref(),
        Some("u2")
    );
    assert!(
        parsed(json!({"spend_metadata": {"a": 1}}))
            .spend_metadata
            .is_some()
    );
    let big = "x".repeat(5000);
    assert!(matches!(
        parse_controls(&[], Some(&json!({"spend_metadata": {"a": big}}))),
        Err(ControlError::TooLarge { .. })
    ));
    let tags: Vec<String> = (0..33).map(|n| format!("t{n}")).collect();
    assert!(matches!(
        parse_controls(&[], Some(&json!({"tags": tags}))),
        Err(ControlError::TooLarge { .. })
    ));
}

#[tokio::test]
async fn request_fallbacks_are_honoured_only_in_a_group_that_opted_in() {
    bounded(async {
        let mut rig = Rig::open("rows_request_fallbacks", Setup::default()).await;
        let reset = || async {
            FaultProxy::start(
                format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
                Fault::CaptureThenReset,
            )
            .await
            .unwrap()
        };
        let (first_proxy, second_proxy) = (reset().await, reset().await);
        let quick = |flag: bool| {
            let mut routing = litellm_domain::router::policy::RoutingPolicy::default();
            routing.retry.base_ms = 1;
            routing.retry.max_ms = 1;
            if flag {
                routing.flags.insert(GroupFlag::RequestFallbacks);
            }
            GroupPolicy {
                routing,
                ..GroupPolicy::default()
            }
        };
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(false))
            .await;
        rig.deployment(
            backup,
            "mistral",
            base_of(second_proxy.addr()),
            "mistral-small-latest",
        )
        .await;
        let open = rig
            .group("opted_in", ModelGroupKind::Exact, quick(true))
            .await;
        rig.deployment(
            open,
            "mistral",
            base_of(first_proxy.addr()),
            "mistral-small-latest",
        )
        .await;
        let closed = rig
            .group("not_opted_in", ModelGroupKind::Exact, quick(false))
            .await;
        rig.deployment(
            closed,
            "mistral",
            base_of(reset().await.addr()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;

        let mut body = chat("not_opted_in");
        body["litellm"] = json!({"fallbacks": ["backup"]});
        let refused = rig.call(body, &[]).await;
        assert!(
            matches!(
                refused,
                Err(AppError::Control(ControlError::NotPermitted { .. }))
            ),
            "{refused:?}"
        );
        assert!(second_proxy.captured_requests().is_empty());

        let mut body = chat("opted_in");
        body["litellm"] = json!({"fallbacks": ["backup"]});
        let outcome = rig.call(body, &[]).await;
        assert!(matches!(outcome, Err(AppError::Upstream(_))), "{outcome:?}");
        assert!(
            !first_proxy.captured_requests().is_empty(),
            "the group's own deployment is tried first"
        );
        assert!(
            !second_proxy.captured_requests().is_empty(),
            "then the requested fallback group"
        );
        rig.close().await;
    })
    .await;
}

fn user_agent(value: &str) -> Vec<(String, String)> {
    vec![("User-Agent".to_owned(), value.to_owned())]
}

#[test]
fn agentic_cli_requests_drop_unsupported_parameters_unless_the_group_or_the_client_says_otherwise()
{
    use litellm_app::inference::controls::with_agentic_cli_default;
    use litellm_domain::router::policy::RoutingPolicy;

    use crate::app::router::fixture::settings;

    let on = settings(RoutingPolicy::default());
    let off = settings(RoutingPolicy {
        agentic_cli_drop_params: false,
        ..RoutingPolicy::default()
    });
    let plain = parse_controls(&[], None).unwrap();
    for (client, agent) in [
        ("claude code", "claude-code/2.0.1"),
        ("claude cli", "claude-cli/1.0"),
        ("codex", "codex_cli_rs/0.5"),
    ] {
        let served = with_agentic_cli_default(plain.clone(), &on, &user_agent(agent));
        assert_eq!(
            served.drop_params,
            Some(true),
            "{client}: dropping is the default"
        );
        let kept = with_agentic_cli_default(plain.clone(), &off, &user_agent(agent));
        assert_eq!(kept.drop_params, None, "{client}: the group turned it off");
    }
    for agent in ["curl/8.0", "Mozilla/5.0", "openai-python/1.0", "cursor/0.4"] {
        let other = with_agentic_cli_default(plain.clone(), &on, &user_agent(agent));
        assert_eq!(
            other.drop_params, None,
            "{agent} is not an agentic CLI of the row"
        );
    }
    assert_eq!(
        with_agentic_cli_default(plain.clone(), &on, &[]).drop_params,
        None
    );
    let explicit = parsed(json!({"drop_params": false}));
    let refused = with_agentic_cli_default(explicit, &on, &user_agent("codex_cli_rs/0.5"));
    assert_eq!(
        refused.drop_params,
        Some(false),
        "the client's own value wins"
    );
}

async fn insert_agent(
    pool: &sqlx::PgPool,
    owner: Option<litellm_domain::ids::OrgId>,
    name: &str,
) -> litellm_domain::ids::AgentId {
    use litellm_infra_postgres::ids::to_uuid;
    let id = litellm_domain::ids::AgentId::new(ulid::Ulid::new());
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
         VALUES ($1, $2, $3, '{}'::jsonb, '0.3', 'a2a')",
        to_uuid(id.ulid()),
        owner.map(|org| to_uuid(org.ulid())),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

/// A.3.13.1 `x-litellm-agent-id` (`Open`): the named agent must be a registered agent the caller's
/// team may call (§8.23.7, the team's `allowed_agents`), otherwise the call is 403 before any
/// upstream call; a callable agent is served.
#[tokio::test]
async fn an_agent_id_header_naming_an_agent_the_team_may_not_call_is_403_and_reaches_no_upstream()
{
    bounded(async {
        use litellm_infra_postgres::ids::to_uuid;
        use std::sync::atomic::Ordering;
        let mut rig = Rig::open("rows_agent_id_header", Setup::default()).await;
        super::stream::stubbed(&mut rig, "agentic").await;
        let pool = rig.pg().clone();
        let callable = insert_agent(&pool, Some(rig.org()), "callable").await;
        let uncallable = insert_agent(&pool, Some(rig.org()), "uncallable").await;
        let unknown = litellm_domain::ids::AgentId::new(ulid::Ulid::new());
        sqlx::query!(
            "UPDATE teams SET allowed_agents = $2 WHERE id = $1",
            to_uuid(rig.stack.fx.team.ulid()),
            &[to_uuid(callable.ulid())]
        )
        .execute(&pool)
        .await
        .unwrap();
        for (case, agent) in [
            ("an agent outside the team's list", uncallable.to_string()),
            ("an agent that is not registered", unknown.to_string()),
            ("a value that is not an agent id", "agent-1".to_owned()),
        ] {
            let refused = rig
                .call(chat("agentic"), &[("x-litellm-agent-id", agent.as_str())])
                .await;
            let error = refused.expect_err(case);
            assert_eq!(
                litellm_api_http::error::status_and_code(&error).0,
                axum::http::StatusCode::FORBIDDEN,
                "{case}: {error:?}"
            );
        }
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            0,
            "a refused agent id reaches no upstream"
        );
        let served = rig
            .call(
                chat("agentic"),
                &[("x-litellm-agent-id", callable.to_string().as_str())],
            )
            .await
            .unwrap();
        assert_eq!(served.status, 200);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}
