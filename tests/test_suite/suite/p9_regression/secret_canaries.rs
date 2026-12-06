//! Secrets never reach a sink (design §8.23 common conventions, plan Task 55 group 2): a unique
//! canary string is put into every secret the running server can be given through its own
//! surfaces, the flow runs, and the canaries are searched in everything the server wrote or
//! answered: replies, error bodies, log and span output, metrics, the request log, the audit log,
//! the event outbox and log and the event payloads.
//!
//! Carried here: the upstream credential of a deployment (seed), the static headers of an agent
//! and the header, query and body secrets of its kill switch (admin API). The secrets that only
//! exist behind a feature backend are cited with the test that scans for them there: plugin keys,
//! the session callback key, external prompt-source tokens and the runner request token. `Debug`
//! output has no sink in a running server; it is pinned by those same tests.

use std::time::{Duration, Instant};

use litellm_test_suite::canary::CanarySet;
use serde_json::{Value, json};

use super::{Cited, assert_cited};
use crate::server::p3_wiring::{Gateway, Upstream, post_request, send};
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http};
use crate::server::p9_wiring::raw;
use crate::server::set;

const LABELS: [&str; 5] = [
    "upstream_credential",
    "agent_static_header",
    "kill_switch_header",
    "kill_switch_query",
    "kill_switch_body",
];

const CHAT_BODY: &str =
    r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#;

fn seed(upstream: &str, credential: &str) -> String {
    format!(
        r#"
[[credentials]]
name = "mistral-main"
kind = "api_key"
payload = {{ api_key = "{credential}" }}

[[model_groups]]
name = "chat-main"

[[deployments]]
model_group = "chat-main"
provider = "mistral"
endpoint = {{ kind = "url", base_url = "{upstream}" }}
upstream_model = "mistral-small-latest"
credential = "mistral-main"
"#
    )
}

/// The row count of each sink table whose rows hold the canary, by `row_to_json`; a table the
/// server never wrote simply holds no row.
async fn rows_holding(pool: &sqlx::PgPool, canary: &str) -> Vec<(&'static str, i64)> {
    let request_logs = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM request_logs r WHERE row_to_json(r)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let request_log_bodies = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM request_log_bodies b WHERE row_to_json(b)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let audit_log = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log a WHERE row_to_json(a)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let event_outbox = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox o WHERE row_to_json(o)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let event_log = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_log l WHERE row_to_json(l)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let event_payloads = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_payloads p WHERE row_to_json(p)::text LIKE '%' || $1 || '%'"#,
        canary
    )
    .fetch_one(pool)
    .await
    .unwrap();
    vec![
        ("request_logs", request_logs),
        ("request_log_bodies", request_log_bodies),
        ("audit_log", audit_log),
        ("event_outbox", event_outbox),
        ("event_log", event_log),
        ("event_payloads", event_payloads),
    ]
}

/// Waits until the request log writer has flushed at least one row, so that the log tables are
/// scanned after the flow's writes and not before them.
async fn wait_for_request_log(pool: &sqlx::PgPool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_logs"#)
            .fetch_one(pool)
            .await
            .unwrap();
        if rows > 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the request log never held a call"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn no_canary_appears_in_any_sink_after_the_full_p9_flow() {
    let canaries = CanarySet::new(&LABELS);
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_seeded_configured(
        "p9_canary_flow",
        &seed(&upstream.base, canaries.value("upstream_credential")),
        None,
        |_, config| {
            set(config, "auth.master_key", MASTER.into());
            set(config, "auth.break_glass", true.into());
        },
    )
    .await;
    let port = gateway.server().port();
    let key = gateway.key().to_owned();
    let mut replies = String::new();

    // the data plane: a chat call with the seeded credential, memory and skills on the same key
    let chat = send(
        port,
        &post_request("/v1/chat/completions", Some(&key), &[], CHAT_BODY),
    )
    .await;
    assert_eq!(chat.status, 200, "{}", chat.body);
    replies.push_str(&chat.body);
    let memory = send(
        port,
        &raw(
            "POST",
            "/v1/memory",
            Some(&key),
            &json!({"key": "canary-flow", "value": "plain"}).to_string(),
        ),
    )
    .await;
    assert!(
        memory.status == 200 || memory.status == 201,
        "{}",
        memory.body
    );
    replies.push_str(&memory.body);
    let skills = send(
        port,
        &raw(
            "GET",
            "/v1/skills?custom_llm_provider=litellm_proxy",
            Some(&key),
            "",
        ),
    )
    .await;
    replies.push_str(&skills.body);

    // the admin plane: an agent whose static header and kill switch carry the canaries
    let bearer = format!("Bearer {MASTER}");
    let json_auth = [
        ("Authorization", bearer.as_str()),
        ("Content-Type", "application/json"),
    ];
    let (status, body) = http(
        gateway.server(),
        "POST",
        "/admin/v1/bootstrap",
        &json_auth,
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}).to_string(),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let agent = json!({
        "name": "canary-agent",
        "card": {"name": "canary-agent"},
        "backend_kind": "a2a",
        "backend_url": "https://agent.example.com/",
        "price": {"cost_per_query": "0"},
        "static_headers": {"x-agent-token": canaries.value("agent_static_header")},
        "kill_switch": {
            "url": "https://hook.example.com/",
            "headers": {"x-hook": canaries.value("kill_switch_header")},
            "query_params": {"t": canaries.value("kill_switch_query")},
            "body": {"b": canaries.value("kill_switch_body")},
        },
    })
    .to_string();
    let (status, created) = http(
        gateway.server(),
        "POST",
        "/admin/v1/agents",
        &json_auth,
        &agent,
    )
    .await;
    assert_eq!(status, 201, "{created}");
    replies.push_str(&created);
    let id = serde_json::from_str::<Value>(&created).unwrap()["id"]
        .as_str()
        .map(str::to_owned);
    // the same create again is an error reply that carries the request's values in no form
    let (status, duplicate) = http(
        gateway.server(),
        "POST",
        "/admin/v1/agents",
        &json_auth,
        &agent,
    )
    .await;
    assert!(status >= 400, "{duplicate}");
    replies.push_str(&duplicate);
    let (_, listed) = http(gateway.server(), "GET", "/admin/v1/agents", &json_auth, "").await;
    replies.push_str(&listed);
    if let Some(id) = id {
        let (_, read) = http(
            gateway.server(),
            "GET",
            &format!("/admin/v1/agents/{id}"),
            &json_auth,
            "",
        )
        .await;
        replies.push_str(&read);
    }

    // the sinks
    wait_for_request_log(gateway.pool()).await;
    tokio::time::sleep(Duration::from_secs(3)).await;
    let metrics = gateway
        .server()
        .get_metrics("/metrics", &[])
        .await
        .map(|(_, body)| body)
        .unwrap_or_default();
    let output = gateway.server().output_text();
    for (name, text) in [
        ("replies", &replies),
        ("server output", &output),
        ("metrics", &metrics),
    ] {
        canaries.assert_absent(name, text);
    }
    for canary in canaries.values() {
        for (table, hits) in rows_holding(gateway.pool(), canary).await {
            assert_eq!(
                hits,
                0,
                "a canary of {:?} is in a row of {table}",
                canaries.labels_in(canary)
            );
        }
    }
}

#[test]
fn the_secrets_behind_a_feature_backend_are_pinned_by_that_features_test() {
    assert_cited(&[
        Cited {
            family: "external prompt source token",
            file: "app/prompts/sources.rs",
            test: "a_credential_of_another_owner_is_not_sent_and_the_token_never_reaches_a_record",
        },
        Cited {
            family: "session callback key",
            file: "app/sandbox/session.rs",
            test: "the_key_plaintext_reaches_the_runner_and_is_never_stored",
        },
        Cited {
            family: "plugin key",
            file: "app/platform/ui_plugins.rs",
            test: "a_disabled_plugin_gets_no_claim_and_is_not_listed_and_the_list_shows_no_key",
        },
        Cited {
            family: "agent secrets in logs and audit",
            file: "app/agents/service.rs",
            test: "agent_secrets_never_reach_logs_or_audit_details",
        },
        Cited {
            family: "hosted backend key in the sandboxed process",
            file: "sandbox_runner/backends_hosted.rs",
            test: "hosted_backend_api_key_never_reaches_the_sandboxed_process_env_or_logs",
        },
        Cited {
            family: "upstream credentials of an MCP call",
            file: "app/mcp/call.rs",
            test: "resolved_upstream_credentials_never_in_logs_spans_errors_or_debug",
        },
        Cited {
            family: "admin sample canary in every response, audit and log",
            file: "http_identity/admin_samples.rs",
            test: "secret_canary_never_appears_in_any_response_audit_log_or_request_log",
        },
        Cited {
            family: "marketplace key leaves no trace",
            file: "server/p9_wiring.rs",
            test: "a_key_in_the_marketplace_url_leaves_no_trace_in_the_request_log_the_logs_or_the_headers",
        },
    ]);
}
