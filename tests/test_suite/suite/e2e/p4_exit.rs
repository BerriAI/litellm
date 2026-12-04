//! P4 exit cases through the gateway process (plan Task 28). The cases that need a real provider
//! are gated by E-LIVE-1: without their variables they are skipped and recorded in
//! `skipped.tsv`; with them they are still skipped as unwritten in local mode and fail in
//! release and record mode, so a skip is never read as a pass.
//!
//! The other cases run the real server binary over real PostgreSQL and Redis. The upstream is the
//! local OpenAI-compatible endpoint of `p3_wiring` (D2 narrow exception, plan E-T21-1: its
//! numbers drive this repository's settlement arithmetic and imitate no provider's bytes); a
//! Responses call reaches it through the chat bridge (design §7.5.3 B5), which is why these
//! cases need no Responses byte stub.

use std::time::{Duration, Instant};

use litellm_domain::keys::parse_key;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::live;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use ulid::Ulid;

use crate::server::p3_wiring::{
    Gateway, Live, Reply, Setup, Upstream, post_request, send, test_key,
};
use crate::server::p4_wiring::StallingUpstream;
use crate::server::{STARTUP, set};

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn legacy_response_id_is_404() {
    let live = Live::open("e2e_p4_legacy_id", Setup::default()).await;
    let get = |id: &str| {
        format!(
            "GET /v1/responses/{id} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\n\r\n",
            live.gateway.key()
        )
    };
    let legacy = send(live.server.port(), &get("resp_abc123")).await;
    let unknown = send(live.server.port(), &get("resp_01ARZ3NDEKTSV4RRFFQ69G5FAV")).await;
    assert_eq!(legacy.status, 404, "{}", legacy.body);
    assert_eq!(unknown.status, 404, "{}", unknown.body);
    assert_eq!(
        legacy.json(),
        unknown.json(),
        "a legacy id and an unknown id answer alike"
    );
}

const REALTIME_BILLING: &str = "e2e::p4_exit::realtime_turn_billing_matrix";
const JOBS: &str = "e2e::p4_exit::async_jobs_create_poll_cancel_deadline_and_stale_poller";
const MANAGED_FILES: &str =
    "e2e::p4_exit::managed_files_three_deployments_partial_failure_and_delete";

const UNWRITTEN: &str = "the live provider run (live register section 25)";

/// With the variables present the run is still unwritten: local mode records the skip with that
/// reason, release and record mode fail.
fn gated(test: &str, vars: &[&str]) {
    if live::require(test, vars).unwrap().is_none() {
        return;
    }
    live::evaluate(
        live::mode().unwrap(),
        test,
        &[UNWRITTEN],
        live::skip_log().unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn realtime_turn_billing_matrix() {
    gated(
        REALTIME_BILLING,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_REALTIME_MODEL",
        ],
    );
}

#[tokio::test]
async fn async_jobs_create_poll_cancel_deadline_and_stale_poller() {
    gated(
        JOBS,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_BATCH_MODEL",
        ],
    );
}

#[tokio::test]
async fn managed_files_three_deployments_partial_failure_and_delete() {
    gated(
        MANAGED_FILES,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_FILES_DEPLOYMENTS",
        ],
    );
}

const GROUP: &str = "chat-main";
const LENGTH_CUT_COMPLETION: &str = r#"{"id":"chatcmpl-cut","object":"chat.completion","created":1,"model":"mistral-small-latest","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#;

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn authed(method: &str, path: &str, key: &str) -> String {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {key}\r\n\r\n"
    )
}

async fn create(port: u16, key: &str, body: &Value) -> Reply {
    send(
        port,
        &post_request("/v1/responses", Some(key), &[], &body.to_string()),
    )
    .await
}

async fn read(port: u16, key: &str, id: &str) -> Reply {
    send(port, &authed("GET", &format!("/v1/responses/{id}"), key)).await
}

fn id_of(reply: &Reply) -> String {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["id"]
        .as_str()
        .unwrap_or_else(|| panic!("no id: {}", reply.body))
        .to_owned()
}

/// The answer to an unknown or foreign id with the id itself taken out, so two of them compare.
fn without_id(reply: &Reply, id: &str) -> String {
    reply.body.replace(id, "<id>")
}

fn unknown_response_id() -> String {
    litellm_domain::ids::ResponseId::from_ulid(Ulid::new()).to_string()
}

async fn wait_for_status(port: u16, key: &str, id: &str, want: &str, within: Duration) -> Value {
    let deadline = Instant::now() + within;
    loop {
        let reply = read(port, key, id).await;
        assert_eq!(reply.status, 200, "{}", reply.body);
        let body = reply.json();
        if body["status"] == want {
            return body;
        }
        assert!(
            Instant::now() < deadline,
            "{id} is {} and not {want}: {body}",
            body["status"]
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn deleted(gateway: &Gateway, id: &str) -> bool {
    sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM responses WHERE id = $1"#,
        id
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap()
}

struct NewKey<'a> {
    secret: &'a str,
    owner_user: Option<Ulid>,
    service_account: Option<Ulid>,
    predecessor: Option<Ulid>,
}

/// Inserts an active, issued key of the fixture's team and returns its id. A key of a service
/// account carries the account's role as its bound role (a DDL check); a successor takes its
/// predecessor's lineage.
async fn insert_key(gateway: &Gateway, key: NewKey<'_>) -> Ulid {
    let id = Ulid::new();
    let parsed = parse_key(key.secret).unwrap();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id, \
                               owner_service_account_id, bound_role, predecessor_key_id, \
                               key_hash, key_prefix, issued_at) \
         VALUES ($1::uuid, COALESCE($2::uuid, $1::uuid), $3, $4, 'active', $5, $6, \
                 CASE WHEN $6::uuid IS NULL THEN NULL ELSE 'member' END, $2, $7, $8, now())",
        to_uuid(id),
        key.predecessor.map(to_uuid),
        to_uuid(ids.org),
        to_uuid(ids.team),
        key.owner_user.map(to_uuid),
        key.service_account.map(to_uuid),
        parsed.hash.0.as_slice(),
        parsed.prefix.to_string()
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    id
}

/// A new user of the fixture's team holding `role` ("member" or "team_admin"), with a key of
/// their own; returns the key string. The change is published and awaited.
async fn team_user_key(gateway: &Gateway, role: &str) -> String {
    let user = Ulid::new();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
        to_uuid(user),
        format!("{role}-{user}@example.test"),
        to_uuid(ids.org)
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role, project_id) \
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(Ulid::new()),
        to_uuid(user),
        to_uuid(ids.org),
        Some(to_uuid(ids.team)),
        role,
        None::<uuid::Uuid>
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let secret = test_key();
    insert_key(
        gateway,
        NewKey {
            secret: &secret,
            owner_user: Some(user),
            service_account: None,
            predecessor: None,
        },
    )
    .await;
    gateway.publish_org_config(GROUP).await;
    secret
}

/// Turns the response cache of the gateway-wide group on and waits until a repeated chat call is
/// answered from it (design §8.5: caching is off unless the group enables it).
async fn enable_group_cache(live: &Live) {
    sqlx::query!(
        "UPDATE model_groups SET cache_policy = $2 WHERE name = $1 AND owner_org IS NULL",
        GROUP,
        json!({"enabled": true, "ttl_s": 600})
    )
    .execute(live.pool())
    .await
    .unwrap();
    live.publish_global_config().await;
    let probe = r#"{"model":"chat-main","messages":[{"role":"user","content":"cache-probe"}],"max_tokens":16}"#;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let before = live.upstream.calls();
        for _ in 0..2 {
            let reply = send(
                live.port(),
                &post_request("/v1/chat/completions", Some(live.key()), &[], probe),
            )
            .await;
            assert_eq!(reply.status, 200, "{}", reply.body);
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        if live.upstream.calls() - before <= 1 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the group cache is not in effect"
        );
    }
}

/// Design §11 (two identical Responses requests hit the cache), §8.5, §8.15: a hit is a new
/// resource with its own id and metadata, deleting one leaves the other, a `store = false`
/// call leaves nothing to read, and a deleted parent cannot be continued through the cache.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn responses_cache_returns_distinct_ids() {
    let live = Live::open("e2e_p4_responses_cache", Setup::default()).await;
    let (port, key) = (live.port(), live.key().to_owned());
    enable_group_cache(&live).await;

    let ask =
        |tag: &str| json!({"model": GROUP, "input": "hi", "store": true, "metadata": {"n": tag}});
    let calls = live.upstream.calls();
    let first = create(port, &key, &ask("a")).await;
    let first_id = id_of(&first);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let second = create(port, &key, &ask("b")).await;
    let second_id = id_of(&second);
    assert_eq!(
        live.upstream.calls(),
        calls + 1,
        "the second call was answered from the cache: {}",
        second.body
    );
    assert_ne!(first_id, second_id, "a hit is a new resource");
    assert_eq!(first.json()["metadata"], json!({"n": "a"}));
    assert_eq!(
        second.json()["metadata"],
        json!({"n": "b"}),
        "a hit carries the metadata of its own request"
    );
    for (id, tag) in [(&first_id, "a"), (&second_id, "b")] {
        let got = read(port, &key, id).await;
        assert_eq!(got.status, 200, "{}", got.body);
        assert_eq!(got.json()["id"], id.as_str());
        assert_eq!(got.json()["metadata"], json!({"n": tag}));
    }

    let unstored = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "store": false}),
    )
    .await;
    let unstored_id = id_of(&unstored);
    assert_eq!(
        read(port, &key, &unstored_id).await.status,
        404,
        "a store=false call leaves no resource to read"
    );

    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{first_id}"), &key),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(read(port, &key, &first_id).await.status, 404);
    assert_eq!(
        read(port, &key, &second_id).await.status,
        200,
        "deleting one does not touch the other"
    );
    let through_cache = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "previous_response_id": first_id}),
    )
    .await;
    assert_eq!(
        through_cache.status, 404,
        "a deleted parent cannot be continued, cache or not: {}",
        through_cache.body
    );
}

/// Design §8.15: an incomplete terminal (here the upstream cut the answer at its output limit,
/// which the chat bridge reports as `incomplete_details.reason = max_output_tokens`) is stored and
/// readable with its reason and partial output, only a completed response can be continued, and
/// DELETE ends all reading. The failed terminal needs a Responses answer with status `failed`,
/// which no chat upstream produces: it stays a live debt (live register section 25).
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn responses_incomplete_is_stored_readable_and_not_continuable() {
    let upstream = Upstream::start_answering(Duration::ZERO, LENGTH_CUT_COMPLETION).await;
    let gateway = Gateway::open("e2e_p4_responses_incomplete", &upstream.base, None, |_| {}).await;
    let live = Live { gateway, upstream };
    let (port, key) = (live.port(), live.key().to_owned());

    let made = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "store": true, "max_output_tokens": 16}),
    )
    .await;
    let id = id_of(&made);
    assert_eq!(made.json()["status"], "incomplete", "{}", made.body);
    assert_eq!(
        made.json()["incomplete_details"]["reason"],
        "max_output_tokens"
    );

    let got = read(port, &key, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    let body = got.json();
    assert_eq!(body["status"], "incomplete");
    assert_eq!(body["incomplete_details"]["reason"], "max_output_tokens");
    assert!(
        body["output"].to_string().contains("\"ok\""),
        "the partial output is kept: {body}"
    );

    let calls = live.upstream.calls();
    let follow_up = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "more", "previous_response_id": id}),
    )
    .await;
    assert_eq!(follow_up.status, 400, "{}", follow_up.body);
    assert_eq!(
        follow_up.json()["error"]["code"],
        "previous_response_not_completed"
    );
    assert_eq!(
        live.upstream.calls(),
        calls,
        "a refused continuation never reaches the upstream"
    );

    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{id}"), &key),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(read(port, &key, &id).await.status, 404);
}

/// Design §8.15: a ServiceAccount's resource is read and continued by any key of the same
/// account, so a rotation (a successor key, the predecessor revoked) keeps access; a user of the
/// same team is told 404.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn service_account_continues_after_rotation() {
    let live = Live::open("e2e_p4_service_account", Setup::default()).await;
    let (port, ids) = (live.port(), *live.ids());
    let account = Ulid::new();
    sqlx::query!(
        "INSERT INTO service_accounts (id, org_id, team_id, name, role, created_by_user_id) \
         VALUES ($1, $2, $3, 'bot', 'member', $4)",
        to_uuid(account),
        to_uuid(ids.org),
        to_uuid(ids.team),
        to_uuid(ids.user)
    )
    .execute(live.pool())
    .await
    .unwrap();
    let first_key = test_key();
    let first_id = insert_key(
        &live,
        NewKey {
            secret: &first_key,
            owner_user: None,
            service_account: Some(account),
            predecessor: None,
        },
    )
    .await;
    let colleague = team_user_key(&live, "member").await;

    let made = create(
        port,
        &first_key,
        &json!({"model": GROUP, "input": "hi", "store": true}),
    )
    .await;
    let id = id_of(&made);
    let owners = sqlx::query!(
        "SELECT owner_user_id, owner_service_account_id FROM responses WHERE id = $1",
        id
    )
    .fetch_one(live.pool())
    .await
    .unwrap();
    assert_eq!(owners.owner_service_account_id, Some(to_uuid(account)));
    assert_eq!(owners.owner_user_id, None);

    let second_key = test_key();
    insert_key(
        &live,
        NewKey {
            secret: &second_key,
            owner_user: None,
            service_account: Some(account),
            predecessor: Some(first_id),
        },
    )
    .await;
    sqlx::query!(
        "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
        to_uuid(first_id)
    )
    .execute(live.pool())
    .await
    .unwrap();
    live.publish_org_config(GROUP).await;

    let got = read(port, &second_key, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    let child = create(
        port,
        &second_key,
        &json!({"model": GROUP, "input": "more", "store": true, "previous_response_id": id}),
    )
    .await;
    let child_id = id_of(&child);
    let parent = sqlx::query_scalar!(
        "SELECT previous_response_id FROM responses WHERE id = $1",
        child_id
    )
    .fetch_one(live.pool())
    .await
    .unwrap();
    assert_eq!(parent.as_deref(), Some(id.as_str()));

    let foreign = read(port, &colleague, &id).await;
    assert_eq!(foreign.status, 404, "{}", foreign.body);
}

/// Design §8.15 and §11 (a non-creator reads a same-team Response): 404 for the same-team
/// member on GET, input items and DELETE with the answer an unknown id gets, 200 for the team
/// admin, who can also continue and delete it.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn non_creator_reads_same_team_response_404_team_admin_200() {
    let live = Live::open("e2e_p4_team_visibility", Setup::default()).await;
    let (port, creator) = (live.port(), live.key().to_owned());
    let colleague = team_user_key(&live, "member").await;
    let admin = team_user_key(&live, "team_admin").await;

    let id = id_of(
        &create(
            port,
            &creator,
            &json!({"model": GROUP, "input": "hi", "store": true}),
        )
        .await,
    );
    let items = format!("/v1/responses/{id}/input_items");
    assert_eq!(read(port, &creator, &id).await.status, 200);

    let unknown = unknown_response_id();
    let unknown_answer = read(port, &colleague, &unknown).await;
    assert_eq!(unknown_answer.status, 404, "{}", unknown_answer.body);
    for (what, raw) in [
        (
            "get",
            authed("GET", &format!("/v1/responses/{id}"), &colleague),
        ),
        ("input_items", authed("GET", &items, &colleague)),
        (
            "delete",
            authed("DELETE", &format!("/v1/responses/{id}"), &colleague),
        ),
    ] {
        let reply = send(port, &raw).await;
        assert_eq!(reply.status, 404, "{what}: {}", reply.body);
        assert_eq!(
            without_id(&reply, &id),
            without_id(&unknown_answer, &unknown),
            "{what}: a foreign id is told apart from an unknown one"
        );
    }
    assert!(!deleted(&live, &id).await, "a refused delete left a mark");

    let got = read(port, &admin, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    assert_eq!(got.json()["id"], id.as_str());
    assert_eq!(send(port, &authed("GET", &items, &admin)).await.status, 200);
    let continued = create(
        port,
        &admin,
        &json!({"model": GROUP, "input": "more", "store": true, "previous_response_id": id}),
    )
    .await;
    assert_eq!(continued.status, 200, "{}", continued.body);
    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{id}"), &admin),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert!(deleted(&live, &id).await);
}

/// The `data:` events a followed stream delivers within `window`; a following stream does not
/// end while the run does not.
async fn follow(port: u16, key: &str, id: &str, query: &str, window: Duration) -> Vec<Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let path = format!("/v1/responses/{id}?stream=true{query}");
    stream
        .write_all(authed("GET", &path, key).as_bytes())
        .await
        .unwrap();
    let mut raw = Vec::new();
    drop(tokio::time::timeout(window, stream.read_to_end(&mut raw)).await);
    let text = String::from_utf8_lossy(&raw).into_owned();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

fn sequence_numbers(events: &[Value]) -> Vec<u64> {
    events
        .iter()
        .map(|event| {
            event["sequence_number"]
                .as_u64()
                .unwrap_or_else(|| panic!("an event without a sequence number: {event}"))
        })
        .collect()
}

fn recovering(config: &mut toml::Table) {
    set(config, "billing.lease_ttl", text("42s"));
    set(config, "billing.pg_failover_rto", text("1s"));
    set(config, "cache.lookup_timeout", text("200ms"));
    set(config, "postgres.admission_statement_timeout", text("2s"));
    set(config, "billing.recovery_interval", text("1s"));
}

async fn background(port: u16, key: &str) -> String {
    let created = create(
        port,
        key,
        &json!({"model": GROUP, "input": "hi", "background": true, "store": true}),
    )
    .await;
    assert_eq!(created.json()["status"], "queued", "{}", created.body);
    id_of(&created)
}

/// Design §8.18.4.1: a background response is returned queued, polled to in_progress with its
/// partial output, followed and resumed by `starting_after` (only events after it), cancelled
/// (the run stops and settles on the partial evidence); a run whose gateway is killed with
/// SIGKILL is taken over after its lease expires: the resource ends `failed` with
/// `gateway_execution_lost`, its persisted partial output stays readable and its operation is
/// uncertain.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn background_responses_poll_resume_cancel_and_kill_9() {
    let upstream = StallingUpstream::start().await;
    let mut gateway = Gateway::open("e2e_p4_background", &upstream.base, None, recovering).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());

    let cancelled = background(port, &key).await;
    upstream
        .wait_for_calls(1, || gateway.server.output_text())
        .await;
    let polled = wait_for_status(
        port,
        &key,
        &cancelled,
        "in_progress",
        Duration::from_secs(15),
    )
    .await;
    assert!(
        polled["output"].to_string().contains("kept"),
        "the persisted partial output is folded into the poll: {polled}"
    );

    tokio::time::sleep(Duration::from_secs(1)).await;
    let all = sequence_numbers(&follow(port, &key, &cancelled, "", Duration::from_secs(2)).await);
    assert!(all.len() >= 3, "{all:?}");
    assert!(all.windows(2).all(|pair| pair[0] < pair[1]), "{all:?}");
    let cut = all[0];
    let resumed = sequence_numbers(
        &follow(
            port,
            &key,
            &cancelled,
            &format!("&starting_after={cut}"),
            Duration::from_secs(2),
        )
        .await,
    );
    assert_eq!(
        resumed,
        all.iter()
            .copied()
            .filter(|seq| *seq > cut)
            .collect::<Vec<_>>(),
        "a resumed stream carries the events after `starting_after` and no other"
    );

    let cancel =
        |id: &str| post_request(&format!("/v1/responses/{id}/cancel"), Some(&key), &[], "{}");
    let asked = send(port, &cancel(&cancelled)).await;
    assert_eq!(asked.status, 200, "{}", asked.body);
    wait_for_status(port, &key, &cancelled, "cancelled", Duration::from_secs(30)).await;
    let again = send(port, &cancel(&cancelled)).await;
    assert_eq!(again.status, 200, "{}", again.body);
    assert_eq!(
        again.json()["status"],
        "cancelled",
        "a repeated cancel is idempotent"
    );
    let bases = sqlx::query_scalar!(
        r#"SELECT settlement_basis AS "basis!" FROM billing_operations
            WHERE response_id = $1 AND settlement_basis IS NOT NULL ORDER BY created_at"#,
        cancelled
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap();
    assert_eq!(
        bases,
        vec!["partial_evidence".to_owned()],
        "a cancelled run settles on the partial evidence of what streamed"
    );

    let lost = background(port, &key).await;
    upstream
        .wait_for_calls(2, || gateway.server.output_text())
        .await;
    wait_for_status(port, &key, &lost, "in_progress", Duration::from_secs(15)).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    gateway.server.sigkill().unwrap();
    let peer = gateway.spawn_peer("e2e_p4_background_peer", recovering);
    peer.wait_ready(STARTUP).await.unwrap();

    let failed =
        wait_for_status(peer.port(), &key, &lost, "failed", Duration::from_secs(150)).await;
    assert_eq!(
        failed["error"]["code"], "gateway_execution_lost",
        "{failed}"
    );
    assert!(
        failed["output"].to_string().contains("kept"),
        "the persisted partial output stays readable: {failed}"
    );
    let states = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE response_id = $1",
        lost
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap();
    assert_eq!(
        states,
        vec!["uncertain".to_owned()],
        "the lost run cannot be proven stopped, so its reservation stays"
    );
    let still = read(peer.port(), &key, &cancelled).await;
    assert_eq!(
        still.json()["status"],
        "cancelled",
        "{}",
        peer.output_text()
    );
}

async fn embed(port: u16, key: &str, inputs: usize) -> Reply {
    let texts: Vec<String> = (0..inputs).map(|n| format!("t{n}")).collect();
    send(
        port,
        &post_request(
            "/v1/embeddings",
            Some(key),
            &[],
            &json!({"model": GROUP, "input": texts}).to_string(),
        ),
    )
    .await
}

/// PostgreSQL's next transaction id: it advances only for transactions that write, and at once,
/// unlike `pg_stat_database.xact_commit`, whose per-backend counts reach the shared statistics
/// up to ten seconds late.
async fn write_xid(gateway: &Gateway) -> i64 {
    sqlx::query_scalar!(r#"SELECT pg_current_xact_id()::text::bigint AS "xid!""#)
        .fetch_one(gateway.pool())
        .await
        .unwrap()
}

/// Design §11 (embeddings 2048 inputs through a max_batch = 1 provider: only 2+1 PostgreSQL
/// transactions, the 2048 part operations settled at once) and §8.4: the call becomes 2048
/// upstream calls, its 2049 ledger rows (the root and one per part) are settled by one
/// transaction, and the PostgreSQL write transactions of the call do not grow with the part
/// count. The exact 2 + 1 is the span count of `app::inference::embeddings`; here the bound is
/// far below one transaction per part.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn embeddings_2048_parts_use_two_plus_one_pg_transactions() {
    const PARTS: usize = 2048;
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_with_policy(
        "e2e_p4_embeddings_parts",
        &upstream.base,
        "mistral-embed",
        None,
        |_| {},
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    sqlx::query!(
        "UPDATE deployments SET params = $1 WHERE provider = 'mistral'",
        json!({"embeddings_max_batch": 1})
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    gateway.publish_global_config().await;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let before = upstream.calls();
        assert_eq!(embed(port, &key, 3).await.status, 200);
        if upstream.calls() - before == 3 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the batch limit is not in effect"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let before_one = write_xid(&gateway).await;
    assert_eq!(embed(port, &key, 1).await.status, 200);
    let before_many = write_xid(&gateway).await;
    let calls = upstream.calls();
    let reply = embed(port, &key, PARTS).await;
    let after_many = write_xid(&gateway).await;
    assert_eq!(reply.status, 200, "{}", gateway.server.output_text());
    assert_eq!(
        upstream.calls() - calls,
        PARTS,
        "one upstream call per part"
    );
    let body = reply.json();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), PARTS);
    assert!(
        data.iter()
            .enumerate()
            .all(|(position, item)| item["index"] == position),
        "the vectors are in input order"
    );
    assert_eq!(
        body["usage"]["prompt_tokens"], PARTS,
        "usage is the sum of the parts"
    );

    let ledger = sqlx::query!(
        r#"SELECT count(*) AS "rows!", count(*) FILTER (WHERE state = 'settled') AS "settled!",
                  count(DISTINCT xmin::text) AS "settling_txns!"
             FROM billing_operations
            WHERE request_id = (SELECT request_id FROM billing_operations
                                 WHERE part_index = 2048 LIMIT 1)"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    assert_eq!(ledger.rows, 2049, "the root and one operation per part");
    assert_eq!(ledger.settled, 2049);
    assert_eq!(
        ledger.settling_txns, 1,
        "the 2048 parts and the root are settled by one transaction"
    );
    // Each reading of the counter is itself one transaction.
    let one_part = before_many - before_one - 1;
    let many_parts = after_many - before_many - 1;
    assert!(
        many_parts <= one_part + 128,
        "{many_parts} write transactions for {PARTS} parts against {one_part} for one: the \
         ledger commits per part"
    );
}
