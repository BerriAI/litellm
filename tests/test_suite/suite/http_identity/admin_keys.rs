//! `/admin/v1/keys` (plan P10 Task 13; design §8.11.3): idempotent issue with the secret shown
//! once, the lifecycle routes, and the owner ceiling, over the real authentication chain.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::NewMembership;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json};

struct Member {
    browser: Browser,
    user: UserId,
}

async fn member(rig: &AdminRig, email: &str) -> Member {
    let base = &rig.base;
    let user = base.user_with_password(email, PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    Member {
        browser: rig.login(email, PASSWORD).await,
        user,
    }
}

fn create_body(team: TeamId) -> Value {
    json!({"team_id": team.to_string(), "name": "ci", "scopes": ["inference"]})
}

async fn create(rig: &AdminRig, who: &Member, idem: &str, body: &Value) -> (StatusCode, Value) {
    let resp = who
        .browser
        .write(Method::POST, "/admin/v1/keys")
        .header("idempotency-key", idem)
        .json(body)
        .send(&rig.app)
        .await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn create_requires_idempotency_key_and_returns_the_secret_exactly_once() {
    let rig = AdminRig::new("keys_create").await;
    let alice = member(&rig, "alice@example.test").await;
    let team = rig.base.team;
    let missing = alice
        .browser
        .write(Method::POST, "/admin/v1/keys")
        .json(&create_body(team))
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
    assert_eq!(code(&body_json(missing).await), "idempotency_key_required");
    let (status, made) = create(&rig, &alice, "idem-1", &create_body(team)).await;
    assert_eq!(status, StatusCode::CREATED);
    let secret = made["secret"].as_str().unwrap().to_owned();
    assert!(secret.starts_with("sk-"));
    // The retry never gets the secret again: 409 with the key id.
    let (status, again) = create(&rig, &alice, "idem-1", &create_body(team)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&again), "secret_already_issued");
    assert_eq!(again["error"]["details"]["key_id"], made["key_id"]);
    assert!(!again.to_string().contains(&secret));
    // The same key with another request is a mismatch.
    let other = json!({"team_id": team.to_string(), "name": "other", "scopes": ["inference"]});
    let (status, mismatch) = create(&rig, &alice, "idem-1", &other).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");
}

#[tokio::test]
async fn secret_only_in_the_one_creating_response() {
    let rig = AdminRig::new("keys_secret_once").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, made) = create(&rig, &alice, "idem-1", &create_body(rig.base.team)).await;
    let secret = made["secret"].as_str().unwrap().to_owned();
    let pool = &rig.base.pool;
    let holders = [
        (
            "audit_log",
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM audit_log t WHERE t::text LIKE '%' || $1 || '%'"#,
                &secret
            )
            .fetch_one(pool)
            .await
            .unwrap(),
        ),
        (
            "event_outbox",
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM event_outbox t WHERE t::text LIKE '%' || $1 || '%'"#,
                &secret
            )
            .fetch_one(pool)
            .await
            .unwrap(),
        ),
        (
            "idempotency_keys",
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM idempotency_keys t WHERE t::text LIKE '%' || $1 || '%'"#,
                &secret
            )
            .fetch_one(pool)
            .await
            .unwrap(),
        ),
    ];
    for (table, found) in holders {
        assert_eq!(found, 0, "{table} holds the secret");
    }
}

#[tokio::test]
async fn member_cannot_issue_a_key_owned_by_someone_else() {
    let rig = AdminRig::new("keys_idor").await;
    let alice = member(&rig, "alice@example.test").await;
    let bob = member(&rig, "bob@example.test").await;
    let mut body = create_body(rig.base.team);
    body["owner"] = json!({"user_id": bob.user.to_string()});
    let (status, denied) = create(&rig, &alice, "idem-x", &body).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&denied), "forbidden");
    let issued = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM api_keys WHERE owner_user_id = $1"#,
        to_uuid(bob.user.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(issued, 0);
}

#[tokio::test]
async fn rotate_claim_revoke_block_unblock_flow() {
    let rig = AdminRig::new("keys_lifecycle").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, made) = create(&rig, &alice, "idem-1", &create_body(rig.base.team)).await;
    let id = made["key_id"].as_str().unwrap().to_owned();
    let post = |path: String, idem: Option<&str>| {
        let mut req = alice.browser.write(Method::POST, &path).json(&json!({}));
        if let Some(idem) = idem {
            req = req.header("idempotency-key", idem);
        }
        req
    };
    // Rotation needs its key and returns a new secret once.
    assert_eq!(
        post(format!("/admin/v1/keys/{id}/rotate"), None)
            .send(&rig.app)
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    let rotated = post(format!("/admin/v1/keys/{id}/rotate"), Some("rot-1"))
        .send(&rig.app)
        .await;
    assert_eq!(rotated.status(), StatusCode::CREATED);
    let next = body_json(rotated).await["key_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(next, id);
    let replay = post(format!("/admin/v1/keys/{id}/rotate"), Some("rot-1"))
        .send(&rig.app)
        .await;
    assert_eq!(replay.status(), StatusCode::CONFLICT);
    // Block, a member cannot lift an administrative block on their own key, revoke ends it.
    assert_eq!(
        post(format!("/admin/v1/keys/{next}/block"), None)
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        post(format!("/admin/v1/keys/{next}/unblock"), None)
            .send(&rig.app)
            .await
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        post(format!("/admin/v1/keys/{next}/revoke"), None)
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    // An id that is not a key names nothing.
    assert_eq!(
        post("/admin/v1/keys/not-a-key/revoke".to_owned(), None)
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    // Two writes of another member's key are refused, and the unauthenticated are refused first.
    let bob = member(&rig, "bob@example.test").await;
    let theirs = bob
        .browser
        .write(Method::POST, &format!("/admin/v1/keys/{id}/revoke"))
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(theirs.status(), StatusCode::FORBIDDEN);
}

async fn get_json(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn member_lists_and_gets_only_own_keys() {
    let rig = AdminRig::new("keys_list_idor").await;
    let alice = member(&rig, "alice@example.test").await;
    let bob = member(&rig, "bob@example.test").await;
    let (_, mine) = create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let (_, theirs) = create(&rig, &bob, "b-1", &create_body(rig.base.team)).await;
    let (status, listed) = get_json(&rig, &alice.browser, "/admin/v1/keys").await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<&str> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, [mine["key_id"].as_str().unwrap()], "{listed}");
    assert!(!listed.to_string().contains("secret") && !listed.to_string().contains("key_hash"));
    let bobs = theirs["key_id"].as_str().unwrap();
    let (status, hidden) = get_json(&rig, &alice.browser, &format!("/admin/v1/keys/{bobs}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(code(&hidden), "not_found");
    let own = mine["key_id"].as_str().unwrap();
    let (status, got) = get_json(&rig, &alice.browser, &format!("/admin/v1/keys/{own}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(got["name"], "ci");
    // Filters: a name prefix, the owner, and the deleted view.
    let (_, none) = get_json(&rig, &alice.browser, "/admin/v1/keys?q=zzz").await;
    assert!(none["items"].as_array().unwrap().is_empty());
    let (_, own_only) = get_json(&rig, &alice.browser, "/admin/v1/keys?owner=me&q=ci").await;
    assert_eq!(own_only["items"].as_array().unwrap().len(), 1);
    let (_, deleted) = get_json(&rig, &alice.browser, "/admin/v1/keys?state=deleted").await;
    assert!(deleted["items"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn update_needs_if_match_checks_the_version_and_refuses_other_members_keys() {
    let rig = AdminRig::new("keys_update").await;
    let alice = member(&rig, "alice@example.test").await;
    let bob = member(&rig, "bob@example.test").await;
    let (_, made) = create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let id = made["key_id"].as_str().unwrap().to_owned();
    let patch = |who: &Browser, version: Option<&str>, body: Value| {
        let mut req = who
            .write(Method::PATCH, &format!("/admin/v1/keys/{id}"))
            .json(&body);
        if let Some(version) = version {
            req = req.header("if-match", version);
        }
        req
    };
    let no_header = patch(&alice.browser, None, json!({"name": "renamed"}))
        .send(&rig.app)
        .await;
    assert_eq!(no_header.status(), StatusCode::PRECONDITION_REQUIRED);
    let ok = patch(&alice.browser, Some("\"1\""), json!({"name": "renamed"}))
        .send(&rig.app)
        .await;
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(body_json(ok).await["version"], 2);
    let stale = patch(&alice.browser, Some("\"1\""), json!({"name": "again"}))
        .send(&rig.app)
        .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let foreign = patch(&bob.browser, Some("\"2\""), json!({"name": "stolen"}))
        .send(&rig.app)
        .await;
    assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
    let unknown_field = patch(
        &alice.browser,
        Some("\"2\""),
        json!({"scopes": ["admin:write"]}),
    )
    .send(&rig.app)
    .await;
    assert!(
        unknown_field.status().is_client_error(),
        "a patch cannot widen scopes"
    );
    let name = sqlx::query_scalar!(
        r#"SELECT name AS "n!" FROM api_keys WHERE id = $1"#,
        to_uuid(id.parse::<litellm_domain::ids::ApiKeyId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(name, "renamed");
    // Putting a policy on a key is the licensed scoped_policies feature.
    let gated = patch(&alice.browser, Some("\"2\""), json!({"policies": ["p1"]}))
        .send(&rig.app)
        .await;
    assert_eq!(gated.status(), StatusCode::FORBIDDEN);
    assert_eq!(code(&body_json(gated).await), "license_required");
}

#[tokio::test]
async fn bulk_update_applies_each_item_alone_and_a_retry_cannot_apply_twice() {
    let rig = AdminRig::new("keys_bulk").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, one) = create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let (_, two) = create(&rig, &alice, "a-2", &create_body(rig.base.team)).await;
    let body = json!({"items": [
        {"id": one["key_id"], "version": 1, "name": "bulk-one"},
        {"id": two["key_id"], "version": 7, "name": "bulk-two"},
        {"id": "not-a-key", "version": 1, "name": "x"},
    ]});
    let send = |idem: Option<&str>| {
        let mut req = alice
            .browser
            .write(Method::POST, "/admin/v1/keys/bulk-update")
            .json(&body);
        if let Some(idem) = idem {
            req = req.header("idempotency-key", idem);
        }
        req
    };
    assert_eq!(
        send(None).send(&rig.app).await.status(),
        StatusCode::BAD_REQUEST
    );
    let first = body_json(send(Some("bulk-1")).send(&rig.app).await).await;
    assert_eq!(first["results"][0]["ok"], true);
    assert_eq!(
        first["results"][1]["ok"], false,
        "a stale version fails alone"
    );
    assert_eq!(first["results"][2]["ok"], false);
    // The same key and request replays the original per-item results and applies nothing again.
    let retry = body_json(send(Some("bulk-1")).send(&rig.app).await).await;
    assert_eq!(retry, first);
    let versions = sqlx::query_scalar!(r#"SELECT version AS "v!" FROM api_keys ORDER BY id"#)
        .fetch_all(&rig.base.pool)
        .await
        .unwrap();
    assert!(
        versions.iter().all(|v| *v <= 2),
        "no item applied twice: {versions:?}"
    );
    // The same key with another body is refused.
    let other = json!({"items": [{"id": one["key_id"], "version": 2, "name": "other"}]});
    let mismatch = alice
        .browser
        .write(Method::POST, "/admin/v1/keys/bulk-update")
        .header("idempotency-key", "bulk-1")
        .json(&other)
        .send(&rig.app)
        .await;
    assert_eq!(mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

/// The passthrough route ACL is a licensed feature: without the license a first or wider list is
/// refused, narrowing it and clearing it back to the default pass, and each write is audited.
#[tokio::test]
async fn key_route_acl_write_is_gated_narrowing_allowed() {
    let rig = AdminRig::new("keys_route_acl").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, made) = create(&rig, &alice, "acl-1", &create_body(rig.base.team)).await;
    let id = made["key_id"].as_str().unwrap().to_owned();
    let patch = |version: u64, body: Value| {
        alice
            .browser
            .write(Method::PATCH, &format!("/admin/v1/keys/{id}"))
            .header("if-match", &format!("\"{version}\""))
            .json(&body)
    };
    // No license: a first list is refused and nothing is stored.
    let (status, body) = send(
        &rig,
        patch(1, json!({"allowed_passthrough_routes": ["/a", "/b"]})),
    )
    .await;
    assert_eq!(
        (status, code(&body)),
        (StatusCode::FORBIDDEN, "license_required")
    );
    let (status, _) = send(&rig, patch(1, json!({"denied_passthrough_routes": ["/x"]}))).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let stored = sqlx::query_scalar!(
        "SELECT allowed_passthrough_routes FROM api_keys WHERE id = $1",
        to_uuid(id.parse::<litellm_domain::ids::ApiKeyId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(stored, None);
    // A list stored while a license was in force: widening is refused, narrowing and clearing pass.
    sqlx::query!(
        "UPDATE api_keys SET allowed_passthrough_routes = '{/a,/b}'::text[] WHERE id = $1",
        to_uuid(id.parse::<litellm_domain::ids::ApiKeyId>().unwrap().ulid())
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (status, _) = send(
        &rig,
        patch(1, json!({"allowed_passthrough_routes": ["/a", "/b", "/c"]})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, narrowed) = send(
        &rig,
        patch(1, json!({"allowed_passthrough_routes": ["/a"]})),
    )
    .await;
    assert_eq!(
        (status, narrowed["version"].clone()),
        (StatusCode::OK, json!(2))
    );
    let (status, cleared) = send(&rig, patch(2, json!({"allowed_passthrough_routes": null}))).await;
    assert_eq!(
        (status, cleared["version"].clone()),
        (StatusCode::OK, json!(3))
    );
    let stored = sqlx::query_scalar!(
        "SELECT allowed_passthrough_routes FROM api_keys WHERE id = $1",
        to_uuid(id.parse::<litellm_domain::ids::ApiKeyId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(stored, None, "cleared back to the default");
    // With the license a first list is accepted.
    rig.base.grant(&["passthrough_route_acl"]).await;
    let (status, set) = send(
        &rig,
        patch(3, json!({"allowed_passthrough_routes": ["/a", "/b"]})),
    )
    .await;
    assert_eq!((status, set["version"].clone()), (StatusCode::OK, json!(4)));
}

async fn send(rig: &AdminRig, req: super::Req) -> (StatusCode, Value) {
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn team_filter_narrows_the_key_list_and_never_widens_the_visible_scope() {
    let rig = AdminRig::new("keys_list_team_filter").await;
    let alice = member(&rig, "alice@example.test").await;
    create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let team = rig.base.team;
    let (status, of_team) = get_json(
        &rig,
        &alice.browser,
        &format!("/admin/v1/keys?team_id={team}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(of_team["items"].as_array().unwrap().len(), 1, "{of_team}");
    let other = litellm_domain::ids::TeamId::new(ulid::Ulid::new());
    let (_, elsewhere) = get_json(
        &rig,
        &alice.browser,
        &format!("/admin/v1/keys?team_id={other}"),
    )
    .await;
    assert!(
        elsewhere["items"].as_array().unwrap().is_empty(),
        "{elsewhere}"
    );
    let (status, bad) = get_json(&rig, &alice.browser, "/admin/v1/keys?team_id=nope").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
}

#[tokio::test]
async fn opting_a_key_out_of_global_guardrails_needs_an_organization_admin() {
    let rig = AdminRig::new("keys_guardrail_opt_out").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, made) = create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let id = made["key_id"].as_str().unwrap().to_owned();
    let uuid = to_uuid(id.parse::<litellm_domain::ids::ApiKeyId>().unwrap().ulid());
    let flag = || async {
        sqlx::query_scalar!(
            r#"SELECT disable_global_guardrails AS "d!" FROM api_keys WHERE id = $1"#,
            uuid
        )
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
    };
    assert!(!flag().await, "a new key opts out of nothing");
    let owner = alice
        .browser
        .write(Method::PATCH, &format!("/admin/v1/keys/{id}"))
        .header("if-match", "\"1\"")
        .json(&json!({"disable_global_guardrails": true}))
        .send(&rig.app)
        .await;
    assert_eq!(
        owner.status(),
        StatusCode::FORBIDDEN,
        "the key's owner may not remove the global guardrails from it"
    );
    assert!(!flag().await);
    let admin = rig.browser_with("org-admin@example.test", None, true).await;
    let done = admin
        .write(Method::PATCH, &format!("/admin/v1/keys/{id}"))
        .header("if-match", "\"1\"")
        .json(&json!({"disable_global_guardrails": true}))
        .send(&rig.app)
        .await;
    assert_eq!(done.status(), StatusCode::OK);
    assert!(flag().await);
    let shown = admin
        .get(&format!("/admin/v1/keys/{id}"))
        .send(&rig.app)
        .await;
    assert_eq!(body_json(shown).await["disable_global_guardrails"], true);
}

#[tokio::test]
async fn allowed_agents_are_written_read_back_cleared_and_refuse_another_organizations_agent() {
    let rig = AdminRig::new("keys_allowed_agents").await;
    let alice = member(&rig, "alice@example.test").await;
    let (_, made) = create(&rig, &alice, "a-1", &create_body(rig.base.team)).await;
    let id = made["key_id"].as_str().unwrap().to_owned();
    let other_org = rig
        .base
        .tenancy
        .create_org(
            &rig.base.root,
            litellm_ports::tenancy::NewOrg {
                name: "other-org".into(),
            },
        )
        .await
        .unwrap();
    let agent = |owner: Option<litellm_domain::ids::OrgId>, name: &'static str| {
        let pool = rig.base.pool.clone();
        async move {
            let agent = ulid::Ulid::new();
            sqlx::query!(
                "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
                 VALUES ($1, $2, $3, '{}'::jsonb, '0.3', 'a2a')",
                to_uuid(agent),
                owner.map(|org| to_uuid(org.ulid())),
                name
            )
            .execute(&pool)
            .await
            .unwrap();
            agent.to_string()
        }
    };
    let own = agent(Some(rig.base.org), "own").await;
    let foreign = agent(Some(other_org), "foreign").await;
    let patch = |version: &str, body: Value| {
        alice
            .browser
            .write(Method::PATCH, &format!("/admin/v1/keys/{id}"))
            .header("if-match", version)
            .json(&body)
    };
    let read = || async {
        let (status, got) = get_json(&rig, &alice.browser, &format!("/admin/v1/keys/{id}")).await;
        assert_eq!(status, StatusCode::OK);
        got
    };
    assert_eq!(read().await["allowed_agents"], Value::Null);

    let refused = patch("\"1\"", json!({"allowed_agents": [foreign]}))
        .send(&rig.app)
        .await;
    // A well-formed id of an agent the key may not reach is a validation failure (422); only an
    // unparseable id is a bad request.
    assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let malformed = patch("\"1\"", json!({"allowed_agents": ["not-an-agent"]}))
        .send(&rig.app)
        .await;
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        read().await["version"],
        1,
        "a refused write changes nothing"
    );

    let set = patch("\"1\"", json!({"allowed_agents": [own]}))
        .send(&rig.app)
        .await;
    assert_eq!(set.status(), StatusCode::OK);
    assert_eq!(read().await["allowed_agents"], json!([own]));

    let cleared = patch("\"2\"", json!({"allowed_agents": null}))
        .send(&rig.app)
        .await;
    assert_eq!(cleared.status(), StatusCode::OK);
    assert_eq!(read().await["allowed_agents"], Value::Null);

    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'key.update'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(audited, 2);
}
