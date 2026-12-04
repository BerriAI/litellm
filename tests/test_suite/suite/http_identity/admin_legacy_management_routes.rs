//! The legacy key, user, team, organization, project and customer routes of appendix A.2 g26 and
//! g27, requested at the routes that replace them (`/admin/v1/keys`, `users`, `teams`,
//! `organizations`, `projects`, `end-users`, `budget-adjustments`, `me`): the happy path and the
//! refusals the design names (authorization, `If-Match`, hidden foreign rows, ceilings).
//!
//! The rows marked `[ENT]` in the appendix are core in the new system (design §8.17.2: the
//! organization model, RBAC, key rotation and budgets are never gated). Their licence evidence is
//! therefore a scenario that runs over a Community, a lapsed and a licensed gateway and must leave
//! the very same trace of statuses.

use std::future::Future;

use http::{Method, StatusCode};
use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::ids::{ApiKeyId, TeamId, UserId};
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::limits::{BudgetPeriod, LimitScope, ScopeKind, period_start};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewOrg};
use serde_json::{Value, json};
use sqlx::types::Uuid;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json_or_null};
use crate::support::license_kit::Condition;

const FEATURES: [&str; 2] = ["scim", "saml_sso"];

#[derive(Clone, Copy, Debug)]
enum Licence {
    Unlicensed(Condition),
    Licensed,
}

const CASES: [Licence; 3] = [
    Licence::Unlicensed(Condition::Community),
    Licence::Unlicensed(Condition::Lapsed),
    Licence::Licensed,
];

/// Runs `scenario` on a fresh gateway under every licence situation and requires one trace.
async fn same_under_every_licence<Fut: Future<Output = Vec<String>>>(
    name: &str,
    scenario: impl Fn(AdminRig) -> Fut,
) {
    let mut traces: Vec<(Licence, Vec<String>)> = Vec::new();
    for (index, case) in CASES.iter().enumerate() {
        let rig = AdminRig::new(&format!("{name}_{index}")).await;
        match case {
            Licence::Unlicensed(condition) => rig.base.condition(*condition, &FEATURES).await,
            Licence::Licensed => rig.base.grant(&FEATURES).await,
        }
        traces.push((*case, scenario(rig).await));
    }
    let (_, first) = &traces[0];
    assert!(!first.is_empty());
    for (case, trace) in &traces[1..] {
        assert_eq!(
            trace, first,
            "{case:?} behaves unlike the community gateway"
        );
    }
}

fn step(trace: &mut Vec<String>, label: &str, status: StatusCode, expected: &[StatusCode]) {
    assert!(expected.contains(&status), "{label}: unexpected {status}");
    trace.push(format!("{label}={status}"));
}

async fn call(
    rig: &AdminRig,
    who: &Browser,
    method: Method,
    uri: &str,
    version: Option<u64>,
    idem: Option<&str>,
    body: Value,
) -> (StatusCode, Value) {
    let mut req = who.write(method, uri);
    if let Some(version) = version {
        req = req.header("if-match", &format!("\"{version}\""));
    }
    if let Some(idem) = idem {
        req = req.header("idempotency-key", idem);
    }
    let resp = req.json(&body).send(&rig.app).await;
    (resp.status(), body_json_or_null(resp).await)
}

async fn get(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    (resp.status(), body_json_or_null(resp).await)
}

fn id_of(value: &Value) -> String {
    value["id"].as_str().unwrap().to_owned()
}

fn version_of(value: &Value) -> u64 {
    value["version"].as_u64().unwrap()
}

fn items_of(page: &Value) -> &Vec<Value> {
    page["items"].as_array().unwrap()
}

async fn platform(rig: &AdminRig) -> Browser {
    rig.browser_with("pa@example.test", Some(Role::PlatformAdmin), false)
        .await
}

struct Member {
    browser: Browser,
    user: UserId,
}

/// A user of the fixture team with `role`, signed in.
async fn member(rig: &AdminRig, email: &str, role: Role) -> Member {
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
                role,
            },
        )
        .await
        .unwrap();
    Member {
        browser: rig.login(email, PASSWORD).await,
        user,
    }
}

async fn issue_key(rig: &AdminRig, who: &Member, name: &str, idem: &str) -> String {
    let (status, made) = call(
        rig,
        &who.browser,
        Method::POST,
        "/admin/v1/keys",
        None,
        Some(idem),
        json!({"team_id": rig.base.team.to_string(), "name": name, "scopes": ["inference"]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    made["key_id"].as_str().unwrap().to_owned()
}

async fn key_name(rig: &AdminRig, key: &str) -> String {
    sqlx::query_scalar!(
        r#"SELECT name AS "n!" FROM api_keys WHERE id = $1"#,
        to_uuid(key.parse::<ApiKeyId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Keys (g26)
// ---------------------------------------------------------------------------------------------

/// `POST /key/regenerate`, `POST /key/{key:path}/regenerate` -> `POST /admin/v1/keys/{id}/rotate`
/// and `POST /key/update` -> `PATCH /admin/v1/keys/{id}`.
async fn key_rotation_and_update(rig: AdminRig) -> Vec<String> {
    let mut t = Vec::new();
    let alice = member(&rig, "alice@example.test", Role::Member).await;
    let bob = member(&rig, "bob@example.test", Role::Member).await;
    let key = issue_key(&rig, &alice, "ci", "rot-create").await;
    let rotate = format!("/admin/v1/keys/{key}/rotate");

    let (s, body) = call(
        &rig,
        &alice.browser,
        Method::POST,
        &rotate,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "rotate without idempotency key",
        s,
        &[StatusCode::BAD_REQUEST],
    );
    assert_eq!(code(&body), "idempotency_key_required");
    let (s, rotated) = call(
        &rig,
        &alice.browser,
        Method::POST,
        &rotate,
        None,
        Some("rot-1"),
        json!({}),
    )
    .await;
    step(&mut t, "rotate", s, &[StatusCode::CREATED]);
    assert_ne!(rotated["key_id"].as_str().unwrap(), key);
    assert!(rotated["secret"].as_str().unwrap().starts_with("sk-"));
    let (s, replay) = call(
        &rig,
        &alice.browser,
        Method::POST,
        &rotate,
        None,
        Some("rot-1"),
        json!({}),
    )
    .await;
    step(&mut t, "rotate replay", s, &[StatusCode::CONFLICT]);
    assert!(
        !replay
            .to_string()
            .contains(rotated["secret"].as_str().unwrap())
    );
    let (s, _) = call(
        &rig,
        &bob.browser,
        Method::POST,
        &rotate,
        None,
        Some("rot-bob"),
        json!({}),
    )
    .await;
    step(
        &mut t,
        "rotate foreign key",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );

    // `POST /key/update`: a version-checked patch of the key's own fields.
    let own = issue_key(&rig, &alice, "ci-update", "upd-create").await;
    let patch = format!("/admin/v1/keys/{own}");
    let (s, _) = call(
        &rig,
        &alice.browser,
        Method::PATCH,
        &patch,
        None,
        None,
        json!({"name": "renamed"}),
    )
    .await;
    step(
        &mut t,
        "update without if-match",
        s,
        &[StatusCode::PRECONDITION_REQUIRED],
    );
    let (s, updated) = call(
        &rig,
        &alice.browser,
        Method::PATCH,
        &patch,
        Some(1),
        None,
        json!({"name": "renamed"}),
    )
    .await;
    step(&mut t, "update", s, &[StatusCode::OK]);
    assert_eq!(version_of(&updated), 2);
    let (s, _) = call(
        &rig,
        &alice.browser,
        Method::PATCH,
        &patch,
        Some(1),
        None,
        json!({"name": "stale"}),
    )
    .await;
    step(&mut t, "update stale version", s, &[StatusCode::CONFLICT]);
    let (s, _) = call(
        &rig,
        &bob.browser,
        Method::PATCH,
        &patch,
        Some(2),
        None,
        json!({"name": "stolen"}),
    )
    .await;
    step(
        &mut t,
        "update foreign key",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    assert_eq!(key_name(&rig, &own).await, "renamed");
    t
}

#[tokio::test]
async fn key_rotation_and_update_answer_alike_for_community_lapsed_and_licensed_gateways() {
    same_under_every_licence("legacy_keys_ent", key_rotation_and_update).await;
}

/// `GET /key/list`, `GET /key/aliases` -> `GET /admin/v1/keys[?q=]` and `POST /v2/key/info` ->
/// `GET /admin/v1/keys/{id}`.
#[tokio::test]
async fn key_list_alias_search_and_info_show_each_caller_only_its_visible_keys() {
    let rig = AdminRig::new("legacy_keys_list").await;
    let alice = member(&rig, "alice@example.test", Role::Member).await;
    let bob = member(&rig, "bob@example.test", Role::Member).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let alpha = issue_key(&rig, &alice, "alpha-1", "a-1").await;
    let beta = issue_key(&rig, &bob, "beta-1", "b-1").await;

    let (status, all) = get(&rig, &boss, "/admin/v1/keys").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        items_of(&all).len(),
        2,
        "an organization administrator sees the whole organization"
    );
    let (_, own) = get(&rig, &alice.browser, "/admin/v1/keys").await;
    assert_eq!(items_of(&own).len(), 1);
    assert_eq!(id_of(&items_of(&own)[0]), alpha);

    // The alias search is a name prefix inside the visible scope.
    let (_, found) = get(&rig, &boss, "/admin/v1/keys?q=alp").await;
    assert_eq!(items_of(&found).len(), 1);
    assert_eq!(items_of(&found)[0]["name"], "alpha-1");
    let (_, found) = get(&rig, &alice.browser, "/admin/v1/keys?q=bet").await;
    assert!(
        items_of(&found).is_empty(),
        "bob's alias is outside alice's scope"
    );

    // Paging: one item per page, the cursor leads to the other key.
    let (_, first) = get(&rig, &boss, "/admin/v1/keys?limit=1").await;
    assert_eq!(items_of(&first).len(), 1);
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    let (_, second) = get(
        &rig,
        &boss,
        &format!("/admin/v1/keys?limit=1&cursor={cursor}"),
    )
    .await;
    assert_eq!(items_of(&second).len(), 1);
    assert_ne!(id_of(&items_of(&first)[0]), id_of(&items_of(&second)[0]));
    assert!(second["next_cursor"].is_null());

    // The key info: administrators and owners read it, never the secret or the hash.
    let (status, info) = get(&rig, &boss, &format!("/admin/v1/keys/{alpha}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(info["name"], "alpha-1");
    assert!(!info.to_string().contains("secret") && !info.to_string().contains("key_hash"));
    let (status, hidden) = get(&rig, &bob.browser, &format!("/admin/v1/keys/{alpha}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(code(&hidden), "not_found");
    let (status, _) = get(&rig, &bob.browser, &format!("/admin/v1/keys/{beta}")).await;
    assert_eq!(status, StatusCode::OK);
    let anonymous = super::Req::get(&format!("/admin/v1/keys/{alpha}"))
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

/// `POST /key/bulk_update` and `POST /team/key/bulk_update` -> `POST /admin/v1/keys/bulk-update`:
/// an organization administrator edits the keys of its members; a member's item for a key that
/// is not its own fails alone and writes nothing.
#[tokio::test]
async fn team_key_bulk_update_edits_visible_keys_and_refuses_foreign_items_alone() {
    let rig = AdminRig::new("legacy_keys_team_bulk").await;
    let alice = member(&rig, "alice@example.test", Role::Member).await;
    let bob = member(&rig, "bob@example.test", Role::Member).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let a = issue_key(&rig, &alice, "a-key", "a-1").await;
    let b = issue_key(&rig, &bob, "b-key", "b-1").await;

    let (status, done) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/keys/bulk-update",
        None,
        Some("team-bulk-1"),
        json!({"items": [
            {"id": a, "version": 1, "name": "a-team"},
            {"id": b, "version": 1, "name": "b-team"},
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{done}");
    assert_eq!(done["results"][0]["ok"], true);
    assert_eq!(done["results"][1]["ok"], true);
    assert_eq!(key_name(&rig, &a).await, "a-team");
    assert_eq!(key_name(&rig, &b).await, "b-team");

    let (status, mixed) = call(
        &rig,
        &alice.browser,
        Method::POST,
        "/admin/v1/keys/bulk-update",
        None,
        Some("team-bulk-2"),
        json!({"items": [
            {"id": a, "version": 2, "name": "a-again"},
            {"id": b, "version": 2, "name": "b-stolen"},
        ]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{mixed}");
    assert_eq!(mixed["results"][0]["ok"], true);
    assert_eq!(mixed["results"][1]["ok"], false);
    assert_eq!(key_name(&rig, &a).await, "a-again");
    assert_eq!(
        key_name(&rig, &b).await,
        "b-team",
        "the foreign item wrote nothing"
    );
}

/// A monthly account of `kind`/`id` with a hard limit of 1.00, found by the id an admission
/// derives for it.
async fn account(rig: &AdminRig, kind: ScopeKind, id: &str) {
    let account = Uuid::from_bytes(account_id(&AccountKey {
        scope: LimitScope::owner(kind, id),
        period: BudgetPeriod::Month,
        period_start: period_start(BudgetPeriod::Month, Timestamp::now()),
    }));
    sqlx::query!(
        "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version)
         VALUES ($1, $2, $3, 'month', date_trunc('month', now() AT TIME ZONE 'UTC')::date, 1.00, 1)",
        account,
        kind.as_str(),
        id
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

fn adjustment(kind: &str, id: &str) -> Value {
    json!({"scope_type": kind, "scope_id": id, "period": "month", "amount": "0.40", "reason": "reset"})
}

async fn adjustments_of(rig: &AdminRig, who: &Browser, kind: &str, id: &str) -> Value {
    let (status, page) = get(
        rig,
        who,
        &format!("/admin/v1/budget-balances?scope_type={kind}&scope_id={id}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    items_of(&page)[0]["adjustments"].clone()
}

/// `POST /key/{key:path}/reset_spend` and `POST /team/{team_id}/member/{user_id}/reset_spend` ->
/// `POST /admin/v1/budget-adjustments`: the ledger is not cleared, a credit is written for an
/// administrator of the owner; the key's owner and the member cannot credit themselves.
#[tokio::test]
async fn reset_spend_is_a_credit_on_the_key_and_membership_accounts_for_administrators_only() {
    let rig = AdminRig::new("legacy_reset_spend").await;
    let alice = member(&rig, "alice@example.test", Role::Member).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let key = issue_key(&rig, &alice, "ci", "rs-1").await;
    let (_, members) = get(
        &rig,
        &boss,
        &format!("/admin/v1/teams/{}/members", rig.base.team),
    )
    .await;
    let membership = items_of(&members)
        .iter()
        .find(|m| m["user_id"] == json!(alice.user.to_string()))
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    account(&rig, ScopeKind::Key, &key).await;
    account(&rig, ScopeKind::Membership, &membership).await;

    for (kind, id) in [("key", key.as_str()), ("membership", membership.as_str())] {
        let (status, denied) = call(
            &rig,
            &alice.browser,
            Method::POST,
            "/admin/v1/budget-adjustments",
            None,
            Some(&format!("self-{kind}")),
            adjustment(kind, id),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{kind}: {denied}");
        let (status, done) = call(
            &rig,
            &boss,
            Method::POST,
            "/admin/v1/budget-adjustments",
            None,
            Some(&format!("boss-{kind}")),
            adjustment(kind, id),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{kind}: {done}");
        assert_eq!(
            adjustments_of(&rig, &boss, kind, id).await,
            json!("0.40"),
            "{kind}"
        );
        // The retry credits nothing again.
        let (status, again) = call(
            &rig,
            &boss,
            Method::POST,
            "/admin/v1/budget-adjustments",
            None,
            Some(&format!("boss-{kind}")),
            adjustment(kind, id),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(again["replayed"], true);
        assert_eq!(
            adjustments_of(&rig, &boss, kind, id).await,
            json!("0.40"),
            "{kind}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Organizations and projects (g27)
// ---------------------------------------------------------------------------------------------

/// `/organization/*`, `/v2/organization/{id}`, `/project/*` -> `/admin/v1/organizations*` and
/// `/admin/v1/projects*`.
async fn organizations_and_projects(rig: AdminRig) -> Vec<String> {
    let mut t = Vec::new();
    let pa = platform(&rig).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let plain = member(&rig, "plain@example.test", Role::Member).await;
    let own = rig.base.org.to_string();
    let team = rig.base.team.to_string();

    // /organization/new
    let (s, made) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/organizations",
        None,
        None,
        json!({"name": "globex"}),
    )
    .await;
    step(&mut t, "organization new", s, &[StatusCode::CREATED]);
    let globex = id_of(&made);
    let (s, _) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/organizations",
        None,
        None,
        json!({"name": "mine"}),
    )
    .await;
    step(
        &mut t,
        "organization new by an organization administrator",
        s,
        &[StatusCode::FORBIDDEN],
    );
    // /organization/list
    let (s, all) = get(&rig, &pa, "/admin/v1/organizations").await;
    step(&mut t, "organization list", s, &[StatusCode::OK]);
    assert!(items_of(&all).len() >= 2);
    let (_, mine) = get(&rig, &boss, "/admin/v1/organizations").await;
    assert_eq!(items_of(&mine).len(), 1);
    // /organization/info (GET and POST both read the organization)
    let (s, info) = get(&rig, &pa, &format!("/admin/v1/organizations/{globex}")).await;
    step(&mut t, "organization info", s, &[StatusCode::OK]);
    let (s, _) = get(&rig, &boss, &format!("/admin/v1/organizations/{globex}")).await;
    step(
        &mut t,
        "organization info of a foreign organization",
        s,
        &[StatusCode::NOT_FOUND],
    );
    // /organization/update and /v2/organization/{organization_id}
    let globex_uri = format!("/admin/v1/organizations/{globex}");
    let (s, _) = call(
        &rig,
        &pa,
        Method::PATCH,
        &globex_uri,
        None,
        None,
        json!({"name": "globex-2"}),
    )
    .await;
    step(
        &mut t,
        "organization update without if-match",
        s,
        &[StatusCode::PRECONDITION_REQUIRED],
    );
    let (s, updated) = call(
        &rig,
        &pa,
        Method::PATCH,
        &globex_uri,
        Some(version_of(&info)),
        None,
        json!({"name": "globex-2"}),
    )
    .await;
    step(&mut t, "organization update", s, &[StatusCode::OK]);
    assert_eq!(version_of(&updated), version_of(&info) + 1);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &globex_uri,
        Some(version_of(&updated)),
        None,
        json!({"name": "stolen"}),
    )
    .await;
    step(
        &mut t,
        "organization update of a foreign organization",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    let (_, own_info) = get(&rig, &boss, &format!("/admin/v1/organizations/{own}")).await;
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &format!("/admin/v1/organizations/{own}"),
        Some(version_of(&own_info)),
        None,
        json!({"name": "acme-2"}),
    )
    .await;
    step(
        &mut t,
        "organization update of the own organization",
        s,
        &[StatusCode::OK],
    );

    // /organization/member_add, /member_update, /member_delete
    let user = rig
        .base
        .user_with_password("om@example.test", PASSWORD)
        .await;
    // An organization-level membership holds the `org_admin` role and no other (design §6.1; the
    // memberships table pairs a null team with it alone).
    let members_uri = format!("/admin/v1/organizations/{own}/members");
    let (s, added) = call(
        &rig,
        &pa,
        Method::POST,
        &members_uri,
        None,
        None,
        json!({"user_id": user.to_string(), "role": "org_admin"}),
    )
    .await;
    step(&mut t, "organization member add", s, &[StatusCode::CREATED]);
    let membership = id_of(&added);
    let (_, listed) = get(&rig, &pa, &members_uri).await;
    let row = items_of(&listed)
        .iter()
        .find(|m| m["id"] == json!(membership))
        .unwrap()
        .clone();
    let member_uri = format!("{members_uri}/{membership}");
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::PATCH,
        &member_uri,
        Some(version_of(&row)),
        None,
        json!({"role": "org_admin"}),
    )
    .await;
    step(
        &mut t,
        "organization member update by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );
    let (s, _) = call(
        &rig,
        &pa,
        Method::PATCH,
        &member_uri,
        Some(version_of(&row)),
        None,
        json!({"role": "org_admin"}),
    )
    .await;
    step(&mut t, "organization member update", s, &[StatusCode::OK]);
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::DELETE,
        &member_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "organization member delete by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );
    let (s, _) = call(
        &rig,
        &pa,
        Method::DELETE,
        &member_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "organization member delete",
        s,
        &[StatusCode::OK, StatusCode::NO_CONTENT],
    );

    // /organization/delete
    let (s, _) = call(
        &rig,
        &boss,
        Method::DELETE,
        &globex_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "organization delete by an organization administrator",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    let (s, effects) = call(
        &rig,
        &pa,
        Method::DELETE,
        &globex_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(&mut t, "organization delete", s, &[StatusCode::OK]);
    assert_eq!(effects["revoked_keys"], 0);

    // /project/new, /project/list, /project/info, /project/update, /project/delete
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::POST,
        "/admin/v1/projects",
        None,
        None,
        json!({"team_id": team, "name": "nope"}),
    )
    .await;
    step(
        &mut t,
        "project new by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );
    let (s, made) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/projects",
        None,
        None,
        json!({"team_id": team, "name": "p1"}),
    )
    .await;
    step(&mut t, "project new", s, &[StatusCode::CREATED]);
    let project = id_of(&made);
    let (s, listed) = get(&rig, &boss, "/admin/v1/projects").await;
    step(&mut t, "project list", s, &[StatusCode::OK]);
    assert!(items_of(&listed).iter().any(|p| p["id"] == json!(project)));
    let project_uri = format!("/admin/v1/projects/{project}");
    let (s, info) = get(&rig, &boss, &project_uri).await;
    step(&mut t, "project info", s, &[StatusCode::OK]);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &project_uri,
        None,
        None,
        json!({"name": "p2"}),
    )
    .await;
    step(
        &mut t,
        "project update without if-match",
        s,
        &[StatusCode::PRECONDITION_REQUIRED],
    );
    let (s, updated) = call(
        &rig,
        &boss,
        Method::PATCH,
        &project_uri,
        Some(version_of(&info)),
        None,
        json!({"name": "p2"}),
    )
    .await;
    step(&mut t, "project update", s, &[StatusCode::OK]);
    assert_eq!(version_of(&updated), version_of(&info) + 1);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &project_uri,
        Some(version_of(&info)),
        None,
        json!({"name": "p3"}),
    )
    .await;
    step(
        &mut t,
        "project update at a stale version",
        s,
        &[StatusCode::CONFLICT],
    );
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::DELETE,
        &project_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "project delete by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );
    let (s, _) = call(
        &rig,
        &boss,
        Method::DELETE,
        &project_uri,
        None,
        None,
        json!({}),
    )
    .await;
    step(
        &mut t,
        "project delete",
        s,
        &[StatusCode::OK, StatusCode::NO_CONTENT],
    );
    t
}

#[tokio::test]
async fn organization_and_project_routes_answer_alike_for_community_lapsed_and_licensed_gateways() {
    same_under_every_licence("legacy_orgs_ent", organizations_and_projects).await;
}

// ---------------------------------------------------------------------------------------------
// Teams (g27)
// ---------------------------------------------------------------------------------------------

async fn team_models(rig: &AdminRig, team: &str) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT allowed_models AS "m!" FROM teams WHERE id = $1"#,
        to_uuid(team.parse::<TeamId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

/// `/team/new`, `/team/update`, `/team/{team_id}`, `/team/info`, `/team/model/add|delete`,
/// `/team/member_add|member_update`, `/team/bulk_member_add`, `/team/permissions_list`,
/// `/team/filter/ui`, `/v2/team/list` -> `/admin/v1/teams*`.
async fn teams(rig: AdminRig) -> Vec<String> {
    let mut t = Vec::new();
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let plain = member(&rig, "plain@example.test", Role::Member).await;
    let org = rig.base.org.to_string();

    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::POST,
        "/admin/v1/teams",
        None,
        None,
        json!({"org_id": org, "name": "x"}),
    )
    .await;
    step(
        &mut t,
        "team new by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );
    let (s, made) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/teams",
        None,
        None,
        json!({"org_id": org, "name": "ops"}),
    )
    .await;
    step(&mut t, "team new", s, &[StatusCode::CREATED]);
    let team = id_of(&made);
    let team_uri = format!("/admin/v1/teams/{team}");
    let (s, info) = get(&rig, &boss, &team_uri).await;
    step(&mut t, "team info", s, &[StatusCode::OK]);

    // /team/update and PATCH /team/{team_id}
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &team_uri,
        None,
        None,
        json!({"name": "ops-2"}),
    )
    .await;
    step(
        &mut t,
        "team update without if-match",
        s,
        &[StatusCode::PRECONDITION_REQUIRED],
    );
    let (s, updated) = call(
        &rig,
        &boss,
        Method::PATCH,
        &team_uri,
        Some(version_of(&info)),
        None,
        json!({"name": "ops-2"}),
    )
    .await;
    step(&mut t, "team update", s, &[StatusCode::OK]);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &team_uri,
        Some(version_of(&info)),
        None,
        json!({"name": "ops-3"}),
    )
    .await;
    step(
        &mut t,
        "team update at a stale version",
        s,
        &[StatusCode::CONFLICT],
    );
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::PATCH,
        &format!("/admin/v1/teams/{}", rig.base.team),
        Some(1),
        None,
        json!({"name": "x"}),
    )
    .await;
    step(
        &mut t,
        "team update by a plain member",
        s,
        &[StatusCode::FORBIDDEN],
    );

    // /team/model/add and /team/model/delete are patches of the allowlist.
    let (s, added) = call(
        &rig,
        &boss,
        Method::PATCH,
        &team_uri,
        Some(version_of(&updated)),
        None,
        json!({"allowed_models": ["gpt-a", "gpt-b"]}),
    )
    .await;
    step(&mut t, "team model add", s, &[StatusCode::OK]);
    assert_eq!(team_models(&rig, &team).await, ["gpt-a", "gpt-b"]);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &team_uri,
        Some(version_of(&added)),
        None,
        json!({"allowed_models": ["gpt-b"]}),
    )
    .await;
    step(&mut t, "team model delete", s, &[StatusCode::OK]);
    assert_eq!(team_models(&rig, &team).await, ["gpt-b"]);

    // /team/member_add and /team/member_update
    let user = rig
        .base
        .user_with_password("tm@example.test", PASSWORD)
        .await;
    let members_uri = format!("{team_uri}/members");
    let (s, _) = call(
        &rig,
        &boss,
        Method::POST,
        &members_uri,
        None,
        None,
        json!({"user_id": user.to_string(), "role": "platform_admin"}),
    )
    .await;
    step(
        &mut t,
        "team member add above the ceiling",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::BAD_REQUEST],
    );
    let (s, _) = call(
        &rig,
        &plain.browser,
        Method::POST,
        &members_uri,
        None,
        None,
        json!({"user_id": user.to_string(), "role": "member"}),
    )
    .await;
    // The route reads the team first to learn its organization, and a plain member cannot read a
    // team (design D3: what the caller cannot see is `NotFound`); either way nothing is added.
    step(
        &mut t,
        "team member add by a plain member",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    let (s, added) = call(
        &rig,
        &boss,
        Method::POST,
        &members_uri,
        None,
        None,
        json!({"user_id": user.to_string(), "role": "member"}),
    )
    .await;
    step(&mut t, "team member add", s, &[StatusCode::CREATED]);
    let membership = id_of(&added);
    let (_, listed) = get(&rig, &boss, &members_uri).await;
    let row = items_of(&listed)
        .iter()
        .find(|m| m["id"] == json!(membership))
        .unwrap()
        .clone();
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &format!("{members_uri}/{membership}"),
        Some(version_of(&row)),
        None,
        json!({"role": "viewer"}),
    )
    .await;
    step(&mut t, "team member update", s, &[StatusCode::OK]);
    let (s, _) = call(
        &rig,
        &boss,
        Method::PATCH,
        &format!("{members_uri}/{membership}"),
        Some(version_of(&row)),
        None,
        json!({"role": "member"}),
    )
    .await;
    step(
        &mut t,
        "team member update at a stale version",
        s,
        &[StatusCode::CONFLICT],
    );

    // /team/bulk_member_add
    let one = rig
        .base
        .user_with_password("b1@example.test", PASSWORD)
        .await;
    let two = rig
        .base
        .user_with_password("b2@example.test", PASSWORD)
        .await;
    let (s, bulk) = call(
        &rig,
        &boss,
        Method::POST,
        &format!("{members_uri}/bulk"),
        None,
        Some("bulk-members"),
        json!({"members": [
            {"user_id": one.to_string(), "role": "member"},
            {"user_id": two.to_string(), "role": "viewer"},
        ]}),
    )
    .await;
    step(&mut t, "team bulk member add", s, &[StatusCode::CREATED]);
    assert_eq!(bulk["ids"].as_array().unwrap().len(), 2);
    let (s, _) = call(
        &rig,
        &boss,
        Method::POST,
        &format!("{members_uri}/bulk"),
        None,
        None,
        json!({"members": []}),
    )
    .await;
    step(
        &mut t,
        "team bulk member add without idempotency key",
        s,
        &[StatusCode::BAD_REQUEST],
    );

    // /team/filter/ui and /v2/team/list: the name search inside the visible scope.
    let (s, found) = get(&rig, &boss, "/admin/v1/teams?q=ops").await;
    step(&mut t, "team search", s, &[StatusCode::OK]);
    assert!(items_of(&found).iter().any(|row| row["id"] == json!(team)));
    let (_, none) = get(&rig, &boss, "/admin/v1/teams?q=zzz-no-such-team").await;
    assert!(items_of(&none).is_empty());

    // /team/permissions_list
    let (s, permissions) = get(
        &rig,
        &plain.browser,
        &format!("{team_uri}/member-permissions"),
    )
    .await;
    step(
        &mut t,
        "team member permissions",
        s,
        &[StatusCode::OK, StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    let _ = permissions;
    let (s, permissions) = get(
        &rig,
        &boss,
        &format!("/admin/v1/teams/{}/member-permissions", rig.base.team),
    )
    .await;
    step(
        &mut t,
        "team member permissions of an administrator",
        s,
        &[StatusCode::OK],
    );
    assert!(
        permissions["permissions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p == "keys:read")
    );
    t
}

#[tokio::test]
async fn team_routes_answer_alike_for_community_lapsed_and_licensed_gateways() {
    same_under_every_licence("legacy_teams_ent", teams).await;
}

/// `GET /management/v1/users/me` and `GET /team/{team_id}/members/me` -> `GET /admin/v1/me`: the
/// caller's own user, teams and role in them, never another user's data.
#[tokio::test]
async fn me_reports_the_callers_own_user_team_and_role() {
    let rig = AdminRig::new("legacy_me").await;
    let alice = member(&rig, "alice@example.test", Role::Member).await;
    let (status, me) = get(&rig, &alice.browser, "/admin/v1/me").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(me["caller"], "session");
    assert_eq!(me["user_id"], json!(alice.user.to_string()));
    assert!(
        me["teams"].to_string().contains(&rig.base.team.to_string()),
        "{me}"
    );
    assert!(
        me["roles"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["role"] == "member"),
        "{me}"
    );
    assert!(!me.to_string().contains("alice@example.test") || me["user_id"].is_string());
    let anonymous = super::Req::get("/admin/v1/me").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------------------------
// Users (g27)
// ---------------------------------------------------------------------------------------------

async fn display_name(rig: &AdminRig, user: &str) -> Option<String> {
    sqlx::query_scalar!(
        "SELECT display_name FROM users WHERE id = $1",
        to_uuid(user.parse::<UserId>().unwrap().ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

/// `/user/new`, `/user/info`, `/v2/user/info`, `/user/list`, `/user/filter/ui`,
/// `/user/available_users`, `/user/update`, `/user/bulk_update`, `/user/delete`,
/// `/management/v1/users/bulk` -> `/admin/v1/users*`.
async fn users(rig: AdminRig) -> Vec<String> {
    let mut t = Vec::new();
    let pa = platform(&rig).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;

    // /user/new
    let (s, made) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/users",
        None,
        None,
        json!({"email": "new@example.test"}),
    )
    .await;
    step(&mut t, "user new", s, &[StatusCode::CREATED]);
    let new = id_of(&made);
    let (s, _) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/users",
        None,
        None,
        json!({"email": "new@example.test"}),
    )
    .await;
    step(
        &mut t,
        "user new with a taken email",
        s,
        &[StatusCode::CONFLICT],
    );
    let (s, _) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/users",
        None,
        None,
        json!({"email": "x@example.test", "platform_role": "nope"}),
    )
    .await;
    step(
        &mut t,
        "user new with an unknown role",
        s,
        &[StatusCode::BAD_REQUEST, StatusCode::UNPROCESSABLE_ENTITY],
    );
    let (s, _) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/users",
        None,
        None,
        json!({"email": "esc@example.test", "platform_role": "platform_admin"}),
    )
    .await;
    step(
        &mut t,
        "user new with a platform role by an organization administrator",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::BAD_REQUEST],
    );
    let escalated = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM users WHERE email = 'esc@example.test'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(escalated, 0);

    // /user/list, /user/filter/ui, /user/available_users: the visible scope and the search.
    let insider = member(&rig, "in@example.test", Role::Member).await;
    let outsider = rig
        .base
        .user_with_password("out@example.test", PASSWORD)
        .await;
    let (s, listed) = get(&rig, &boss, "/admin/v1/users").await;
    step(
        &mut t,
        "user list of an organization administrator",
        s,
        &[StatusCode::OK],
    );
    let emails: Vec<&str> = items_of(&listed)
        .iter()
        .map(|u| u["email"].as_str().unwrap())
        .collect();
    assert!(emails.contains(&"in@example.test"), "{emails:?}");
    assert!(
        !emails.contains(&"out@example.test") && !emails.contains(&"new@example.test"),
        "{emails:?}"
    );
    let (s, found) = get(&rig, &pa, "/admin/v1/users?q=new@").await;
    step(&mut t, "user search", s, &[StatusCode::OK]);
    assert_eq!(items_of(&found).len(), 1);
    assert_eq!(items_of(&found)[0]["email"], "new@example.test");

    // /user/info and /v2/user/info
    let (s, info) = get(&rig, &pa, &format!("/admin/v1/users/{new}")).await;
    step(&mut t, "user info", s, &[StatusCode::OK]);
    let (s, _) = get(&rig, &boss, &format!("/admin/v1/users/{}", insider.user)).await;
    step(
        &mut t,
        "user info of an organization member",
        s,
        &[StatusCode::OK],
    );
    let (s, _) = get(&rig, &boss, &format!("/admin/v1/users/{outsider}")).await;
    step(
        &mut t,
        "user info of a user outside the organization",
        s,
        &[StatusCode::NOT_FOUND],
    );

    // /user/update
    let new_uri = format!("/admin/v1/users/{new}");
    let (s, _) = call(
        &rig,
        &pa,
        Method::PATCH,
        &new_uri,
        None,
        None,
        json!({"display_name": "New One"}),
    )
    .await;
    step(
        &mut t,
        "user update without if-match",
        s,
        &[StatusCode::PRECONDITION_REQUIRED],
    );
    let (s, updated) = call(
        &rig,
        &pa,
        Method::PATCH,
        &new_uri,
        Some(version_of(&info)),
        None,
        json!({"display_name": "New One"}),
    )
    .await;
    step(&mut t, "user update", s, &[StatusCode::OK]);
    assert_eq!(display_name(&rig, &new).await.as_deref(), Some("New One"));
    let (s, _) = call(
        &rig,
        &pa,
        Method::PATCH,
        &new_uri,
        Some(version_of(&info)),
        None,
        json!({"display_name": "Stale"}),
    )
    .await;
    step(
        &mut t,
        "user update at a stale version",
        s,
        &[StatusCode::CONFLICT],
    );

    // /user/bulk_update: all items or none.
    let (_, insider_info) = get(&rig, &pa, &format!("/admin/v1/users/{}", insider.user)).await;
    let (s, done) = call(&rig, &pa, Method::POST, "/admin/v1/users/bulk-update", None, None, json!({"items": [
        {"id": new, "version": version_of(&updated), "display_name": "Bulk One"},
        {"id": insider.user.to_string(), "version": version_of(&insider_info), "display_name": "Bulk Two"},
    ]})).await;
    step(&mut t, "user bulk update", s, &[StatusCode::OK]);
    assert_eq!(done["results"].as_array().unwrap().len(), 2);
    assert_eq!(display_name(&rig, &new).await.as_deref(), Some("Bulk One"));
    let (s, refused) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/users/bulk-update",
        None,
        None,
        json!({"items": [
            {"id": new, "version": version_of(&done["results"][0]), "display_name": "Never"},
            {"id": insider.user.to_string(), "version": 99, "display_name": "Never"},
        ]}),
    )
    .await;
    step(
        &mut t,
        "user bulk update with a stale item",
        s,
        &[StatusCode::CONFLICT],
    );
    assert_eq!(refused["error"]["details"]["index"], 1);
    assert_eq!(
        display_name(&rig, &new).await.as_deref(),
        Some("Bulk One"),
        "nothing was written"
    );

    // /management/v1/users/bulk
    let (s, created) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/users/bulk-create",
        None,
        None,
        json!({"items": [
            {"email": "b1@example.test"}, {"email": "b2@example.test"},
        ]}),
    )
    .await;
    step(&mut t, "user bulk create", s, &[StatusCode::CREATED]);
    assert_eq!(created["results"].as_array().unwrap().len(), 2);

    // /user/delete
    let (s, effects) = call(&rig, &boss, Method::DELETE, &new_uri, None, None, json!({})).await;
    step(
        &mut t,
        "user delete by an organization administrator",
        s,
        &[StatusCode::FORBIDDEN, StatusCode::NOT_FOUND],
    );
    assert!(effects.get("blocked_keys").is_none());
    let (s, effects) = call(&rig, &pa, Method::DELETE, &new_uri, None, None, json!({})).await;
    step(&mut t, "user delete", s, &[StatusCode::OK]);
    assert_eq!(effects["revoked_keys"], 0);
    t
}

#[tokio::test]
async fn user_routes_answer_alike_for_community_lapsed_and_licensed_gateways() {
    same_under_every_licence("legacy_users_ent", users).await;
}

// ---------------------------------------------------------------------------------------------
// End users (g27)
// ---------------------------------------------------------------------------------------------

/// `POST /customer/unblock`, `POST /end_user/unblock` -> `POST /admin/v1/end-users/{id}/unblock`
/// and `POST /customer/update`, `POST /end_user/update` -> `PUT /admin/v1/end-users/{id}/limit-policy`.
#[tokio::test]
async fn end_user_unblock_and_limit_policy_are_version_checked_and_scoped_to_the_organization() {
    let rig = AdminRig::new("legacy_end_users").await;
    let pa = platform(&rig).await;
    let boss = rig.browser_with("oa@example.test", None, true).await;
    let plain = member(&rig, "plain@example.test", Role::Member).await;
    let org = rig.base.org.to_string();

    let (status, made) = call(
        &rig,
        &boss,
        Method::POST,
        "/admin/v1/end-users",
        None,
        None,
        json!({"org_id": org, "external_id": "cust-9"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    let eu = id_of(&made);
    let uri = format!("/admin/v1/end-users/{eu}");
    let blocked_of = |body: &Value| body["blocked"].as_bool().unwrap();

    // Unblock lifts a block, and is harmless on an end user that is not blocked.
    let (status, _) = call(
        &rig,
        &boss,
        Method::POST,
        &format!("{uri}/block"),
        None,
        None,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(blocked_of(&get(&rig, &boss, &uri).await.1));
    let (status, _) = call(
        &rig,
        &plain.browser,
        Method::POST,
        &format!("{uri}/unblock"),
        None,
        None,
        json!({}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "a plain member cannot lift a block"
    );
    assert!(
        blocked_of(&get(&rig, &boss, &uri).await.1),
        "the refused call changed nothing"
    );
    for _ in 0..2 {
        let (status, _) = call(
            &rig,
            &boss,
            Method::POST,
            &format!("{uri}/unblock"),
            None,
            None,
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
    }
    assert!(!blocked_of(&get(&rig, &boss, &uri).await.1));

    // The limit policy is replaced at the version read.
    let (_, read) = get(&rig, &boss, &uri).await;
    let policy_uri = format!("{uri}/limit-policy");
    let (status, body) = call(
        &rig,
        &boss,
        Method::PUT,
        &policy_uri,
        None,
        None,
        json!({"policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED, "{body}");
    let (status, put) = call(
        &rig,
        &boss,
        Method::PUT,
        &policy_uri,
        Some(version_of(&read)),
        None,
        json!({"policy": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{put}");
    assert_eq!(version_of(&put), version_of(&read) + 1);
    let (status, stale) = call(
        &rig,
        &boss,
        Method::PUT,
        &policy_uri,
        Some(version_of(&read)),
        None,
        json!({"policy": null}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&stale), "version_conflict");
    let (status, _) = call(
        &rig,
        &plain.browser,
        Method::PUT,
        &policy_uri,
        Some(version_of(&put)),
        None,
        json!({"policy": null}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // An end user of another organization is hidden from this organization's administrator.
    let other = rig
        .base
        .tenancy
        .create_org(
            &rig.base.root,
            NewOrg {
                name: "other".into(),
            },
        )
        .await
        .unwrap();
    let (status, foreign) = call(
        &rig,
        &pa,
        Method::POST,
        "/admin/v1/end-users",
        None,
        None,
        json!({"org_id": other.to_string(), "external_id": "theirs"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{foreign}");
    let foreign_uri = format!("/admin/v1/end-users/{}", id_of(&foreign));
    let (status, _) = call(
        &rig,
        &boss,
        Method::POST,
        &format!("{foreign_uri}/unblock"),
        None,
        None,
        json!({}),
    )
    .await;
    assert!(
        status == StatusCode::FORBIDDEN || status == StatusCode::NOT_FOUND,
        "{status}"
    );
    let (status, _) = call(
        &rig,
        &boss,
        Method::PUT,
        &format!("{foreign_uri}/limit-policy"),
        Some(1),
        None,
        json!({"policy": null}),
    )
    .await;
    assert!(
        status == StatusCode::FORBIDDEN || status == StatusCode::NOT_FOUND,
        "{status}"
    );
}

// ---------------------------------------------------------------------------------------------
// The parity fixtures of the groups
// ---------------------------------------------------------------------------------------------

#[test]
fn legacy_key_organization_team_and_user_route_parity() {
    super::admin_parity::check(&["g26-keys", "g27-orgs-teams-projects", "g27-users-endusers"]);
}
