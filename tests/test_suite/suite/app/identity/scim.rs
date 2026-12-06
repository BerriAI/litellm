//! SCIM v2 server: provisioning, change guard, shadow mode, token and network rules, seats and
//! tenant isolation (plan Task 26; design §8.21.7, §8.17.9, D37, D42, D43; E-T22-1) over
//! PostgreSQL and Redis.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_app::auth::{AuthConfig, AuthError, Credentials, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::providers::{
    IdentityError, MappingDraft, MappingTargetSpec, ProviderAdmin,
};
use litellm_app::identity::scim::{
    ListParams, ListQuery, Scim, ScimAdminError, ScimCaller, ScimFlows, ScimHttpError, ScimOp,
    ScimResource, ScimStores, TokenRequest,
};
use litellm_app::identity::sessions::Sessions;
use litellm_app::license::{Gate, GateCounters, LicenseEvaluator, LicenseHandle, LicenseService};
use litellm_app::{OsSecretRng, UlidGen};
use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::identity::mapping::{MappingError, MappingMatch, MappingTarget, RoleSync};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::identity::scim::{GROUP_SCHEMA, PATCH_SCHEMA, USER_SCHEMA};
use litellm_domain::ids::{
    ApiKeyId, EventId, IdentityProviderId, LicenseId, OrgId, RoleMappingId, ScimGroupId, TeamId,
    UserId,
};
use litellm_infra_identity::saml::BergshamraSamlVerifier;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::identity::{PgIdentityRepo, PgUserIdentityRepo};
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::scim::PgScimRepo;
use litellm_infra_redis::{KeySpace, RedisSessionStore};
use litellm_license_signer::sign_license;
use litellm_ports::clock::Clock;
use litellm_ports::identity::{
    IdentityRepo, MappingRow, MergeRequest, NewProvider, ProviderDraft, ProviderMode,
    ProviderPatch, ScimRepoError, UserIdentityRepo,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::{fixture_key_hash, fixture_key_prefix};
use litellm_test_suite::{fixture_path, read_json};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::app::auth::start;
use crate::app::keys::{Fx, TestClock, fixture};
use crate::app::tenancy::{at, session};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;
use crate::support::scim_replay::{self, ScimTransport, batches};

const DAY: SignedDuration = SignedDuration::from_hours(24);
const FEATURES: [&str; 2] = ["scim", "org_idp"];

type TestScim = Scim<PgScimRepo, PgIdentityRepo, PgLicenseRepo, UlidGen, TestClock, OsSecretRng>;
type Sess = Sessions<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo>;
type Reply = Result<litellm_app::identity::scim::ScimReply, ScimHttpError>;

fn ctx_from(client: &str) -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: client.parse().unwrap(),
        method: "POST".to_owned(),
        route: "/scim/v2/Users".to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

fn ctx() -> RequestContext {
    ctx_from("203.0.113.9")
}

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

fn user_body(name: &str, external: Option<&str>) -> Value {
    let mut body = json!({
        "schemas": [USER_SCHEMA], "userName": name, "displayName": format!("Name of {name}"),
        "active": true,
    });
    if let (Some(external), Some(fields)) = (external, body.as_object_mut()) {
        fields.insert("externalId".to_owned(), json!(external));
    }
    body
}

fn patch_body(ops: Value) -> Value {
    json!({"schemas": [PATCH_SCHEMA], "Operations": ops})
}

fn set_active(active: bool) -> Value {
    patch_body(json!([{"op": "replace", "path": "active", "value": active}]))
}

fn group_body(name: &str, members: &[UserId]) -> Value {
    json!({
        "schemas": [GROUP_SCHEMA], "displayName": name,
        "members": members.iter().map(|m| json!({"value": m.to_string()})).collect::<Vec<_>>(),
    })
}

fn id_of(reply: &Reply) -> String {
    reply.as_ref().unwrap().body.as_ref().unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn user_id_of(reply: &Reply) -> UserId {
    id_of(reply).parse().unwrap()
}

fn body_of(reply: Reply) -> Value {
    reply.unwrap().body.unwrap()
}

fn failure(reply: Reply) -> ScimHttpError {
    reply.unwrap_err()
}

fn assert_user_resource(body: &Value, user_name: &str, active: bool) {
    let id = body["id"].as_str().unwrap();
    assert!(id.parse::<UserId>().is_ok());
    assert_eq!(body["schemas"], json!([USER_SCHEMA]));
    assert_eq!(body["userName"], json!(user_name.to_lowercase()));
    assert_eq!(body["active"], json!(active));
    assert_eq!(body["meta"]["resourceType"], "User");
    assert!(body["meta"]["created"].is_string() && body["meta"]["lastModified"].is_string());
    assert!(
        body["meta"]["location"]
            .as_str()
            .unwrap()
            .ends_with(&format!("/scim/v2/Users/{id}"))
    );
    assert_eq!(body["emails"][0]["value"], json!(user_name.to_lowercase()));
}

struct Rig {
    fx: Fx,
    _redis: TestRedis,
    identity: PgIdentityRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    scim: TestScim,
    sessions: Sess,
    admin: ProviderAdmin<PgIdentityRepo, PgLicenseRepo, UlidGen>,
    keys: TestKeys,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let keys = TestKeys::load().unwrap();
        let license_repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
        let (handle, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
        let evaluator = LicenseEvaluator::new(license_repo.clone(), verifier(), writer);
        let counters = Arc::new(GateCounters::default());
        let service = LicenseService::new(
            license_repo.clone(),
            verifier(),
            handle.clone(),
            Arc::clone(&counters),
            UlidGen,
        );
        let gate = Gate::new(handle.clone(), license_repo, UlidGen, counters);
        let scim = Scim::new(
            ScimStores {
                repo: PgScimRepo::new(&fx.h.pools, Arc::new(UlidGen)),
                identity: identity.clone(),
                directory: directory.clone(),
                gate: gate.clone(),
                license: handle.clone(),
            },
            UlidGen,
            fx.clock.clone(),
            OsSecretRng,
            "https://gw.example.test/",
        );
        let sessions = Sessions::new(
            Arc::new(PgLoginRepo::new(&fx.h.pools)),
            RedisSessionStore::new(connect(&redis).await, KeySpace::new(redis.prefix())),
            directory.clone(),
            fx.clock.clone(),
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&fx.h.pools)),
        );
        let admin = ProviderAdmin::new(
            identity.clone(),
            gate,
            handle,
            UlidGen,
            Arc::new(BergshamraSamlVerifier::new()),
        );
        Rig {
            fx,
            _redis: redis,
            identity,
            directory,
            scim,
            sessions,
            admin,
            keys,
            service,
            evaluator,
        }
    }

    fn org(&self) -> OrgId {
        self.fx.org
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    async fn grant(&self, features: &[&str], limits: Value) {
        let now = self.pg_now().await;
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": LicenseId::new(Ulid::new()).to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": limits,
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
    }

    async fn provider_with(
        &self,
        owner: Option<OrgId>,
        config: Value,
        max_role: Role,
        mode: ProviderMode,
    ) -> IdentityProviderId {
        let id = IdentityProviderId::new(Ulid::new());
        let draft = ProviderDraft {
            owner_org: owner,
            name: format!("scim-{id}"),
            kind: ProviderKind::Scim,
            enabled: true,
            mode,
            config,
            credential_id: None,
            aux_credential_id: None,
            max_role,
            role_sync: RoleSync::Sync,
            jit_enabled: false,
        };
        let new = NewProvider {
            id,
            draft,
            created_by_user: None,
            created_by_role: Some(Role::PlatformAdmin),
        };
        self.identity
            .create_provider(&audit(), &new, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
        id
    }

    /// An organization provider of the fixture organization whose domain `example.test` is verified.
    async fn org_provider(&self) -> IdentityProviderId {
        self.org_provider_of(self.org(), "example.test").await
    }

    async fn org_provider_of(&self, org: OrgId, domain: &str) -> IdentityProviderId {
        self.verify_domain(domain, org).await;
        self.provider_with(Some(org), json!({}), Role::Member, ProviderMode::Active)
            .await
    }

    async fn platform_provider(&self) -> IdentityProviderId {
        self.provider_with(None, json!({}), Role::OrgAdmin, ProviderMode::Active)
            .await
    }

    async fn verify_domain(&self, domain: &str, org: OrgId) {
        sqlx::query!(
            "INSERT INTO org_email_domains (id, domain, org_id, status, challenge_token)
             VALUES ($1, $2, $3, 'verified', 'token') ON CONFLICT DO NOTHING",
            to_uuid(Ulid::new()),
            domain,
            to_uuid(org.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn token(&self, provider: IdentityProviderId) -> SecretValue {
        self.scim
            .create_token(&self.fx.h.root, provider, TokenRequest::default())
            .await
            .unwrap()
            .secret
    }

    async fn caller(&self, provider: IdentityProviderId) -> ScimCaller {
        let secret = self.token(provider).await;
        self.scim.authenticate(&secret, &ctx()).await.unwrap()
    }

    async fn user(&self, caller: &ScimCaller, name: &str) -> UserId {
        let reply = self.scim.create_user(caller, &user_body(name, None)).await;
        assert_eq!(reply.as_ref().unwrap().status, 201);
        user_id_of(&reply)
    }

    async fn users(&self, caller: &ScimCaller, count: usize) -> Vec<UserId> {
        let mut users = Vec::new();
        for i in 0..count {
            users.push(self.user(caller, &format!("user{i}@example.test")).await);
        }
        users
    }

    async fn group(&self, caller: &ScimCaller, name: &str, members: &[UserId]) -> ScimGroupId {
        let reply = self
            .scim
            .create_group(caller, &group_body(name, members))
            .await;
        assert_eq!(reply.as_ref().unwrap().status, 201);
        id_of(&reply).parse().unwrap()
    }

    async fn status(&self, user: UserId) -> String {
        sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn rows(&self, table: &str) -> i64 {
        let n = match table {
            "users" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM users"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "identities" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_identities"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "teams" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM teams"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "scim_groups" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM scim_groups"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "scim_audit" => {
                sqlx::query_scalar!(
                    r#"SELECT count(*) AS "n!" FROM audit_log WHERE action LIKE 'scim.%'"#
                )
                .fetch_one(&self.fx.h.pool)
                .await
            }
            other => panic!("unknown table {other}"),
        };
        n.unwrap()
    }

    async fn audits(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn guard_alerts(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'identity' AND metadata->>'alert_type' = 'scim_change_guard_tripped'"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn memberships(&self, user: UserId) -> Vec<(String, Option<Ulid>, bool)> {
        sqlx::query!(
            r#"SELECT role, team_id, (granted_by_provider_id IS NOT NULL) AS "by_provider!"
                 FROM memberships WHERE user_id = $1 ORDER BY role, id"#,
            to_uuid(user.ulid())
        )
        .fetch_all(&self.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|m| (m.role, m.team_id.map(Ulid::from), m.by_provider))
        .collect()
    }

    async fn platform_role(&self, user: UserId) -> (Option<String>, bool) {
        let row = sqlx::query!(
            r#"SELECT platform_role, (platform_role_granted_by_provider_id IS NOT NULL) AS "granted!"
                 FROM users WHERE id = $1"#,
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        (row.platform_role, row.granted)
    }

    async fn team_of_group(&self, group: ScimGroupId) -> TeamId {
        let team = sqlx::query_scalar!(
            "SELECT team_id FROM scim_groups WHERE id = $1",
            to_uuid(group.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
        .unwrap();
        TeamId::new(Ulid::from(team))
    }

    async fn insert_key(&self, owner: UserId, team: TeamId) -> ApiKeyId {
        let id = ApiKeyId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, key_hash, key_prefix,
                                   issued_at, lineage_root_id)
             SELECT $1, t.org_id, t.id, 'active', $3, $4, $5, now(), $1 FROM teams t WHERE t.id = $2",
            to_uuid(id.ulid()),
            to_uuid(team.ulid()),
            to_uuid(owner.ulid()),
            fixture_key_hash(id.ulid()),
            fixture_key_prefix(id.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    async fn key_state(&self, key: ApiKeyId) -> (String, Vec<String>) {
        let row = sqlx::query!(
            "SELECT state, block_reasons FROM api_keys WHERE id = $1",
            to_uuid(key.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        (row.state, row.block_reasons)
    }

    async fn set_mode(&self, provider: IdentityProviderId, mode: ProviderMode) {
        let version = self.identity.get_provider(provider).await.unwrap().version;
        let patch = ProviderPatch {
            mode: Some(mode),
            ..ProviderPatch::default()
        };
        self.identity
            .update_provider(&audit(), provider, version, &patch)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn map_scim_group(
        &self,
        provider: IdentityProviderId,
        group: &str,
        target: MappingTarget,
        confirm: bool,
    ) {
        let row = MappingRow {
            id: RoleMappingId::new(Ulid::new()),
            provider_id: provider,
            match_: MappingMatch::ScimGroup(group.to_owned()),
            target,
            confirm_platform_role: confirm,
            created_by_user: None,
        };
        self.identity
            .create_mapping(&audit(), &row, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn ids_by_external(&self, caller: &ScimCaller, external: &str) -> Vec<String> {
        let filter = format!("externalId eq \"{external}\"");
        let query = ListQuery {
            filter: Some(&filter),
            ..ListQuery::default()
        };
        let listed = body_of(self.scim.list_users(caller, query).await);
        listed["Resources"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_owned())
            .collect()
    }

    async fn merge(&self, from: UserId, into: UserId) {
        let req = MergeRequest {
            from,
            into,
            org: Some(self.org()),
            limits: None,
            source_audit: EventId::new(Ulid::new()),
            foreign_links_allowed: true,
        };
        PgUserIdentityRepo::new(&self.fx.h.pools)
            .merge(&audit(), &req)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn okta_and_entra_doc_requests_round_trip() {
    bounded(async {
        let rig = Rig::new("scim_vendor_docs").await;
        rig.grant(&FEATURES, json!({})).await;
        for (vendor, domain) in [("okta_docs", "example.com"), ("entra_docs", "testuser.com")] {
            let provider = rig.org_provider_of(rig.org(), domain).await;
            let caller = rig.caller(provider).await;
            let create =
                read_json(&fixture_path(&format!("scim/{vendor}/create_user.json"))).unwrap();
            let name = create["userName"].as_str().unwrap().to_owned();

            let created = rig.scim.create_user(&caller, &create).await;
            assert_eq!(created.as_ref().unwrap().status, 201, "{vendor}");
            let created = body_of(created);
            assert_user_resource(&created, &name, true);
            assert_eq!(created["externalId"], create["externalId"]);
            let id = created["id"].as_str().unwrap().to_owned();
            assert_eq!(
                rig.scim
                    .create_user(&caller, &create)
                    .await
                    .unwrap_err()
                    .scim_type,
                Some("uniqueness"),
                "a repeated POST of the same resource is a conflict"
            );

            let fetched = body_of(rig.scim.get_user(&caller, &id).await);
            assert_eq!(fetched["id"], created["id"]);
            let filter = format!("userName eq \"{name}\"");
            let query = ListQuery {
                filter: Some(&filter),
                ..ListQuery::default()
            };
            let listed = body_of(rig.scim.list_users(&caller, query).await);
            assert_eq!(listed["totalResults"], 1);
            assert_eq!(listed["Resources"][0]["id"], created["id"]);
            assert_eq!(
                listed["schemas"],
                json!(["urn:ietf:params:scim:api:messages:2.0:ListResponse"])
            );

            let deactivate =
                read_json(&fixture_path(&format!("scim/{vendor}/deactivate.json"))).unwrap();
            let patched = body_of(rig.scim.patch_user(&caller, &id, &deactivate).await);
            assert_user_resource(&patched, &name, false);
            assert_user_resource(
                &body_of(rig.scim.get_user(&caller, &id).await),
                &name,
                false,
            );
        }

        let config = rig.scim.service_provider_config();
        assert_eq!(config["patch"]["supported"], true);
        assert_eq!(config["bulk"]["supported"], false);
        assert_eq!(rig.scim.schemas()["totalResults"], 2);
        assert_eq!(
            rig.scim.resource_types()["Resources"][0]["endpoint"],
            "/Users"
        );
    })
    .await;
}

/// Inserts a live authorization server grant of `user` and returns its id.
async fn insert_grant(rig: &Rig, user: UserId, client: &str, refresh: u8) -> uuid::Uuid {
    sqlx::query!(
        "INSERT INTO oauth_clients (client_id, redirect_uris) VALUES ($1, ARRAY['http://127.0.0.1:7777/cb'])
         ON CONFLICT (client_id) DO NOTHING",
        client
    )
    .execute(&rig.fx.h.pool)
    .await
    .unwrap();
    let id = uuid::Uuid::new_v4();
    sqlx::query!(
        "INSERT INTO oauth_grants (id, family_id, client_id, user_id, kind, scopes, resource,
                                   refresh_token_sha256, expires_at)
         VALUES ($1, $1, $2, $3, 'mcp', ARRAY['mcp'], 'https://gw.example.test/mcp', $4,
                 now() + interval '14 days')",
        id,
        client,
        to_uuid(user.ulid()),
        vec![refresh; 32],
    )
    .execute(&rig.fx.h.pool)
    .await
    .unwrap();
    id
}

async fn grant_revoked(rig: &Rig, id: uuid::Uuid) -> bool {
    sqlx::query_scalar!(
        r#"SELECT revoked_at IS NOT NULL AS "revoked!" FROM oauth_grants WHERE id = $1"#,
        id
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn delete_user_without_a_prior_disable_revokes_the_users_oauth_grants() {
    bounded(async {
        let rig = Rig::new("scim_delete_user_grants").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let user = rig.user(&caller, "kim@example.test").await;
        let other = rig.user(&caller, "lee@example.test").await;
        let kims = insert_grant(&rig, user, "client-kim", 1).await;
        let lees = insert_grant(&rig, other, "client-lee", 2).await;
        assert!(!grant_revoked(&rig, kims).await);

        let reply = rig
            .scim
            .delete_user(&caller, &user.to_string())
            .await
            .unwrap();
        assert_eq!(reply.status, 204);

        assert!(
            grant_revoked(&rig, kims).await,
            "the refresh token of a deleted user stops working with the delete"
        );
        assert!(
            !grant_revoked(&rig, lees).await,
            "only the deleted user's grants"
        );

        // A deactivation by the provisioning patch ends the grants the same way.
        let third = rig.user(&caller, "max@example.test").await;
        let maxs = insert_grant(&rig, third, "client-max", 3).await;
        let patched = rig
            .scim
            .patch_user(&caller, &third.to_string(), &set_active(false))
            .await;
        assert!(patched.is_ok());
        assert!(grant_revoked(&rig, maxs).await);
    })
    .await;
}

#[tokio::test]
async fn delete_user_deactivates_without_deleting() {
    bounded(async {
        let rig = Rig::new("scim_delete_user").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let user = rig.user(&caller, "kim@example.test").await;
        let other = rig.user(&caller, "lee@example.test").await;
        let key = rig.insert_key(user, rig.fx.team).await;
        let session = rig.sessions.issue(user, None, &ctx()).await.unwrap();
        let sid = session.session_id.clone();
        assert!(
            rig.sessions
                .authenticate(&sid, None, None, false, &ctx())
                .await
                .is_ok()
        );
        let (users_before, rows_before) = (rig.usage("users").await, rig.rows("users").await);
        let epoch_before = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();

        let reply = rig
            .scim
            .delete_user(&caller, &user.to_string())
            .await
            .unwrap();
        assert_eq!((reply.status, reply.body), (204, None));

        assert_eq!(rig.rows("users").await, rows_before, "the user row stays");
        assert_eq!(rig.status(user).await, "scim_deactivated");
        assert_eq!(rig.status(other).await, "active", "only the named user");
        assert_eq!(
            rig.key_state(key).await,
            ("blocked".to_owned(), vec!["owner_disabled".to_owned()]),
            "the key is blocked, not revoked"
        );
        assert_eq!(
            rig.usage("users").await,
            users_before - 1,
            "the seat is released"
        );
        let epoch_after = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(epoch_after, epoch_before + 1);
        assert_eq!(
            rig.sessions
                .authenticate(&sid, None, None, false, &ctx())
                .await
                .map(drop),
            Err(AuthError::Unauthenticated),
            "the session stops being valid"
        );
        let shown = body_of(rig.scim.get_user(&caller, &user.to_string()).await);
        assert_eq!(shown["active"], false, "a deactivated user is still listed");

        let again = rig
            .scim
            .delete_user(&caller, &user.to_string())
            .await
            .unwrap();
        assert_eq!(again.status, 204);
        assert_eq!(
            rig.usage("users").await,
            users_before - 1,
            "deleting twice releases once"
        );

        let back = rig
            .scim
            .patch_user(&caller, &user.to_string(), &set_active(true))
            .await;
        assert_eq!(body_of(back)["active"], true);
        assert_eq!(rig.status(user).await, "active");
        assert_eq!(
            rig.usage("users").await,
            users_before,
            "reactivation takes the seat again"
        );
        assert_eq!(
            rig.key_state(key).await.0,
            "active",
            "the owner_disabled block is lifted"
        );
    })
    .await;
}

#[tokio::test]
async fn scim_never_reactivates_a_disabled_user() {
    bounded(async {
        let rig = Rig::new("scim_disabled_user").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let source = rig
            .scim
            .create_user(&caller, &user_body("old@example.test", Some("ext-old")))
            .await;
        let (source, target) = (
            user_id_of(&source),
            rig.scim
                .create_user(&caller, &user_body("new@example.test", Some("ext-new")))
                .await,
        );
        let target = user_id_of(&target);
        rig.merge(source, target).await;
        assert_eq!(
            rig.status(source).await,
            "disabled",
            "a merge disables the absorbed user"
        );
        let (seats, users, audits) = (
            rig.usage("users").await,
            rig.rows("users").await,
            rig.audits("scim.user.reactivate_denied").await,
        );

        let patched = failure(
            rig.scim
                .patch_user(&caller, &source.to_string(), &set_active(true))
                .await,
        );
        assert_eq!(
            (patched.status, patched.scim_type),
            (409, Some("mutability"))
        );
        let replaced = failure(
            rig.scim
                .replace_user(
                    &caller,
                    &source.to_string(),
                    &user_body("old@example.test", Some("ext-old")),
                )
                .await,
        );
        assert_eq!(replaced.status, 409);
        let object_form = patch_body(json!([{"op": "replace", "value": {"active": "True"}}]));
        assert_eq!(
            failure(
                rig.scim
                    .patch_user(&caller, &source.to_string(), &object_form)
                    .await
            )
            .status,
            409
        );

        assert_eq!(rig.status(source).await, "disabled");
        assert_eq!(
            rig.status(target).await,
            "active",
            "the target is untouched"
        );
        assert_eq!(rig.usage("users").await, seats, "no seat is taken");
        assert_eq!(rig.rows("users").await, users);
        assert_eq!(
            rig.audits("scim.user.reactivate_denied").await,
            audits + 1,
            "one refusal per user and window is audited"
        );

        let admin_disabled = rig.user(&caller, "gone@example.test").await;
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(admin_disabled.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            failure(
                rig.scim
                    .patch_user(&caller, &admin_disabled.to_string(), &set_active(true))
                    .await
            )
            .status,
            409
        );
        let quiet =
            patch_body(json!([{"op": "replace", "path": "displayName", "value": "Still Gone"}]));
        let renamed = body_of(
            rig.scim
                .patch_user(&caller, &admin_disabled.to_string(), &quiet)
                .await,
        );
        assert_eq!(
            renamed["displayName"], "Still Gone",
            "other attributes of a disabled user can change"
        );
        assert_eq!(renamed["active"], false);
        assert_eq!(rig.status(admin_disabled).await, "disabled");

        let by_external = rig.ids_by_external(&caller, "ext-old").await;
        assert_eq!(
            by_external,
            vec![target.to_string()],
            "a push for the old external id reaches the surviving user"
        );
        let duplicate = rig
            .scim
            .create_user(&caller, &user_body("third@example.test", Some("ext-old")))
            .await;
        assert_eq!(failure(duplicate).scim_type, Some("uniqueness"));
    })
    .await;
}

#[tokio::test]
async fn merged_in_foreign_accounts_are_beyond_scim_reach() {
    bounded(async {
        let rig = Rig::new("scim_merge_foreign").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig
            .provider_with(
                Some(rig.org()),
                json!({}),
                Role::OrgAdmin,
                ProviderMode::Active,
            )
            .await;
        rig.verify_domain("example.test", rig.org()).await;
        rig.map_scim_group(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        let caller = rig.caller(provider).await;
        let admin_member = rig.user(&caller, "scim.admin@example.test").await;
        let carried = rig.user(&caller, "carried@example.test").await;
        let admins = rig.group(&caller, "admins", &[admin_member, carried]).await;
        assert_eq!(
            rig.memberships(admin_member).await.len(),
            2,
            "member of its team and org_admin"
        );

        let manual = rig.fx.h.user("manual@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET home_org_id = $2 WHERE id = $1",
            to_uuid(manual.ulid()),
            to_uuid(rig.org().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.merge(carried, manual).await;
        let merged = rig.memberships(manual).await;
        assert_eq!(
            merged,
            vec![],
            "no role the provider granted came along with the merge"
        );
        let members = body_of(rig.scim.get_group(&caller, &admins.to_string()).await);
        assert_eq!(
            members["members"].as_array().unwrap().len(),
            1,
            "the group membership the merge moved to the foreign account is not shown"
        );

        let add = patch_body(
            json!([{"op": "add", "path": "members", "value": [{"value": manual.to_string()}]}]),
        );
        let refused = failure(
            rig.scim
                .patch_group(&caller, &admins.to_string(), &add)
                .await,
        );
        assert_eq!(
            (refused.status, refused.scim_type),
            (400, Some("invalidValue"))
        );
        let replaced = failure(
            rig.scim
                .replace_group(
                    &caller,
                    &admins.to_string(),
                    &group_body("admins", &[admin_member, manual]),
                )
                .await,
        );
        assert_eq!(replaced.status, 400);
        assert_eq!(
            rig.memberships(manual).await,
            merged,
            "SCIM granted nothing to the foreign account"
        );
        let group = body_of(rig.scim.get_group(&caller, &admins.to_string()).await);
        assert_eq!(group["members"].as_array().unwrap().len(), 1);
        assert_eq!(
            failure(rig.scim.get_user(&caller, &manual.to_string()).await).status,
            404
        );
        assert_eq!(
            failure(rig.scim.delete_user(&caller, &manual.to_string()).await).status,
            404
        );
        assert_eq!(rig.status(manual).await, "active");

        let kept = rig
            .scim
            .patch_group(
                &caller,
                &admins.to_string(),
                &patch_body(json!([{"op": "remove", "path": "members"}])),
            )
            .await;
        assert_eq!(body_of(kept)["members"], json!([]));
        assert_eq!(
            rig.memberships(admin_member).await,
            vec![],
            "removing the member takes back what the provider granted"
        );
    })
    .await;
}

#[tokio::test]
async fn providers_and_organizations_are_isolated() {
    bounded(async {
        let rig = Rig::new("scim_isolation").await;
        rig.grant(&FEATURES, json!({})).await;
        let globex = rig.fx.h.org("globex").await;
        let (acme_provider, globex_provider, platform) = (
            rig.org_provider().await,
            rig.org_provider_of(globex, "globex.test").await,
            rig.platform_provider().await,
        );
        let (acme, other, root) = (
            rig.caller(acme_provider).await,
            rig.caller(globex_provider).await,
            rig.caller(platform).await,
        );
        let user = rig.user(&acme, "a@example.test").await;
        let their_user = rig.user(&other, "g@globex.test").await;
        let platform_user = rig.user(&root, "p@platform.test").await;
        let group = rig.group(&acme, "eng", &[user]).await;
        let their_group = rig.group(&other, "eng", &[their_user]).await;
        let ids = [user.to_string(), their_user.to_string(), platform_user.to_string()];

        for (caller, foreign) in [(&acme, &ids[1..]), (&other, &ids[..1]), (&root, &ids[..2]), (&acme, &ids[2..])] {
            for id in foreign {
                assert_eq!(failure(rig.scim.get_user(caller, id).await).status, 404, "{id}");
                assert_eq!(failure(rig.scim.patch_user(caller, id, &set_active(false)).await).status, 404);
                assert_eq!(
                    failure(rig.scim.replace_user(caller, id, &user_body("z@example.test", None)).await).status,
                    404
                );
                assert_eq!(failure(rig.scim.delete_user(caller, id).await).status, 404);
            }
        }
        for id in [&their_user, &user] {
            assert_eq!(rig.status(*id).await, "active");
        }
        assert_eq!(rig.status(platform_user).await, "active");

        let listed = body_of(rig.scim.list_users(&acme, ListQuery::default()).await);
        assert_eq!(listed["totalResults"], 1, "a provider lists only its own users");
        assert_eq!(listed["Resources"][0]["id"], json!(user.to_string()));
        let groups = body_of(rig.scim.list_groups(&acme, ListQuery::default()).await);
        assert_eq!(groups["totalResults"], 1);
        assert_eq!(failure(rig.scim.get_group(&acme, &their_group.to_string()).await).status, 404);
        assert_eq!(failure(rig.scim.delete_group(&acme, &their_group.to_string()).await).status, 404);
        let rename = patch_body(json!([{"op": "replace", "path": "displayName", "value": "hijack"}]));
        assert_eq!(failure(rig.scim.patch_group(&acme, &their_group.to_string(), &rename).await).status, 404);
        let theirs = body_of(rig.scim.get_group(&other, &their_group.to_string()).await);
        assert_eq!(theirs["displayName"], "eng");

        let steal = patch_body(json!([{"op": "add", "path": "members", "value": [{"value": their_user.to_string()}]}]));
        assert_eq!(failure(rig.scim.patch_group(&acme, &group.to_string(), &steal).await).status, 400);
        let platform_member = patch_body(json!([{"op": "add", "path": "members", "value": [{"value": platform_user.to_string()}]}]));
        assert_eq!(failure(rig.scim.patch_group(&acme, &group.to_string(), &platform_member).await).status, 400);
        assert_eq!(
            body_of(rig.scim.get_group(&acme, &group.to_string()).await)["members"].as_array().unwrap().len(),
            1
        );

        let strangers = rig.scim.create_user(&acme, &user_body("someone@globex.test", None)).await;
        assert_eq!(failure(strangers).status, 400, "an organization's SCIM cannot provision another organization's domain");
        assert_eq!(
            failure(rig.scim.create_user(&acme, &user_body("x@unverified.test", None)).await).scim_type,
            Some("invalidValue")
        );
        let platform_ok = rig.scim.create_user(&root, &user_body("anyone@anywhere.test", None)).await;
        assert_eq!(platform_ok.unwrap().status, 201);
        let homed = sqlx::query_scalar!(
            "SELECT home_org_id FROM users WHERE id = $1",
            to_uuid(platform_user.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(homed, None, "platform SCIM users belong to no organization");
    })
    .await;
}

#[tokio::test]
async fn placeholder_and_existing_addresses_are_never_taken_over() {
    bounded(async {
        let rig = Rig::new("scim_email_rules").await;
        rig.grant(&FEATURES, json!({})).await;
        let platform = rig.platform_provider().await;
        let caller = rig.caller(platform).await;

        let existing = sqlx::query!(
            "SELECT id, managed_by_provider_id FROM users WHERE lower(email) = 'dev@example.test'"
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        let identities = rig.rows("identities").await;
        let taken = rig
            .scim
            .create_user(&caller, &user_body("DEV@example.test", None))
            .await;
        let taken = failure(taken);
        assert_eq!((taken.status, taken.scim_type), (409, Some("uniqueness")));
        assert!(!taken.body().to_string().contains("dev@example.test"));
        assert_eq!(
            rig.rows("identities").await,
            identities,
            "no link to the existing user"
        );
        let still = sqlx::query_scalar!(
            "SELECT managed_by_provider_id FROM users WHERE id = $1",
            existing.id
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            still, existing.managed_by_provider_id,
            "the user is not adopted"
        );

        let placeholder = format!("{}@jit.invalid", Ulid::new());
        let refused = rig
            .scim
            .create_user(&caller, &user_body(&placeholder, None))
            .await;
        assert_eq!(failure(refused).scim_type, Some("invalidValue"));
        let victim = rig.user(&caller, "v@example.test").await;
        let rename =
            patch_body(json!([{"op": "replace", "path": "userName", "value": placeholder}]));
        assert_eq!(
            failure(
                rig.scim
                    .patch_user(&caller, &victim.to_string(), &rename)
                    .await
            )
            .scim_type,
            Some("invalidValue")
        );
        let collide =
            patch_body(json!([{"op": "replace", "path": "userName", "value": "dev@example.test"}]));
        assert_eq!(
            failure(
                rig.scim
                    .patch_user(&caller, &victim.to_string(), &collide)
                    .await
            )
            .scim_type,
            Some("uniqueness")
        );
        let unchanged = body_of(rig.scim.get_user(&caller, &victim.to_string()).await);
        assert_eq!(unchanged["userName"], "v@example.test");
    })
    .await;
}

#[tokio::test]
async fn external_ids_are_idempotent() {
    bounded(async {
        let rig = Rig::new("scim_external_ids").await;
        rig.grant(&FEATURES, json!({})).await;
        let caller = rig.caller(rig.org_provider().await).await;
        let first = rig
            .scim
            .create_user(&caller, &user_body("one@example.test", Some("ext-1")))
            .await;
        assert_eq!(first.unwrap().status, 201);
        let (users, seats, identities) = (
            rig.rows("users").await,
            rig.usage("users").await,
            rig.rows("identities").await,
        );

        let again = rig
            .scim
            .create_user(&caller, &user_body("two@example.test", Some("ext-1")))
            .await;
        let again = failure(again);
        assert_eq!((again.status, again.scim_type), (409, Some("uniqueness")));
        let same_name = rig
            .scim
            .create_user(&caller, &user_body("one@example.test", Some("ext-2")))
            .await;
        assert_eq!(failure(same_name).status, 409);
        assert_eq!(
            (
                rig.rows("users").await,
                rig.usage("users").await,
                rig.rows("identities").await
            ),
            (users, seats, identities),
            "a refused create leaves nothing behind"
        );

        let group = rig
            .scim
            .create_group(
                &caller,
                &json!({
                    "schemas": [GROUP_SCHEMA], "displayName": "eng", "externalId": "g-ext"
                }),
            )
            .await;
        assert_eq!(group.unwrap().status, 201);
        let teams = rig.rows("teams").await;
        let duplicate = rig
            .scim
            .create_group(
                &caller,
                &json!({
                    "schemas": [GROUP_SCHEMA], "displayName": "ops", "externalId": "g-ext"
                }),
            )
            .await;
        assert_eq!(failure(duplicate).scim_type, Some("uniqueness"));
        let same_group_name = rig
            .scim
            .create_group(&caller, &group_body("eng", &[]))
            .await;
        assert_eq!(failure(same_group_name).scim_type, Some("uniqueness"));
        assert_eq!(
            rig.rows("teams").await,
            teams,
            "the refused group left no team behind"
        );
    })
    .await;
}

#[tokio::test]
async fn fifty_concurrent_provisions_take_exactly_one_last_seat() {
    bounded(async {
        let rig = Rig::new("scim_last_seat").await;
        let provider = rig.org_provider().await;
        let existing = rig.usage("users").await;
        rig.grant(&FEATURES, json!({"max_users": existing + 1}))
            .await;
        let caller = rig.caller(provider).await;
        let before = rig.rows("users").await;

        let results = join_all((0..50).map(|i| {
            let (rig, caller) = (&rig, &caller);
            async move {
                rig.scim
                    .create_user(caller, &user_body(&format!("seat{i}@example.test"), None))
                    .await
            }
        }))
        .await;

        let created = results
            .iter()
            .filter(|r| matches!(r, Ok(reply) if reply.status == 201))
            .count();
        let refused: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
        assert_eq!(created, 1);
        assert_eq!(refused.len(), 49);
        assert!(
            refused
                .iter()
                .all(|e| e.status == 403 && e.detail == "license_limit_exceeded")
        );
        assert_eq!(
            rig.usage("users").await,
            existing + 1,
            "the counter equals the limit"
        );
        assert_eq!(rig.rows("users").await, before + 1, "49 rolled back");

        let inactive = rig
            .scim
            .create_user(
                &caller,
                &json!({
                    "schemas": [USER_SCHEMA], "userName": "parked@example.test", "active": false
                }),
            )
            .await;
        assert_eq!(
            inactive.unwrap().status,
            201,
            "an inactive user takes no seat"
        );
        assert_eq!(rig.usage("users").await, existing + 1);
        let late = rig
            .scim
            .create_user(&caller, &user_body("late@example.test", None))
            .await;
        assert_eq!(failure(late).detail, "license_limit_exceeded");
        let parked = rig
            .scim
            .list_users(
                &caller,
                ListQuery {
                    filter: Some(r#"userName eq "parked@example.test""#),
                    ..ListQuery::default()
                },
            )
            .await;
        let parked = body_of(parked)["Resources"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let activate = failure(
            rig.scim
                .patch_user(&caller, &parked, &set_active(true))
                .await,
        );
        assert_eq!(
            (activate.status, activate.detail.as_str()),
            (403, "license_limit_exceeded"),
            "reactivation is a seat too"
        );
        assert_eq!(
            rig.status(parked.parse().unwrap()).await,
            "scim_deactivated"
        );
    })
    .await;
}

#[tokio::test]
async fn unlicensed_scim_returns_403_and_changes_nothing() {
    bounded(async {
        let rig = Rig::new("scim_unlicensed").await;
        let org = rig.org_provider().await;
        let platform = rig.platform_provider().await;
        let (org_token, platform_token) = (rig.token(org).await, rig.token(platform).await);
        let counts = (
            rig.rows("users").await,
            rig.rows("teams").await,
            rig.usage("users").await,
            rig.usage("teams").await,
            rig.rows("scim_groups").await,
        );

        for token in [&org_token, &platform_token] {
            let blocked = rig.scim.authenticate(token, &ctx()).await.unwrap_err();
            assert_eq!(
                (blocked.status, blocked.detail.as_str()),
                (403, "license_required")
            );
            assert_eq!(blocked.body()["status"], "403");
            assert_eq!(
                blocked.body()["schemas"],
                json!(["urn:ietf:params:scim:api:messages:2.0:Error"])
            );
        }
        assert_eq!(
            counts,
            (
                rig.rows("users").await,
                rig.rows("teams").await,
                rig.usage("users").await,
                rig.usage("teams").await,
                rig.rows("scim_groups").await,
            )
        );
        assert_eq!(rig.audits("scim.user.create").await, 0);
    })
    .await;
}

#[tokio::test]
async fn org_scim_also_needs_org_idp() {
    bounded(async {
        let rig = Rig::new("scim_org_idp").await;
        rig.grant(&["scim"], json!({})).await;
        let org = rig.token(rig.org_provider().await).await;
        let platform = rig.token(rig.platform_provider().await).await;

        assert!(rig.scim.authenticate(&platform, &ctx()).await.is_ok());
        let blocked = rig.scim.authenticate(&org, &ctx()).await.unwrap_err();
        assert_eq!(
            (blocked.status, blocked.detail.as_str()),
            (403, "license_required"),
            "an organization provider also needs org_idp"
        );
    })
    .await;
}

#[tokio::test]
async fn token_rules() {
    bounded(async {
        let rig = Rig::new("scim_tokens").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;

        let first = rig.scim.create_token(&rig.fx.h.root, provider, TokenRequest::default()).await.unwrap();
        let second = rig.scim.create_token(&rig.fx.h.root, provider, TokenRequest::default()).await.unwrap();
        let third = rig.scim.create_token(&rig.fx.h.root, provider, TokenRequest::default()).await;
        assert_eq!(third.unwrap_err(), ScimAdminError::TooManyTokens);
        let secret = first.secret.expose().to_owned();
        let tail = secret.rsplit_once('-').unwrap().1.to_owned();
        assert!(secret.starts_with("scim-") && tail.len() == 32);
        assert!(!format!("{first:?}").contains(&tail), "the plaintext stays out of Debug");
        for table in ["scim_tokens", "audit_log", "event_outbox", "idempotency_keys"] {
            let hits = match table {
                "scim_tokens" => sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM scim_tokens t WHERE t::text LIKE '%' || $1 || '%'"#, tail).fetch_one(&rig.fx.h.pool).await,
                "audit_log" => sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log t WHERE t::text LIKE '%' || $1 || '%'"#, tail).fetch_one(&rig.fx.h.pool).await,
                "event_outbox" => sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox t WHERE t::text LIKE '%' || $1 || '%'"#, tail).fetch_one(&rig.fx.h.pool).await,
                _ => sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM idempotency_keys t WHERE t::text LIKE '%' || $1 || '%'"#, tail).fetch_one(&rig.fx.h.pool).await,
            };
            assert_eq!(hits.unwrap(), 0, "the plaintext is in no row of {table}");
        }
        let listed = rig.scim.list_tokens(&rig.fx.h.root, provider).await.unwrap();
        assert_eq!(listed.len(), 2);
        assert!(listed.iter().any(|t| t.prefix == first.prefix && t.last_used_at.is_none()));

        let caller = rig.scim.authenticate(&first.secret, &ctx()).await.unwrap();
        assert_eq!((caller.provider, caller.token), (provider, first.id));
        let run = start(&rig.fx, "scim_token_inference", AuthConfig::default()).await;
        let as_key = Credentials::Bearer(first.secret.clone());
        assert_eq!(
            run.authenticator().authenticate_key(&as_key, "203.0.113.9".parse().unwrap()).await.map(drop),
            Err(AuthError::Unauthenticated),
            "a SCIM token is no inference credential"
        );
        run.stop().await;

        let same_prefix = format!("scim-{}-{}", first.prefix, "A".repeat(32));
        let mut attempts = vec![same_prefix, "scim-short".to_owned(), String::new(), secret.replace("scim-", "sk-")];
        attempts.push(format!("{secret} "));
        for attempt in attempts {
            let denied = rig.scim.authenticate(&SecretValue::new(attempt), &ctx()).await.unwrap_err();
            assert_eq!((denied.status, denied.detail.as_str()), (401, "authentication failed"));
        }

        rig.scim.revoke_token(&rig.fx.h.root, provider, first.id).await.unwrap();
        assert_eq!(rig.scim.authenticate(&first.secret, &ctx()).await.unwrap_err().status, 401, "revoked");
        let replacement = rig.scim.create_token(&rig.fx.h.root, provider, TokenRequest::default()).await.unwrap();
        assert!(rig.scim.authenticate(&replacement.secret, &ctx()).await.is_ok(), "revoking frees a slot");
        let too_long = TokenRequest { ttl: Some(SignedDuration::from_hours(24 * 365 * 3)), ..TokenRequest::default() };
        assert!(matches!(
            rig.scim.revoke_token(&rig.fx.h.root, provider, second.id).await,
            Ok(())
        ));
        assert!(matches!(
            rig.scim.create_token(&rig.fx.h.root, provider, too_long).await,
            Err(ScimAdminError::Invalid(_))
        ));

        let short = TokenRequest { ttl: Some(SignedDuration::from_hours(1)), ..TokenRequest::default() };
        let brief = rig.scim.create_token(&rig.fx.h.root, provider, short).await.unwrap();
        assert!(rig.scim.authenticate(&brief.secret, &ctx()).await.is_ok());
        rig.fx.clock.advance(SignedDuration::from_hours(2));
        assert_eq!(rig.scim.authenticate(&brief.secret, &ctx()).await.unwrap_err().status, 401, "expired");

        let org_admin = session(rig.fx.owner, at(Role::OrgAdmin, RoleScope::Org(rig.org())));
        assert!(rig.scim.list_tokens(&org_admin, provider).await.is_ok(), "an org admin manages its own provider");
        let platform = rig.platform_provider().await;
        assert_eq!(rig.scim.list_tokens(&org_admin, platform).await.unwrap_err(), ScimAdminError::Forbidden);
        assert_eq!(
            rig.scim.create_token(&rig.fx.admin, provider, TokenRequest::default()).await.unwrap_err(),
            ScimAdminError::Forbidden,
            "a team admin cannot issue tokens"
        );
        let unknown = IdentityProviderId::new(Ulid::new());
        assert_eq!(rig.scim.list_tokens(&org_admin, unknown).await.unwrap_err(), ScimAdminError::Forbidden);
        assert_eq!(rig.scim.list_tokens(&rig.fx.h.root, unknown).await.unwrap_err(), ScimAdminError::NotFound);
    })
    .await;
}

/// Ruling 134 matrix rows for `ScimGuard`: the guard state and its reset are the provider owner's
/// (`Read`/`Write(ScimGuard)` at the provider's scope); another scope, a read-only platform role on
/// a reset and a team administrator are refused before the guard is read or reset.
#[tokio::test]
async fn scim_guard_state_and_reset_are_refused_outside_the_providers_owner() {
    bounded(async {
        let rig = Rig::new("scim_guard_authz").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let platform = rig.platform_provider().await;
        let org_admin = session(rig.fx.owner, at(Role::OrgAdmin, RoleScope::Org(rig.org())));
        let viewer = session(rig.fx.owner, at(Role::PlatformViewer, RoleScope::Platform));

        assert!(
            rig.scim.guard_state(&org_admin, provider).await.is_ok(),
            "an org admin reads its own provider's guard"
        );
        assert!(
            rig.scim.guard_state(&viewer, provider).await.is_ok(),
            "platform_viewer reads every guard"
        );
        assert_eq!(
            rig.scim
                .guard_state(&org_admin, platform)
                .await
                .unwrap_err(),
            ScimAdminError::Forbidden
        );
        assert_eq!(
            rig.scim
                .reset_guard(&org_admin, platform)
                .await
                .unwrap_err(),
            ScimAdminError::Forbidden
        );
        assert_eq!(
            rig.scim.reset_guard(&viewer, provider).await.unwrap_err(),
            ScimAdminError::Forbidden
        );
        assert_eq!(
            rig.scim
                .guard_state(&rig.fx.admin, provider)
                .await
                .unwrap_err(),
            ScimAdminError::Forbidden
        );
        assert_eq!(
            rig.scim
                .reset_guard(&rig.fx.admin, provider)
                .await
                .unwrap_err(),
            ScimAdminError::Forbidden
        );
        assert!(
            rig.scim.reset_guard(&org_admin, provider).await.is_ok(),
            "the owner's org admin resets it"
        );
    })
    .await;
}

#[tokio::test]
async fn token_allowlist_layers_intersect_with_platform_and_org_layers() {
    bounded(async {
        let rig = Rig::new("scim_token_cidrs").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let scoped = rig
            .scim
            .create_token(
                &rig.fx.h.root,
                provider,
                TokenRequest {
                    allowed_cidrs: Some(vec!["192.0.2.0/24".parse().unwrap()]),
                    ..TokenRequest::default()
                },
            )
            .await
            .unwrap();
        let open = rig
            .scim
            .create_token(&rig.fx.h.root, provider, TokenRequest::default())
            .await
            .unwrap();
        let status =
            |reply: Result<ScimCaller, ScimHttpError>| reply.map(drop).map_err(|e| e.status);

        assert_eq!(
            status(
                rig.scim
                    .authenticate(&scoped.secret, &ctx_from("192.0.2.5"))
                    .await
            ),
            Ok(())
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&scoped.secret, &ctx_from("198.51.100.5"))
                    .await
            ),
            Err(403)
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&open.secret, &ctx_from("198.51.100.5"))
                    .await
            ),
            Ok(())
        );

        let (mut settings, version) = rig.identity.get_auth_settings().await.unwrap();
        settings.ip_allowlist = Some(vec![
            "198.51.100.0/24".parse().unwrap(),
            "10.0.0.0/8".parse().unwrap(),
        ]);
        rig.identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&scoped.secret, &ctx_from("192.0.2.5"))
                    .await
            ),
            Err(403),
            "the token layer cannot widen the platform layer"
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&open.secret, &ctx_from("192.0.2.5"))
                    .await
            ),
            Err(403),
            "the platform layer applies to SCIM"
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&open.secret, &ctx_from("198.51.100.5"))
                    .await
            ),
            Ok(())
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&scoped.secret, &ctx_from("198.51.100.5"))
                    .await
            ),
            Err(403),
            "the platform layer cannot widen the token layer"
        );

        sqlx::query!(
            "UPDATE organizations SET allowed_cidrs = $2::text[]::cidr[] WHERE id = $1",
            to_uuid(rig.org().ulid()),
            &["10.1.0.0/16".to_owned()][..]
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&open.secret, &ctx_from("198.51.100.5"))
                    .await
            ),
            Err(403),
            "the organization layer applies too"
        );
        assert_eq!(
            status(
                rig.scim
                    .authenticate(&open.secret, &ctx_from("10.1.2.3"))
                    .await
            ),
            Ok(())
        );
    })
    .await;
}

#[tokio::test]
async fn destructive_burst_trips_guard_with_503_and_alert() {
    bounded(async {
        let rig = Rig::new("scim_guard_burst").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let users = rig.users(&caller, 100).await;

        for (i, user) in users.iter().take(50).enumerate() {
            let id = user.to_string();
            if i % 2 == 0 {
                assert_eq!(
                    rig.scim.delete_user(&caller, &id).await.unwrap().status,
                    204
                );
            } else {
                let patched = body_of(rig.scim.patch_user(&caller, &id, &set_active(false)).await);
                assert_eq!(patched["active"], false);
            }
        }
        assert_eq!(rig.guard_alerts().await, 0);

        let tripped = failure(rig.scim.delete_user(&caller, &users[50].to_string()).await);
        assert_eq!(tripped.status, 503);
        assert!(
            tripped.retry_after.is_some_and(|s| (1..=900).contains(&s)),
            "{tripped:?}"
        );
        assert_eq!(tripped.body()["status"], "503");
        assert_eq!(
            rig.status(users[50]).await,
            "active",
            "the 51st user is untouched"
        );
        assert_eq!(rig.guard_alerts().await, 1);
        let via_patch = failure(
            rig.scim
                .patch_user(&caller, &users[51].to_string(), &set_active(false))
                .await,
        );
        assert_eq!(
            via_patch.status, 503,
            "a deactivation by PATCH is guarded too"
        );
        assert_eq!(
            rig.guard_alerts().await,
            1,
            "one alert per provider and hour"
        );
        let state = rig
            .scim
            .guard_state(&rig.fx.h.root, provider)
            .await
            .unwrap();
        assert!(state.tripped_at.is_some());
        assert_eq!(state.in_window, 50);

        let created = rig
            .scim
            .create_user(&caller, &user_body("fresh@example.test", None))
            .await;
        assert_eq!(
            created.unwrap().status,
            201,
            "creating users is not destructive"
        );
        let rename =
            patch_body(json!([{"op": "replace", "path": "displayName", "value": "Renamed"}]));
        assert!(
            rig.scim
                .patch_user(&caller, &users[52].to_string(), &rename)
                .await
                .is_ok()
        );
        assert_eq!(
            body_of(
                rig.scim
                    .patch_user(&caller, &users[0].to_string(), &set_active(true))
                    .await
            )["active"],
            true,
            "reactivating is not destructive"
        );

        let now = rig.fx.clock.now();
        let too_far = now.checked_add(SignedDuration::from_hours(25)).unwrap();
        assert!(matches!(
            rig.scim
                .approve_guard(&rig.fx.h.root, provider, too_far)
                .await,
            Err(ScimAdminError::Invalid(_))
        ));
        assert!(matches!(
            rig.scim
                .approve_guard(&rig.fx.h.root, provider, now - SignedDuration::from_mins(1))
                .await,
            Err(ScimAdminError::Invalid(_))
        ));
        assert_eq!(
            rig.scim
                .approve_guard(&rig.fx.admin, provider, now.checked_add(DAY / 2).unwrap())
                .await,
            Err(ScimAdminError::Forbidden)
        );
        let org_admin = session(rig.fx.owner, at(Role::OrgAdmin, RoleScope::Org(rig.org())));
        let until = now.checked_add(SignedDuration::from_hours(1)).unwrap();
        rig.scim
            .approve_guard(&org_admin, provider, until)
            .await
            .unwrap();
        assert!(
            rig.scim
                .guard_state(&org_admin, provider)
                .await
                .unwrap()
                .tripped_at
                .is_none()
        );
        assert_eq!(
            rig.scim
                .delete_user(&caller, &users[50].to_string())
                .await
                .unwrap()
                .status,
            204
        );
        assert_eq!(rig.status(users[50]).await, "scim_deactivated");
        assert_eq!(rig.audits("scim.guard.approve").await, 1);

        rig.scim.reset_guard(&org_admin, provider).await.unwrap();
        let state = rig
            .scim
            .guard_state(&rig.fx.h.root, provider)
            .await
            .unwrap();
        assert_eq!(
            (state.in_window, state.tripped_at, state.approved_until),
            (0, None, None)
        );
        assert_eq!(rig.audits("scim.guard.reset").await, 1);
    })
    .await;
}

#[tokio::test]
async fn empty_member_replace_counts_every_removed_member() {
    bounded(async {
        let rig = Rig::new("scim_member_replace").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let secret = rig.token(provider).await;
        let users = rig.users(&caller, 200).await;
        let group = rig.group(&caller, "everyone", &users).await;
        let gid = group.to_string();

        let replaced = failure(rig.scim.replace_group(&caller, &gid, &group_body("everyone", &[])).await);
        assert_eq!(replaced.status, 503);
        let patched = failure(
            rig.scim
                .patch_group(&caller, &gid, &patch_body(json!([{"op": "replace", "path": "members", "value": []}])))
                .await,
        );
        assert_eq!(patched.status, 503);
        let removed_one_by_one = failure(
            rig.scim.patch_group(&caller, &gid, &patch_body(json!([{"op": "remove", "path": "members"}]))).await,
        );
        assert_eq!(removed_one_by_one.status, 503);
        let intact = body_of(rig.scim.get_group(&caller, &gid).await);
        assert_eq!(intact["members"].as_array().unwrap().len(), 200, "the members did not change");
        let team = rig.team_of_group(group).await;
        let granted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM memberships WHERE team_id = $1 AND granted_by_provider_id = $2"#,
            to_uuid(team.ulid()),
            to_uuid(provider.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(granted, 200);
        let smaller = failure(
            rig.scim
                .replace_group(&caller, &gid, &group_body("everyone", &users[..100]))
                .await,
        );
        assert_eq!(smaller.status, 503, "a replacement by a smaller set counts the difference");
        let small = rig.scim.replace_group(&caller, &gid, &group_body("everyone", &users[..160])).await;
        assert!(small.is_ok(), "40 removals stay under the threshold");

        rig.set_mode(provider, ProviderMode::Shadow).await;
        let shadow = rig.scim.authenticate(&secret, &ctx()).await.unwrap();
        assert!(shadow.shadow());
        let audits = rig.audits("scim.shadow_diff").await;
        let before = rig.rows("scim_groups").await;
        let same_request = rig.scim.replace_group(&shadow, &gid, &group_body("everyone", &[])).await;
        assert_eq!(same_request.as_ref().unwrap().status, 200, "a shadow provider is not guarded");
        let unchanged = body_of(rig.scim.get_group(&shadow, &gid).await);
        assert_eq!(unchanged["members"].as_array().unwrap().len(), 160, "no entity changed");
        assert_eq!(rig.audits("scim.shadow_diff").await, audits + 1);
        let details = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'scim.shadow_diff' ORDER BY id DESC LIMIT 1"
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(details["destructive_affected"], 160);
        assert_eq!(details["resource"], "Group");
        assert_eq!(rig.rows("scim_groups").await, before);
    })
    .await;
}

#[tokio::test]
async fn shadow_provider_computes_differences_and_writes_no_entities() {
    bounded(async {
        let rig = Rig::new("scim_shadow").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let secret = rig.token(provider).await;
        let active = rig.scim.authenticate(&secret, &ctx()).await.unwrap();
        let user = rig.user(&active, "real@example.test").await;
        let seats = rig.usage("users").await;
        rig.set_mode(provider, ProviderMode::Shadow).await;
        let caller = rig.scim.authenticate(&secret, &ctx()).await.unwrap();
        let (users, teams, groups, audits) = (
            rig.rows("users").await,
            rig.rows("teams").await,
            rig.rows("scim_groups").await,
            rig.audits("scim.shadow_diff").await,
        );

        let created = rig
            .scim
            .create_user(&caller, &user_body("ghost@example.test", None))
            .await;
        let ghost = body_of(created);
        assert_user_resource(&ghost, "ghost@example.test", true);
        assert_eq!(
            failure(
                rig.scim
                    .get_user(&caller, ghost["id"].as_str().unwrap())
                    .await
            )
            .status,
            404,
            "nothing was written"
        );
        let group = rig
            .scim
            .create_group(&caller, &group_body("ghosts", &[user]))
            .await;
        assert_eq!(group.unwrap().status, 201);
        assert_eq!(
            rig.scim
                .patch_user(&caller, &user.to_string(), &set_active(false))
                .await
                .unwrap()
                .status,
            200
        );
        assert_eq!(
            rig.scim
                .delete_user(&caller, &user.to_string())
                .await
                .unwrap()
                .status,
            204
        );
        let rename =
            patch_body(json!([{"op": "replace", "path": "displayName", "value": "Other"}]));
        assert_eq!(
            body_of(
                rig.scim
                    .patch_user(&caller, &user.to_string(), &rename)
                    .await
            )["displayName"],
            "Name of real@example.test"
        );

        assert_eq!(
            (
                rig.rows("users").await,
                rig.rows("teams").await,
                rig.rows("scim_groups").await
            ),
            (users, teams, groups)
        );
        assert_eq!(rig.status(user).await, "active");
        assert_eq!(rig.usage("users").await, seats);
        assert_eq!(rig.audits("scim.shadow_diff").await, audits + 5);
        assert_eq!(rig.guard_alerts().await, 0);
    })
    .await;
}

#[tokio::test]
async fn delete_group_detaches_without_deleting_team_or_keys() {
    bounded(async {
        let rig = Rig::new("scim_delete_group").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let caller = rig.caller(provider).await;
        let (a, b) = (
            rig.user(&caller, "a@example.test").await,
            rig.user(&caller, "b@example.test").await,
        );
        let side = rig.fx.h.team(rig.org(), "side").await;
        rig.fx
            .h
            .member(a, rig.org(), Some(side), Role::Member)
            .await;
        rig.fx
            .h
            .member(b, rig.org(), Some(rig.fx.team), Role::TeamAdmin)
            .await;
        sqlx::query!(
            "INSERT INTO scim_group_links (provider_id, external_group, team_id, created_by)
             VALUES ($1, 'eng', $2, 'test')",
            to_uuid(provider.ulid()),
            to_uuid(rig.fx.team.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let linked = rig.group(&caller, "eng", &[a, b]).await;
        let managed = rig.group(&caller, "ops", &[a]).await;
        let (linked_team, managed_team) = (rig.fx.team, rig.team_of_group(managed).await);
        assert_ne!(
            managed_team, linked_team,
            "an unlinked group gets a team of its own"
        );
        let (key_a, key_b) = (
            rig.insert_key(a, managed_team).await,
            rig.insert_key(b, linked_team).await,
        );
        let before_a = rig.memberships(a).await;
        assert!(
            before_a.contains(&("member".to_owned(), Some(linked_team.ulid()), true)),
            "{before_a:?}"
        );
        assert!(before_a.contains(&("member".to_owned(), Some(managed_team.ulid()), true)));
        assert!(before_a.contains(&("member".to_owned(), Some(side.ulid()), false)));
        let before_b = rig.memberships(b).await;
        assert_eq!(
            before_b,
            vec![("team_admin".to_owned(), Some(linked_team.ulid()), false)],
            "a manual membership is never overwritten"
        );

        for group in [linked, managed] {
            let reply = rig
                .scim
                .delete_group(&caller, &group.to_string())
                .await
                .unwrap();
            assert_eq!((reply.status, reply.body), (204, None));
        }

        for team in [linked_team, managed_team] {
            let row = sqlx::query!(
                r#"SELECT deleted_at IS NULL AS "live!", scim_detached_at IS NOT NULL AS "detached!"
                     FROM teams WHERE id = $1"#,
                to_uuid(team.ulid())
            )
            .fetch_one(&rig.fx.h.pool)
            .await
            .unwrap();
            assert_eq!(
                (row.live, row.detached),
                (true, true),
                "the team stays, marked detached"
            );
        }
        assert_eq!(rig.key_state(key_a).await.0, "active", "keys are untouched");
        assert_eq!(rig.key_state(key_b).await.0, "active");
        assert_eq!(
            rig.memberships(a).await,
            vec![("member".to_owned(), Some(side.ulid()), false)],
            "only the memberships the provider granted are removed"
        );
        assert_eq!(
            rig.memberships(b).await,
            before_b,
            "a manual membership survives"
        );
        assert_eq!(
            (rig.status(a).await.as_str(), rig.status(b).await.as_str()),
            ("active", "active")
        );
        assert_eq!(
            failure(rig.scim.get_group(&caller, &linked.to_string()).await).status,
            404
        );
        assert_eq!(
            failure(rig.scim.delete_group(&caller, &linked.to_string()).await).status,
            404
        );
        let gone = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM scim_groups WHERE deleted_at IS NOT NULL"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(gone, 2);
    })
    .await;
}

#[tokio::test]
async fn platform_groups_reach_teams_only_through_links_or_auto_create() {
    bounded(async {
        let rig = Rig::new("scim_platform_groups").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.platform_provider().await;
        let caller = rig.caller(provider).await;
        let user = rig.user(&caller, "p@example.test").await;
        let teams = rig.rows("teams").await;

        let bare = rig.group(&caller, "bare", &[user]).await;
        assert_eq!(rig.rows("teams").await, teams, "no team without a link");
        assert_eq!(rig.memberships(user).await, vec![]);
        assert_eq!(
            body_of(rig.scim.get_group(&caller, &bare.to_string()).await)["members"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        sqlx::query!(
            "INSERT INTO scim_group_links (provider_id, external_group, team_id, created_by)
             VALUES ($1, 'linked', $2, 'test')",
            to_uuid(provider.ulid()),
            to_uuid(rig.fx.team.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.group(&caller, "linked", &[user]).await;
        assert_eq!(
            rig.rows("teams").await,
            teams,
            "a linked group uses the existing team"
        );
        assert_eq!(
            rig.memberships(user).await,
            vec![("member".to_owned(), Some(rig.fx.team.ulid()), true)]
        );

        let auto = rig
            .provider_with(
                None,
                json!({"auto_create_team_org_id": rig.org().to_string()}),
                Role::OrgAdmin,
                ProviderMode::Active,
            )
            .await;
        let auto_caller = rig.caller(auto).await;
        let member = rig.user(&auto_caller, "q@example.test").await;
        let created = rig.group(&auto_caller, "auto-team", &[member]).await;
        let team = rig.team_of_group(created).await;
        assert_eq!(rig.rows("teams").await, teams + 1);
        assert_eq!(
            rig.memberships(member).await,
            vec![("member".to_owned(), Some(team.ulid()), true)]
        );
    })
    .await;
}

#[tokio::test]
async fn scim_created_teams_hit_the_team_limit() {
    bounded(async {
        let rig = Rig::new("scim_team_limit").await;
        let provider = rig.org_provider().await;
        let teams = rig.usage("teams").await;
        rig.grant(&FEATURES, json!({"max_teams": teams})).await;
        let caller = rig.caller(provider).await;
        let (rows, groups) = (rig.rows("teams").await, rig.rows("scim_groups").await);

        let refused = failure(
            rig.scim
                .create_group(&caller, &group_body("over", &[]))
                .await,
        );
        assert_eq!(
            (refused.status, refused.detail.as_str()),
            (403, "license_limit_exceeded")
        );
        assert_eq!(
            (rig.rows("teams").await, rig.rows("scim_groups").await),
            (rows, groups)
        );
        assert_eq!(rig.usage("teams").await, teams);
    })
    .await;
}

#[tokio::test]
async fn admin_group_promotion_only_via_confirmed_platform_mapping() {
    bounded(async {
        let rig = Rig::new("scim_admin_promotion").await;
        rig.grant(&FEATURES, json!({})).await;
        sqlx::query!("UPDATE users SET password_hash = 'x' WHERE email = 'root@example.test'")
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
        let idem = || Ulid::new().to_string();
        let admin_target = MappingTargetSpec::Platform(Role::PlatformAdmin);
        let draft = |confirm| MappingDraft {
            match_: MappingMatch::ScimGroup("root-admins".to_owned()),
            target: admin_target,
            confirm_platform_role: confirm,
        };

        let org_provider = rig
            .provider_with(
                Some(rig.org()),
                json!({}),
                Role::OrgAdmin,
                ProviderMode::Active,
            )
            .await;
        rig.verify_domain("example.test", rig.org()).await;
        for confirm in [false, true] {
            let refused = rig
                .admin
                .create_mapping(&rig.fx.h.root, org_provider, draft(confirm), &idem())
                .await;
            assert_eq!(
                refused,
                Err(IdentityError::Mapping(
                    MappingError::OrgProviderPlatformRole
                )),
                "an organization provider cannot map a platform role (confirm = {confirm})"
            );
        }
        rig.map_scim_group(
            org_provider,
            "root-admins",
            MappingTarget::Platform(Role::PlatformAdmin),
            true,
        )
        .await;
        let org_caller = rig.caller(org_provider).await;
        let climber = rig.user(&org_caller, "climber@example.test").await;
        rig.group(&org_caller, "root-admins", &[climber]).await;
        assert_eq!(
            rig.platform_role(climber).await,
            (None, false),
            "a mapping that slipped into the table still grants nothing at evaluation"
        );

        let platform = rig
            .provider_with(None, json!({}), Role::PlatformAdmin, ProviderMode::Active)
            .await;
        let unconfirmed = rig
            .admin
            .create_mapping(&rig.fx.h.root, platform, draft(false), &idem())
            .await;
        assert!(matches!(
            unconfirmed,
            Err(IdentityError::Mapping(
                MappingError::PlatformRoleNeedsConfirmation
            ))
        ));
        rig.admin
            .create_mapping(&rig.fx.h.root, platform, draft(true), &idem())
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        let caller = rig.caller(platform).await;
        let chosen = rig.user(&caller, "chosen@example.test").await;
        let bystander = rig.user(&caller, "bystander@example.test").await;
        let admins = rig.group(&caller, "root-admins", &[chosen]).await;
        assert_eq!(
            rig.platform_role(chosen).await,
            (Some("platform_admin".to_owned()), true)
        );
        assert_eq!(rig.platform_role(bystander).await, (None, false));
        rig.group(&caller, "everyone-else", &[bystander]).await;
        assert_eq!(
            rig.platform_role(bystander).await,
            (None, false),
            "other groups do not promote"
        );

        let epoch = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(chosen.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        let removal = patch_body(
            json!([{"op": "remove", "path": format!("members[value eq \"{chosen}\"]")}]),
        );
        rig.scim
            .patch_group(&caller, &admins.to_string(), &removal)
            .await
            .unwrap();
        assert_eq!(
            rig.platform_role(chosen).await,
            (None, false),
            "leaving the group takes the role back"
        );
        let after = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(chosen.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(after, epoch + 1, "sessions end with the role");
    })
    .await;
}

#[tokio::test]
async fn error_bodies_name_no_internals() {
    bounded(async {
        let leaked = ScimHttpError::from(ScimRepoError::Persistence(
            "password=hunter2 host=db.internal".to_owned(),
        ));
        assert_eq!(leaked.status, 500);
        assert!(!leaked.body().to_string().contains("hunter2"));
        assert!(!leaked.body().to_string().contains("db.internal"));

        let rig = Rig::new("scim_error_bodies").await;
        rig.grant(&FEATURES, json!({})).await;
        let caller = rig.caller(rig.org_provider().await).await;
        let secretish = "S3CRET-marker";
        let bad = rig
            .scim
            .create_user(&caller, &user_body(secretish, None))
            .await;
        let bad = failure(bad);
        assert_eq!(bad.status, 400);
        assert!(
            !bad.body().to_string().contains(secretish),
            "request content is not echoed"
        );
        let missing = failure(rig.scim.get_user(&caller, secretish).await);
        assert_eq!(missing.status, 404);
        assert!(!missing.body().to_string().contains(secretish));
        let filtered = rig
            .scim
            .list_users(
                &caller,
                ListQuery {
                    filter: Some(&format!("emails co \"{secretish}\"")),
                    ..ListQuery::default()
                },
            )
            .await;
        let filtered = failure(filtered);
        assert_eq!(
            (filtered.status, filtered.scim_type),
            (400, Some("invalidFilter"))
        );
        assert!(!filtered.body().to_string().contains(secretish));
        let paths = failure(
            rig.scim
                .patch_user(
                    &caller,
                    &Ulid::new().to_string(),
                    &patch_body(json!([{"op": "add", "path": secretish}])),
                )
                .await,
        );
        assert!(!paths.body().to_string().contains(secretish));
        let paged = body_of(
            rig.scim
                .list_users(
                    &caller,
                    ListQuery {
                        start_index: Some(-4),
                        count: Some(100_000),
                        ..ListQuery::default()
                    },
                )
                .await,
        );
        assert_eq!(paged["startIndex"], 1, "a bad startIndex is clamped");
    })
    .await;
}

struct AppTransport<'a> {
    rig: &'a Rig,
    caller: &'a ScimCaller,
}

fn list_params(query: &str) -> ListParams {
    let mut params = ListParams::default();
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        match key.as_ref() {
            "filter" => params.filter = Some(value.into_owned()),
            "startIndex" => params.start_index = value.parse().ok(),
            "count" => params.count = value.parse().ok(),
            other => panic!("unsupported recorded query parameter {other}"),
        }
    }
    params
}

impl ScimTransport for AppTransport<'_> {
    async fn send(&self, method: &str, path: &str, body: Option<&Value>) -> scim_replay::Reply {
        let (target, query) = path.split_once('?').unwrap_or((path, ""));
        let mut segments = target.trim_start_matches('/').splitn(2, '/');
        let resource = match segments.next() {
            Some("Users") => ScimResource::Users,
            Some("Groups") => ScimResource::Groups,
            other => panic!("unsupported recorded path {other:?}"),
        };
        let id = segments.next().map(str::to_owned);
        let body = body.cloned().unwrap_or(Value::Null);
        let op = match (method, id) {
            ("POST", None) => ScimOp::Create(body),
            ("GET", None) => ScimOp::List(list_params(query)),
            ("GET", Some(id)) => ScimOp::Get(id),
            ("PUT", Some(id)) => ScimOp::Replace(id, body),
            ("PATCH", Some(id)) => ScimOp::Patch(id, body),
            ("DELETE", Some(id)) => ScimOp::Delete(id),
            (method, id) => panic!("unsupported recorded request {method} {id:?}"),
        };
        match self.rig.scim.handle(self.caller, resource, op).await {
            Ok(reply) => scim_replay::Reply {
                status: reply.status,
                body: reply.body,
            },
            Err(error) => scim_replay::Reply {
                status: error.status,
                body: Some(error.body()),
            },
        }
    }
}

/// Replays the sample and, when checked in, the recording of `vendor` against an organization
/// provider whose verified domain is the one recordings are redacted to.
async fn replay(vendor: &str, domain: &str, test: &str) {
    let batches = batches(vendor);
    assert!(!batches.is_empty(), "{vendor} has no batch to replay");
    for (n, batch) in batches.iter().enumerate() {
        let rig = Rig::new(&format!("{test}_{n}")).await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider_of(rig.org(), domain).await;
        let caller = rig.caller(provider).await;
        let transport = AppTransport {
            rig: &rig,
            caller: &caller,
        };
        let replayed = scim_replay::replay(&transport, batch).await;
        assert_eq!(replayed, batch.exchanges.len());
    }
}

#[tokio::test]
async fn recorded_okta_requests_replay() {
    bounded(replay("okta", "example.com", "rec_okta")).await;
}

#[tokio::test]
async fn recorded_entra_requests_replay() {
    bounded(replay("entra", "testuser.com", "rec_entra")).await;
}

#[tokio::test]
async fn merge_drops_provider_grants_and_scopes_scim_links() {
    bounded(async {
        let rig = Rig::new("scim_merge_scope").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig
            .provider_with(
                Some(rig.org()),
                json!({}),
                Role::OrgAdmin,
                ProviderMode::Active,
            )
            .await;
        rig.verify_domain("example.test", rig.org()).await;
        rig.map_scim_group(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        let caller = rig.caller(provider).await;
        let mut ids = Vec::new();
        for (name, external) in [("s1", "e-s1"), ("s2", "e-s2"), ("t1", "e-t1")] {
            let reply = rig
                .scim
                .create_user(
                    &caller,
                    &user_body(&format!("{name}@example.test"), Some(external)),
                )
                .await;
            ids.push(user_id_of(&reply));
        }
        let (s1, s2, t1) = (ids[0], ids[1], ids[2]);
        let manual = rig.fx.h.user("manual2@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET home_org_id = $2 WHERE id = $1",
            to_uuid(manual.ulid()),
            to_uuid(rig.org().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let admins = rig.group(&caller, "admins", &[s1, s2]).await;
        assert!(!rig.memberships(s1).await.is_empty() && !rig.memberships(s2).await.is_empty());

        rig.merge(s1, t1).await;
        rig.merge(s2, manual).await;

        assert_eq!(
            rig.memberships(t1).await,
            vec![],
            "a managed target keeps no IdP-granted role"
        );
        assert_eq!(
            rig.memberships(manual).await,
            vec![],
            "a foreign target keeps no IdP-granted role"
        );
        assert_eq!(
            rig.ids_by_external(&caller, "e-s1").await,
            vec![t1.to_string()]
        );
        assert_eq!(
            rig.ids_by_external(&caller, "e-s2").await,
            Vec::<String>::new()
        );
        let links = sqlx::query_scalar!(
            r#"SELECT (SELECT count(*) FROM scim_external_ids WHERE resource_id = $1)
                    + (SELECT count(*) FROM scim_group_members WHERE user_id = $1) AS "n!""#,
            to_uuid(manual.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            links, 0,
            "no SCIM link follows a merge into a user the provider does not manage"
        );
        let group = body_of(rig.scim.get_group(&caller, &admins.to_string()).await);
        assert_eq!(group["members"][0]["value"], json!(t1.to_string()));
        assert_eq!(group["members"].as_array().unwrap().len(), 1);
    })
    .await;
}

#[tokio::test]
async fn reactivation_keeps_other_key_blocks() {
    bounded(async {
        let rig = Rig::new("scim_key_blocks").await;
        rig.grant(&FEATURES, json!({})).await;
        let caller = rig.caller(rig.org_provider().await).await;
        let user = rig.user(&caller, "k@example.test").await;
        let (held, plain) = (
            rig.insert_key(user, rig.fx.team).await,
            rig.insert_key(user, rig.fx.team).await,
        );
        sqlx::query!(
            "UPDATE api_keys SET state = 'blocked', block_reasons = '{admin}' WHERE id = $1",
            to_uuid(held.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();

        rig.scim
            .delete_user(&caller, &user.to_string())
            .await
            .unwrap();
        assert_eq!(
            rig.key_state(plain).await,
            ("blocked".to_owned(), vec!["owner_disabled".to_owned()])
        );
        rig.scim
            .patch_user(&caller, &user.to_string(), &set_active(true))
            .await
            .unwrap();

        assert_eq!(rig.key_state(plain).await, ("active".to_owned(), vec![]));
        assert_eq!(
            rig.key_state(held).await,
            ("blocked".to_owned(), vec!["admin".to_owned()]),
            "a key an administrator blocked stays blocked"
        );
    })
    .await;
}

#[tokio::test]
async fn concurrent_reactivations_take_exactly_one_seat() {
    bounded(async {
        let rig = Rig::new("scim_reactivation_seat").await;
        let provider = rig.org_provider().await;
        let mut parked = Vec::new();
        for i in 0..5 {
            let id = UserId::new(Ulid::new());
            sqlx::query!(
                "INSERT INTO users (id, email, status, home_org_id, managed_by_provider_id)
                 VALUES ($1, $2, 'scim_deactivated', $3, $4)",
                to_uuid(id.ulid()),
                format!("parked{i}@example.test"),
                to_uuid(rig.org().ulid()),
                to_uuid(provider.ulid())
            )
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
            parked.push(id);
        }
        let seats = rig.usage("users").await;
        rig.grant(&FEATURES, json!({"max_users": seats + 1})).await;
        let caller = rig.caller(provider).await;

        let results = join_all(parked.iter().map(|user| {
            let (rig, caller) = (&rig, &caller);
            async move {
                rig.scim
                    .patch_user(caller, &user.to_string(), &set_active(true))
                    .await
            }
        }))
        .await;

        let ok = results.iter().filter(|r| r.is_ok()).count();
        let refused: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
        assert_eq!((ok, refused.len()), (1, 4));
        assert!(
            refused
                .iter()
                .all(|e| e.status == 403 && e.detail == "license_limit_exceeded")
        );
        assert_eq!(rig.usage("users").await, seats + 1);
    })
    .await;
}

#[tokio::test]
async fn put_without_active_keeps_the_current_state() {
    bounded(async {
        let rig = Rig::new("scim_put_active").await;
        rig.grant(&FEATURES, json!({})).await;
        let caller = rig.caller(rig.org_provider().await).await;
        let without_active = |name: &str| json!({"schemas": [USER_SCHEMA], "userName": name});
        let (active, parked, disabled) = (
            rig.user(&caller, "a@example.test").await,
            rig.user(&caller, "p@example.test").await,
            rig.user(&caller, "d@example.test").await,
        );
        rig.scim
            .delete_user(&caller, &parked.to_string())
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(disabled.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let seats = rig.usage("users").await;

        for (user, name, expected) in [
            (active, "a@example.test", "active"),
            (parked, "p@example.test", "scim_deactivated"),
            (disabled, "d@example.test", "disabled"),
        ] {
            let reply = rig
                .scim
                .replace_user(&caller, &user.to_string(), &without_active(name))
                .await;
            assert_eq!(reply.unwrap().status, 200, "{name}");
            assert_eq!(rig.status(user).await, expected, "{name}");
        }
        assert_eq!(rig.usage("users").await, seats, "no seat moved");
        let explicit = rig
            .scim
            .replace_user(
                &caller,
                &disabled.to_string(),
                &user_body("d@example.test", None),
            )
            .await;
        assert_eq!(
            failure(explicit).status,
            409,
            "an explicit active = true is still refused"
        );
    })
    .await;
}

#[tokio::test]
async fn shadow_group_delete_noop_replace_and_group_filter_rules() {
    bounded(async {
        let rig = Rig::new("scim_shadow_group_delete").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;
        let secret = rig.token(provider).await;
        let active = rig.scim.authenticate(&secret, &ctx()).await.unwrap();
        let user = rig.user(&active, "member@example.test").await;
        let group = rig.group(&active, "eng", &[user]).await;

        let before = body_of(rig.scim.get_user(&active, &user.to_string()).await);
        let same_name = patch_body(
            json!([{"op": "replace", "path": "displayName", "value": "Name of member@example.test"}]),
        );
        let noop = body_of(rig.scim.patch_user(&active, &user.to_string(), &same_name).await);
        assert_eq!(noop, before, "a patch that changes nothing writes nothing");
        let by_user_name = ListQuery {
            filter: Some("userName eq \"member@example.test\""),
            ..ListQuery::default()
        };
        assert_eq!(
            failure(rig.scim.list_groups(&active, by_user_name).await).status,
            400,
            "groups cannot be filtered by userName"
        );

        for external in ["ext-1", "ext-2"] {
            let body = user_body("member@example.test", Some(external));
            let reply = rig.scim.replace_user(&active, &user.to_string(), &body).await;
            assert_eq!(reply.unwrap().status, 200);
        }
        let stored = sqlx::query_scalar!(
            "SELECT external_id FROM scim_external_ids
              WHERE provider_id = $1 AND resource_type = 'User' AND resource_id = $2",
            to_uuid(provider.ulid()),
            to_uuid(user.ulid())
        )
        .fetch_all(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(stored, vec!["ext-2".to_owned()], "a changed external id replaces the old one");

        let renamed = rig
            .scim
            .replace_group(&active, &group.to_string(), &group_body("engineering", &[user]))
            .await;
        assert_eq!(renamed.unwrap().status, 200);
        let team = rig.team_of_group(group).await;
        let team_name = sqlx::query_scalar!(
            "SELECT name FROM teams WHERE id = $1",
            to_uuid(team.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(team_name, "engineering", "the managed team follows the group name");

        rig.set_mode(provider, ProviderMode::Shadow).await;
        let shadow = rig.scim.authenticate(&secret, &ctx()).await.unwrap();
        let (groups, audits) = (
            rig.rows("scim_groups").await,
            rig.audits("scim.shadow_diff").await,
        );
        let reply = rig
            .scim
            .delete_group(&shadow, &group.to_string())
            .await
            .unwrap();
        assert_eq!((reply.status, reply.body), (204, None));
        assert_eq!(rig.rows("scim_groups").await, groups, "the group stays");
        assert_eq!(rig.audits("scim.shadow_diff").await, audits + 1);
    })
    .await;
}

#[tokio::test]
async fn a_token_request_with_an_unusable_idempotency_key_issues_nothing() {
    bounded(async {
        let rig = Rig::new("scim_token_bad_idem").await;
        rig.grant(&FEATURES, json!({})).await;
        let provider = rig.org_provider().await;

        for key in [String::new(), "k".repeat(256)] {
            let refused = rig
                .scim
                .create_token(
                    &rig.fx.h.root,
                    provider,
                    TokenRequest {
                        idempotency_key: Some(key.clone()),
                        ..TokenRequest::default()
                    },
                )
                .await;
            assert!(
                matches!(refused, Err(ScimAdminError::Invalid(_))),
                "{}-byte key",
                key.len()
            );
        }
        assert!(
            rig.scim
                .list_tokens(&rig.fx.h.root, provider)
                .await
                .unwrap()
                .is_empty()
        );
    })
    .await;
}
