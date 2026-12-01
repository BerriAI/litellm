//! Identity configuration repository (plan Task 16; design §8.21.2, §8.21.3, §8.21.6, §8.21.14).

use std::time::Duration;

use futures_util::future::join_all;
use litellm_domain::authz::Role;
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::login::{IdentityChannel, LoginPlan, OrgAuthPolicy};
use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleDiff, RoleSync};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{
    ApiKeyId, EventId, IdentityProviderId, InvitationId, JwtKeyMappingId, MembershipId, OrgId,
    RoleMappingId, TeamId, UserId, UserIdentityId,
};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::read_all;
use litellm_ports::config::RevisionVector;
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::identity::{
    AppliedPlan, IdentityRepo, IdentityRepoError, JwtKeyMappingPatch, JwtKeyMappingRow, LoginIds,
    LoginRepo, LoginRepoError, MappingRow, NewProvider, ProviderDraft, ProviderMode, ProviderPatch,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgIdentityRepo,
    a: FixtureIds,
    b: FixtureIds,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-identity-repo".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgIdentityRepo::new(&pools);
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        repo,
        a,
        b,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn revisions(&self) -> RevisionVector {
        let mut conn = self.pool.acquire().await.unwrap();
        read_all(&mut conn).await.unwrap()
    }

    async fn audit_rows(&self, action: &str) -> Vec<(Option<OrgId>, String, Value)> {
        sqlx::query!(
            "SELECT org_id, target_id, details FROM audit_log WHERE action = $1 ORDER BY id",
            action
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| {
            (
                r.org_id.map(|o| OrgId::new(Ulid::from(o))),
                r.target_id,
                r.details,
            )
        })
        .collect()
    }

    async fn outbox_events(&self, audit: &AuditEntry) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE event_id = $1 AND kind = 'admin_audit'"#,
            to_uuid(audit.id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn org_policy_row(&self, org: OrgId) -> Value {
        sqlx::query_scalar!(
            "SELECT auth_policy FROM organizations WHERE id = $1",
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

fn org(ids: &FixtureIds) -> OrgId {
    OrgId::new(ids.org)
}

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: "01JGZ00000000000000000ADMN".to_owned(),
    }
}

fn oidc_draft(owner: Option<OrgId>, name: &str) -> ProviderDraft {
    ProviderDraft {
        owner_org: owner,
        name: name.to_owned(),
        kind: ProviderKind::Oidc,
        enabled: true,
        mode: ProviderMode::Active,
        config: json!({"issuer": "https://idp.example.test"}),
        credential_id: None,
        aux_credential_id: None,
        max_role: if owner.is_some() {
            Role::Member
        } else {
            Role::OrgAdmin
        },
        role_sync: RoleSync::Sync,
        jit_enabled: false,
    }
}

fn jwt_draft(owner: Option<OrgId>, name: &str, audience: &str) -> ProviderDraft {
    ProviderDraft {
        kind: ProviderKind::Jwt,
        config: json!({"issuer": "https://jwt.example.test", "audience": audience}),
        ..oidc_draft(owner, name)
    }
}

fn new_provider(draft: ProviderDraft) -> NewProvider {
    NewProvider {
        id: IdentityProviderId::new(Ulid::new()),
        draft,
        created_by_user: None,
        created_by_role: Some(Role::PlatformAdmin),
    }
}

async fn create(h: &Harness, draft: ProviderDraft) -> IdentityProviderId {
    h.repo
        .create_provider(&audit(), &new_provider(draft), None)
        .await
        .unwrap()
}

fn group_mapping(provider: IdentityProviderId, target: MappingTarget) -> MappingRow {
    MappingRow {
        id: RoleMappingId::new(Ulid::new()),
        provider_id: provider,
        match_: MappingMatch::Group("eng".to_owned()),
        target,
        confirm_platform_role: matches!(target, MappingTarget::Platform(_)),
        created_by_user: None,
    }
}

fn key_mapping(provider: IdentityProviderId, key: Ulid, value: &str) -> JwtKeyMappingRow {
    JwtKeyMappingRow {
        id: JwtKeyMappingId::new(Ulid::new()),
        provider_id: provider,
        claim_name: "team".to_owned(),
        claim_value: value.to_owned(),
        key_id: ApiKeyId::new(key),
        created_by: "tester".to_owned(),
        version: 1,
    }
}

#[tokio::test]
async fn provider_write_bumps_scope_revision_and_audits() {
    bounded(async {
        let h = harness("identity_repo_revision").await;
        let (org_a, org_b) = (org(&h.a), org(&h.b));
        let start = h.revisions().await;

        let entry = audit();
        let org_provider = h
            .repo
            .create_provider(
                &entry,
                &new_provider(oidc_draft(Some(org_a), "org-sso")),
                None,
            )
            .await
            .unwrap();
        let after_org = h.revisions().await;
        assert_eq!(after_org.orgs[&org_a], start.orgs[&org_a] + 1);
        assert_eq!(after_org.orgs[&org_b], start.orgs[&org_b]);
        assert_eq!(after_org.global, start.global);
        assert_eq!(h.outbox_events(&entry).await, 1);
        let rows = h.audit_rows("identity_provider.create").await;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, Some(org_a));
        assert_eq!(rows[0].1, org_provider.to_string());

        create(&h, oidc_draft(None, "platform-sso")).await;
        let after_platform = h.revisions().await;
        assert_eq!(after_platform.global, after_org.global + 1);
        assert_eq!(after_platform.orgs, after_org.orgs);

        let mapping = group_mapping(org_provider, MappingTarget::Org(org_a, Role::Viewer));
        h.repo
            .create_mapping(&audit(), &mapping, None)
            .await
            .unwrap();
        let after_mapping = h.revisions().await;
        assert_eq!(after_mapping.orgs[&org_a], after_platform.orgs[&org_a] + 1);
        assert_eq!(after_mapping.global, after_platform.global);

        let patch = ProviderPatch {
            enabled: Some(false),
            ..ProviderPatch::default()
        };
        let version = h
            .repo
            .update_provider(&audit(), org_provider, 1, &patch)
            .await
            .unwrap();
        assert_eq!(version, 2);
        assert_eq!(
            h.repo
                .update_provider(&audit(), org_provider, 1, &patch)
                .await,
            Err(IdentityRepoError::VersionConflict)
        );
        let after_update = h.revisions().await;
        assert_eq!(after_update.orgs[&org_a], after_mapping.orgs[&org_a] + 1);
        let updates = h.audit_rows("identity_provider.update").await;
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].2, json!({"changed": ["enabled"]}));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn jwt_key_mapping_scope_is_enforced() {
    bounded(async {
        let h = harness("identity_repo_jwt_scope").await;
        let org_a = org(&h.a);
        let org_provider = create(&h, jwt_draft(Some(org_a), "org-jwt", "api-a")).await;
        let platform_provider = create(&h, jwt_draft(None, "platform-jwt", "api-p")).await;

        let foreign = h
            .repo
            .create_jwt_key_mapping(&audit(), &key_mapping(org_provider, h.b.key, "x"), None)
            .await;
        assert!(
            matches!(foreign, Err(IdentityRepoError::Invalid(_))),
            "{foreign:?}"
        );
        assert!(
            h.repo
                .list_jwt_key_mappings(org_provider)
                .await
                .unwrap()
                .is_empty()
        );

        let own = key_mapping(org_provider, h.a.key, "x");
        h.repo
            .create_jwt_key_mapping(&audit(), &own, None)
            .await
            .unwrap();
        let before = h.revisions().await;
        let moved = h
            .repo
            .update_jwt_key_mapping(
                &audit(),
                own.id,
                1,
                &JwtKeyMappingPatch {
                    key_id: Some(ApiKeyId::new(h.b.key)),
                    ..JwtKeyMappingPatch::default()
                },
            )
            .await;
        assert!(
            matches!(moved, Err(IdentityRepoError::Invalid(_))),
            "{moved:?}"
        );
        assert_eq!(h.revisions().await, before);

        h.repo
            .create_jwt_key_mapping(
                &audit(),
                &key_mapping(platform_provider, h.b.key, "y"),
                None,
            )
            .await
            .unwrap();
        let missing = h
            .repo
            .create_jwt_key_mapping(
                &audit(),
                &key_mapping(platform_provider, Ulid::new(), "z"),
                None,
            )
            .await;
        assert!(
            matches!(missing, Err(IdentityRepoError::Invalid(_))),
            "{missing:?}"
        );
        let not_jwt = create(&h, oidc_draft(None, "not-jwt")).await;
        let wrong_kind = h
            .repo
            .create_jwt_key_mapping(&audit(), &key_mapping(not_jwt, h.a.key, "w"), None)
            .await;
        assert!(
            matches!(wrong_kind, Err(IdentityRepoError::Invalid(_))),
            "{wrong_kind:?}"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn delete_provider_removes_tokens_and_key_mappings_but_keeps_identities() {
    bounded(async {
        let h = harness("identity_repo_delete").await;
        let provider = create(&h, jwt_draft(None, "doomed", "api")).await;
        h.repo
            .create_jwt_key_mapping(&audit(), &key_mapping(provider, h.a.key, "x"), None)
            .await
            .unwrap();
        let p = to_uuid(provider.ulid());
        sqlx::query!(
            "INSERT INTO scim_tokens (id, provider_id, token_hash, token_prefix, expires_at, created_by)
             VALUES ($1, $2, $3, 'abcd1234', now() + interval '1 day', 'tester')",
            to_uuid(Ulid::new()),
            p,
            vec![7_u8; 32]
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, 'sub-1', 'jwt', 'tester')",
            to_uuid(Ulid::new()),
            to_uuid(h.a.user),
            p
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let entry = audit();
        h.repo.delete_provider(&entry, provider).await.unwrap();

        assert_eq!(h.repo.get_provider(provider).await, Err(IdentityRepoError::NotFound));
        assert!(h.repo.list_providers(None).await.unwrap().is_empty());
        let left = sqlx::query!(
            r#"SELECT (SELECT count(*) FROM scim_tokens WHERE provider_id = $1) AS "tokens!",
                      (SELECT count(*) FROM jwt_key_mappings WHERE provider_id = $1) AS "mappings!",
                      (SELECT count(*) FROM user_identities WHERE provider_id = $1) AS "identities!""#,
            p
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!((left.tokens, left.mappings, left.identities), (0, 0, 1));
        assert_eq!(
            h.repo.delete_provider(&audit(), provider).await,
            Err(IdentityRepoError::NotFound)
        );
        let audited = h.audit_rows("identity_provider.delete").await;
        assert_eq!(audited.len(), 1);
        assert_eq!(
            audited[0].2,
            json!({"deleted_scim_tokens": 1, "deleted_jwt_key_mappings": 1})
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_with_idempotency_key_replays_the_first_provider() {
    bounded(async {
        let h = harness("identity_repo_idempotency").await;
        let key = |text: &str, digest: u8| IdempotencyKey {
            principal_id: "user:tester".to_owned(),
            key: text.to_owned(),
            request_sha256: [digest; 32],
        };
        let first = h
            .repo
            .create_provider(
                &audit(),
                &new_provider(oidc_draft(None, "once")),
                Some(&key("idem-1", 1)),
            )
            .await
            .unwrap();
        let replay = h
            .repo
            .create_provider(
                &audit(),
                &new_provider(oidc_draft(None, "once")),
                Some(&key("idem-1", 1)),
            )
            .await
            .unwrap();
        assert_eq!(replay, first);
        assert_eq!(h.repo.list_providers(None).await.unwrap().len(), 1);
        assert_eq!(
            h.repo
                .create_provider(
                    &audit(),
                    &new_provider(oidc_draft(None, "other")),
                    Some(&key("idem-1", 2))
                )
                .await,
            Err(IdentityRepoError::IdempotencyMismatch)
        );
        let duplicate = h
            .repo
            .create_provider(&audit(), &new_provider(oidc_draft(None, "once")), None)
            .await;
        assert!(
            matches!(duplicate, Err(IdentityRepoError::Duplicate(_))),
            "{duplicate:?}"
        );

        let rolled_back = h
            .repo
            .create_provider(
                &audit(),
                &new_provider(ProviderDraft {
                    owner_org: Some(OrgId::new(Ulid::new())),
                    ..oidc_draft(None, "orphan")
                }),
                Some(&key("idem-3", 3)),
            )
            .await;
        assert!(
            matches!(rolled_back, Err(IdentityRepoError::Invalid(_))),
            "{rolled_back:?}"
        );
        let retried = h
            .repo
            .create_provider(
                &audit(),
                &new_provider(oidc_draft(None, "orphan")),
                Some(&key("idem-3", 3)),
            )
            .await;
        assert!(
            retried.is_ok(),
            "a failed write leaves no idempotency record: {retried:?}"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn directory_rows_hold_enabled_providers_mappings_settings_and_org_state() {
    bounded(async {
        let h = harness("identity_repo_directory").await;
        let org_a = org(&h.a);
        let enabled = create(&h, oidc_draft(Some(org_a), "on")).await;
        let disabled = create(&h, oidc_draft(None, "off")).await;
        h.repo
            .update_provider(
                &audit(),
                disabled,
                1,
                &ProviderPatch {
                    enabled: Some(false),
                    ..ProviderPatch::default()
                },
            )
            .await
            .unwrap();
        let team = TeamId::new(h.a.team);
        let mapping = group_mapping(enabled, MappingTarget::Team(org_a, team, Role::Member));
        h.repo
            .create_mapping(&audit(), &mapping, None)
            .await
            .unwrap();
        let on_disabled = group_mapping(disabled, MappingTarget::Org(org_a, Role::Viewer));
        h.repo
            .create_mapping(&audit(), &on_disabled, None)
            .await
            .unwrap();
        let policy = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: vec![enabled],
        };
        h.repo
            .put_auth_policy(&audit(), org_a, &policy)
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE organizations SET allowed_cidrs = ARRAY['10.1.0.0/16']::cidr[] WHERE id = $1",
            to_uuid(h.a.org)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let settings = AuthSettings {
            admin_only_routes: vec!["/admin/*".to_owned()],
            ..AuthSettings::default()
        };
        h.repo
            .update_auth_settings(&audit(), 1, &settings, false)
            .await
            .unwrap();

        let rows = h.repo.load_directory().await.unwrap();

        assert_eq!(
            rows.providers.iter().map(|p| p.id).collect::<Vec<_>>(),
            vec![enabled]
        );
        assert_eq!(rows.mappings.len(), 1);
        assert_eq!(
            rows.mappings[0].target,
            MappingTarget::Team(org_a, team, Role::Member)
        );
        assert_eq!(rows.settings, settings);
        let row_a = rows.orgs.iter().find(|o| o.org == org_a).unwrap();
        assert_eq!(row_a.auth_policy, policy);
        assert_eq!(
            row_a.allowed_cidrs,
            Some(vec!["10.1.0.0/16".parse().unwrap()])
        );
        let row_b = rows.orgs.iter().find(|o| o.org == org(&h.b)).unwrap();
        assert_eq!(row_b.allowed_cidrs, None);
        assert_eq!(row_b.auth_policy, OrgAuthPolicy::default());
        assert_eq!(
            h.org_policy_row(org_a).await,
            json!({"sso_enforced": true, "allowed_providers": [enabled.to_string()]})
        );
        assert_eq!(
            h.repo
                .update_auth_settings(&audit(), 1, &settings, false)
                .await,
            Err(IdentityRepoError::VersionConflict)
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn delete_jwt_key_mapping_requires_the_authorized_key() {
    bounded(async {
        let h = harness("identity_repo_delete_mapping_key").await;
        let provider = create(&h, jwt_draft(None, "platform-jwt", "api")).await;
        let mapping = key_mapping(provider, h.a.key, "x");
        h.repo
            .create_jwt_key_mapping(&audit(), &mapping, None)
            .await
            .unwrap();
        let before = h.revisions().await;

        let wrong = h
            .repo
            .delete_jwt_key_mapping(&audit(), mapping.id, ApiKeyId::new(h.b.key))
            .await;

        assert_eq!(wrong, Err(IdentityRepoError::VersionConflict));
        assert_eq!(
            h.repo.list_jwt_key_mappings(provider).await.unwrap().len(),
            1
        );
        assert_eq!(h.revisions().await, before);
        h.repo
            .delete_jwt_key_mapping(&audit(), mapping.id, ApiKeyId::new(h.a.key))
            .await
            .unwrap();
        assert!(
            h.repo
                .list_jwt_key_mappings(provider)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            h.repo
                .delete_jwt_key_mapping(&audit(), mapping.id, ApiKeyId::new(h.a.key))
                .await,
            Err(IdentityRepoError::NotFound)
        );
        h.close().await;
    })
    .await;
}

fn invited_plan(
    provider: IdentityProviderId,
    invitation: Ulid,
    org: OrgId,
    subject: &str,
    email: &str,
) -> AppliedPlan {
    AppliedPlan {
        plan: LoginPlan::InvitedJit {
            invitation: InvitationId::new(invitation),
            org,
        },
        provider,
        subject: subject.to_owned(),
        channel: IdentityChannel::OrgIdp,
        email: Some(email.to_owned()),
        display_name: None,
        diff: RoleDiff::default(),
        limit: None,
        ids: LoginIds {
            user: UserId::new(Ulid::new()),
            identity: UserIdentityId::new(Ulid::new()),
            invitation_membership: MembershipId::new(Ulid::new()),
            memberships: Vec::new(),
            sync_audit: EventId::new(Ulid::new()),
            alert: EventId::new(Ulid::new()),
        },
    }
}

#[tokio::test]
async fn concurrent_sso_logins_consume_an_invitation_exactly_once() {
    bounded(async {
        let h = harness("identity_invitation_race").await;
        let org = org(&h.a);
        let provider = create(&h, oidc_draft(Some(org), "acme")).await;
        let invitation = Ulid::new();
        sqlx::query!(
            "INSERT INTO invitations (id, org_id, team_id, email, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, 'race@acme.test', 'member', $4, now() + interval '1 hour', 'test')",
            to_uuid(invitation),
            to_uuid(org.ulid()),
            to_uuid(h.a.team),
            Sha256::digest(invitation.to_string()).to_vec()
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let repo = PgLoginRepo::new(&h.pools);
        let plans: Vec<AppliedPlan> = (0..6)
            .map(|n| invited_plan(provider, invitation, org, &format!("sub-{n}"), "race@acme.test"))
            .collect();

        let entry = audit();
        let results = join_all(plans.iter().map(|plan| repo.apply_login(&entry, plan))).await;

        assert_eq!(
            results.iter().filter(|r| r.is_ok()).count(),
            1,
            "{results:?}"
        );
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| *e == LoginRepoError::Raced),
            "{results:?}"
        );
        let users = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users WHERE email = 'race@acme.test'"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let members = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM memberships m JOIN users u ON u.id = m.user_id
                WHERE u.email = 'race@acme.test'"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let links = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE provider_id = $1"#,
            to_uuid(provider.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!((users, members, links), (1, 1, 1));
        let again = repo
            .apply_login(
                &audit(),
                &invited_plan(provider, invitation, org, "sub-late", "race@acme.test"),
            )
            .await;
        assert_eq!(again, Err(LoginRepoError::Raced), "a consumed invitation stays consumed");
        h.close().await;
    })
    .await;
}
