//! The passthrough registry on real PostgreSQL (design §8.18.9; plan P4 Task 24): versioned
//! writes, the live path index per owner, soft deletion and the key route lists.

use litellm_domain::ids::{ApiKeyId, CredentialId, OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::acl::permits;
use litellm_domain::passthrough::route::HttpMethod;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::passthrough::PgPassthroughRepo;
use litellm_ports::passthrough::{
    EndpointAuth, EndpointDraft, PassthroughRepo, PassthroughStoreError,
};
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

use super::billing::Ledger;
use super::bounded;

fn draft(org: Option<OrgId>, path: &str) -> EndpointDraft {
    EndpointDraft {
        org,
        path: path.to_owned(),
        target: "https://example.com/base".to_owned(),
        credential: None,
        auth: EndpointAuth::Required,
        cost_per_request: Decimal::new(25, 2),
        max_cost_per_request: Some(Decimal::ONE),
        usage_parser: Some(json!({"cost": "$.cost"})),
        body_limit_bytes: Some(4096),
        allow_streaming: false,
        methods: vec![HttpMethod::Get, HttpMethod::Post],
        include_subpath: true,
        allowed_headers: vec!["x-custom".to_owned()],
    }
}

fn id() -> PassthroughEndpointId {
    PassthroughEndpointId::new(Ulid::new())
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn endpoints_round_trip_with_versioned_writes_and_owner_scoped_paths() {
    bounded(async {
        let l = Ledger::open("pt_pg_registry", 4).await;
        let repo = PgPassthroughRepo::new(&l.pools);
        let org = OrgId::new(l.tenant.org);
        let first = id();
        let row = repo
            .write(first, None, &draft(Some(org), "/pt/a"))
            .await
            .unwrap();
        assert_eq!(row.version, 1);
        let live = repo.live().await.unwrap();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].draft, draft(Some(org), "/pt/a"));

        let taken = repo
            .write(id(), None, &draft(Some(org), "/pt/a"))
            .await
            .unwrap_err();
        assert_eq!(taken, PassthroughStoreError::PathTaken);
        repo.write(id(), None, &draft(None, "/pt/a")).await.unwrap();

        let mut changed = draft(Some(org), "/pt/a");
        changed.methods = Vec::new();
        changed.max_cost_per_request = None;
        let v2 = repo.write(first, Some(1), &changed).await.unwrap();
        assert_eq!(v2.version, 2);
        let stale = repo.write(first, Some(1), &changed).await.unwrap_err();
        assert_eq!(stale, PassthroughStoreError::Conflict);
        let foreign_org = repo
            .write(first, Some(2), &draft(None, "/pt/a"))
            .await
            .unwrap_err();
        assert_eq!(
            foreign_org,
            PassthroughStoreError::NotFound,
            "an endpoint never moves to another owner"
        );
        let stored = repo.live().await.unwrap();
        let mine = stored.iter().find(|r| r.id == first).unwrap();
        assert_eq!(
            mine.draft.methods.len(),
            5,
            "no methods means the default set"
        );

        assert_eq!(
            repo.delete(first, Some(org), 1).await.unwrap_err(),
            PassthroughStoreError::Conflict
        );
        repo.delete(first, Some(org), 2).await.unwrap();
        assert_eq!(
            repo.delete(first, Some(org), 3).await.unwrap_err(),
            PassthroughStoreError::NotFound
        );
        repo.write(id(), None, &draft(Some(org), "/pt/a"))
            .await
            .unwrap();
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn credential_owner_and_key_route_lists_are_read_from_their_rows() {
    bounded(async {
        let l = Ledger::open("pt_pg_acl", 4).await;
        let repo = PgPassthroughRepo::new(&l.pools);
        let org = OrgId::new(l.tenant.org);
        let global = CredentialId::new(Ulid::new());
        let owned = CredentialId::new(Ulid::new());
        for (cred, owner) in [(global, None), (owned, Some(l.tenant.org))] {
            sqlx::query!(
                "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
                 VALUES ($1, $2, $3, 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek')",
                to_uuid(cred.ulid()),
                owner.map(to_uuid),
                format!("c-{}", cred.ulid())
            )
            .execute(&l.pool)
            .await
            .unwrap();
        }
        assert_eq!(repo.credential_owner(global).await.unwrap(), Some(None));
        assert_eq!(repo.credential_owner(owned).await.unwrap(), Some(Some(org)));
        assert_eq!(repo.credential_owner(CredentialId::new(Ulid::new())).await.unwrap(), None);

        let key = ApiKeyId::new(l.tenant.key);
        let open = repo.key_acl(key).await.unwrap().unwrap();
        assert!(permits(&open, "/any"), "a key without lists may use every route");
        sqlx::query!(
            "UPDATE api_keys SET allowed_passthrough_routes = ARRAY['/a','/b/*'],
                                 denied_passthrough_routes = ARRAY['/b/secret'] WHERE id = $1",
            to_uuid(key.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let acl = repo.key_acl(key).await.unwrap().unwrap();
        assert!(permits(&acl, "/a") && permits(&acl, "/b/open"));
        assert!(!permits(&acl, "/b/secret") && !permits(&acl, "/c"));
        assert_eq!(repo.key_acl(ApiKeyId::new(Ulid::new())).await.unwrap(), None);
        l.close().await;
    })
    .await;
}
