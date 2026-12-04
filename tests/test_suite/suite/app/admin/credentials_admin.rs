//! Credential use cases (plan P10 Task 16; design §8.11.4, §8.13) over real PostgreSQL: metadata
//! only, scoped to the owner, audited, and refused while a deployment uses the credential.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::credentials::{CredentialDraft, CredentialsAdmin};
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::LicenseHandle;
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::credential::CredentialKind;
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::secrets::{
    ActivateOutcome, FinishOutcome, KekId, KekState, KekStore, KekStoreError,
};
use litellm_util::secret::SecretValue;

use super::model_rig::{ACTIVE_KEK, Rig, deployment_draft, key_ring_of};

const CANARY: &str = "sk-test-canary-0123456789";

fn payload() -> SecretValue {
    SecretValue::new(format!(r#"{{"api_key":"{CANARY}"}}"#))
}

#[tokio::test]
async fn credential_payload_is_never_returned() {
    let rig = Rig::new("credentials_payload", false).await;
    let created = rig
        .credentials
        .create(
            &rig.admin_a,
            CredentialDraft {
                owner_org: Some(rig.org_a),
                name: "openai-key".to_owned(),
                kind: CredentialKind::ApiKey,
                payload: payload(),
                allowed_provider: Some("aiohttp_openai".to_owned()),
                allowed_origins: vec!["https://api.example.com".to_owned()],
            },
        )
        .await
        .unwrap();
    assert_eq!(created.allowed_provider.as_deref(), Some("openai"));
    let read = rig.credentials.get(&rig.admin_a, created.id).await.unwrap();
    let listed = rig.credentials.list(&rig.admin_a, None, 10).await.unwrap();
    assert_eq!(listed, std::slice::from_ref(&read));
    // Replacing the payload and renaming return a version and nothing else.
    let replaced = rig
        .credentials
        .update_payload(
            &rig.admin_a,
            created.id,
            created.version,
            SecretValue::new(r#"{"api_key":"sk-test-second-0123456789"}"#),
        )
        .await
        .unwrap();
    assert_eq!(replaced, created.version + 1);
    let renamed = rig
        .credentials
        .rename(&rig.admin_a, created.id, replaced, "openai-key-2")
        .await
        .unwrap();
    assert_eq!(renamed, replaced + 1);
    // Nothing a caller or an auditor can read carries the payload.
    let everything = format!(
        "{created:?} {read:?} {listed:?} {:?}",
        rig.credentials.get(&rig.admin_a, created.id).await.unwrap()
    );
    assert!(!everything.contains(CANARY) && !everything.contains("sk-test-second"));
    let audit = sqlx::query_scalar!(
        r#"SELECT concat_ws(' ', action, target_kind, target_id, details::text) AS "row!" FROM audit_log"#
    )
    .fetch_all(&rig.pool)
    .await
    .unwrap()
    .join("\n");
    assert!(!audit.contains(CANARY) && !audit.contains("sk-test-second"));
    let stored = sqlx::query_scalar!("SELECT ciphertext FROM credentials")
        .fetch_one(&rig.pool)
        .await
        .unwrap();
    assert!(
        !stored
            .windows(CANARY.len())
            .any(|window| window == CANARY.as_bytes()),
        "the payload is stored sealed"
    );
    // Writes are audited, in the transaction of the write.
    let actions = rig.audit_actions().await;
    for expected in [
        "credential.create",
        "credential.update_payload",
        "credential.rename",
    ] {
        assert!(
            actions.iter().any(|a| a == expected),
            "no {expected} in {actions:?}"
        );
    }
    // A payload that does not fit its kind is refused and written nowhere.
    let refused = rig
        .credentials
        .create(
            &rig.admin_a,
            CredentialDraft {
                owner_org: Some(rig.org_a),
                name: "bad".to_owned(),
                kind: CredentialKind::ApiKey,
                payload: SecretValue::new(r#"{"unknown":"sk-test-canary-bad"}"#),
                allowed_provider: None,
                allowed_origins: Vec::new(),
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(&refused, AdminFailure::Validation { fields } if fields[0].path == "payload"));
    assert!(!format!("{refused:?}").contains("sk-test-canary-bad"));
}

#[tokio::test]
async fn org_admin_cannot_read_or_use_global_credentials() {
    let rig = Rig::new("credentials_global", false).await;
    let global = rig
        .api_key_credential(&rig.root, None, "platform-key", None, &[])
        .await;
    let private = rig
        .api_key_credential(&rig.admin_a, Some(rig.org_a), "org-key", None, &[])
        .await;
    assert_eq!(
        rig.credentials.get(&rig.admin_a, global).await.unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        rig.credentials
            .usage(&rig.admin_a, global)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    let visible: Vec<_> = rig
        .credentials
        .list(&rig.admin_a, None, 10)
        .await
        .unwrap()
        .into_iter()
        .map(|c| c.id)
        .collect();
    assert_eq!(visible, [private]);
    let all = rig.credentials.list(&rig.root, None, 10).await.unwrap();
    assert_eq!(all.len(), 2);
    // Writes to the platform's credentials and to another organization's are refused.
    assert_eq!(
        rig.credentials
            .update_payload(&rig.admin_a, global, 1, payload())
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.credentials
            .rename(&rig.admin_a, global, 1, "taken")
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.credentials
            .delete(&rig.admin_a, global)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.credentials
            .delete(&rig.admin_b, private)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        rig.credentials
            .get(&rig.admin_b, private)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    for (by, owner) in [
        (&rig.admin_a, None),
        (&rig.admin_a, Some(rig.org_b)),
        (&rig.member, Some(rig.org_a)),
    ] {
        let refused = rig
            .credentials
            .create(
                by,
                CredentialDraft {
                    owner_org: owner,
                    name: "refused".to_owned(),
                    kind: CredentialKind::ApiKey,
                    payload: payload(),
                    allowed_provider: None,
                    allowed_origins: Vec::new(),
                },
            )
            .await
            .unwrap_err();
        assert_eq!(refused, AdminFailure::Forbidden);
    }
    // The kinds that belong to the identity resources are not created here.
    for kind in [
        CredentialKind::SamlSpKeypair,
        CredentialKind::IdentitySecret,
    ] {
        let refused = rig
            .credentials
            .create(
                &rig.root,
                CredentialDraft {
                    owner_org: None,
                    name: "identity".to_owned(),
                    kind,
                    payload: payload(),
                    allowed_provider: None,
                    allowed_origins: Vec::new(),
                },
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&refused, AdminFailure::Validation { fields } if fields[0].path == "kind")
        );
    }
}

/// A store that reports a key encryption key that is no longer the active one: the state a writer
/// holds when a rotation activates between its read and its write.
struct LaggingKekStore {
    inner: PgKekStore,
    reported: KekId,
}

impl KekStore for LaggingKekStore {
    async fn initialize(&self, first: &KekId) -> Result<KekState, KekStoreError> {
        self.inner.initialize(first).await
    }

    async fn state(&self) -> Result<KekState, KekStoreError> {
        let mut state = self.inner.state().await?;
        state.active = self.reported.clone();
        Ok(state)
    }

    async fn request_rotation(&self, target: &KekId) -> Result<KekState, KekStoreError> {
        self.inner.request_rotation(target).await
    }

    async fn activate(
        &self,
        lease: &LeaderLease,
        target: &KekId,
        ttl: Duration,
    ) -> Result<ActivateOutcome, KekStoreError> {
        self.inner.activate(lease, target, ttl).await
    }

    async fn finish(&self, lease: &LeaderLease) -> Result<FinishOutcome, KekStoreError> {
        self.inner.finish(lease).await
    }
}

#[tokio::test]
async fn stale_kek_is_503_kek_rotating() {
    let rig = Rig::new("credentials_stale_kek", false).await;
    let (license, _writer) = LicenseHandle::new();
    let ring = key_ring_of(ACTIVE_KEK)
        .merge(key_ring_of("kek-next"))
        .unwrap();
    let lagging = CredentialsAdmin::new(
        PgModelAdminRepo::new(&rig.pools),
        Arc::new(CredentialService::new(
            PgCredentialRepo::new(&rig.pools),
            ring,
            Arc::new(PlaintextCache::new(Duration::from_secs(60), 100)),
        )),
        LaggingKekStore {
            inner: PgKekStore::new(&rig.pools),
            reported: KekId(ACTIVE_KEK.to_owned()),
        },
        Tenancy::new(PgTenancyRepo::new(&rig.pools), UlidGen, license),
        UlidGen,
        Arc::new(super::model_rig::Directory),
    );
    // The rotation activated: the database now names another active key.
    sqlx::query!("UPDATE kek_state SET active_kek_id = 'kek-next'")
        .execute(&rig.pool)
        .await
        .unwrap();
    let refused = lagging
        .create(
            &rig.admin_a,
            CredentialDraft {
                owner_org: Some(rig.org_a),
                name: "late".to_owned(),
                kind: CredentialKind::ApiKey,
                payload: payload(),
                allowed_provider: None,
                allowed_origins: Vec::new(),
            },
        )
        .await
        .unwrap_err();
    assert_eq!(refused, AdminFailure::KekRotating);
    assert!(
        rig.credentials
            .list(&rig.root, None, 10)
            .await
            .unwrap()
            .is_empty(),
        "nothing was written"
    );
    // A writer that reads the state afresh seals under the new key once its ring holds it; the
    // rig's ring does not, which is a failure of its own, not a rotation.
    let unknown = rig
        .credentials
        .create(
            &rig.admin_a,
            CredentialDraft {
                owner_org: Some(rig.org_a),
                name: "unknown-key".to_owned(),
                kind: CredentialKind::ApiKey,
                payload: payload(),
                allowed_provider: None,
                allowed_origins: Vec::new(),
            },
        )
        .await
        .unwrap_err();
    assert_eq!(unknown, AdminFailure::Persistence);
}

#[tokio::test]
async fn usage_lists_referencing_deployments_in_scope_only() {
    let rig = Rig::new("credentials_usage", false).await;
    let credential = rig
        .api_key_credential(&rig.admin_a, Some(rig.org_a), "org-key", None, &[])
        .await;
    let group_a = rig.group(&rig.admin_a, Some(rig.org_a), "group-a").await;
    let mut draft = deployment_draft(group_a.id, "https://api.example.com");
    draft.credential = Some(credential);
    let deployment = rig
        .models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    // A row of another organization that references the credential: not written by the use
    // cases (they refuse it), planted to show the scope of the listing.
    let group_b = rig.group(&rig.admin_b, Some(rig.org_b), "group-b").await;
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, credential_id, upstream_model)
         VALUES ($1, $2, $3, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.example.com/\"}', $4, 'gpt-test')",
        to_uuid(ulid::Ulid::new()),
        to_uuid(group_b.id.ulid()),
        to_uuid(rig.org_b.ulid()),
        to_uuid(credential.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let own = rig
        .credentials
        .usage(&rig.admin_a, credential)
        .await
        .unwrap();
    assert_eq!(own.len(), 1);
    assert_eq!(own[0].deployment, deployment.id);
    assert_eq!(
        rig.credentials
            .usage(&rig.root, credential)
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        rig.credentials
            .usage(&rig.admin_b, credential)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
}

#[tokio::test]
async fn delete_in_use_is_cascade_conflict() {
    let rig = Rig::new("credentials_delete", false).await;
    let credential = rig
        .api_key_credential(&rig.admin_a, Some(rig.org_a), "org-key", None, &[])
        .await;
    let group = rig.group(&rig.admin_a, Some(rig.org_a), "group").await;
    let mut draft = deployment_draft(group.id, "https://api.example.com");
    draft.credential = Some(credential);
    let deployment = rig
        .models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    assert!(matches!(
        rig.credentials
            .delete(&rig.admin_a, credential)
            .await
            .unwrap_err(),
        AdminFailure::CascadeConflict { count: 1, .. }
    ));
    // Once no live deployment uses it the credential goes, and it is audited.
    rig.models
        .delete_deployment(&rig.admin_a, deployment.id, None)
        .await
        .unwrap();
    rig.credentials
        .delete(&rig.admin_a, credential)
        .await
        .unwrap();
    assert_eq!(
        rig.credentials
            .get(&rig.admin_a, credential)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert!(
        rig.audit_actions()
            .await
            .iter()
            .any(|a| a == "credential.delete")
    );
}

#[tokio::test]
async fn deleting_a_group_releases_the_credentials_of_its_deployments() {
    let rig = Rig::new("credentials_group_delete", false).await;
    let credential = rig
        .api_key_credential(&rig.admin_a, Some(rig.org_a), "org-key", None, &[])
        .await;
    let group = rig.group(&rig.admin_a, Some(rig.org_a), "group").await;
    let mut draft = deployment_draft(group.id, "https://api.example.com");
    draft.credential = Some(credential);
    rig.models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    assert!(matches!(
        rig.credentials
            .delete(&rig.admin_a, credential)
            .await
            .unwrap_err(),
        AdminFailure::CascadeConflict { .. }
    ));
    rig.models
        .delete_group(&rig.admin_a, group.id)
        .await
        .unwrap();
    rig.credentials
        .delete(&rig.admin_a, credential)
        .await
        .unwrap();
}
