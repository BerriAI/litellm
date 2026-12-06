//! The setup shared by the model, credential and routing use case tests: one real database, the
//! three use cases over it, an administrator of each of two organizations, a member and a viewer.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use litellm_app::UlidGen;
use litellm_app::admin::credentials::{CredentialDraft, CredentialsAdmin};
use litellm_app::admin::models::{
    DeploymentDraft, DeploymentRow, GroupDraft, GroupRecord, ModelsAdmin, ProviderEntry,
    ReachabilityProbe,
};
use litellm_app::admin::routing::RoutingAdmin;
use litellm_app::admin::settings::SettingsAdmin;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::{Gate, GateCounters, LicenseHandle};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, ModelGroupId, OrgId, UserId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_infra_http::{HttpAgentOutbound, HttpClients, HttpConfig};
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::admin::ProviderDirectory;
use litellm_ports::config::{ConfigSnapshotData, SnapshotSource};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_ports::tenancy::{Actor, NewOrg, NewTeam};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use sqlx::PgPool;
use ulid::Ulid;
use zeroize::Zeroizing;

pub(super) type Models = ModelsAdmin<PgModelAdminRepo, PgTenancyRepo, UlidGen, PgLicenseRepo>;
pub(super) type Credentials = CredentialsAdmin<
    PgModelAdminRepo,
    PgCredentialRepo,
    KeyRing,
    PgKekStore,
    PgTenancyRepo,
    UlidGen,
>;
pub(super) type Routing =
    RoutingAdmin<PgModelAdminRepo, UlidGen, SettingsAdmin<PgSettingsRepo, UlidGen, PgLicenseRepo>>;

const KEK: &str = "kek-model-rig";

/// The adapters the cases know of: `openai` (with an alias, an embeddings batch limit and video
/// jobs), `ollama` and `anthropic`.
pub(super) struct Directory;

impl ProviderDirectory for Directory {
    fn canonical(&self, name: &str) -> Option<String> {
        match name {
            "openai" | "ollama" | "anthropic" => Some(name.to_owned()),
            "aiohttp_openai" => Some("openai".to_owned()),
            _ => None,
        }
    }

    fn adapter_max_batch(&self, deployment: &DeploymentRow) -> Option<u32> {
        (deployment.provider == "openai").then_some(100)
    }

    fn serves_video(&self, deployment: &DeploymentRow) -> bool {
        deployment.provider == "openai"
    }

    fn providers(&self) -> Vec<ProviderEntry> {
        vec![
            ProviderEntry {
                id: "ollama".to_owned(),
                aliases: Vec::new(),
            },
            ProviderEntry {
                id: "openai".to_owned(),
                aliases: vec!["aiohttp_openai".to_owned()],
            },
        ]
    }
}

pub(super) struct Rig {
    _db: TestDb,
    pub(super) pool: PgPool,
    db_url: String,
    pub(super) pools: PgPools,
    pub(super) models: Models,
    pub(super) credentials: Credentials,
    pub(super) routing: Routing,
    pub(super) root: Actor,
    pub(super) org_a: OrgId,
    pub(super) org_b: OrgId,
    pub(super) admin_a: Actor,
    pub(super) admin_b: Actor,
    pub(super) member: Actor,
    pub(super) viewer: Actor,
}

pub(super) fn actor(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

pub(super) const ACTIVE_KEK: &str = KEK;

/// The one model the rig's catalog prices for video seconds.
pub(super) const VIDEO_MODEL: &str = "sora-2";

/// A key ring holding one fresh key encryption key named `id`.
pub(super) fn key_ring_of(id: &str) -> KeyRing {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    KeyRing::from_material(KekId(id.to_owned()), SecretValue::new(encoded)).unwrap()
}

impl Rig {
    /// `priced` says whether the catalog prices every model on every family but video: it decides
    /// whether a deployment may declare extra endpoints. Only `VIDEO_MODEL` is priced for video.
    pub(super) async fn new(case: &str, priced: bool) -> Rig {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-model-admin".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let root_user = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
            to_uuid(root_user.ulid())
        )
        .execute(&pool)
        .await
        .unwrap();
        let root = Actor {
            subject: Subject {
                caller: Caller::Session { user: root_user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: root_user.to_string(),
        };
        let (license, _writer) = LicenseHandle::new();
        let tenancy = || Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, license.clone());
        let setup = tenancy();
        let mut orgs = Vec::new();
        for name in ["org-a", "org-b"] {
            let org = setup
                .create_org(&root, NewOrg { name: name.into() })
                .await
                .unwrap();
            let team = setup
                .create_team(
                    &root,
                    NewTeam {
                        org,
                        name: format!("team-{name}"),
                        limit_policy: None,
                        allowed_models: None,
                    },
                )
                .await
                .unwrap();
            orgs.push((org, team));
        }
        let (org_a, team_a) = orgs[0];
        let (org_b, _team_b) = orgs[1];
        let gate = || {
            Gate::new(
                license.clone(),
                PgLicenseRepo::new(&pools, Arc::new(UlidGen)),
                UlidGen,
                Arc::new(GateCounters::default()),
            )
        };
        let outbound = Arc::new(HttpAgentOutbound::new(
            Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
            vec!["127.0.0.0/8".parse().unwrap()],
        ));
        let models = ModelsAdmin::new(
            PgModelAdminRepo::new(&pools),
            tenancy(),
            gate(),
            UlidGen,
            Arc::new(Directory),
            Arc::new(
                move |_owner: Option<OrgId>,
                      _provider: &str,
                      model: &str,
                      family: EndpointFamily| match family {
                    EndpointFamily::Video => model == VIDEO_MODEL,
                    _ => priced,
                },
            ),
            Arc::new(ReachabilityProbe::new(outbound)),
        );
        PgKekStore::new(&pools)
            .initialize(&KekId(KEK.to_owned()))
            .await
            .unwrap();
        let credentials = CredentialsAdmin::new(
            PgModelAdminRepo::new(&pools),
            Arc::new(CredentialService::new(
                PgCredentialRepo::new(&pools),
                key_ring_of(KEK),
                Arc::new(PlaintextCache::new(Duration::from_secs(60), 100)),
            )),
            PgKekStore::new(&pools),
            tenancy(),
            UlidGen,
            Arc::new(Directory),
        );
        let routing = RoutingAdmin::new(
            PgModelAdminRepo::new(&pools),
            UlidGen,
            SettingsAdmin::new(
                PgSettingsRepo::new(&pools),
                UlidGen,
                gate(),
                30,
                Default::default(),
            ),
        );
        Rig {
            db_url: db.url(),
            _db: db,
            pool,
            pools,
            models,
            credentials,
            routing,
            root,
            org_a,
            org_b,
            admin_a: actor(Role::OrgAdmin, RoleScope::Org(org_a)),
            admin_b: actor(Role::OrgAdmin, RoleScope::Org(org_b)),
            member: actor(Role::Member, RoleScope::Team(team_a)),
            viewer: actor(Role::Viewer, RoleScope::Team(team_a)),
        }
    }

    pub(super) async fn group(&self, by: &Actor, owner: Option<OrgId>, name: &str) -> GroupRecord {
        self.models
            .create_group(by, group_draft(owner, name))
            .await
            .unwrap()
    }

    pub(super) async fn api_key_credential(
        &self,
        by: &Actor,
        owner: Option<OrgId>,
        name: &str,
        provider: Option<&str>,
        origins: &[&str],
    ) -> CredentialId {
        self.credentials
            .create(
                by,
                CredentialDraft {
                    owner_org: owner,
                    name: name.to_owned(),
                    kind: CredentialKind::ApiKey,
                    payload: SecretValue::new(r#"{"api_key":"sk-test-canary-0123456789"}"#),
                    allowed_provider: provider.map(str::to_owned),
                    allowed_origins: origins.iter().map(|o| (*o).to_owned()).collect(),
                },
            )
            .await
            .unwrap()
            .id
    }

    pub(super) fn url(&self) -> String {
        self.db_url.clone()
    }

    /// The configuration the data plane would load now, read from the database.
    pub(super) async fn snapshot(&self) -> ConfigSnapshotData {
        PgSnapshotSource::new(
            &self.pools,
            SecretValue::new(self.db_url.clone()),
            format!("litellm-test-model-{}", Ulid::new()),
        )
        .load_full()
        .await
        .unwrap()
    }

    /// The revision of the scope (`None` is the global one).
    pub(super) async fn revision(&self, org: Option<OrgId>) -> i64 {
        sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id IS NOT DISTINCT FROM $1",
            org.map(|o| to_uuid(o.ulid()))
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    pub(super) async fn audit_actions(&self) -> Vec<String> {
        sqlx::query_scalar!("SELECT action FROM audit_log ORDER BY at, id")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }
}

pub(super) fn group_draft(owner: Option<OrgId>, name: &str) -> GroupDraft {
    GroupDraft {
        owner_org: owner,
        name: name.to_owned(),
        aliases: Vec::new(),
        kind: ModelGroupKind::Exact,
        admission: GroupAdmission::default(),
        wildcard: None,
        public: false,
    }
}

pub(super) fn url(raw: &str) -> Endpoint {
    serde_json::from_value(serde_json::json!({"kind": "url", "base_url": raw})).unwrap()
}

pub(super) fn deployment_draft(group: ModelGroupId, base_url: &str) -> DeploymentDraft {
    DeploymentDraft {
        group,
        provider: "openai".to_owned(),
        endpoint: url(base_url),
        upstream_model: "gpt-test".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential: None,
        enabled: true,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        lar1_type: None,
    }
}
