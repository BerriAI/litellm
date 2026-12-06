//! The integration list of the management use case over the real PostgreSQL store (design
//! §8.22.6, §8.11): the query is narrowed by the single visible-scope rule
//! (`litellm_domain::admin::visible_scope`), so every caller sees exactly the destinations of its
//! visible scope, a page is short only at the end, and a list and a read by id agree.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::integrations::{
    Actor, AdminError, AdminServices, ConfigValidator, DeadLetterReplay, ExportRunError,
    ExportRunner, IntegrationAdmin, IntegrationSecrets, ReplayError, ReplayOutcome,
    SecretOpenError, TestSendServices,
};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, IntegrationId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{BatchPolicy, IntegrationKind, IntegrationScope};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_infra_postgres::integrations::PgIntegrations;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::integration::{DeliveryEntitlement, IntegrationRecord, IntegrationRepo};
use litellm_test_suite::fake_destination::{FakeDestinationDriver, FakeRegistry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureOrg, FixtureTeam, TenantFixture};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;

use crate::support::bounded;

/// List and read never open a secret, start an export or replay a dead letter: the probes refuse.
pub(crate) struct Refusing;

impl IntegrationSecrets for Refusing {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        Box::pin(async { Err(SecretOpenError::OriginNotAllowed) })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async { Err(SecretOpenError::OriginNotAllowed) })
    }
}

impl DeliveryEntitlement for Refusing {
    fn entitled(&self, _feature: FeatureId, _scope_key: &str) -> bool {
        false
    }
}

impl ExportRunner for Refusing {
    fn run_now(&self, _integration: IntegrationId) -> BoxFuture<'_, Result<(), ExportRunError>> {
        Box::pin(async { Err(ExportRunError::NotScheduled) })
    }
}

impl DeadLetterReplay for Refusing {
    fn replay(
        &self,
        _integration: IntegrationId,
        _seq: u64,
    ) -> BoxFuture<'_, Result<ReplayOutcome, ReplayError>> {
        Box::pin(async {
            Ok(ReplayOutcome {
                content_expired: false,
            })
        })
    }
}

/// Organization A has two teams (`team` with `key`, and `other_team`); organization B has one.
pub(crate) struct Tenants {
    pub(crate) org_a: OrgId,
    pub(crate) team_a: TeamId,
    pub(crate) key_a: ApiKeyId,
    pub(crate) other_team_a: TeamId,
    pub(crate) org_b: OrgId,
    pub(crate) team_b: TeamId,
}

/// One destination of every scope in both organizations, plus the internal consumer, each with
/// an id after the previous one so a page boundary falls where the test expects it.
struct Rows {
    global: IntegrationId,
    internal: IntegrationId,
    org_a: IntegrationId,
    team_a: IntegrationId,
    key_a: IntegrationId,
    other_team_a: IntegrationId,
    org_b: IntegrationId,
    team_b: IntegrationId,
}

impl Rows {
    fn all_visible(&self) -> BTreeSet<IntegrationId> {
        BTreeSet::from([
            self.global,
            self.org_a,
            self.team_a,
            self.key_a,
            self.other_team_a,
            self.org_b,
            self.team_b,
        ])
    }

    fn every_id(&self) -> Vec<IntegrationId> {
        let mut ids: Vec<_> = self.all_visible().into_iter().collect();
        ids.push(self.internal);
        ids
    }
}

struct Site {
    _db: TestDb,
    pool: sqlx::PgPool,
    pools: PgPools,
    admin: IntegrationAdmin<PgIntegrations>,
    t: Tenants,
    rows: Rows,
}

/// A fresh database with its pools.
pub(crate) async fn connect(case: &str) -> (TestDb, sqlx::PgPool, PgPools) {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: format!("litellm-test-{case}"),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    (db, pool, pools)
}

pub(crate) async fn tenants(pool: &sqlx::PgPool) -> Tenants {
    let (org_a, team_a, key_a, other_team_a) = (Ulid::new(), Ulid::new(), Ulid::new(), Ulid::new());
    let (org_b, team_b) = (Ulid::new(), Ulid::new());
    TenantFixture::insert_tenants(
        pool,
        &[
            FixtureOrg {
                id: org_a,
                name: format!("alpha-{org_a}"),
                teams: vec![
                    FixtureTeam {
                        id: team_a,
                        name: format!("alpha-team-{team_a}"),
                        keys: vec![key_a],
                    },
                    FixtureTeam {
                        id: other_team_a,
                        name: format!("alpha-other-{other_team_a}"),
                        keys: Vec::new(),
                    },
                ],
            },
            FixtureOrg {
                id: org_b,
                name: format!("beta-{org_b}"),
                teams: vec![FixtureTeam {
                    id: team_b,
                    name: format!("beta-team-{team_b}"),
                    keys: Vec::new(),
                }],
            },
        ],
    )
    .await
    .unwrap();
    Tenants {
        org_a: OrgId::new(org_a),
        team_a: TeamId::new(team_a),
        key_a: ApiKeyId::new(key_a),
        other_team_a: TeamId::new(other_team_a),
        org_b: OrgId::new(org_b),
        team_b: TeamId::new(team_b),
    }
}

/// Stores one destination whose id is `(ms, n)`, so ids sort in the order the test inserts.
async fn put(
    store: &PgIntegrations,
    (ms, n): (u64, u128),
    kind: IntegrationKind,
    scope: IntegrationScope,
) -> IntegrationId {
    let rec = IntegrationRecord {
        id: IntegrationId::new(Ulid::from_parts(ms, n)),
        kind,
        scope,
        name: format!("destination-{n}"),
        enabled: true,
        config: json!({ "endpoint": "https://hooks.example.com/ingest" }),
        credential_id: None,
        event_kinds: vec![],
        suppress_inherited: false,
        content: ContentMode::None,
        version: 1,
        created_by: "tests".to_owned(),
    };
    store.create(&rec).await.unwrap();
    rec.id
}

fn admin(pools: &PgPools) -> IntegrationAdmin<PgIntegrations> {
    let egress = Arc::new(EgressFactory::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        EgressConfig {
            allow_private: Vec::new(),
            request_timeout: Duration::from_secs(10),
        },
    ));
    let schemas = Arc::new(ManifestSchemas::load().unwrap());
    IntegrationAdmin::new(
        PgIntegrations::new(pools),
        AdminServices {
            validator: ConfigValidator::new(schemas.clone(), egress.clone(), BTreeMap::new()),
            schemas,
            secrets: Arc::new(Refusing),
            entitlement: Arc::new(Refusing),
            replay: Arc::new(Refusing),
            exports: Arc::new(Refusing),
            clock: Arc::new(SystemClock),
            ids: Arc::new(UlidGen),
        },
        TestSendServices {
            drivers: Arc::new(FakeRegistry::new(FakeDestinationDriver::new(BatchPolicy {
                max_events: 512,
                max_bytes: 4 * 1024 * 1024,
                max_linger: Duration::ZERO,
            }))),
            egress,
            secrets: Arc::new(Refusing),
            entitlement: Arc::new(Refusing),
            clock: Arc::new(SystemClock),
            ids: Arc::new(UlidGen),
            redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
        },
    )
}

impl Site {
    async fn open(case: &str) -> Site {
        let (db, pool, pools) = connect(case).await;
        let t = tenants(&pool).await;
        let store = PgIntegrations::new(&pools);
        let ms = Ulid::new().timestamp_ms();
        let generic = IntegrationKind::GenericApi;
        let team = |org, team| IntegrationScope::Team { org, team };
        let rows = Rows {
            global: put(&store, (ms, 1), generic, IntegrationScope::Global).await,
            internal: put(
                &store,
                (ms, 2),
                IntegrationKind::Internal,
                IntegrationScope::Global,
            )
            .await,
            org_a: put(&store, (ms, 3), generic, IntegrationScope::Org(t.org_a)).await,
            team_a: put(&store, (ms, 4), generic, team(t.org_a, t.team_a)).await,
            key_a: put(
                &store,
                (ms, 5),
                generic,
                IntegrationScope::Key {
                    org: t.org_a,
                    team: t.team_a,
                    key: t.key_a,
                },
            )
            .await,
            other_team_a: put(&store, (ms, 6), generic, team(t.org_a, t.other_team_a)).await,
            org_b: put(&store, (ms, 7), generic, IntegrationScope::Org(t.org_b)).await,
            team_b: put(&store, (ms, 8), generic, team(t.org_b, t.team_b)).await,
        };
        Site {
            _db: db,
            pool,
            admin: admin(&pools),
            pools,
            t,
            rows,
        }
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    /// Every page of the caller's list at page size `limit`; each page but the last is full.
    async fn listed(&self, actor: &Actor, limit: u32) -> BTreeSet<IntegrationId> {
        let mut seen = BTreeSet::new();
        let mut after = None;
        loop {
            let page = self.admin.list(actor, after, Some(limit)).await.unwrap();
            let size = page.items.len();
            seen.extend(page.items.iter().map(|rec| rec.id));
            match page.next {
                Some(next) => {
                    assert_eq!(
                        size,
                        usize::try_from(limit).unwrap(),
                        "a page with a next cursor is full"
                    );
                    after = Some(next);
                }
                None => return seen,
            }
        }
    }

    /// The rows the caller reads by id, out of every stored row.
    async fn readable(&self, actor: &Actor) -> BTreeSet<IntegrationId> {
        let mut seen = BTreeSet::new();
        for id in self.rows.every_id() {
            if self.admin.get(actor, id).await.is_ok() {
                seen.insert(id);
            }
        }
        seen
    }
}

pub(crate) fn session(grants: Vec<RoleGrant>) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants,
        },
        audit_id: user.to_string(),
    }
}

pub(crate) fn one(role: Role, scope: RoleScope) -> Actor {
    session(vec![RoleGrant { role, scope }])
}

pub(crate) fn key(grants: Vec<RoleGrant>, scopes: &[KeyScope]) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Key {
                key: ApiKeyId::new(Ulid::new()),
                owner_user: Some(user),
                scopes: scopes.iter().copied().collect(),
            },
            grants,
        },
        audit_id: user.to_string(),
    }
}

#[tokio::test]
async fn each_caller_lists_exactly_its_visible_integrations_and_reads_the_same_rows_by_id() {
    bounded(async {
        let site = Site::open("integration_lists_visible_scope").await;
        let (t, r) = (&site.t, &site.rows);
        let org_a_rows = BTreeSet::from([r.org_a, r.team_a, r.key_a, r.other_team_a]);
        let cases: Vec<(&str, Actor, BTreeSet<IntegrationId>)> = vec![
            (
                "platform admin",
                one(Role::PlatformAdmin, RoleScope::Platform),
                r.all_visible(),
            ),
            (
                "platform viewer",
                one(Role::PlatformViewer, RoleScope::Platform),
                r.all_visible(),
            ),
            (
                "org admin",
                one(Role::OrgAdmin, RoleScope::Org(t.org_a)),
                org_a_rows.clone(),
            ),
            (
                "org admin of the other organization",
                one(Role::OrgAdmin, RoleScope::Org(t.org_b)),
                BTreeSet::from([r.org_b, r.team_b]),
            ),
            (
                "team admin",
                one(Role::TeamAdmin, RoleScope::Team(t.team_a)),
                BTreeSet::from([r.team_a, r.key_a]),
            ),
            (
                "team admin of the other team",
                one(Role::TeamAdmin, RoleScope::Team(t.other_team_a)),
                BTreeSet::from([r.other_team_a]),
            ),
            (
                "team admin of the other organization's team",
                one(Role::TeamAdmin, RoleScope::Team(t.team_b)),
                BTreeSet::from([r.team_b]),
            ),
            (
                "member",
                one(Role::Member, RoleScope::Team(t.team_a)),
                BTreeSet::new(),
            ),
            (
                "team viewer",
                one(Role::Viewer, RoleScope::Team(t.team_a)),
                BTreeSet::new(),
            ),
            (
                "project admin",
                one(
                    Role::ProjectAdmin,
                    RoleScope::Project(ProjectId::new(Ulid::new())),
                ),
                BTreeSet::new(),
            ),
            (
                "billing admin",
                one(Role::BillingAdmin, RoleScope::Platform),
                BTreeSet::new(),
            ),
            (
                "org admin who is a member elsewhere",
                session(vec![
                    RoleGrant {
                        role: Role::OrgAdmin,
                        scope: RoleScope::Org(t.org_b),
                    },
                    RoleGrant {
                        role: Role::Member,
                        scope: RoleScope::Team(t.team_a),
                    },
                ]),
                BTreeSet::from([r.org_b, r.team_b]),
            ),
            (
                "org admin key with admin:read",
                key(
                    vec![RoleGrant {
                        role: Role::OrgAdmin,
                        scope: RoleScope::Org(t.org_a),
                    }],
                    &[KeyScope::AdminRead],
                ),
                org_a_rows,
            ),
        ];
        for (who, actor, expected) in &cases {
            for limit in [1, 2, 50] {
                assert_eq!(
                    &site.listed(actor, limit).await,
                    expected,
                    "{who} lists its visible scope at page size {limit}"
                );
            }
            assert_eq!(
                &site.readable(actor).await,
                expected,
                "{who} reads by id exactly the rows it lists"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_caller_outside_every_visible_scope_gets_one_empty_page_and_no_row_by_id() {
    bounded(async {
        let site = Site::open("integration_lists_nothing_visible").await;
        let t = &site.t;
        let without_admin_read = key(
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(t.org_a),
            }],
            &[KeyScope::Inference],
        );
        let callers = [
            ("member", one(Role::Member, RoleScope::Team(t.team_a))),
            (
                "billing admin",
                one(Role::BillingAdmin, RoleScope::Platform),
            ),
            (
                "org admin key without admin:read",
                without_admin_read.clone(),
            ),
        ];
        for (who, actor) in &callers {
            let page = site.admin.list(actor, None, Some(1)).await.unwrap();
            assert!(page.items.is_empty(), "{who} sees no destination");
            assert_eq!(page.next, None, "{who} is not handed a cursor to follow");
        }
        assert_eq!(
            site.admin.get(&without_admin_read, site.rows.org_a).await,
            Err(AdminError::Forbidden),
            "a key without admin:read is refused a read"
        );
        assert_eq!(
            site.admin
                .get(
                    &one(Role::Member, RoleScope::Team(t.team_a)),
                    site.rows.team_a
                )
                .await,
            Err(AdminError::NotFound),
            "a member's team destination answers like a missing one"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_internal_consumer_never_shortens_a_page_or_answers_a_read() {
    bounded(async {
        let site = Site::open("integration_lists_internal").await;
        let platform = one(Role::PlatformAdmin, RoleScope::Platform);
        let first = site.admin.list(&platform, None, Some(2)).await.unwrap();
        assert_eq!(
            first.items.iter().map(|rec| rec.id).collect::<Vec<_>>(),
            vec![site.rows.global, site.rows.org_a],
            "the internal consumer stored between them is not part of the page"
        );
        assert_eq!(first.next, Some(site.rows.org_a));
        assert_eq!(
            site.admin.get(&platform, site.rows.internal).await,
            Err(AdminError::NotFound)
        );
        site.close().await;
    })
    .await;
}
