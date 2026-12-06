//! The guardrail list of the management use case over the real PostgreSQL store (design
//! §8.22.6, §8.11): the query is narrowed by the single visible-scope rule
//! (`litellm_domain::admin::visible_scope`), so an organization's caller lists exactly the rows
//! it reads by id, a caller that reads no guardrail gets one empty page without a cursor, and a
//! platform reader's list holds the gateway's own instances (plan P8 E-T44-7).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::guardrails::admin::{
    AdminServices, GuardrailAdmin, GuardrailAdminError, GuardrailWriteGate,
};
use litellm_app::guardrails::binder::RefusingModels;
use litellm_app::guardrails::content_lists::ContentFilterLists;
use litellm_app::guardrails::resolver::ManifestDrivers;
use litellm_app::guardrails::runner::{GuardrailRunner, RequestModels};
use litellm_app::integrations::Actor;
use litellm_app::license::GatedObject;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{KeyScope, Role, RoleGrant, RoleScope};
use litellm_domain::ids::{GuardrailId, OrgId, ProjectId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_guardrails_local::content_filter::data::BuiltinCatalog;
use litellm_infra_postgres::guardrail_lists::PgContentFilterLists;
use litellm_infra_postgres::guardrails_admin::PgGuardrailAdmin;
use litellm_infra_postgres::pools::PgPools;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::egress::GuardrailRegistry;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use ulid::Ulid;

use crate::app::integrations::admin_lists::{
    Refusing, Tenants, connect, key, one, session, tenants,
};
use crate::support::bounded;

/// List and read never write: every write is refused.
struct NoWrites;

impl GuardrailWriteGate for NoWrites {
    fn check_write<'a>(
        &'a self,
        _actor: &'a Actor,
        feature: FeatureId,
        _change: (Option<&'a GatedConfig>, Option<&'a GatedConfig>),
        _object: &'a GatedObject,
    ) -> BoxFuture<'a, Result<WriteClass, FeatureId>> {
        Box::pin(async move { Err(feature) })
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Two gateway-wide instances, two of organization A and one of organization B.
struct Rows {
    global: BTreeSet<GuardrailId>,
    org_a: BTreeSet<GuardrailId>,
    org_b: BTreeSet<GuardrailId>,
}

impl Rows {
    fn every_id(&self) -> BTreeSet<GuardrailId> {
        self.global
            .iter()
            .chain(&self.org_a)
            .chain(&self.org_b)
            .copied()
            .collect()
    }
}

struct Site {
    _db: TestDb,
    pool: sqlx::PgPool,
    pools: PgPools,
    admin: GuardrailAdmin<PgGuardrailAdmin>,
    t: Tenants,
    rows: Rows,
}

async fn instances(
    pool: &sqlx::PgPool,
    names: &[&str],
    owner: Option<OrgId>,
) -> BTreeSet<GuardrailId> {
    let mut ids = BTreeSet::new();
    for name in names {
        let spec = InstanceSpec::new(name, "block_code_execution", owner);
        ids.insert(GuardrailFixture::instance(pool, &spec).await.unwrap());
    }
    ids
}

fn admin(pools: &PgPools) -> GuardrailAdmin<PgGuardrailAdmin> {
    let registry: Arc<dyn GuardrailRegistry> = Arc::new(StaticGuardrailRegistry::new());
    let runner = Arc::new(GuardrailRunner::new(
        Arc::clone(&registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(SystemClock),
    ));
    GuardrailAdmin::new(
        PgGuardrailAdmin::new(pools),
        AdminServices {
            registry,
            drivers: Arc::new(ManifestDrivers),
            secrets: Arc::new(Refusing),
            gate: Arc::new(NoWrites),
            runner,
            models: RequestModels(Arc::new(RefusingModels)),
            ids: Arc::new(UlidGen),
            default_timeout: Duration::from_secs(5),
        },
    )
}

impl Site {
    async fn open(case: &str) -> Site {
        let (db, pool, pools) = connect(case).await;
        let t = tenants(&pool).await;
        let rows = Rows {
            global: instances(&pool, &["global-one", "global-two"], None).await,
            org_a: instances(&pool, &["alpha-one", "alpha-two"], Some(t.org_a)).await,
            org_b: instances(&pool, &["beta-one"], Some(t.org_b)).await,
        };
        Site {
            _db: db,
            admin: admin(&pools),
            pool,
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
    async fn listed(&self, actor: &Actor, limit: u32) -> BTreeSet<GuardrailId> {
        let mut seen = BTreeSet::new();
        let mut after = None;
        loop {
            let page = self.admin.list(actor, after, Some(limit)).await.unwrap();
            let size = page.items.len();
            seen.extend(page.items.iter().map(|row| row.id));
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
    async fn readable(&self, actor: &Actor) -> BTreeSet<GuardrailId> {
        let mut seen = BTreeSet::new();
        for id in self.rows.every_id() {
            if self.admin.get(actor, id).await.is_ok() {
                seen.insert(id);
            }
        }
        seen
    }
}

#[tokio::test]
async fn each_organization_caller_lists_exactly_the_guardrails_it_reads_by_id() {
    bounded(async {
        let site = Site::open("guardrail_lists_visible_scope").await;
        let (t, r) = (&site.t, &site.rows);
        let cases: Vec<(&str, Actor, &BTreeSet<GuardrailId>)> = vec![
            (
                "org admin",
                one(Role::OrgAdmin, RoleScope::Org(t.org_a)),
                &r.org_a,
            ),
            (
                "org admin of the other organization",
                one(Role::OrgAdmin, RoleScope::Org(t.org_b)),
                &r.org_b,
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
                &r.org_b,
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
                &r.org_a,
            ),
        ];
        let nothing = BTreeSet::new();
        let empty: Vec<(&str, Actor, &BTreeSet<GuardrailId>)> = vec![
            (
                "team admin",
                one(Role::TeamAdmin, RoleScope::Team(t.team_a)),
                &nothing,
            ),
            (
                "team admin of the other team",
                one(Role::TeamAdmin, RoleScope::Team(t.other_team_a)),
                &nothing,
            ),
            (
                "member",
                one(Role::Member, RoleScope::Team(t.team_a)),
                &nothing,
            ),
            (
                "team viewer",
                one(Role::Viewer, RoleScope::Team(t.team_a)),
                &nothing,
            ),
            (
                "project admin",
                one(
                    Role::ProjectAdmin,
                    RoleScope::Project(ProjectId::new(Ulid::new())),
                ),
                &nothing,
            ),
            (
                "billing admin",
                one(Role::BillingAdmin, RoleScope::Platform),
                &nothing,
            ),
        ];
        for (who, actor, expected) in cases.iter().chain(&empty) {
            for limit in [1, 2, 50] {
                assert_eq!(
                    site.listed(actor, limit).await,
                    **expected,
                    "{who} lists its visible scope at page size {limit}"
                );
            }
            assert_eq!(
                site.readable(actor).await,
                **expected,
                "{who} reads by id exactly the rows it lists"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_platform_reader_lists_the_gateway_instances_and_reads_any_by_id() {
    bounded(async {
        let site = Site::open("guardrail_lists_platform").await;
        for (who, actor) in [
            (
                "platform admin",
                one(Role::PlatformAdmin, RoleScope::Platform),
            ),
            (
                "platform viewer",
                one(Role::PlatformViewer, RoleScope::Platform),
            ),
        ] {
            for limit in [1, 50] {
                assert_eq!(
                    site.listed(&actor, limit).await,
                    site.rows.global,
                    "{who} lists the gateway's own instances (E-T44-7)"
                );
            }
            assert_eq!(
                site.readable(&actor).await,
                site.rows.every_id(),
                "{who} reads every instance by id"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_caller_that_reads_no_guardrail_gets_one_empty_page_and_no_row_by_id() {
    bounded(async {
        let site = Site::open("guardrail_lists_nothing_visible").await;
        let t = &site.t;
        let without_admin_read = key(
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(t.org_a),
            }],
            &[KeyScope::Inference],
        );
        let callers = [
            (
                "billing admin",
                one(Role::BillingAdmin, RoleScope::Platform),
            ),
            (
                "team admin",
                one(Role::TeamAdmin, RoleScope::Team(t.team_a)),
            ),
            (
                "org admin key without admin:read",
                without_admin_read.clone(),
            ),
        ];
        for (who, actor) in &callers {
            let page = site.admin.list(actor, None, Some(1)).await.unwrap();
            assert!(page.items.is_empty(), "{who} sees no guardrail");
            assert_eq!(page.next, None, "{who} is not handed a cursor to follow");
        }
        let alpha = site.rows.org_a.first().copied().unwrap();
        assert_eq!(
            site.admin.get(&without_admin_read, alpha).await.err(),
            Some(GuardrailAdminError::Forbidden),
            "a key without admin:read is refused a read"
        );
        assert_eq!(
            site.admin
                .get(&one(Role::OrgAdmin, RoleScope::Org(t.org_b)), alpha)
                .await
                .err(),
            Some(GuardrailAdminError::NotFound),
            "another organization's guardrail answers like a missing one"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_platform_viewer_who_administers_an_organization_still_validates_content_filter_files() {
    bounded(async {
        let site = Site::open("guardrail_lists_write_any").await;
        let lists = ContentFilterLists::new(
            PgContentFilterLists::new(&site.pools),
            Arc::new(BuiltinCatalog),
            Arc::new(UlidGen),
        );
        let words = r#"{"blocked_words":[{"keyword":"forbidden","action":"BLOCK"}]}"#;
        let viewer = RoleGrant {
            role: Role::PlatformViewer,
            scope: RoleScope::Platform,
        };
        let org_admin = RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(site.t.org_a),
        };
        assert_eq!(
            lists
                .validate(&session(vec![viewer]), "blocked_words", "words", words)
                .err(),
            Some(GuardrailAdminError::Forbidden),
            "a platform viewer alone writes no file"
        );
        let validated = lists
            .validate(
                &session(vec![viewer, org_admin]),
                "blocked_words",
                "words",
                words,
            )
            .unwrap();
        assert!(validated.valid(), "{validated:?}");
        site.close().await;
    })
    .await;
}
