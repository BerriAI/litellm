use std::time::Duration;

use litellm_app::resources::{Deleters, ResourcesConfig};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::UserId;
use litellm_domain::managed::ManagedId;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_ports::provider::ProviderResourceRef;
use litellm_ports::resources::{LostCopyEnd, ResourceRepo};
use ulid::Ulid;

use super::{LEAK, World, service_of, world, world_with};
use crate::support::{bounded, capture_logs};

async fn backdate_bindings(w: &World, id: &str, attempts: i32) {
    sqlx::query!(
        "UPDATE managed_resource_bindings SET updated_at = now() - interval '12 hours', attempts = $2
          WHERE resource_id = $1 AND state = 'deleting'",
        id,
        attempts
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn reconcile_moves_stale_creating_to_deleting_after_1h() {
    bounded(async {
        let w = world("res_stale_creating", 2).await;
        let owner = w.owner().await;
        let mut spec = w.spec(MinBindings::All);
        spec.activation = litellm_app::resources::Activation::OnSettle;
        let made = w
            .svc
            .create(&*w.kind, &owner, spec, &"s".to_owned())
            .await
            .unwrap();
        assert_eq!(made.record.state, ResourceState::Creating);
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(report.timed_out, 0, "{report:?}");
        assert_eq!(w.row(&made.record.id).await.state, ResourceState::Creating);

        sqlx::query!(
            "UPDATE managed_resources SET created_at = now() - interval '2 hours' WHERE id = $1",
            made.record.id.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!((report.timed_out, report.deleted), (1, 1), "{report:?}");
        assert_eq!(w.row(&made.record.id).await.state, ResourceState::Deleted);
        assert_eq!(
            w.kind.deleted().len(),
            2,
            "the copies the crashed uploader made are deleted"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn reconcile_deletes_expired_resources() {
    bounded(async {
        let w = world("res_expired", 1).await;
        let owner = w.owner().await;
        let mut spec = w.spec(MinBindings::All);
        spec.expires_at = jiff::Timestamp::now()
            .checked_add(jiff::SignedDuration::from_hours(1))
            .ok();
        let live = w
            .svc
            .create(&*w.kind, &owner, spec.clone(), &"l".to_owned())
            .await
            .unwrap();
        let due = w
            .svc
            .create(&*w.kind, &owner, spec, &"d".to_owned())
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE managed_resources SET expires_at = now() - interval '1 minute' WHERE id = $1",
            due.record.id.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let gone = w.svc.get(due.record.id.as_str(), &owner).await.unwrap_err();
        assert!(
            matches!(gone, litellm_app::error::AppError::NotFound),
            "expiry hides it before the pass"
        );
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!((report.expired, report.deleted), (1, 1), "{report:?}");
        assert_eq!(w.row(&due.record.id).await.state, ResourceState::Deleted);
        assert_eq!(w.row(&live.record.id).await.state, ResourceState::Active);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn orphaned_after_retry_budget_alerts() {
    bounded(async {
        let w = world("res_orphaned", 2).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "o").await.unwrap();
        let id = made.record.id.clone();
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(id.as_str(), &owner).await.unwrap();
        let (logs, _guard) = capture_logs();
        backdate_bindings(&w, id.as_str(), 23).await;
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!((report.orphaned, report.deleted), (1, 0), "{report:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Orphaned);
        assert!(
            logs.text().contains("managed_resource_orphaned"),
            "the alert is logged"
        );
        let error = w.svc.get(id.as_str(), &owner).await.unwrap_err();
        assert!(matches!(error, litellm_app::error::AppError::NotFound));
        let kept: Vec<_> = w
            .bindings(&id)
            .await
            .into_iter()
            .filter_map(|b| b.last_error)
            .collect();
        assert_eq!(
            kept.len(),
            1,
            "the failing binding keeps its last error: {kept:?}"
        );
        assert!(!kept[0].contains(LEAK), "{kept:?}");

        w.kind.heal_delete_on(w.deployments[0]);
        backdate_bindings(&w, id.as_str(), 24).await;
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(
            report.deleted, 1,
            "an orphan whose copy can be deleted later is deleted: {report:?}"
        );
        assert_eq!(w.row(&id).await.state, ResourceState::Deleted);
        w.close().await;
    })
    .await;
}

fn subject(role: Role, scope: RoleScope) -> Subject {
    Subject {
        caller: Caller::Session {
            user: UserId::new(Ulid::new()),
        },
        grants: vec![RoleGrant { role, scope }],
    }
}

#[tokio::test]
async fn admin_abandon_marks_deleted_with_audit() {
    bounded(async {
        let w = world("res_abandon", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "a").await.unwrap();
        let id = made.record.id.clone();
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(id.as_str(), &owner).await.unwrap();
        let stuck = w
            .svc
            .abandon(
                &subject(Role::BillingAdmin, RoleScope::Platform),
                id.as_str(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(stuck, litellm_app::error::AppError::NotFound),
            "only an orphan can be abandoned"
        );
        backdate_bindings(&w, id.as_str(), 23).await;
        w.svc.reconcile_pass().await.unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Orphaned);

        let member = subject(Role::Member, RoleScope::Team(made.record.owner.team));
        let denied = w.svc.abandon(&member, id.as_str()).await.unwrap_err();
        assert!(matches!(denied, litellm_app::error::AppError::NotFound));
        assert_eq!(w.row(&id).await.state, ResourceState::Orphaned);

        let (logs, _guard) = capture_logs();
        w.svc
            .abandon(
                &subject(Role::BillingAdmin, RoleScope::Platform),
                id.as_str(),
            )
            .await
            .unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Deleted);
        assert!(
            logs.text().contains("managed_resource_abandoned"),
            "the left-over copy is audited"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_generation_reconcile_write_is_rejected() {
    bounded(async {
        let w = world("res_generation", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "g").await.unwrap();
        let id = made.record.id.clone();
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(id.as_str(), &owner).await.unwrap();
        let repo = &w.rig.resources_repo;
        let dep = w.deployments[0];
        let first = repo.claim_binding(&id, dep, 1).await.unwrap().unwrap();
        assert_eq!(first, 2);
        assert_eq!(
            repo.claim_binding(&id, dep, 1).await.unwrap(),
            None,
            "a second instance holding the old count loses"
        );
        let late = repo
            .finish_binding(&id, dep, 1, BindingState::Deleted, None)
            .await
            .unwrap();
        assert!(!late, "a write of a superseded attempt is refused");
        assert_eq!(w.bindings(&id).await[0].state, BindingState::Deleting);
        assert!(
            repo.finish_binding(&id, dep, first, BindingState::Deleted, None)
                .await
                .unwrap()
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pass_leaves_a_binding_that_failed_recently_for_its_backoff() {
    bounded(async {
        let w = world_with(
            "res_backoff",
            1,
            ResourcesConfig {
                reconcile_interval: Duration::from_millis(50),
                ..ResourcesConfig::default()
            },
        )
        .await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "b").await.unwrap();
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(made.record.id.as_str(), &owner).await.unwrap();
        assert_eq!(w.kind.deleted().len(), 1);
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(report.pending, 1);
        assert_eq!(
            w.kind.deleted().len(),
            1,
            "inside the backoff no new attempt is made"
        );
        w.close().await;
    })
    .await;
}

struct Retire {
    tenancy: litellm_app::admin::tenancy::Tenancy<
        litellm_infra_postgres::tenancy::PgTenancyRepo,
        litellm_app::UlidGen,
    >,
    root: litellm_ports::tenancy::Actor,
    lock: litellm_infra_postgres::jobs::PgJobLock,
    lease: litellm_ports::jobs::LeaderLease,
    shred: litellm_infra_postgres::team_deks::PgDekShredRepo,
}

impl Retire {
    async fn open(w: &World) -> Retire {
        let root = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role)
             VALUES ($1, 'retire-root@example.test', 'platform_admin')",
            litellm_infra_postgres::ids::to_uuid(root.ulid())
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let lock = litellm_infra_postgres::jobs::PgJobLock::connect(
            &litellm_util::secret::SecretValue::new(w.rig.stack.fx.h.db.url()),
            litellm_domain::ids::InstanceId::new(Ulid::new()),
            w.rig.pools(),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let job = litellm_app::secrets::shred::DekCryptoShred {
            repo: litellm_infra_postgres::team_deks::PgDekShredRepo::new(w.rig.pools()),
            batch: 1,
        };
        let lease =
            litellm_ports::jobs::JobLock::try_acquire(&lock, litellm_app::jobs::Job::name(&job))
                .await
                .unwrap()
                .unwrap();
        Retire {
            tenancy: litellm_app::admin::tenancy::Tenancy::new(
                litellm_infra_postgres::tenancy::PgTenancyRepo::new(w.rig.pools()),
                litellm_app::UlidGen,
                litellm_app::license::LicenseHandle::new().0,
            ),
            root: crate::app::tenancy::session(
                root,
                crate::app::tenancy::at(Role::PlatformAdmin, RoleScope::Platform),
            ),
            lock,
            lease,
            shred: litellm_infra_postgres::team_deks::PgDekShredRepo::new(w.rig.pools()),
        }
    }

    async fn delete_team(
        &self,
        team: litellm_domain::ids::TeamId,
    ) -> Result<litellm_ports::tenancy::CascadeEffects, litellm_ports::tenancy::TenancyError> {
        self.tenancy
            .delete_team(
                &self.root,
                team,
                litellm_ports::tenancy::CascadeMode::Revoke,
            )
            .await
    }

    async fn shred(
        &self,
        team: litellm_domain::ids::TeamId,
    ) -> litellm_ports::secrets::ShredOutcome {
        litellm_ports::secrets::DekShredRepo::shred(&self.shred, &self.lease, team)
            .await
            .unwrap()
    }

    async fn close(self) {
        self.lock.close().await;
    }
}

async fn deks(w: &World, team: litellm_domain::ids::TeamId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM team_deks WHERE team_id = $1"#,
        litellm_infra_postgres::ids::to_uuid(team.ulid())
    )
    .fetch_one(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
}

fn states(rows: &[litellm_ports::resources::BindingRow]) -> Vec<BindingState> {
    rows.iter().map(|b| b.state).collect()
}

#[tokio::test]
async fn deleting_a_team_moves_only_its_active_resources_to_deleting() {
    bounded(async {
        let mut w = world("res_retire_scope", 2).await;
        let r = Retire::open(&w).await;
        let owner = w.owner().await;
        let other = w.other_team().await;
        let mut active = Vec::new();
        for payload in ["a", "b"] {
            active.push(
                w.create(&owner, MinBindings::All, payload)
                    .await
                    .unwrap()
                    .record
                    .id,
            );
        }
        let mut pending = w.spec(MinBindings::All);
        pending.activation = litellm_app::resources::Activation::OnSettle;
        let creating = w
            .svc
            .create(&*w.kind, &owner, pending, &"c".to_owned())
            .await
            .unwrap()
            .record
            .id;
        let gone = w
            .create(&owner, MinBindings::All, "g")
            .await
            .unwrap()
            .record
            .id;
        w.svc.delete(gone.as_str(), &owner).await.unwrap();
        let theirs = w
            .create(&other, MinBindings::All, "t")
            .await
            .unwrap()
            .record
            .id;
        assert_eq!(w.row(&creating).await.state, ResourceState::Creating);
        assert_eq!(w.row(&gone).await.state, ResourceState::Deleted);
        let deleted_before = w.kind.deleted().len();
        let version_of_gone = w.row(&gone).await.version;

        r.delete_team(owner.team).await.unwrap();

        for id in &active {
            let row = w.row(id).await;
            assert_eq!(row.state, ResourceState::Deleting, "{id}");
            assert!(row.deleted_at.is_some());
            assert_eq!(row.version, 3, "one transition");
            let bindings = w.bindings(id).await;
            assert_eq!(states(&bindings), vec![BindingState::Deleting; 2]);
            assert!(bindings.iter().all(|b| b.attempts == 0));
            assert!(matches!(
                w.svc.get(id.as_str(), &owner).await,
                Err(litellm_app::error::AppError::NotFound)
            ));
        }
        assert_eq!(w.row(&creating).await.state, ResourceState::Creating);
        assert_eq!(
            states(&w.bindings(&creating).await),
            vec![BindingState::Active; 2]
        );
        let kept = w.row(&gone).await;
        assert_eq!(
            (kept.state, kept.version),
            (ResourceState::Deleted, version_of_gone)
        );
        assert_eq!(w.row(&theirs).await.state, ResourceState::Active);
        assert_eq!(
            states(&w.bindings(&theirs).await),
            vec![BindingState::Active; 2]
        );
        assert_eq!(
            w.kind.deleted().len(),
            deleted_before,
            "the provider is not called in the cascade transaction"
        );
        r.close().await;
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_a_team_with_an_open_operation_moves_no_resource() {
    bounded(async {
        let w = world("res_retire_open_op", 2).await;
        let r = Retire::open(&w).await;
        let owner = w.owner().await;
        let id = w
            .create(&owner, MinBindings::All, "o")
            .await
            .unwrap()
            .record
            .id;
        let catalog = sqlx::query_scalar!("SELECT id FROM catalog_versions LIMIT 1")
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        let op = crate::app::cascade::insert_op(
            &w.rig.stack.fx.h.pool,
            catalog,
            owner.org,
            owner.team,
            "reserved",
        )
        .await;
        let refused = r.delete_team(owner.team).await;
        assert!(
            matches!(
                refused,
                Err(litellm_ports::tenancy::TenancyError::CascadeConflict { count: 1, .. })
            ),
            "{refused:?}"
        );
        assert_eq!(w.row(&id).await.state, ResourceState::Active);
        assert_eq!(
            states(&w.bindings(&id).await),
            vec![BindingState::Active; 2]
        );

        sqlx::query!(
            "UPDATE billing_operations SET state = 'cancelled', terminal_at = clock_timestamp()
              WHERE id = $1",
            op
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        r.delete_team(owner.team).await.unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);
        r.close().await;
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_delete_then_provider_delete_then_shred_makes_the_data_unreadable() {
    bounded(async {
        let w = world("res_retire_chain", 2).await;
        let r = Retire::open(&w).await;
        let owner = w.owner().await;
        let mut ids = Vec::new();
        for payload in ["x", "y"] {
            ids.push(
                w.create(&owner, MinBindings::All, payload)
                    .await
                    .unwrap()
                    .record
                    .id,
            );
        }
        assert_eq!(
            deks(&w, owner.team).await,
            1,
            "the bindings are sealed under the team key"
        );

        r.delete_team(owner.team).await.unwrap();
        let blocked = r.shred(owner.team).await;
        assert!(
            matches!(
                blocked,
                litellm_ports::secrets::ShredOutcome::Blocked(
                    litellm_ports::secrets::ShredBlock::ResourcesRemain(2)
                )
            ),
            "{blocked:?}"
        );
        assert_eq!(
            deks(&w, owner.team).await,
            1,
            "the key stays while copies exist"
        );

        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!((report.deleted, report.orphaned), (2, 0), "{report:?}");
        for id in &ids {
            assert_eq!(w.row(id).await.state, ResourceState::Deleted);
        }
        let mut called: Vec<String> = w.kind.deleted().into_iter().map(|(_, p)| p).collect();
        called.sort();
        let mut expected: Vec<String> = w
            .deployments
            .iter()
            .flat_map(|d| ["x", "y"].map(|p| super::provider_id(*d, p)))
            .collect();
        expected.sort();
        assert_eq!(
            called, expected,
            "every copy of every resource is deleted once"
        );

        let shredded = r.shred(owner.team).await;
        assert!(
            matches!(shredded, litellm_ports::secrets::ShredOutcome::Shredded),
            "{shredded:?}"
        );
        assert_eq!(deks(&w, owner.team).await, 0);
        r.close().await;
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_provider_delete_that_keeps_failing_orphans_the_resource_and_only_then_allows_the_shred()
{
    bounded(async {
        let w = world("res_retire_orphan", 2).await;
        let r = Retire::open(&w).await;
        let owner = w.owner().await;
        let id = w
            .create(&owner, MinBindings::All, "f")
            .await
            .unwrap()
            .record
            .id;
        w.kind.fail_delete_on(w.deployments[0]);

        r.delete_team(owner.team).await.unwrap();
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(
            (report.pending, report.deleted, report.orphaned),
            (1, 0, 0),
            "{report:?}"
        );
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);
        let early = r.shred(owner.team).await;
        assert!(
            matches!(
                early,
                litellm_ports::secrets::ShredOutcome::Blocked(
                    litellm_ports::secrets::ShredBlock::ResourcesRemain(1)
                )
            ),
            "a failing provider delete never allows an early shred: {early:?}"
        );
        assert_eq!(deks(&w, owner.team).await, 1);

        backdate_bindings(&w, id.as_str(), 23).await;
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!((report.orphaned, report.deleted), (1, 0), "{report:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Orphaned);
        let late = r.shred(owner.team).await;
        assert!(
            matches!(late, litellm_ports::secrets::ShredOutcome::Shredded),
            "an orphan no longer holds the key: {late:?}"
        );
        assert_eq!(deks(&w, owner.team).await, 0);
        r.close().await;
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_resource_of_a_kind_without_a_deleter_is_orphaned_with_an_alert_after_the_timeout() {
    bounded(async {
        let w = world("res_no_deleter", 1).await;
        let owner = w.owner().await;
        let made = w.create(&owner, MinBindings::All, "n").await.unwrap();
        let id = made.record.id.clone();
        w.kind.fail_delete_on(w.deployments[0]);
        w.svc.delete(id.as_str(), &owner).await.unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);

        let bare = service_of(&w.rig, Deleters::default(), ResourcesConfig::default());
        let (logs, _guard) = capture_logs();
        let report = bare.reconcile_pass().await.unwrap();
        assert_eq!((report.orphaned, report.pending), (0, 1), "{report:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);
        assert!(
            !logs
                .text()
                .contains("managed_resource_orphaned_without_deleter")
        );

        sqlx::query!(
            "UPDATE managed_resources SET deleted_at = now() - interval '14 minutes' WHERE id = $1",
            id.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let report = bare.reconcile_pass().await.unwrap();
        assert_eq!(
            (report.orphaned, report.pending),
            (0, 1),
            "the default timeout is 15 minutes: {report:?}"
        );

        sqlx::query!(
            "UPDATE managed_resources SET deleted_at = now() - interval '16 minutes' WHERE id = $1",
            id.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let report = bare.reconcile_pass().await.unwrap();
        assert_eq!((report.orphaned, report.pending), (1, 0), "{report:?}");
        assert_eq!(w.row(&id).await.state, ResourceState::Orphaned);
        assert!(
            logs.text()
                .contains("managed_resource_orphaned_without_deleter"),
            "the alert is logged"
        );

        let report = bare.reconcile_pass().await.unwrap();
        assert_eq!(
            (report.orphaned, report.pending),
            (0, 1),
            "an orphan is not orphaned again: {report:?}"
        );

        w.kind.heal_delete_on(w.deployments[0]);
        backdate_bindings(&w, id.as_str(), 24).await;
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(
            report.deleted, 1,
            "a deleter that appears later deletes the orphan: {report:?}"
        );
        assert_eq!(w.row(&id).await.state, ResourceState::Deleted);
        w.close().await;
    })
    .await;
}

/// A lost copy of a new resource of `w`'s owner on the world's first deployment, due now.
async fn lost_copy(w: &World, provider: &str) -> (ManagedId, sqlx::types::Uuid) {
    let owner = w.owner().await;
    let made = w.create(&owner, MinBindings::All, "lc").await.unwrap();
    let row = w.row(&made.record.id).await;
    let onto = {
        let snapshot = w.rig.svc.snapshot.load();
        litellm_app::router::group_deployments(&snapshot, &owner, w.group)
            .into_iter()
            .find(|d| d.id == w.deployments[0])
            .expect("the world's deployment is visible")
    };
    w.svc
        .record_lost_copy(
            &row,
            &onto,
            &ProviderResourceRef::new(provider),
            "it failed",
        )
        .await
        .unwrap();
    let id = sqlx::query_scalar!(
        "SELECT id FROM lost_provider_copies WHERE resource_id = $1",
        row.id.as_str()
    )
    .fetch_one(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
    make_due(w, id).await;
    (row.id, id)
}

async fn make_due(w: &World, id: sqlx::types::Uuid) {
    sqlx::query!(
        "UPDATE lost_provider_copies SET next_attempt_at = now() - interval '1 minute' WHERE id = $1",
        id
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
}

struct LostState {
    state: String,
    attempts: i32,
    due_later: bool,
    last_error: Option<String>,
}

async fn lost_state(w: &World, id: sqlx::types::Uuid) -> LostState {
    let r = sqlx::query!(
        r#"SELECT state, attempts, next_attempt_at > now() AS "due_later!", last_error
             FROM lost_provider_copies WHERE id = $1"#,
        id
    )
    .fetch_one(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
    LostState {
        state: r.state,
        attempts: r.attempts,
        due_later: r.due_later,
        last_error: r.last_error,
    }
}

async fn lost_audits(w: &World, resource: &ManagedId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log
            WHERE action = 'managed_resource.lost_copy_deleted' AND target_id = $1"#,
        resource.as_str()
    )
    .fetch_one(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_lost_copy_is_deleted_on_retry_once_with_one_audit_row() {
    bounded(async {
        let w = world("res_lost_copy_deleted", 1).await;
        let (resource, id) = lost_copy(&w, "lost-1").await;
        let recorded = lost_state(&w, id).await;
        assert_eq!((recorded.state.as_str(), recorded.attempts), ("pending", 1));

        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(report.lost_deleted, 1, "{report:?}");
        assert!(
            w.kind
                .deleted()
                .contains(&(w.deployments[0], "lost-1".to_owned()))
        );
        assert_eq!(lost_state(&w, id).await.state, "deleted");
        assert_eq!(lost_audits(&w, &resource).await, 1);

        make_due(&w, id).await;
        let again = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(again.lost_deleted, 0, "{again:?}");
        let tries = w
            .kind
            .deleted()
            .iter()
            .filter(|(_, provider)| provider == "lost-1")
            .count();
        assert_eq!(tries, 1, "a deleted lost copy is not tried again");
        assert_eq!(lost_audits(&w, &resource).await, 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_lost_copy_that_keeps_failing_backs_off_then_is_exhausted_with_an_alert() {
    bounded(async {
        let w = world("res_lost_copy_exhausted", 1).await;
        w.kind.fail_delete_on(w.deployments[0]);
        let (resource, id) = lost_copy(&w, "lost-2").await;

        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(
            (report.lost_deleted, report.lost_exhausted),
            (0, 0),
            "{report:?}"
        );
        let retried = lost_state(&w, id).await;
        assert_eq!((retried.state.as_str(), retried.attempts), ("pending", 2));
        assert!(retried.due_later, "the next attempt waits for the backoff");
        let message = retried.last_error.expect("the failure is recorded");
        assert!(!message.contains(LEAK), "{message}");

        sqlx::query!(
            "UPDATE lost_provider_copies SET created_at = now() - interval '8 days' WHERE id = $1",
            id
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        make_due(&w, id).await;
        let (logs, _guard) = capture_logs();
        let report = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(report.lost_exhausted, 1, "{report:?}");
        assert_eq!(lost_state(&w, id).await.state, "exhausted");
        assert!(
            logs.text().contains("lost_provider_copy_exhausted"),
            "the alert is logged"
        );
        assert_eq!(lost_audits(&w, &resource).await, 0);

        make_due(&w, id).await;
        w.kind.heal_delete_on(w.deployments[0]);
        let after = w.svc.reconcile_pass().await.unwrap();
        assert_eq!(
            after.lost_deleted, 0,
            "an exhausted copy is not retried: {after:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_lost_copy_attempt_is_claimed_once_and_a_superseded_attempt_cannot_end_it() {
    bounded(async {
        let w = world("res_lost_copy_claim", 1).await;
        let (_, id) = lost_copy(&w, "lost-3").await;
        let repo = &w.rig.resources_repo;
        let lost = litellm_infra_postgres::ids::from_uuid(id);

        let first = repo.claim_lost_copy(lost, 1).await.unwrap();
        assert_eq!(first, Some(2));
        assert_eq!(repo.claim_lost_copy(lost, 1).await.unwrap(), None);
        let newer = repo.claim_lost_copy(lost, 2).await.unwrap();
        assert_eq!(newer, Some(3));

        assert!(
            !repo
                .finish_lost_copy(lost, 2, &LostCopyEnd::Deleted)
                .await
                .unwrap()
        );
        assert_eq!(lost_state(&w, id).await.state, "pending");
        assert!(
            repo.finish_lost_copy(lost, 3, &LostCopyEnd::Deleted)
                .await
                .unwrap()
        );
        assert!(
            !repo
                .finish_lost_copy(lost, 3, &LostCopyEnd::Deleted)
                .await
                .unwrap()
        );
        assert_eq!(lost_state(&w, id).await.state, "deleted");
        w.close().await;
    })
    .await;
}
