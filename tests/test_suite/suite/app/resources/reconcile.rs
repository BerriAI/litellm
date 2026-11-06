use std::time::Duration;

use litellm_app::resources::ResourcesConfig;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::UserId;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_ports::resources::ResourceRepo;
use ulid::Ulid;

use super::{LEAK, World, world, world_with};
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
