//! Managed resources on real PostgreSQL (design §8.18.7; plan P4 Task 12): the fenced state
//! moves, the bindings the moves carry along, the keyset list, and the activation effect of the
//! settlement transaction.

use jiff::Timestamp;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{ApiKeyId, DeploymentId, InstanceId, OperationId, OrgId, TeamId, UserId};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::responses::Owner;
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_infra_postgres::resources::PgResourceRepo;
use litellm_ports::billing::{BillingError, BillingRepo, SettleEffect, SettlementBatch};
use litellm_ports::resources::{
    MetadataPatch, NewBinding, NewResource, ResourceRepo, ResourceRow, ResourceStoreError,
};
use litellm_ports::responses::SealedBytes;
use serde_json::json;
use ulid::Ulid;

use super::billing::{Ledger, settlement};
use super::bounded;

struct World {
    l: Ledger,
    repo: PgResourceRepo,
    deployments: Vec<DeploymentId>,
}

async fn world(case: &str, deployments: usize) -> World {
    let l = Ledger::open(case, 8).await;
    let mut ids = Vec::new();
    for _ in 0..deployments {
        ids.push(l.deployment().await);
    }
    let repo = PgResourceRepo::new(&l.pools);
    World {
        l,
        repo,
        deployments: ids,
    }
}

impl World {
    fn owner(&self) -> Owner {
        Owner {
            org: OrgId::new(self.l.tenant.org),
            team: TeamId::new(self.l.tenant.team),
            user: Some(UserId::new(self.l.tenant.user)),
            service_account: None,
        }
    }

    fn new_resource(&self, required: u32) -> NewResource {
        NewResource {
            id: ManagedId::generate("file", Ulid::new()).unwrap(),
            internal_id: Ulid::new(),
            kind: "file".to_owned(),
            parent: None,
            owner: self.owner(),
            key: ApiKeyId::new(self.l.tenant.key),
            placement: vec![self.l.group],
            min: MinBindings::All,
            required,
            purpose: None,
            metadata: json!({}),
            bytes: Some(3),
            expires_at: None,
        }
    }

    async fn insert(&self, required: u32) -> ManagedId {
        let resource = self.new_resource(required);
        let id = resource.id.clone();
        self.repo.insert(resource).await.unwrap();
        id
    }

    async fn bind(&self, id: &ManagedId, deployment: DeploymentId, state: BindingState) {
        self.repo
            .put_binding(NewBinding {
                resource: id.clone(),
                deployment,
                provider_ref: SealedBytes::new(vec![7, 7]),
                state,
                last_error: None,
            })
            .await
            .unwrap();
    }

    async fn row(&self, id: &ManagedId) -> ResourceRow {
        self.repo.get(id).await.unwrap().unwrap()
    }

    async fn close(self) {
        self.l.close().await;
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn transition_is_fenced_by_state_and_version_and_carries_the_bindings() {
    bounded(async {
        let w = world("res_pg_transition", 3).await;
        let id = w.insert(2).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        w.bind(&id, w.deployments[1], BindingState::Active).await;
        w.bind(&id, w.deployments[2], BindingState::Failed).await;
        let row = w.row(&id).await;
        assert_eq!(
            (row.state, row.version, row.deleted_at),
            (ResourceState::Creating, 1, None)
        );

        assert!(
            !w.repo
                .transition(&id, ResourceState::Creating, ResourceState::Active, 9)
                .await
                .unwrap(),
            "stale version"
        );
        assert!(
            !w.repo
                .transition(&id, ResourceState::Active, ResourceState::Deleting, 1)
                .await
                .unwrap(),
            "wrong state"
        );
        assert!(
            w.repo
                .transition(&id, ResourceState::Creating, ResourceState::Deleting, 1)
                .await
                .unwrap()
        );
        let moved = w.row(&id).await;
        assert_eq!((moved.state, moved.version), (ResourceState::Deleting, 2));
        assert!(moved.deleted_at.is_some(), "the hide time is stamped");
        let states: Vec<_> = w
            .repo
            .bindings(&id)
            .await
            .unwrap()
            .into_iter()
            .map(|b| (b.deployment, b.state, b.attempts))
            .collect();
        let of = |d: DeploymentId| states.iter().find(|s| s.0 == d).unwrap().1;
        assert_eq!(of(w.deployments[0]), BindingState::Deleting);
        assert_eq!(of(w.deployments[1]), BindingState::Deleting);
        assert_eq!(
            of(w.deployments[2]),
            BindingState::Deleted,
            "a copy that never existed needs no deletion"
        );
        assert!(
            !w.repo
                .transition(&id, ResourceState::Creating, ResourceState::Deleting, 1)
                .await
                .unwrap(),
            "a second writer of the same event loses"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bindings_are_replaced_per_deployment_and_claims_are_counted() {
    bounded(async {
        let w = world("res_pg_bindings", 2).await;
        let a = w.insert(1).await;
        let b = w.insert(1).await;
        w.bind(&a, w.deployments[0], BindingState::Failed).await;
        w.bind(&a, w.deployments[0], BindingState::Active).await;
        w.bind(&b, w.deployments[1], BindingState::Active).await;
        let rows = w.repo.bindings_of(&[a.clone(), b.clone()]).await.unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            w.repo.bindings(&a).await.unwrap()[0].state,
            BindingState::Active
        );
        assert_eq!(
            w.repo.claim_binding(&a, w.deployments[0], 0).await.unwrap(),
            None,
            "only a deleting binding can be claimed"
        );
        assert!(
            w.repo
                .transition(&a, ResourceState::Creating, ResourceState::Active, 1)
                .await
                .unwrap()
        );
        assert!(
            w.repo
                .transition(&a, ResourceState::Active, ResourceState::Deleting, 2)
                .await
                .unwrap()
        );
        assert_eq!(
            w.repo.claim_binding(&a, w.deployments[0], 0).await.unwrap(),
            Some(1)
        );
        w.bind(&a, w.deployments[0], BindingState::Deleting).await;
        assert_eq!(
            w.repo.bindings(&a).await.unwrap()[0].attempts,
            1,
            "a rewrite keeps the attempt count"
        );
        assert!(w.repo.bindings_of(&[]).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn adopt_binding_writes_only_for_an_active_resource_and_never_over_a_live_binding() {
    bounded(async {
        let w = world("res_pg_adopt", 3).await;
        let id = w.insert(1).await;
        let adopt = |deployment: DeploymentId, tag: u8, state: BindingState| {
            let repo = w.repo.clone();
            let id = id.clone();
            async move {
                repo.adopt_binding(NewBinding {
                    resource: id,
                    deployment,
                    provider_ref: SealedBytes::new(vec![tag]),
                    state,
                    last_error: None,
                })
                .await
                .unwrap()
            }
        };
        assert!(
            !adopt(w.deployments[0], 1, BindingState::Active).await,
            "a creating resource takes no adopted copy"
        );
        assert!(w.repo.bindings(&id).await.unwrap().is_empty());

        assert!(
            w.repo
                .transition(&id, ResourceState::Creating, ResourceState::Active, 1)
                .await
                .unwrap()
        );
        assert!(adopt(w.deployments[0], 1, BindingState::Active).await);
        assert!(
            !adopt(w.deployments[0], 2, BindingState::Active).await,
            "a live binding is never replaced"
        );
        let first = w.repo.bindings(&id).await.unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].provider_ref.as_slice(), &[1]);

        w.bind(&id, w.deployments[1], BindingState::Failed).await;
        assert!(
            adopt(w.deployments[1], 3, BindingState::Active).await,
            "a failed binding is replaced"
        );
        w.bind(&id, w.deployments[2], BindingState::Deleting).await;
        assert!(
            !adopt(w.deployments[2], 4, BindingState::Active).await,
            "a binding being deleted is left to its deletion"
        );
        let rows = w.repo.bindings(&id).await.unwrap();
        let of = |d: DeploymentId| rows.iter().find(|b| b.deployment == d).unwrap();
        assert_eq!(of(w.deployments[1]).state, BindingState::Active);
        assert_eq!(of(w.deployments[1]).provider_ref.as_slice(), &[3]);
        assert_eq!(of(w.deployments[2]).state, BindingState::Deleting);
        assert_eq!(of(w.deployments[2]).provider_ref.as_slice(), &[7, 7]);

        let other = w.insert(1).await;
        w.repo
            .transition(&other, ResourceState::Creating, ResourceState::Active, 1)
            .await
            .unwrap();
        w.repo
            .transition(&other, ResourceState::Active, ResourceState::Deleting, 2)
            .await
            .unwrap();
        let late = w
            .repo
            .adopt_binding(NewBinding {
                resource: other.clone(),
                deployment: w.deployments[0],
                provider_ref: SealedBytes::new(vec![9]),
                state: BindingState::Active,
                last_error: None,
            })
            .await
            .unwrap();
        assert!(!late, "a resource that is being deleted takes no new copy");
        assert!(w.repo.bindings(&other).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_adopters_of_one_deployment_leave_one_binding_and_one_winner() {
    bounded(async {
        let w = world("res_pg_adopt_race", 1).await;
        let id = w.insert(1).await;
        w.repo
            .transition(&id, ResourceState::Creating, ResourceState::Active, 1)
            .await
            .unwrap();
        let attempt = |tag: u8| {
            w.repo.adopt_binding(NewBinding {
                resource: id.clone(),
                deployment: w.deployments[0],
                provider_ref: SealedBytes::new(vec![tag]),
                state: BindingState::Active,
                last_error: None,
            })
        };
        let (a, b) = tokio::join!(attempt(1), attempt(2));
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!(a ^ b, "exactly one adopter wins: {a} {b}");
        let rows = w.repo.bindings(&id).await.unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].provider_ref.as_slice(), &[if a { 1 } else { 2 }]);
        w.close().await;
    })
    .await;
}
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn list_pages_by_id_and_shows_only_creating_and_active() {
    bounded(async {
        let w = world("res_pg_list", 1).await;
        let mut ids = Vec::new();
        for _ in 0..4 {
            ids.push(w.insert(1).await);
        }
        ids.sort();
        w.repo
            .transition(&ids[0], ResourceState::Creating, ResourceState::Deleting, 1)
            .await
            .unwrap();
        let team = TeamId::new(w.l.tenant.team);
        let page = w.repo.list(team, "file", None, 2).await.unwrap();
        assert_eq!(
            page.iter().map(|r| r.id.clone()).collect::<Vec<_>>(),
            vec![ids[1].clone(), ids[2].clone()]
        );
        let next = w.repo.list(team, "file", Some(&ids[2]), 10).await.unwrap();
        assert_eq!(
            next.iter().map(|r| r.id.clone()).collect::<Vec<_>>(),
            vec![ids[3].clone()]
        );
        assert!(
            w.repo
                .list(team, "container", None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            w.repo
                .list(TeamId::new(Ulid::new()), "file", None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn patch_is_fenced_by_version() {
    bounded(async {
        let w = world("res_pg_patch", 1).await;
        let id = w.insert(1).await;
        let patch = MetadataPatch {
            metadata: Some(json!({"a": 1})),
            expires_at: Some(Some(Timestamp::from_second(4_000_000_000).unwrap())),
        };
        assert!(!w.repo.patch(&id, 5, &patch).await.unwrap());
        assert!(w.repo.patch(&id, 1, &patch).await.unwrap());
        let row = w.row(&id).await;
        assert_eq!((row.metadata, row.version), (json!({"a": 1}), 2));
        assert_eq!(
            row.expires_at,
            Some(Timestamp::from_second(4_000_000_000).unwrap())
        );
        let clear = MetadataPatch {
            metadata: None,
            expires_at: Some(None),
        };
        assert!(w.repo.patch(&id, 2, &clear).await.unwrap());
        let row = w.row(&id).await;
        assert_eq!((row.metadata, row.expires_at), (json!({"a": 1}), None));
        w.close().await;
    })
    .await;
}

async fn dispatched(w: &World) -> (OperationId, litellm_ports::billing::Lease) {
    let op =
        w.l.repo
            .admit(w.l.batch(Vec::new(), "0.05"))
            .await
            .unwrap()
            .ops[0]
            .id;
    let lease =
        w.l.repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
    (op, lease)
}

async fn settle_activating(
    w: &World,
    op: OperationId,
    lease: litellm_ports::billing::Lease,
    id: &ManagedId,
) -> Result<(), BillingError> {
    w.l.repo
        .settle(SettlementBatch {
            lease: Some(lease),
            items: vec![settlement(
                &w.l,
                op,
                Money::ZERO,
                SettlementBasis::Authoritative,
            )],
            release: Vec::new(),
            effects: vec![SettleEffect::ActivateResource {
                op,
                resource: id.clone(),
            }],
        })
        .await
        .map(drop)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activate_resource_commits_with_the_settlement() {
    bounded(async {
        let w = world("res_pg_activate", 2).await;
        let id = w.insert(2).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        w.bind(&id, w.deployments[1], BindingState::Active).await;
        let (op, lease) = dispatched(&w).await;
        settle_activating(&w, op, lease, &id).await.unwrap();
        let row = w.row(&id).await;
        assert_eq!((row.state, row.version), (ResourceState::Active, 2));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activation_needs_the_minimum_of_active_bindings() {
    bounded(async {
        let w = world("res_pg_activate_min", 2).await;
        let id = w.insert(2).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        w.bind(&id, w.deployments[1], BindingState::Failed).await;
        let (op, lease) = dispatched(&w).await;
        settle_activating(&w, op, lease, &id).await.unwrap();
        assert_eq!(
            w.row(&id).await.state,
            ResourceState::Creating,
            "one copy of two is not enough"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cancelled_operation_never_activates_a_resource() {
    bounded(async {
        let w = world("res_pg_activate_cancelled", 1).await;
        let id = w.insert(1).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        let op =
            w.l.repo
                .admit(w.l.batch(Vec::new(), "0.05"))
                .await
                .unwrap()
                .ops[0]
                .id;
        w.l.repo.abort_before_dispatch(&[op]).await.unwrap();
        w.l.repo
            .apply_effects(vec![SettleEffect::ActivateResource {
                op,
                resource: id.clone(),
            }])
            .await
            .unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Creating);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deleted_resource_is_not_resurrected_by_a_late_activation() {
    bounded(async {
        let w = world("res_pg_activate_late", 1).await;
        let id = w.insert(1).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        assert!(
            w.repo
                .transition(&id, ResourceState::Creating, ResourceState::Deleting, 1)
                .await
                .unwrap()
        );
        let (op, lease) = dispatched(&w).await;
        settle_activating(&w, op, lease, &id).await.unwrap();
        assert_eq!(w.row(&id).await.state, ResourceState::Deleting);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activation_rolls_back_with_a_failed_settlement() {
    bounded(async {
        let w = world("res_pg_activate_rollback", 1).await;
        let id = w.insert(1).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        let (op, lease) = dispatched(&w).await;
        sqlx::query!(
            "CREATE FUNCTION fail_settled() RETURNS trigger LANGUAGE plpgsql AS \
             $$ BEGIN IF NEW.state = 'settled' THEN RAISE EXCEPTION 'injected'; END IF; \
             RETURN NEW; END $$"
        )
        .execute(&w.l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER fail_settled BEFORE UPDATE ON billing_operations \
             FOR EACH ROW EXECUTE FUNCTION fail_settled()"
        )
        .execute(&w.l.pool)
        .await
        .unwrap();
        assert!(settle_activating(&w, op, lease, &id).await.is_err());
        assert_eq!(w.row(&id).await.state, ResourceState::Creating);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_activation_naming_an_operation_outside_the_batch_is_refused() {
    bounded(async {
        let w = world("res_pg_activate_foreign_op", 1).await;
        let id = w.insert(1).await;
        w.bind(&id, w.deployments[0], BindingState::Active).await;
        let (op, lease) = dispatched(&w).await;
        let stranger = OperationId::new(Ulid::new());
        let refused =
            w.l.repo
                .settle(SettlementBatch {
                    lease: Some(lease),
                    items: vec![settlement(
                        &w.l,
                        op,
                        Money::ZERO,
                        SettlementBasis::Authoritative,
                    )],
                    release: Vec::new(),
                    effects: vec![SettleEffect::ActivateResource {
                        op: stranger,
                        resource: id.clone(),
                    }],
                })
                .await;
        assert!(
            matches!(refused, Err(BillingError::InvalidBatch(_))),
            "{refused:?}"
        );
        assert_eq!(w.row(&id).await.state, ResourceState::Creating);
        w.close().await;
    })
    .await;
}

impl World {
    fn file_attachment(&self, store: &ManagedId, file: &ManagedId) -> NewResource {
        NewResource {
            kind: "vector_store_file".to_owned(),
            id: ManagedId::generate("vsf", Ulid::new()).unwrap(),
            parent: Some(store.clone()),
            metadata: json!({ "file_id": file.to_string() }),
            ..self.new_resource(1)
        }
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn one_file_is_attached_to_a_store_once_until_its_attachment_is_released() {
    bounded(async {
        let w = world("res_pg_vs_file_unique", 1).await;
        let store = w.insert(1).await;
        let file = w.insert(1).await;
        let other_file = w.insert(1).await;
        let other_store = w.insert(1).await;

        let first = w.file_attachment(&store, &file);
        let first_id = first.id.clone();
        w.repo.insert(first).await.unwrap();

        let duplicate = w.repo.insert(w.file_attachment(&store, &file)).await;
        assert!(
            matches!(duplicate, Err(ResourceStoreError::Duplicate)),
            "{duplicate:?}"
        );
        w.repo
            .insert(w.file_attachment(&store, &other_file))
            .await
            .unwrap();
        w.repo
            .insert(w.file_attachment(&other_store, &file))
            .await
            .unwrap();

        assert!(
            w.repo
                .transition(
                    &first_id,
                    ResourceState::Creating,
                    ResourceState::Deleting,
                    1
                )
                .await
                .unwrap()
        );
        w.repo
            .insert(w.file_attachment(&store, &file))
            .await
            .unwrap();
        w.close().await;
    })
    .await;
}
