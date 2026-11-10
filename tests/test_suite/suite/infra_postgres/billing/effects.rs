//! Typed effects of the admission and settlement transactions on real PostgreSQL (design §8.15
//! deletion boundary, §4.2 steps 5 and 8, §8.7.1; plan P4 Task 6): the parent response lock of a
//! continuation, the queued row of a background response, the response saved with its
//! settlement, and the `response_saved` flag that keeps a late settlement from reviving a
//! response that was deleted or swept.

use jiff::{SignedDuration, Timestamp};
use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{InstanceId, OperationId, ResponseId, TeamId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::responses::{ItemHash, ResponseProtocol, Viewer};
use litellm_domain::state::response::ResponseState;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::responses::PgResponseRepo;
use litellm_ports::billing::{
    AdmissionBatch, AdmitEffect, AdmitEffectResult, AdmitError, BillingRepo, EffectError, Lease,
    ParentSnapshot, SettleEffect, SettlementBatch,
};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_ports::responses::{
    DeleteOutcome, NewResponseRow, ResponseRecord, ResponseRepo, SealedBytes,
};
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use ulid::Ulid;

use super::{
    Ledger, Table, bounded, counted, dec, monthly, settle_item, settlement, statement_counts,
};
use crate::support::wait_for_lock_waiters;

const POOL: u32 = 8;

fn now() -> Timestamp {
    Timestamp::from_microsecond(Timestamp::now().as_microsecond()).unwrap()
}

fn later(hours: i64) -> Timestamp {
    now()
        .checked_add(SignedDuration::from_hours(hours))
        .unwrap()
}

fn new_id() -> ResponseId {
    ResponseId::from_ulid(Ulid::new())
}

/// A lease for a job that was never elected, so its epoch is the 0 the fence expects.
fn leader() -> LeaderLease {
    LeaderLease {
        job: JobName("responses_cleanup"),
        epoch: LeaderEpoch(0),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

fn viewer(t: FixtureIds) -> Viewer {
    Viewer {
        org: litellm_domain::ids::OrgId::new(t.org),
        team: TeamId::new(t.team),
        user: Some(UserId::new(t.user)),
        service_account: None,
        grants: Vec::new(),
    }
}

fn lock(parent: ResponseId, viewer: &Viewer) -> AdmitEffect {
    AdmitEffect::LockParentResponse {
        id: parent,
        viewer: viewer.clone(),
    }
}

fn with_effects(mut batch: AdmissionBatch, effects: Vec<AdmitEffect>) -> AdmissionBatch {
    batch.effects = effects;
    batch
}

fn record(l: &Ledger, status: ResponseState) -> ResponseRecord {
    ResponseRecord {
        id: new_id(),
        team: TeamId::new(l.tenant.team),
        user: Some(UserId::new(l.tenant.user)),
        service_account: None,
        key: litellm_domain::ids::ApiKeyId::new(l.tenant.key),
        model_group: l.group,
        origin_deployment: None,
        previous_response: None,
        depth: 0,
        protocol: ResponseProtocol::Responses,
        background: false,
        status,
        input_snapshot: Vec::new(),
        output_items: Vec::new(),
        envelope: SealedBytes::new(vec![1, 2, 3]),
        usage: None,
        created_at: now(),
        expires_at: later(24),
    }
}

fn queued_row(l: &Ledger) -> NewResponseRow {
    NewResponseRow {
        id: new_id(),
        team: TeamId::new(l.tenant.team),
        user: Some(UserId::new(l.tenant.user)),
        service_account: None,
        key: litellm_domain::ids::ApiKeyId::new(l.tenant.key),
        model_group: l.group,
        previous_response: None,
        depth: 0,
        protocol: ResponseProtocol::Responses,
        input_snapshot: vec![ItemHash::of(b"queued input")],
        envelope: litellm_ports::responses::SealedBytes::new(b"queued".to_vec()),
        created_at: now(),
        expires_at: later(24),
    }
}

/// A ledger with its model group row created, and the response repository over the same pools.
async fn open(case: &str) -> (Ledger, PgResponseRepo) {
    let l = Ledger::open(case, POOL).await;
    l.deployment().await;
    let repo = PgResponseRepo::new(&l.pools);
    (l, repo)
}

async fn completed_parent(l: &Ledger, repo: &PgResponseRepo) -> ResponseId {
    let parent = record(l, ResponseState::Completed);
    repo.persist_terminal(&parent).await.unwrap();
    parent.id
}

/// `(status, background)` of a response row.
async fn response(l: &Ledger, id: &ResponseId) -> Option<(String, bool)> {
    sqlx::query!(
        "SELECT status, background FROM responses WHERE id = $1",
        id.to_string()
    )
    .fetch_optional(&l.pool)
    .await
    .unwrap()
    .map(|r| (r.status, r.background))
}

async fn responses(l: &Ledger) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM responses"#)
        .fetch_one(&l.pool)
        .await
        .unwrap()
}

async fn response_saved(l: &Ledger, op: OperationId) -> bool {
    sqlx::query_scalar!(
        "SELECT response_saved FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

/// A dispatched operation of a new request and its lease.
async fn dispatched(l: &Ledger) -> (OperationId, Lease) {
    let op = l.repo.admit(l.batch(Vec::new(), "0.05")).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

fn save(op: OperationId, record: &ResponseRecord) -> SettleEffect {
    SettleEffect::SaveResponse {
        op,
        record: Box::new(record.clone()),
    }
}

async fn settle_saving(l: &Ledger, op: OperationId, lease: Lease, record: &ResponseRecord) {
    l.repo
        .settle(SettlementBatch {
            lease: Some(lease),
            items: vec![settlement(
                l,
                op,
                Money::ZERO,
                SettlementBasis::Authoritative,
            )],
            release: Vec::new(),
            effects: vec![save(op, record)],
        })
        .await
        .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parent_lock_refuses_continuation_after_committed_delete() {
    bounded(async {
        let (l, repo) = open("effects_parent_deleted").await;
        let parent = completed_parent(&l, &repo).await;
        let v = viewer(l.tenant);

        let first = l
            .repo
            .admit(with_effects(
                l.batch(Vec::new(), "0.05"),
                vec![lock(parent, &v)],
            ))
            .await
            .unwrap();
        assert!(matches!(
            first.effects[..],
            [AdmitEffectResult::ParentLocked(ParentSnapshot {
                depth: 0,
                ..
            })]
        ));

        assert_eq!(
            repo.soft_delete(&parent, &v, now()).await.unwrap(),
            DeleteOutcome::Deleted
        );
        let operations = l.count(Table::Operations).await;
        let refused = l
            .repo
            .admit(with_effects(
                l.batch(Vec::new(), "0.05"),
                vec![lock(parent, &v)],
            ))
            .await
            .unwrap_err();
        assert_eq!(refused, AdmitError::Effect(EffectError::ParentNotFound));
        assert_eq!(l.count(Table::Operations).await, operations);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parent_lock_answers_not_found_alike_for_foreign_expired_and_missing() {
    bounded(async {
        let (l, repo) = open("effects_parent_uniform").await;
        let other = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        let mine = completed_parent(&l, &repo).await;
        let mut expired = record(&l, ResponseState::Completed);
        expired.created_at = later(-48);
        expired.expires_at = later(-1);
        repo.persist_terminal(&expired).await.unwrap();

        let cases = [
            ("foreign team", mine, viewer(other)),
            ("expired", expired.id, viewer(l.tenant)),
            ("missing", new_id(), viewer(l.tenant)),
        ];
        for (name, parent, v) in cases {
            let refused = l
                .repo
                .admit(with_effects(
                    l.batch(Vec::new(), "0.05"),
                    vec![lock(parent, &v)],
                ))
                .await
                .unwrap_err();
            assert_eq!(
                refused,
                AdmitError::Effect(EffectError::ParentNotFound),
                "{name}"
            );
        }
        assert_eq!(l.count(Table::Operations).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parent_lock_makes_delete_wait_for_running_admission() {
    bounded(async {
        let (l, repo) = open("effects_delete_waits").await;
        let parent = completed_parent(&l, &repo).await;
        let v = viewer(l.tenant);
        let budgets = || vec![l.budget(ScopeKind::Team, monthly("10.00"))];
        l.repo.admit(l.batch(budgets(), "0.05")).await.unwrap();

        let mut blocker = l.pool.begin().await.unwrap();
        sqlx::query!("SELECT id FROM budget_accounts FOR UPDATE")
            .fetch_all(&mut *blocker)
            .await
            .unwrap();
        let admission = tokio::spawn({
            let ledger = l.repo.clone();
            let batch = with_effects(l.batch(budgets(), "0.05"), vec![lock(parent, &v)]);
            async move { ledger.admit(batch).await }
        });
        wait_for_lock_waiters(&l.pool, 1).await;
        let delete = tokio::spawn({
            let repo = repo.clone();
            let v = v.clone();
            async move { repo.soft_delete(&parent, &v, now()).await }
        });
        wait_for_lock_waiters(&l.pool, 2).await;
        assert!(
            !delete.is_finished(),
            "a delete must wait for an admission that holds the parent"
        );

        blocker.commit().await.unwrap();
        let admitted = admission.await.unwrap().unwrap();
        assert!(matches!(
            admitted.effects[..],
            [AdmitEffectResult::ParentLocked(_)]
        ));
        assert_eq!(delete.await.unwrap().unwrap(), DeleteOutcome::Deleted);
        assert_eq!(l.count(Table::Operations).await, 2);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn parent_not_completed_refuses_admission_and_rolls_back_reservations() {
    bounded(async {
        let (l, repo) = open("effects_parent_not_completed").await;
        let v = viewer(l.tenant);
        let failed = record(&l, ResponseState::Failed);
        repo.persist_terminal(&failed).await.unwrap();
        let queued = queued_row(&l);
        l.repo
            .admit(with_effects(
                l.batch(Vec::new(), "0.05"),
                vec![AdmitEffect::InsertQueuedResponse(Box::new(queued.clone()))],
            ))
            .await
            .unwrap();
        let operations = l.count(Table::Operations).await;

        for parent in [failed.id, queued.id] {
            let batch = with_effects(
                l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.05"),
                vec![lock(parent, &v)],
            );
            assert_eq!(
                l.repo.admit(batch).await.unwrap_err(),
                AdmitError::Effect(EffectError::ParentNotCompleted)
            );
        }
        assert_eq!(l.count(Table::Operations).await, operations);
        assert_eq!(l.count(Table::Reservations).await, 0);
        assert_eq!(l.count(Table::Accounts).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn queued_response_row_commits_with_admission() {
    bounded(async {
        let (l, _) = open("effects_queued_commits").await;
        let row = queued_row(&l);
        let admitted = l
            .repo
            .admit(with_effects(
                l.batch(Vec::new(), "0.05"),
                vec![AdmitEffect::InsertQueuedResponse(Box::new(row.clone()))],
            ))
            .await
            .unwrap();
        assert_eq!(
            admitted.effects,
            vec![AdmitEffectResult::QueuedInserted { inserted: true }]
        );
        assert_eq!(
            response(&l, &row.id).await,
            Some(("queued".to_owned(), true))
        );
        assert_eq!(l.count(Table::Operations).await, 1);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn queued_response_insert_is_idempotent_on_replayed_admission() {
    bounded(async {
        let (l, _) = open("effects_queued_replay").await;
        let row = queued_row(&l);
        let batch = with_effects(
            l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.05"),
            vec![AdmitEffect::InsertQueuedResponse(Box::new(row.clone()))],
        );
        l.repo.admit(batch.clone()).await.unwrap();
        let again = l.repo.admit(batch).await.unwrap();
        assert!(again.ops[0].replayed);
        assert_eq!(
            again.effects,
            vec![AdmitEffectResult::QueuedInserted { inserted: false }]
        );
        assert_eq!(responses(&l).await, 1);
        assert_eq!(l.count(Table::Operations).await, 1);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn effect_failure_rolls_back_the_whole_admission() {
    bounded(async {
        let (l, _) = open("effects_admission_rollback").await;
        let v = viewer(l.tenant);
        let row = queued_row(&l);
        let batch = with_effects(
            l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.05"),
            vec![
                AdmitEffect::InsertQueuedResponse(Box::new(row.clone())),
                lock(new_id(), &v),
            ],
        );
        assert_eq!(
            l.repo.admit(batch).await.unwrap_err(),
            AdmitError::Effect(EffectError::ParentNotFound)
        );
        assert_eq!(
            response(&l, &row.id).await,
            None,
            "the queued row rolled back"
        );
        assert_eq!(l.count(Table::Operations).await, 0);
        assert_eq!(l.count(Table::Reservations).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn effects_without_operations_are_refused() {
    bounded(async {
        let (l, _) = open("effects_without_operations").await;
        let mut batch = l.batch(Vec::new(), "0.05");
        batch.ops.clear();
        batch.effects = vec![AdmitEffect::InsertQueuedResponse(Box::new(queued_row(&l)))];
        assert_eq!(
            l.repo.admit(batch).await.unwrap_err(),
            AdmitError::InvalidBatch("effects need operations")
        );
        assert_eq!(responses(&l).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn save_response_commits_with_settlement() {
    bounded(async {
        let (l, _) = open("effects_save_commits").await;
        let (op, lease) = dispatched(&l).await;
        let saved = record(&l, ResponseState::Completed);
        settle_saving(&l, op, lease, &saved).await;
        assert_eq!(l.state(op).await, "settled");
        assert!(response_saved(&l, op).await);
        assert_eq!(
            response(&l, &saved.id).await,
            Some(("completed".to_owned(), false))
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rollback_discards_the_saved_response() {
    bounded(async {
        let (l, _) = open("effects_save_rollback").await;
        let (op, lease) = dispatched(&l).await;
        sqlx::query!(
            "CREATE FUNCTION fail_settled() RETURNS trigger LANGUAGE plpgsql AS \
             $$ BEGIN IF NEW.state = 'settled' THEN RAISE EXCEPTION 'injected'; END IF; \
             RETURN NEW; END $$"
        )
        .execute(&l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER fail_settled BEFORE UPDATE ON billing_operations \
             FOR EACH ROW EXECUTE FUNCTION fail_settled()"
        )
        .execute(&l.pool)
        .await
        .unwrap();

        let unsaved = record(&l, ResponseState::Completed);
        let failed = l
            .repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    op,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
                release: Vec::new(),
                effects: vec![save(op, &unsaved)],
            })
            .await;
        assert!(failed.is_err(), "{failed:?}");
        assert_eq!(l.state(op).await, "dispatched");
        assert!(!response_saved(&l, op).await);
        assert_eq!(response(&l, &unsaved.id).await, None);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn late_settlement_does_not_resurrect_deleted_response() {
    bounded(async {
        let (l, repo) = open("effects_no_resurrection").await;
        let (op, lease) = dispatched(&l).await;
        let saved = record(&l, ResponseState::Completed);
        settle_saving(&l, op, lease, &saved).await;
        let v = viewer(l.tenant);
        assert_eq!(
            repo.soft_delete(&saved.id, &v, now()).await.unwrap(),
            DeleteOutcome::Deleted
        );
        assert_eq!(repo.sweep_expired(&leader(), 10, now()).await.unwrap(), 1);
        assert_eq!(response(&l, &saved.id).await, None);

        l.repo.apply_effects(vec![save(op, &saved)]).await.unwrap();
        assert_eq!(response(&l, &saved.id).await, None, "apply_effects");

        l.repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    op,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
                release: Vec::new(),
                effects: vec![save(op, &saved)],
            })
            .await
            .unwrap();
        assert_eq!(
            response(&l, &saved.id).await,
            None,
            "a settled operation read back"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn already_saved_operation_skips_effect() {
    bounded(async {
        let (l, _) = open("effects_already_saved").await;
        let (op, lease) = dispatched(&l).await;
        let first = record(&l, ResponseState::Completed);
        settle_saving(&l, op, lease, &first).await;

        let second = record(&l, ResponseState::Completed);
        l.repo.apply_effects(vec![save(op, &second)]).await.unwrap();
        assert_eq!(response(&l, &second.id).await, None);
        assert_eq!(responses(&l).await, 1);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn effect_naming_an_operation_outside_the_batch_is_refused() {
    bounded(async {
        let (l, _) = open("effects_outside_batch").await;
        let (op, lease) = dispatched(&l).await;
        let (stranger, _) = dispatched(&l).await;
        let unsaved = record(&l, ResponseState::Completed);
        let refused = l
            .repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    op,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
                release: Vec::new(),
                effects: vec![save(stranger, &unsaved)],
            })
            .await
            .unwrap_err();
        assert_eq!(
            refused,
            litellm_ports::billing::BillingError::InvalidBatch(
                "an effect names an operation outside the batch"
            )
        );
        assert_eq!(l.state(op).await, "dispatched");
        assert_eq!(responses(&l).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn apply_effects_saves_for_an_uncertain_operation_without_settling_it() {
    bounded(async {
        let (l, _) = open("effects_uncertain").await;
        let budgets = vec![l.budget(ScopeKind::Team, monthly("10.00"))];
        let op = l.repo.admit(l.batch(budgets, "0.05")).await.unwrap().ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        settle_item(
            &l,
            Some(lease),
            settlement(&l, op, Money::ZERO, SettlementBasis::Unknown),
        )
        .await
        .unwrap();
        assert_eq!(l.state(op).await, "uncertain");

        let saved = record(&l, ResponseState::Completed);
        l.repo.apply_effects(vec![save(op, &saved)]).await.unwrap();
        assert_eq!(l.state(op).await, "uncertain");
        assert_eq!(
            l.reserved(ScopeKind::Team).await,
            dec("0.05"),
            "the reservation is kept"
        );
        assert!(response_saved(&l, op).await);
        assert_eq!(
            response(&l, &saved.id).await,
            Some(("completed".to_owned(), false))
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_without_effects_matches_p3_behaviour() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("effects_p3_behaviour", 2).await;
        let budgets = vec![
            l.budget(ScopeKind::Key, monthly("10.00")),
            l.budget(ScopeKind::Team, monthly("10.00")),
        ];
        let admitted = l.repo.admit(l.batch(budgets, "0.50")).await.unwrap();
        let op = admitted.ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        settle_item(
            &l,
            Some(lease),
            settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative),
        )
        .await
        .unwrap();
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![counted(5, 1)]
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(5, 2)]
        );
        assert!(statement_counts(&cap, "billing.effects_txn").is_empty());
        assert!(!response_saved(&l, op).await);
        assert_eq!(responses(&l).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn effects_run_before_the_account_lock() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("effects_before_lock", 2).await;
        l.deployment().await;
        let repo = PgResponseRepo::new(&l.pools);
        let parent = completed_parent(&l, &repo).await;
        let v = viewer(l.tenant);
        let budgets = || {
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ]
        };
        let admitted = l
            .repo
            .admit(with_effects(
                l.batch(budgets(), "0.50"),
                vec![lock(parent, &v)],
            ))
            .await
            .unwrap();
        let op = admitted.ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        settle_saving(&l, op, lease, &record(&l, ResponseState::Completed)).await;
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![counted(6, 1)],
            "one more statement, none of them after the account lock"
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(8, 2)],
            "three more statements, none of them after the account lock"
        );
        l.close().await;
    })
    .await;
}

async fn credential(l: &Ledger, name: &str) -> litellm_domain::ids::CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id) \
         VALUES ($1, $2, 'api_key', $3, $3, 'test-kek')",
        to_uuid(id),
        name,
        &[0u8][..]
    )
    .execute(&l.pool)
    .await
    .unwrap();
    litellm_domain::ids::CredentialId::new(id)
}

fn conversation(
    l: &Ledger,
    id: &str,
    credential: litellm_domain::ids::CredentialId,
) -> SettleEffect {
    SettleEffect::RecordConversation(Box::new(litellm_ports::responses::ConversationRecord {
        id: id.to_owned(),
        team: TeamId::new(l.tenant.team),
        user: Some(UserId::new(l.tenant.user)),
        service_account: None,
        credential,
    }))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn first_use_of_a_conversation_is_recorded_and_never_rewritten() {
    bounded(async {
        let (l, repo) = open("effects_conversation").await;
        assert_eq!(repo.get_conversation("conv_1").await.unwrap(), None);
        let first = credential(&l, "first").await;
        let second = credential(&l, "second").await;

        l.repo
            .apply_effects(vec![conversation(&l, "conv_1", first)])
            .await
            .unwrap();
        l.repo
            .apply_effects(vec![conversation(&l, "conv_1", second)])
            .await
            .unwrap();

        let row = repo.get_conversation("conv_1").await.unwrap().unwrap();
        assert_eq!(row.credential, first, "a later use rewrote the pin");
        assert_eq!(row.owner.team, TeamId::new(l.tenant.team));
        assert_eq!(row.owner.user, Some(UserId::new(l.tenant.user)));
        assert_eq!(repo.get_conversation("conv_2").await.unwrap(), None);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn conversation_record_commits_with_the_settlement() {
    bounded(async {
        let (l, repo) = open("effects_conversation_tx").await;
        let (op, lease) = dispatched(&l).await;
        let credential = credential(&l, "pinned").await;
        l.repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    op,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
                release: Vec::new(),
                effects: vec![conversation(&l, "conv_tx", credential)],
            })
            .await
            .unwrap();
        assert!(repo.get_conversation("conv_tx").await.unwrap().is_some());
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bind_response_marks_the_operations_and_identifies_the_in_flight_resource() {
    bounded(async {
        let (l, repo) = open("effects_bind_response").await;
        let id = new_id();
        let admitted = l
            .repo
            .admit(with_effects(
                l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.05"),
                vec![AdmitEffect::BindResponse { id }],
            ))
            .await
            .unwrap();
        assert_eq!(admitted.effects, vec![AdmitEffectResult::Bound]);
        let bound = sqlx::query_scalar!(
            r#"SELECT response_id AS "response_id!" FROM billing_operations WHERE id = $1"#,
            litellm_infra_postgres::ids::to_uuid(admitted.ops[0].id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(bound, id.to_string());
        let owner = repo.in_flight_owner(&id).await.unwrap().unwrap();
        assert_eq!(owner.team, TeamId::new(l.tenant.team));
        assert_eq!(owner.user, Some(UserId::new(l.tenant.user)));
        assert!(repo.in_flight_owner(&new_id()).await.unwrap().is_none());
        l.close().await;
    })
    .await;
}
