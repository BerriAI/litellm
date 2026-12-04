//! The close of the budget accounts of idle agent sessions (design §8.23.7, D-S1): the reclaim
//! deletes an account nothing touched for the session TTL, never one with a held reservation, and
//! never races a call into a failure or a double reservation.

use std::time::Duration;

use litellm_app::agents::session::SessionBudgetReclaimJob;
use litellm_app::jobs::{Job, Schedule};
use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{InstanceId, OperationId, UserId};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, ScopeKind};
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_ports::billing::{
    AdmissionBatch, BillingError, BillingRepo, BudgetScope, SessionBudgetReclaim,
};
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use super::{Ledger, Table, bounded, dec, money, monthly, settle_item, settlement};

const JOB: JobName = JobName("agent_session_budget_reclaim");
const TTL: Duration = Duration::from_secs(3600);
const BATCH: u32 = 100;

/// One leader lease of the reclaim job and one stale lease (an earlier epoch) of it.
async fn leases(l: &Ledger) -> (PgJobLock, LeaderLease, LeaderLease) {
    let lock = PgJobLock::connect(
        &SecretValue::new(l.db.url()),
        InstanceId::new(Ulid::new()),
        &l.pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    let stale = lock.try_acquire(JOB).await.unwrap().unwrap();
    lock.release(&stale).await.unwrap();
    let lease = lock.try_acquire(JOB).await.unwrap().unwrap();
    (lock, lease, stale)
}

/// The scope id of the session account of the fixture organization.
fn scope_id(l: &Ledger, session: &str) -> String {
    format!("{}:{session}", l.tenant.org)
}

/// The hard budget of a session: one `total` account for the life of the session.
fn session_budget(l: &Ledger, session: &str, hard: &str) -> BudgetScope {
    BudgetScope {
        scope: LimitScope::owner(ScopeKind::AgentSession, scope_id(l, session)),
        budget: Budget {
            hard_limit: Some(money(hard)),
            soft_limit: None,
            period: BudgetPeriod::Total,
        },
        policy_version: 0,
    }
}

/// A one-operation batch on the session budget and on the fixture team's monthly budget.
fn call(l: &Ledger, session: &str, bound: &str) -> AdmissionBatch {
    l.batch(
        vec![
            session_budget(l, session, "1.00"),
            l.budget(ScopeKind::Team, monthly("10.00")),
        ],
        bound,
    )
}

async fn settle(l: &Ledger, op: OperationId, amount: &str) {
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    settle_item(
        l,
        Some(lease),
        settlement(l, op, money(amount), SettlementBasis::Authoritative),
    )
    .await
    .unwrap();
}

/// Admits a call on the session and settles it.
async fn settled_call(l: &Ledger, session: &str, bound: &str, amount: &str) {
    let op = l.repo.admit(call(l, session, bound)).await.unwrap().ops[0].id;
    settle(l, op, amount).await;
}

/// Makes the session account look untouched for `hours`.
async fn idle_for(l: &Ledger, session: &str, hours: i64) {
    sqlx::query!(
        "UPDATE budget_accounts SET updated_at = clock_timestamp() - $2::bigint * interval '1 hour'
          WHERE scope_kind = 'agent_session' AND scope_id = $1",
        scope_id(l, session),
        hours
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

/// `(reserved, settled)` of the session account, `None` when there is none.
async fn session_account(
    l: &Ledger,
    session: &str,
) -> Option<(rust_decimal::Decimal, rust_decimal::Decimal)> {
    let accounts = l
        .accounts(ScopeKind::AgentSession, &scope_id(l, session))
        .await;
    assert!(accounts.len() <= 1, "{accounts:?}");
    accounts.first().map(|a| (a.1, a.2))
}

/// `(settled operations, summed spend event cost)`: what the session's calls left in the ledger.
async fn ledger_evidence(l: &Ledger) -> (i64, rust_decimal::Decimal) {
    let operations = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = 'settled'"#
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    let cost = sqlx::query_scalar!(
        r#"SELECT COALESCE(sum(cost), 0) AS "cost!" FROM spend_events WHERE kind = 'usage'"#
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    (operations, cost)
}

async fn reclaim(l: &Ledger, lease: &LeaderLease) -> u64 {
    l.repo
        .reclaim_idle_session_accounts(lease, TTL, BATCH)
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn idle_session_account_is_deleted_once_with_its_settled_reservations() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_idle", 2).await;
        let (lock, lease, _) = leases(&l).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0"), dec("0.05")))
        );
        assert_eq!(l.count(Table::Reservations).await, 2);

        let events = l.count(Table::SpendEvents).await;
        let evidence = ledger_evidence(&l).await;
        assert_eq!(
            evidence.1,
            dec("0.05"),
            "the session's spend is in the ledger"
        );
        idle_for(&l, "s1", 2).await;
        assert_eq!(reclaim(&l, &lease).await, 1);
        assert_eq!(session_account(&l, "s1").await, None);
        assert_eq!(
            l.count(Table::Reservations).await,
            1,
            "only the reservation on the team account is left"
        );
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0"));
        assert_eq!(l.count(Table::SpendEvents).await, events);
        assert_eq!(
            ledger_evidence(&l).await,
            evidence,
            "operations, spend events and their costs are untouched by the reclaim"
        );
        assert_eq!(
            reclaim(&l, &lease).await,
            0,
            "the account is reclaimed once"
        );

        // The next call of the same session id opens a fresh account.
        let op = l.repo.admit(call(&l, "s1", "0.10")).await.unwrap().ops[0].id;
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0.10"), dec("0")))
        );
        settle(&l, op, "0.02").await;
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0"), dec("0.02")))
        );
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activity_within_the_ttl_keeps_the_account() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_activity", 2).await;
        let (lock, lease, _) = leases(&l).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        assert_eq!(reclaim(&l, &lease).await, 0, "just touched");

        idle_for(&l, "s1", 2).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        assert_eq!(reclaim(&l, &lease).await, 0, "a call resets the idle timer");
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0"), dec("0.10")))
        );

        idle_for(&l, "s1", 2).await;
        assert_eq!(reclaim(&l, &lease).await, 1);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn account_an_administrator_adjusted_keeps_its_credit_record() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_adjusted", 2).await;
        let (lock, lease, _) = leases(&l).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        l.repo
            .adjust_budget(
                AccountKey {
                    scope: LimitScope::owner(ScopeKind::AgentSession, scope_id(&l, "s1")),
                    period: BudgetPeriod::Total,
                    period_start: "1970-01-01".parse().unwrap(),
                },
                money("0.50"),
                "granted headroom".to_owned(),
                UserId::new(l.tenant.user),
                None,
            )
            .await
            .unwrap();
        idle_for(&l, "s1", 2).await;
        assert_eq!(reclaim(&l, &lease).await, 0, "the credit record is kept");
        let credits = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM budget_adjustments j
                 JOIN budget_accounts a ON a.id = j.account_id
                WHERE a.scope_kind = 'agent_session' AND a.scope_id = $1"#,
            scope_id(&l, "s1")
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(credits, 1);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn account_with_a_held_reservation_is_kept_until_it_settles() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_held", 2).await;
        let (lock, lease, _) = leases(&l).await;
        let op = l.repo.admit(call(&l, "s1", "0.10")).await.unwrap().ops[0].id;
        idle_for(&l, "s1", 2).await;
        assert_eq!(reclaim(&l, &lease).await, 0);
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0.10"), dec("0")))
        );

        settle(&l, op, "0.04").await;
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0"), dec("0.04"))),
            "the operation settled its reservation exactly once"
        );
        idle_for(&l, "s1", 2).await;
        assert_eq!(reclaim(&l, &lease).await, 1);
        assert_eq!(session_account(&l, "s1").await, None);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn account_locked_by_a_call_is_skipped_and_reclaimed_later() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_locked", 2).await;
        let (lock, lease, _) = leases(&l).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        idle_for(&l, "s1", 2).await;

        let mut holder = l.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM budget_accounts WHERE scope_kind = 'agent_session' AND scope_id = $1
               FOR UPDATE",
            scope_id(&l, "s1")
        )
        .fetch_one(&mut *holder)
        .await
        .unwrap();
        assert_eq!(reclaim(&l, &lease).await, 0, "locked elsewhere");
        holder.rollback().await.unwrap();
        assert_eq!(reclaim(&l, &lease).await, 1);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stale_lease_reclaims_nothing() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_fenced", 2).await;
        let (lock, lease, stale) = leases(&l).await;
        settled_call(&l, "s1", "0.10", "0.05").await;
        idle_for(&l, "s1", 2).await;
        let fenced = l
            .repo
            .reclaim_idle_session_accounts(&stale, TTL, BATCH)
            .await;
        assert!(
            matches!(fenced, Err(BillingError::Fenced(JobError::Fenced { .. }))),
            "{fenced:?}"
        );
        assert_eq!(
            session_account(&l, "s1").await,
            Some((dec("0"), dec("0.05")))
        );

        let job = SessionBudgetReclaimJob {
            repo: l.repo.clone(),
            idle: TTL,
        };
        assert_eq!(job.name(), JOB);
        assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(60)));
        assert!(job.admin_only());
        let dropped = job.run_once(&stale).await;
        assert!(
            matches!(dropped, Err(JobError::Fenced { .. })),
            "{dropped:?}"
        );
        job.run_once(&lease).await.unwrap();
        assert_eq!(session_account(&l, "s1").await, None);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reclaim_racing_a_call_never_fails_it_and_reserves_once() {
    bounded(async {
        let l = Ledger::open("billing_session_reclaim_race", 4).await;
        let (lock, lease, _) = leases(&l).await;
        for round in 0..20 {
            let session = format!("race{round}");
            settled_call(&l, &session, "0.10", "0.05").await;
            idle_for(&l, &session, 2).await;
            let (reclaimed, admitted) = tokio::join!(
                l.repo.reclaim_idle_session_accounts(&lease, TTL, BATCH),
                l.repo.admit(call(&l, &session, "0.10")),
            );
            reclaimed.unwrap();
            let op = admitted.unwrap().ops[0].id;
            let (reserved, _) = session_account(&l, &session).await.unwrap();
            assert_eq!(reserved, dec("0.10"), "round {round}: reserved once");
            let held = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM budget_reservations r
                     JOIN budget_accounts a ON a.id = r.account_id
                    WHERE a.scope_kind = 'agent_session' AND a.scope_id = $1 AND r.state = 'held'"#,
                scope_id(&l, &session)
            )
            .fetch_one(&l.pool)
            .await
            .unwrap();
            assert_eq!(held, 1, "round {round}");
            settle(&l, op, "0.01").await;
        }
        lock.release(&lease).await.unwrap();
        lock.close().await;
        l.close().await;
    })
    .await;
}
