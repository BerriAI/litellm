//! What the ledger transactions report (plan Task 35): the admission and settlement times, how
//! long a transaction waited for its account locks, and the operations settled without a price,
//! counted once however often the settlement is replayed.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::meter::Meter;
use litellm_domain::ids::{InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_ports::billing::{BillingRepo, Lease, SettleItem, SettlementBatch};
use litellm_ports::telemetry::PlatformMetrics;
use ulid::Ulid;

use super::{Ledger, bounded, money, monthly, settlement};

#[derive(Default)]
struct Recorder {
    admissions: Mutex<Vec<Duration>>,
    settlements: Mutex<Vec<Duration>>,
    lock_waits: Mutex<Vec<Duration>>,
    unpriced: Mutex<u64>,
}

fn read(list: &Mutex<Vec<Duration>>) -> Vec<Duration> {
    list.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

impl PlatformMetrics for Recorder {
    fn price_missing(&self, count: u64) {
        *self.unpriced.lock().unwrap_or_else(PoisonError::into_inner) += count;
    }

    fn admission_took(&self, took: Duration) {
        self.admissions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(took);
    }

    fn settlement_took(&self, took: Duration) {
        self.settlements
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(took);
    }

    fn lock_wait(&self, took: Duration) {
        self.lock_waits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(took);
    }

    fn config_notify_latency(&self, _took: Duration) {}

    fn config_listen_reconnect(&self) {}
}

impl Recorder {
    fn unpriced(&self) -> u64 {
        *self.unpriced.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

async fn admit_and_dispatch(l: &Ledger, repo: &PgBillingRepo) -> (OperationId, Lease) {
    let batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "5");
    let op = repo.admit(batch).await.unwrap().ops[0].id;
    let lease = repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn settle(repo: &PgBillingRepo, lease: Lease, item: SettleItem) {
    repo.settle(SettlementBatch {
        release: Vec::new(),
        lease: Some(lease),
        items: vec![item],
        effects: Vec::new(),
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn admission_and_settlement_are_timed_and_unpriced_settlements_counted_once() {
    bounded(async {
        let l = Ledger::open("billing_metrics_times", 2).await;
        let recorder = Arc::new(Recorder::default());
        let repo = l.repo.clone().with_metrics(recorder.clone());

        let (priced, lease) = admit_and_dispatch(&l, &repo).await;
        assert_eq!(read(&recorder.admissions).len(), 1);
        assert_eq!(
            read(&recorder.lock_waits).len(),
            1,
            "admission locks the accounts"
        );
        assert!(read(&recorder.settlements).is_empty());

        settle(
            &repo,
            lease,
            settlement(&l, priced, money("5"), SettlementBasis::Authoritative),
        )
        .await;
        assert_eq!(read(&recorder.settlements).len(), 1);
        assert_eq!(
            recorder.unpriced(),
            0,
            "a fully priced settlement counts nothing"
        );

        let (unpriced, lease) = admit_and_dispatch(&l, &repo).await;
        let mut item = settlement(&l, unpriced, money("5"), SettlementBasis::Authoritative);
        item.cost.price_missing.insert(Meter::TEXT_INPUT);
        settle(&repo, lease, item).await;
        assert_eq!(recorder.unpriced(), 1);

        let mut replay = settlement(&l, unpriced, money("5"), SettlementBasis::Authoritative);
        replay.cost.price_missing.insert(Meter::TEXT_INPUT);
        settle(&repo, lease, replay).await;
        assert_eq!(
            recorder.unpriced(),
            1,
            "an operation already settled is not counted again"
        );
        assert_eq!(read(&recorder.settlements).len(), 3);
        l.close().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn lock_wait_is_the_time_spent_waiting_for_the_account_rows() {
    bounded(async {
        let l = Ledger::open("billing_metrics_lock_wait", 4).await;
        let recorder = Arc::new(Recorder::default());
        let repo = l.repo.clone().with_metrics(recorder.clone());
        let first = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "1");
        repo.admit(first).await.unwrap();

        let mut tx = l.pool.begin().await.unwrap();
        sqlx::query!("SELECT id FROM budget_accounts WHERE scope_kind = 'team' FOR UPDATE")
            .fetch_all(&mut *tx)
            .await
            .unwrap();
        let second = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "1");
        let blocked = tokio::spawn({
            let repo = repo.clone();
            async move { repo.admit(second).await }
        });
        tokio::time::sleep(Duration::from_millis(500)).await;
        tx.commit().await.unwrap();
        blocked.await.unwrap().unwrap();

        let waits = read(&recorder.lock_waits);
        assert_eq!(waits.len(), 2);
        assert!(
            waits[1] >= Duration::from_millis(400),
            "the second admission waited for the row lock for about 500 ms: {waits:?}"
        );
        l.close().await;
    })
    .await;
}
