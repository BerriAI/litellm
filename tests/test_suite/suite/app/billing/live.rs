//! Live PostgreSQL failover during a long stream (§11, plan D11): skipped and recorded in
//! `skipped.tsv` in `local` mode when `LITELLM_TEST_PG_FAILOVER_ADMIN_URL` or
//! `LITELLM_TEST_PG_FAILOVER_CMD` is missing, a failure in `release` (P1 D2). With both present,
//! the case database must live on the failover cluster: `LITELLM_TEST_PG_ADMIN_URL` (where case
//! databases are created) must name the same host and port as the failover admin URL, or the
//! case fails before touching anything. The operator hook then performs a synchronous-replica
//! failover mid-stream while a recovery loop runs; the stream's lease either survives (generation
//! 1, keeper not lost, settled with it) or was taken over (generation 2, keeper lost, settled by
//! evidence), and a settlement confirmed before the failover stays settled.

use std::process::Command;
use std::time::{Duration, Instant};

use litellm_app::billing::LeaseKeeper;
use litellm_app::ops::PgHealthFeed;
use litellm_domain::billing::{BillingOpState, SettlementBasis};
use litellm_domain::usage::Usage;
use litellm_ports::billing::{BillingError, BillingRepo, SettleOutcome, SettlementBatch};
use litellm_test_suite::live::require;

use super::recovery::{Recovery, lease_row, repo_with};
use crate::infra_postgres::billing::{Ledger, gpt4o_cost, llm_detail, monthly, settlement};

const ADMIN_VAR: &str = "LITELLM_TEST_PG_FAILOVER_ADMIN_URL";
const CMD_VAR: &str = "LITELLM_TEST_PG_FAILOVER_CMD";
const CASE_ADMIN_VAR: &str = "LITELLM_TEST_PG_ADMIN_URL";
/// Above any failover RTO the live cluster is expected to meet (D7: TTL > RTO).
const TTL: Duration = Duration::from_secs(30);
/// The whole case, failover included.
const DEADLINE: Duration = Duration::from_secs(300);

/// `(host, port)` of a PostgreSQL URL.
fn endpoint(url: &str) -> (String, Option<u16>) {
    let url = url::Url::parse(url).unwrap();
    (url.host_str().unwrap_or_default().to_owned(), url.port())
}

// Multi-threaded, and the hook runs on a blocking thread: the keeper and the recovery loop keep
// running on the runtime while the failover happens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial_test::serial(pg_heavy)]
async fn pg_failover_long_stream() {
    let Some(vars) = require(
        "app::billing::live::pg_failover_long_stream",
        &[ADMIN_VAR, CMD_VAR, CASE_ADMIN_VAR],
    )
    .unwrap() else {
        return;
    };
    assert_eq!(
        endpoint(&vars[CASE_ADMIN_VAR]),
        endpoint(&vars[ADMIN_VAR]),
        "{CASE_ADMIN_VAR} must name the failover cluster of {ADMIN_VAR}"
    );
    let case = async {
        let l = Ledger::open("app_live_pg_failover", 2).await;
        assert_eq!(endpoint(&l.db.url()), endpoint(&vars[ADMIN_VAR]));
        let repo = repo_with(&l, TTL);
        let deployment = l.deployment().await;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 100,
            ..Usage::default()
        };
        let budget = || vec![l.budget(litellm_domain::limits::ScopeKind::Team, monthly("10.00"))];
        // A confirmed final state before the failover.
        let mut done = l.batch(budget(), "0.50");
        done.ops[0].deployment = Some(deployment);
        let done = repo.admit(done).await.unwrap().ops[0].clone();
        let done_lease = repo
            .dispatch(
                &[done.id],
                litellm_domain::ids::InstanceId::new(ulid::Ulid::new()),
            )
            .await
            .unwrap()
            .lease;
        let done_cost = gpt4o_cost(&l, &usage, done.event_at);
        let mut item = settlement(&l, done.id, done_cost.total, SettlementBasis::Authoritative);
        item.usage_detail = llm_detail(&l, deployment, usage.clone());
        item.cost = done_cost.clone();
        repo.settle(SettlementBatch {
            effects: Vec::new(),
            release: Vec::new(),
            lease: Some(done_lease),
            items: vec![item],
        })
        .await
        .unwrap();
        // The long stream: dispatched, its lease renewed through the failover.
        let mut stream = l.batch(budget(), "0.50");
        stream.ops[0].deployment = Some(deployment);
        let stream = repo.admit(stream).await.unwrap().ops[0].clone();
        let lease = repo
            .dispatch(
                &[stream.id],
                litellm_domain::ids::InstanceId::new(ulid::Ulid::new()),
            )
            .await
            .unwrap()
            .lease;
        let keeper = LeaseKeeper::spawn(repo.clone(), vec![stream.id], lease, TTL / 5);
        let (_feed, health) = PgHealthFeed::channel();
        let recovery = Recovery::start(repo.clone(), health, TTL, 100, Duration::from_secs(1));
        let (hook, admin) = (vars[CMD_VAR].clone(), vars[ADMIN_VAR].clone());
        let status = tokio::task::spawn_blocking(move || {
            Command::new("sh")
                .args(["-c", &hook])
                .env(ADMIN_VAR, &admin)
                .status()
        })
        .await
        .unwrap()
        .unwrap();
        assert!(status.success(), "failover hook: {status}");
        tokio::time::sleep(TTL).await;
        recovery.stop().await;
        let generation = lease_row(&l, stream.id).await.0;
        // A take-over is seen by the keeper at its next renewal, at most one interval later.
        let mut lost = keeper.lost();
        let seen_lost =
            tokio::time::timeout(TTL / 5 + Duration::from_secs(5), lost.wait_for(|l| *l))
                .await
                .is_ok_and(|seen| seen.is_ok());
        keeper.stop().await;
        assert!(
            matches!((generation, seen_lost), (1, false) | (2, true)),
            "a taken-over lease (generation 2) is exactly a lost keeper: \
             generation {generation}, lost {seen_lost}"
        );
        // The stream settles with its original generation, or, if its lease was taken over,
        // through evidence; either way exactly once.
        let cost = gpt4o_cost(&l, &usage, stream.event_at);
        let mut item = settlement(&l, stream.id, cost.total, SettlementBasis::Authoritative);
        item.usage_detail = llm_detail(&l, deployment, usage.clone());
        item.cost = cost.clone();
        let retry_until = Instant::now() + TTL;
        let outcome = loop {
            match repo
                .settle(SettlementBatch {
                    effects: Vec::new(),
                    release: Vec::new(),
                    lease: Some(lease),
                    items: vec![item.clone()],
                })
                .await
            {
                Ok(settled) => {
                    assert_eq!(generation, 1);
                    break settled.items[0].outcome;
                }
                Err(BillingError::StaleGeneration { .. }) => {
                    assert_eq!(generation, 2);
                    break repo
                        .submit_evidence(
                            stream.id,
                            SettlementBasis::Authoritative,
                            llm_detail(&l, deployment, usage.clone()),
                            cost.clone(),
                            serde_json::json!({ "source": "after failover" }),
                        )
                        .await
                        .unwrap();
                }
                // The new primary is still being promoted: retry.
                Err(BillingError::Persistence(error)) => {
                    assert!(
                        Instant::now() < retry_until,
                        "the new primary did not accept the settlement within {TTL:?}: {error}"
                    );
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                Err(other) => panic!("settlement after failover: {other}"),
            }
        };
        assert!(matches!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                ..
            }
        ));
        // The confirmed final state survived the failover.
        assert_eq!(l.state(done.id).await, "settled");
        l.close().await;
    };
    tokio::time::timeout(DEADLINE, case)
        .await
        .unwrap_or_else(|_| panic!("the failover case exceeded {DEADLINE:?}"));
}
