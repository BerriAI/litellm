//! Live PostgreSQL failover during a long stream (§11, plan D11): skipped and recorded in
//! `skipped.tsv` in `local` mode when `LITELLM_TEST_PG_FAILOVER_ADMIN_URL` or
//! `LITELLM_TEST_PG_FAILOVER_CMD` is missing, a failure in `release` (P1 D2). With both present,
//! the case database lives on the failover cluster (`LITELLM_TEST_PG_ADMIN_URL` names its
//! primary) and the operator hook performs a synchronous-replica failover mid-stream.

use std::process::Command;
use std::time::Duration;

use litellm_app::billing::LeaseKeeper;
use litellm_domain::billing::{BillingOpState, SettlementBasis};
use litellm_domain::usage::Usage;
use litellm_ports::billing::{BillingError, BillingRepo, SettleOutcome, SettlementBatch};
use litellm_test_suite::live::require;

use super::recovery::{TTL, repo_with};
use crate::infra_postgres::billing::{Ledger, gpt4o_cost, llm_detail, monthly, settlement};
use crate::support::bounded;

const ADMIN_VAR: &str = "LITELLM_TEST_PG_FAILOVER_ADMIN_URL";
const CMD_VAR: &str = "LITELLM_TEST_PG_FAILOVER_CMD";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pg_failover_long_stream() {
    let Some(vars) = require(
        "app::billing::live::pg_failover_long_stream",
        &[ADMIN_VAR, CMD_VAR],
    )
    .unwrap() else {
        return;
    };
    bounded(async {
        let l = Ledger::open("app_live_pg_failover", 2).await;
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
        let status = Command::new("sh")
            .args(["-c", &vars[CMD_VAR]])
            .env(ADMIN_VAR, &vars[ADMIN_VAR])
            .status()
            .unwrap();
        assert!(status.success(), "failover hook: {status}");
        tokio::time::sleep(TTL).await;
        keeper.stop().await;
        // The stream settles with its original generation, or, if its lease was taken over,
        // through evidence; either way exactly once.
        let cost = gpt4o_cost(&l, &usage, stream.event_at);
        let mut item = settlement(&l, stream.id, cost.total, SettlementBasis::Authoritative);
        item.usage_detail = llm_detail(&l, deployment, usage.clone());
        item.cost = cost.clone();
        let outcome = loop {
            match repo
                .settle(SettlementBatch {
                    lease: Some(lease),
                    items: vec![item.clone()],
                })
                .await
            {
                Ok(settled) => break settled.items[0].outcome,
                Err(BillingError::StaleGeneration { .. }) => {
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
                Err(BillingError::Persistence(_)) => {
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
    })
    .await;
}
