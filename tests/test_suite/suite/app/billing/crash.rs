//! Crash points of a call (§11, plan D10): the `billing_probe` process admits a real operation,
//! stops after the reserved commit, the dispatched commit or the upstream completion, and is
//! killed (SIGKILL); a recovery loop then decides what the ledger may conclude. The lease
//! settings check (D7) closes the file.

use std::io::BufReader;
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::time::Duration;

use litellm_app::billing::{ConfigError, LeaseSettings, validate};
use litellm_app::ops::PgHealthFeed;
use litellm_domain::billing::{BillingOpState, SettlementBasis};
use litellm_domain::ids::{DeploymentId, OperationId};
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{BillingRepo, SettleOutcome};
use litellm_test_suite::billing::{ProbeFixture, StopAfter};
use litellm_test_suite::process::wait_for_line;
use ulid::Ulid;

use super::recovery::{
    INTERVAL, Recovery, TTL, backlog_count, lease_row, repo_with, team_account, wait_state,
};
use crate::infra_postgres::billing::{Ledger, Table, dec, gpt4o_cost, llm_detail};
use crate::support::bounded;

/// A started probe that announced its stop point.
pub(crate) struct Probe {
    child: Child,
    op: OperationId,
    /// Lines printed before `READY`.
    lines: Vec<String>,
}

impl Probe {
    pub(crate) async fn run(l: &Ledger, deployment: DeploymentId, stop: StopAfter) -> Probe {
        let fixture = ProbeFixture {
            org: l.tenant.org.to_string(),
            team: l.tenant.team.to_string(),
            key: l.tenant.key.to_string(),
            group: l.group.to_string(),
            deployment: deployment.to_string(),
            catalog_version: l.price.catalog.to_string(),
            team_budget: "10.00".to_owned(),
            bound: "0.50".to_owned(),
            lease_ttl_ms: u64::try_from(TTL.as_millis()).unwrap(),
        };
        let mut child = Command::new(env!("CARGO_BIN_EXE_billing_probe"))
            .args([
                "--db-url",
                &l.db.url(),
                "--stop-after",
                stop.name(),
                "--fixture",
                &serde_json::to_string(&fixture).unwrap(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (lines, _rest) = match wait_for_line(stdout, "READY ", Duration::from_secs(30)).await {
            Ok(found) => found,
            Err(error) => {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("billing_probe did not get ready: {error}");
            }
        };
        let ready = lines.last().unwrap();
        let op = OperationId::new(Ulid::from_str(ready.trim_start_matches("READY ")).unwrap());
        Probe { child, op, lines }
    }

    /// SIGKILL, and reap the process.
    pub(crate) fn kill(mut self) -> (OperationId, Vec<String>) {
        self.child.kill().unwrap();
        let status = self.child.wait().unwrap();
        assert!(!status.success(), "{status}");
        (self.op, self.lines)
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kill_after_reserved_commit_cancels_safely() {
    bounded(async {
        let l = Ledger::open("app_crash_reserved", 2).await;
        let deployment = l.deployment().await;
        let (op, _) = Probe::run(&l, deployment, StopAfter::Reserved).await.kill();
        assert_eq!(l.state(op).await, "reserved");
        assert_eq!(team_account(&l).await, (dec("0.50"), dec("0")));
        // Recovery starts after the crash, so the checks above cannot race it.
        let (_feed, health) = PgHealthFeed::channel();
        let recovery = Recovery::start(repo_with(&l, TTL), health, TTL, 100, INTERVAL);
        // The grace holds back only dispatched operations: the expired reservation is cancelled.
        wait_state(&l, op, "cancelled", Duration::from_secs(8)).await;
        recovery.stop().await;
        assert_eq!(team_account(&l).await, (dec("0"), dec("0")));
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        // Provably never sent: it was never dispatched.
        assert_eq!(lease_row(&l, op).await.1, None);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kill_after_dispatched_commit_keeps_uncertain_reservation() {
    bounded(async {
        let l = Ledger::open("app_crash_dispatched", 2).await;
        let deployment = l.deployment().await;
        let (_feed, health) = PgHealthFeed::channel();
        let recovery = Recovery::start(repo_with(&l, TTL), health, TTL, 100, INTERVAL);
        let (op, _) = Probe::run(&l, deployment, StopAfter::Dispatched)
            .await
            .kill();
        let (generation, dispatched_at) = lease_row(&l, op).await;
        assert_eq!(generation, 1);
        assert!(dispatched_at.is_some());
        // Past the TTL and the grace: uncertain, the reservation kept and counted.
        wait_state(&l, op, "uncertain", Duration::from_secs(10)).await;
        // A few more passes: recovery never moves it again and never dispatches it again.
        tokio::time::sleep(INTERVAL * 3).await;
        recovery.stop().await;
        assert_eq!(l.state(op).await, "uncertain");
        assert_eq!(lease_row(&l, op).await, (2, dispatched_at));
        assert_eq!(team_account(&l).await, (dec("0.50"), dec("0")));
        assert_eq!(backlog_count(&l, deployment).await, Some(1));
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kill_after_upstream_completion_keeps_uncertain_reservation() {
    bounded(async {
        let l = Ledger::open("app_crash_upstream_complete", 2).await;
        let deployment = l.deployment().await;
        let repo = repo_with(&l, TTL);
        let (_feed, health) = PgHealthFeed::channel();
        let recovery = Recovery::start(repo.clone(), health, TTL, 100, INTERVAL);
        let (op, lines) = Probe::run(&l, deployment, StopAfter::UpstreamComplete)
            .await
            .kill();
        // The usage the upstream reported, as the probe's evidence line.
        let usage: Usage = lines
            .iter()
            .find_map(|line| line.strip_prefix("USAGE "))
            .map(|json| serde_json::from_str(json).unwrap())
            .unwrap();
        wait_state(&l, op, "uncertain", Duration::from_secs(10)).await;
        recovery.stop().await;
        assert_eq!(team_account(&l).await, (dec("0.50"), dec("0")));
        let event_at = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM event_at) * 1000000)::bigint AS "us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let at = litellm_infra_postgres::ids::ts_from_micros(event_at).unwrap();
        let cost = gpt4o_cost(&l, &usage, at);
        let submit = || {
            repo.submit_evidence(
                op,
                SettlementBasis::Authoritative,
                llm_detail(&l, deployment, usage.clone()),
                cost.clone(),
                serde_json::json!({ "source": "probe stdout" }),
            )
        };
        assert_eq!(
            submit().await.unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: cost.total
            }
        );
        assert_eq!(
            submit().await.unwrap(),
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(cost.total)
            }
        );
        // The accounts moved exactly once.
        assert_eq!(team_account(&l).await, (dec("0"), cost.total.amount()));
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(backlog_count(&l, deployment).await, Some(0));
        l.close().await;
    })
    .await;
}

#[test]
fn validate_rejects_ttl_not_above_rto() {
    let second = Duration::from_secs(1);
    assert_eq!(
        validate(&LeaseSettings {
            lease_ttl: second,
            pg_failover_rto: second,
        }),
        Err(ConfigError::LeaseTtlNotAboveRto {
            lease_ttl: second,
            rto: second
        })
    );
    assert_eq!(
        validate(&LeaseSettings {
            lease_ttl: TTL,
            pg_failover_rto: second,
        }),
        Ok(())
    );
    let message = validate(&LeaseSettings {
        lease_ttl: Duration::from_secs(60),
        pg_failover_rto: Duration::from_secs(120),
    })
    .unwrap_err()
    .to_string();
    assert!(message.starts_with("lease_ttl_not_above_rto"), "{message}");
}
