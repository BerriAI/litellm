//! Live Redis primary/replica switch during a long stream (§11, plan D11): skipped and recorded
//! in `skipped.tsv` in `local` mode when `LITELLM_TEST_REDIS_CLUSTER_URLS` or
//! `LITELLM_TEST_REDIS_FAILOVER_CMD` is missing, a failure in `release` (P1 D2). With both
//! present, the admission limiter talks to the cluster (comma-separated seed URLs) and the
//! operator hook switches a primary while a dispatched stream holds its concurrency permit: the
//! stream is never cancelled, its permit survives through renewal, and it settles normally.

use std::process::Command;
use std::time::{Duration, Instant};

use litellm_app::admission::{AdmissionFailure, AdmissionShape};
use litellm_ports::limits::LimitKind;
use litellm_test_suite::live::require;

use super::e2e::{RedisChoice, Setup, Stack, policy, rates};

const URLS_VAR: &str = "LITELLM_TEST_REDIS_CLUSTER_URLS";
const CMD_VAR: &str = "LITELLM_TEST_REDIS_FAILOVER_CMD";
/// The whole case, failover included.
const DEADLINE: Duration = Duration::from_secs(300);

// Multi-threaded, and the hook runs on a blocking thread: the permit renewal keeps running on the
// runtime while the switch happens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial_test::serial(pg_heavy)]
async fn redis_replica_switch_long_stream() {
    let Some(vars) = require(
        "app::admission::live::redis_replica_switch_long_stream",
        &[URLS_VAR, CMD_VAR],
    )
    .unwrap() else {
        return;
    };
    let urls: Vec<String> = vars[URLS_VAR]
        .split(',')
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(str::to_owned)
        .collect();
    assert!(!urls.is_empty(), "{URLS_VAR} names no node");
    let cmd = vars[CMD_VAR].clone();
    let case = async {
        let s = Stack::open(
            "adm_live_redis_switch",
            Setup {
                team_policy: Some(policy(None, Some(rates(None, None, Some(1))))),
                permit_ttl: Duration::from_secs(30),
                redis: RedisChoice::Cluster(urls),
                ..Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut stream = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut stream, &[key]).await.unwrap();
        let status = tokio::task::spawn_blocking(move || {
            Command::new("sh").arg("-c").arg(&cmd).status().unwrap()
        })
        .await
        .unwrap();
        assert!(status.success(), "{CMD_VAR} failed: {status}");
        // Past one full permit TTL after the switch: only renewals keep the permit.
        let until = Instant::now() + Duration::from_secs(35);
        while Instant::now() < until {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        // The cluster is read through the service only: the permit still holds the single slot.
        let refused = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan(None))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &refused,
                AdmissionFailure::RateLimited(r) if r.kind == LimitKind::Concurrency
            ),
            "{refused:?}"
        );
        let op = stream.operation(&key).unwrap();
        s.service
            .settle(stream, vec![s.item(op, "0.01")], 1_000)
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        let deadline = Instant::now() + Duration::from_secs(10);
        let next = loop {
            match s
                .service
                .admit(&p, AdmissionShape::CALL, s.plan(None))
                .await
            {
                Ok(t) => break t,
                Err(failure) => {
                    assert!(Instant::now() < deadline, "{failure:?}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        };
        s.service.abandon(next).await;
        s.close().await;
    };
    tokio::time::timeout(DEADLINE, case).await.unwrap();
}
