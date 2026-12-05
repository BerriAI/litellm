//! The scheduled tasks of design appendix A.3.10 (the 22 legacy tasks) and of section 8.16, checked
//! against what a running server registers. The registry is read from the server itself: the
//! `job` label of `litellm_job_leader` is the set of jobs of the scheduler (`JobMetricsSource`),
//! whichever role runs them. Nothing in production code was added for this check.
//!
//! The mapping tables below are the reviewed reading of the design; the design table itself is
//! parsed, so a changed or a new row fails here until the mapping is updated.

use std::collections::BTreeSet;

use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::workspace_root;
use serial_test::serial;
use xtask::parity::rows::{RowStatus, extract_a3_a4};

use crate::server::{Fixture, STARTUP};

/// How the new system realises one of the 22 legacy tasks.
enum Backing {
    /// Leader-elected jobs of the scheduler, registered under the default configuration.
    Scheduled(&'static [&'static str]),
    /// Jobs registered only when their section is configured or enabled (off by default).
    OnlyWhenConfigured(&'static [&'static str]),
    /// A loop of every instance, not a job of the scheduler; it must not be one.
    InstanceLoop(&'static str),
    /// The design records the task as not applicable, with a reason in the mapping cell.
    NotApplicable,
}

use Backing::{InstanceLoop, NotApplicable, OnlyWhenConfigured, Scheduled};

/// The 22 rows of appendix A.3.10, by their number in the table.
const A3_10: [(u8, Backing); 22] = [
    (1, InstanceLoop("model_info_refresh")),
    (2, Scheduled(&["partition_maintenance"])),
    (
        3,
        Scheduled(&["partition_maintenance", "request_log_retention"]),
    ),
    (4, NotApplicable),
    (5, Scheduled(&["alert_detector_fallback_report"])),
    (6, Scheduled(&["alert_detector_reports"])),
    (7, Scheduled(&["alert_detector_reports"])),
    (8, Scheduled(&["ptu_fixed_cost"])),
    (9, Scheduled(&["alert_detector_user_spend"])),
    (10, InstanceLoop("async_job_poll")),
    (11, NotApplicable),
    (12, NotApplicable),
    (13, Scheduled(&["key_lifecycle"])),
    (14, InstanceLoop("request_log_rollup_flush")),
    (15, NotApplicable),
    (16, NotApplicable),
    (17, Scheduled(&["heartbeat_cleanup"])),
    (18, NotApplicable),
    (19, OnlyWhenConfigured(&["catalog_refresh"])),
    (20, Scheduled(&["mcp_discovery_retry"])),
    (21, NotApplicable),
    (22, OnlyWhenConfigured(&["spend_capture_check"])),
];

/// Every `JobName` of the code base with the words of the design row that owns it (a part of the
/// first cell of a section 8.16 table row, or the section that defines it).
const OWNERSHIP: [(&str, &str); 54] = [
    ("partition_maintenance", "分区预创建"),
    ("partition_maintenance", "分区清理"),
    ("billing_archive", "billing 归档"),
    ("idempotency_cleanup", "幂等记录清理"),
    ("key_lifecycle", "key 生命周期"),
    ("ptu_fixed_cost", "PTU 固定成本分摊"),
    ("request_log_partitions", "分区预创建"),
    ("request_log_retention", "日志分区清理"),
    ("request_log_short_retention", "组织级短保留"),
    ("request_log_erasure", "请求日志擦除"),
    ("spend_export", "spend 导出"),
    ("spend_export_cleanup", "导出产物清理"),
    ("outbox_sequencer", "outbox 排序器"),
    ("event_log_retention", "`event_log` 保留"),
    ("entitlement_sweeper", "8.17.13"),
    ("finops_export", "FinOps 导出"),
    ("alert_detector_outage", "告警检测器"),
    ("alert_detector_slow", "告警检测器"),
    ("alert_detector_hanging", "告警检测器"),
    ("alert_detector_user_spend", "告警检测器"),
    ("alert_detector_reports", "告警检测器"),
    ("alert_detector_fallback_report", "告警检测器"),
    ("alert_detector_deprecation", "告警检测器"),
    ("alert_detector_projected_limit", "告警检测器"),
    ("alert_detector_failed_tracking", "告警检测器"),
    ("alert_state_sweeper", "告警检测器"),
    ("alert_job_failures", "告警检测器"),
    ("alert_pipeline_watchdog", "告警检测器"),
    ("spend_capture_check", "spend 捕获率核对"),
    ("responses_cleanup", "Responses 清理"),
    ("storage_meter", "存储计量"),
    ("catalog_refresh", "目录刷新"),
    ("price_backfill", "补价重算"),
    ("model_discovery", "模型发现"),
    ("active_probe", "主动探活"),
    ("kek_rewrap", "KEK rewrap"),
    ("dek_crypto_shred", "延迟 crypto-shred"),
    ("heartbeat_cleanup", "实例心跳清理"),
    ("license_clock_tick", "授权时钟"),
    ("license_state_record", "授权状态记录"),
    ("license_usage_reconcile", "授权计数对账"),
    ("domain_claim_verify", "域名认领验证"),
    ("harness_reaper", "harness 会话回收"),
    ("router_embeddings", "router profile embedding"),
    ("alert_detector_daily_report", "告警检测器"),
    ("mcp_health_check", "MCP 健康检查"),
    ("mcp_discovery_retry", "MCP 上游发现重试"),
    ("oauth_record_cleanup", "OAuth 记录清理"),
    ("openapi_spec_refresh", "OpenAPI 规格刷新"),
    ("prompt_external_sync", "外部配置同步"),
    ("provider_spec_review", "provider spec 复核"),
    ("platform_retention", "平台数据保留"),
    ("shadow_eval_close", "shadow eval 收尾"),
    ("agent_session_budget_reclaim", "agent 会话预算回收"),
];

/// Rows of the section 8.16 table that no `JobName` realises: loops of every instance, work done on
/// demand, tasks that are not implemented yet and tasks removed by a ruling (provider OAuth token
/// refresh, [用户裁定 2026-12-05：ruling 47]). Each is an open item for its phase or a removed
/// task, not a job.
const NOT_A_SCHEDULED_JOB: [&str; 6] = [
    "billing 恢复",
    "集成投递",
    "异步作业轮询",
    "托管资源补偿",
    "Anthropic beta header",
    "provider OAuth 令牌刷新",
];

fn design() -> String {
    std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap()
}

/// A server of the default role and the default configuration, and the jobs it registers. The
/// server is killed when the returned value is dropped; declare it after the fixture.
async fn running_server(case: &str) -> (Fixture, ServerProcess, BTreeSet<String>) {
    let fx = Fixture::new(case);
    let server = fx.spawn(case, &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let (status, body) = server.get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!(status, 200, "{body}");
    let jobs: BTreeSet<String> = body
        .lines()
        .filter_map(|line| line.strip_prefix(r#"litellm_job_leader{job=""#))
        .filter_map(|rest| rest.split_once('"'))
        .map(|(job, _)| job.to_owned())
        .collect();
    assert!(
        !jobs.is_empty(),
        "the server exposes no job series:\n{body}"
    );
    (fx, server, jobs)
}

/// The cells of the A.3.10 table row numbered `number`: old task, new mapping, status (the table
/// also has a column for the old behaviour between the old task and the new mapping).
fn a3_10_cells(design: &str, number: u8) -> (String, String, String) {
    let table = design
        .lines()
        .skip_while(|line| !line.starts_with("**A.3.10 所列 22 个任务**"))
        .skip(1)
        .take_while(|line| !line.starts_with("**状态"));
    for line in table {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        if cells
            .get(1)
            .is_some_and(|first| *first == number.to_string())
        {
            return (
                (*cells.get(2).unwrap_or(&"")).to_owned(),
                (*cells.get(4).unwrap_or(&"")).to_owned(),
                (*cells.get(5).unwrap_or(&"")).to_owned(),
            );
        }
    }
    panic!("row {number} is not in the A.3.10 table");
}

#[test]
fn the_design_table_still_has_the_22_rows_the_mapping_reads() {
    let design = design();
    let rows = extract_a3_a4(&design).unwrap();
    for (number, _) in &A3_10 {
        let id = format!("A3.10:{number}");
        assert!(
            rows.iter().any(|row| row.id.0 == id),
            "{id} is not a row of the extracted design"
        );
        let (old, mapping, status) = a3_10_cells(&design, *number);
        assert!(
            !old.is_empty() && !mapping.is_empty() && !status.is_empty(),
            "row {number}: {old} | {mapping} | {status}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_a3_10_job_is_registered_or_documented_not_applicable() {
    let design = design();
    let rows = extract_a3_a4(&design).unwrap();
    let (_fx, _server, registered) = running_server("app_jobs_inventory_a3_10").await;
    for (number, backing) in &A3_10 {
        let id = format!("A3.10:{number}");
        let row = rows.iter().find(|row| row.id.0 == id).unwrap();
        let (_, mapping, _) = a3_10_cells(&design, *number);
        match backing {
            NotApplicable => {
                assert_eq!(
                    row.status.0,
                    RowStatus::NotApplicable,
                    "{id} is mapped as not applicable but the design says otherwise"
                );
                let reason = mapping.strip_prefix("**不适用**").unwrap_or_default();
                assert!(
                    reason.trim_start_matches(['：', ':', ' ']).chars().count() >= 8,
                    "{id}: a not applicable row needs its reason in the mapping cell: {mapping}"
                );
            }
            Scheduled(jobs) => {
                let claimed = matches!(row.status.0, RowStatus::InProgress | RowStatus::Accepted);
                for job in *jobs {
                    // A row claimed as implemented or accepted must be backed by its job.
                    assert!(
                        !claimed || registered.contains(*job),
                        "{id} is {:?} in the design but `{job}` is not registered: {registered:?}",
                        row.status.0
                    );
                }
            }
            OnlyWhenConfigured(jobs) => {
                for job in *jobs {
                    assert!(
                        !registered.contains(*job),
                        "{id}: `{job}` must stay off in the default configuration"
                    );
                }
            }
            InstanceLoop(name) => assert!(
                !registered.contains(*name),
                "{id}: `{name}` is a loop of every instance, not a job of the scheduler"
            ),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn no_registered_job_is_missing_from_the_ownership_list() {
    let design = design();
    let (_fx, _server, registered) = running_server("app_jobs_inventory_owned").await;
    let owned: BTreeSet<&str> = OWNERSHIP.iter().map(|(job, _)| *job).collect();
    let unowned: Vec<&String> = registered
        .iter()
        .filter(|job| !owned.contains(job.as_str()))
        .collect();
    assert!(
        unowned.is_empty(),
        "registered jobs without an owner in the design: {unowned:?}"
    );
    // The jobs of the first phases that every role registers are really there.
    for job in [
        "partition_maintenance",
        "billing_archive",
        "idempotency_cleanup",
        "key_lifecycle",
        "ptu_fixed_cost",
    ] {
        assert!(registered.contains(job), "{job} is not registered");
    }
    let missing: Vec<&str> = OWNERSHIP
        .iter()
        .filter(|(_, anchor)| !design.contains(*anchor))
        .map(|(job, _)| *job)
        .collect();
    assert!(
        missing.is_empty(),
        "owning design rows that no longer exist: {missing:?}"
    );
}

#[test]
fn every_section_8_16_row_is_a_job_or_explicitly_not_one() {
    let design = design();
    let rows: Vec<String> = design
        .lines()
        .skip_while(|line| !line.starts_with("| 任务 | 周期 | 说明 |"))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .filter_map(|line| line.split('|').nth(1))
        .map(|cell| cell.replace('`', "").trim().to_owned())
        .collect();
    assert!(rows.len() >= 40, "the 8.16 table has {} rows", rows.len());
    let unclassified: Vec<&String> = rows
        .iter()
        .filter(|row| {
            !OWNERSHIP
                .iter()
                .any(|(_, anchor)| row.contains(&anchor.replace('`', "")))
                && !NOT_A_SCHEDULED_JOB
                    .iter()
                    .any(|anchor| row.contains(anchor))
        })
        .collect();
    assert!(
        unclassified.is_empty(),
        "section 8.16 rows that are neither a registered job nor listed as not one: {unclassified:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_registered_job_is_elected_with_an_epoch_by_the_single_instance() {
    let (fx, _server, registered) = running_server("app_jobs_inventory_election").await;
    let pool = fx.db.pool().await.unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let rows = sqlx::query!(
            r#"SELECT job_name AS "job_name!", leader_instance_id, leader_epoch AS "leader_epoch!"
                 FROM job_runs"#
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        let unled: Vec<&String> = registered
            .iter()
            .filter(|job| {
                !rows.iter().any(|row| {
                    row.job_name == **job
                        && row.leader_instance_id.is_some()
                        && row.leader_epoch >= 1
                })
            })
            .collect();
        if unled.is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "registered jobs that no instance elected: {unled:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    pool.close().await;
}
