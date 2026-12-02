//! The supervisor of the long-running loops: one that ends before shutdown is named in an ERROR
//! line and turns `/health/ready` off. The loop is ended through `server.fault_end_task`.

use std::time::{Duration, Instant};

use serial_test::serial;

use super::{Fixture, STARTUP, readiness, set, str_field};

const SUPERVISED: [&str; 6] = [
    "scheduler",
    "heartbeat",
    "readiness_probe",
    "readiness_publisher",
    "config_watcher",
    "config_reloader",
];

const ENDED: &str = "background_task_ended: the instance stops reporting ready";

fn is_task_ended(line: &serde_json::Value, task: &str) -> bool {
    line["level"] == "ERROR" && line["message"] == ENDED && str_field(line, "task") == Some(task)
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_loop_that_ends_early_is_named_and_readiness_goes_off() {
    for task in SUPERVISED {
        let case = format!("server_supervision_{task}");
        let fx = Fixture::new(&case);
        let mut config = fx.config();
        set(
            &mut config,
            "server.fault_end_task",
            toml::Value::String(task.to_owned()),
        );
        let server = fx.spawn(&case, &config, &[]);
        server
            .wait_for_log(|line| is_task_ended(line, task), STARTUP)
            .await
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (status, body) = readiness(&server).await;
            if status == 503 {
                assert_eq!(body["status"], "not_ready", "{task}: {body}");
                assert_eq!(body["checks"]["tasks"], "task_ended", "{task}: {body}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{task}: still answers {status}: {body}"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn healthy_loops_keep_readiness_and_log_no_ended_task() {
    let fx = Fixture::new("server_supervision_healthy");
    let server = fx.spawn("server_supervision_healthy", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;
    let (status, body) = readiness(&server).await;
    assert_eq!(status, 200, "{body}");
    assert!(body["checks"].get("tasks").is_none(), "{body}");
    assert!(
        !server
            .log_lines()
            .iter()
            .any(|line| line["message"] == ENDED),
        "{}",
        server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn unknown_fault_task_name_is_a_configuration_error() {
    let fx = Fixture::new("server_supervision_unknown");
    let mut config = fx.config();
    set(
        &mut config,
        "server.fault_end_task",
        toml::Value::String("no_such_loop".to_owned()),
    );
    let mut server = fx.spawn("server_supervision_unknown", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
}
