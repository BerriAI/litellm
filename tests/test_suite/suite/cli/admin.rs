//! `litellm admin kek` against real gateway instances: the status shows the phase and which
//! instance holds which KEK id (never key material), and a rotation needs a confirmation and says
//! which instances still lack the new KEK.

use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use litellm_test_suite::server::ServerProcess;
use rand::RngCore as _;
use serde_json::Value;
use serial_test::serial;

use super::login_e2e::Gateway;
use super::{Home, run_cli, stderr, stdout};
use crate::server::p6_wiring::{MASTER, with_master_key};
use crate::server::{Fixture, STARTUP, set};

const MASTER_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", MASTER)];
const SECOND_KEK_ENV: &str = "LITELLM_KEK_K2";

fn kek_entry(id: &str, variable: &str) -> toml::Value {
    let mut entry = toml::Table::new();
    entry.insert("id".to_owned(), id.into());
    entry.insert(
        "source".to_owned(),
        format!("secret://env/{variable}").into(),
    );
    toml::Value::Table(entry)
}

/// `GET system/kek` with the master key, once `count` instances have reported.
async fn kek_with_instances(gateway: &Gateway, count: usize) -> Value {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, kek) = gateway
            .master("GET", "/admin/v1/system/kek", &Value::Null)
            .await;
        if status == 200
            && kek["instances"]
                .as_array()
                .is_some_and(|instances| instances.len() >= count)
        {
            return kek;
        }
        assert!(
            Instant::now() < deadline,
            "{count} instances never reported: {kek}"
        );
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn kek_status_prints_phase_and_instances_without_key_material() {
    let gateway = Gateway::with_master_key("cli_admin_kek_status").await;
    gateway.bootstrap().await;
    kek_with_instances(&gateway, 1).await;
    let home = Home::new("cli_admin_kek_status_home");
    let output = run_cli(
        &home,
        gateway.base.as_str(),
        MASTER_KEY,
        None,
        &["admin", "kek", "status"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    let status: Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(status["kek"]["active"], "k1");
    assert_eq!(status["kek"]["phase"], "idle");
    let loaded = status["kek"]["instances"].as_array().unwrap();
    assert_eq!(loaded.len(), 1, "{status}");
    assert_eq!(loaded[0]["kek_ids"], serde_json::json!(["k1"]));
    assert!(
        status["instances"].is_object(),
        "the instance list is shown too"
    );
    assert!(
        !stdout(&output).contains(gateway.fx.kek_material())
            && !stderr(&output).contains(gateway.fx.kek_material()),
        "key material never reaches the output"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn kek_rotate_requires_confirmation_and_surfaces_missing_instances() {
    let fx = Fixture::new("cli_admin_kek_rotate");
    let mut second = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut second);
    let second = STANDARD.encode(second);
    // The first instance holds both KEKs, the second only the active one.
    let mut config = with_master_key(&fx);
    set(
        &mut config,
        "kek",
        toml::Value::Array(vec![
            kek_entry("k1", "LITELLM_KEK_K1"),
            kek_entry("k2", SECOND_KEK_ENV),
        ]),
    );
    let mut env = fx.env();
    env.push((SECOND_KEK_ENV, second));
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let both = ServerProcess::spawn(
        "cli_admin_kek_rotate_both",
        &toml::to_string(&config).unwrap(),
        &[],
        &env,
    )
    .unwrap();
    both.wait_ready(STARTUP).await.unwrap();
    let base = url::Url::parse(&both.base_url()).unwrap();
    let gateway = Gateway {
        server: both,
        fx,
        base,
    };
    gateway.bootstrap().await;
    let lacking = gateway.fx.spawn(
        "cli_admin_kek_rotate_one",
        &gateway.fx.config(),
        &["--role", "data-plane"],
    );
    lacking.wait_ready(STARTUP).await.unwrap();
    let kek = kek_with_instances(&gateway, 2).await;
    let holds = |id: &str| -> Vec<String> {
        kek["instances"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|instance| {
                instance["kek_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|k| k == id)
            })
            .map(|instance| instance["instance_id"].as_str().unwrap().to_owned())
            .collect()
    };
    let with_second = holds("k2");
    assert_eq!(with_second.len(), 1, "{kek}");
    let missing: Vec<String> = holds("k1")
        .into_iter()
        .filter(|id| !with_second.contains(id))
        .collect();
    assert_eq!(missing.len(), 1, "{kek}");

    let home = Home::new("cli_admin_kek_rotate_home");
    let base = gateway.base.as_str();
    for answer in [None, Some("no\n"), Some("\n")] {
        let declined = run_cli(
            &home,
            base,
            MASTER_KEY,
            answer,
            &["admin", "kek", "rotate", "--target", "k2"],
        )
        .await;
        assert_eq!(declined.status.code(), Some(2), "{}", stderr(&declined));
    }
    let (status, untouched) = gateway
        .master("GET", "/admin/v1/system/kek", &Value::Null)
        .await;
    assert_eq!(status, 200, "{untouched}");
    assert_eq!(
        untouched["phase"], "idle",
        "no rotation starts without a confirmation"
    );

    let rotate = run_cli(
        &home,
        base,
        MASTER_KEY,
        None,
        &["admin", "kek", "rotate", "--target", "k2", "--yes"],
    )
    .await;
    assert!(rotate.status.success(), "{}", stderr(&rotate));
    let answer: Value = serde_json::from_str(&stdout(&rotate)).unwrap();
    assert_eq!(answer["phase"], "waiting_for_instances", "{answer}");
    assert_eq!(answer["target"], "k2");
    let report = stderr(&rotate);
    assert!(
        report.contains(&missing[0]),
        "the instance that lacks the new KEK is named: {report}"
    );
    assert!(
        !report.contains(&with_second[0]),
        "an instance that loaded it is not: {report}"
    );
    drop(lacking);
}
