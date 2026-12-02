//! P6 server wiring (plan Task 31; design §8.12, §8.16, §8.17.6, §8.21): the `license_evaluation`
//! startup step, the `[session]`, `[license]` and `[identity]` sections, the leader-elected P6
//! jobs, and the surfaces the identity phase mounts, by role. The server binary trusts only the
//! embedded production keys, so what a license file must do to be accepted is covered where the
//! test keys can be injected (`one_time_license_import_is_deduplicated`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::license::{GateCounters, LicenseHandle, LicenseService};
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_license_signer::sign_license;
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::server::ServerProcess;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use ulid::Ulid;

use super::config::check_config;
use super::startup::startup_steps;
use super::{Fixture, STARTUP, STARTUP_STEPS, instance_id, is_step, set, str_field};

pub(crate) const MASTER: &str = "p6-wiring-master-key-0000000000001";
pub(crate) const ADMIN_EMAIL: &str = "first-admin@example.test";
const EPOCH: &str = "1970-01-01T00:00:00Z";
const DAY: SignedDuration = SignedDuration::from_hours(24);

pub(crate) fn with_master_key(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    set(
        &mut config,
        "auth.master_key",
        toml::Value::String(MASTER.to_owned()),
    );
    set(&mut config, "auth.break_glass", toml::Value::Boolean(true));
    config
}

/// One HTTP/1.1 request on a fresh connection: status code and body.
pub(crate) async fn http(
    server: &ServerProcess,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.port()))
        .await
        .unwrap();
    let extra: String = headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_default();
    (status, body)
}

/// Bootstraps the gateway and reads `GET /admin/v1/license` with the master key.
async fn license_view(server: &ServerProcess) -> Value {
    let auth = format!("Bearer {MASTER}");
    let bootstrap = http(
        server,
        "POST",
        "/admin/v1/bootstrap",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}).to_string(),
    )
    .await;
    assert_eq!(bootstrap.0, 201, "{}", bootstrap.1);
    let (status, body) = http(
        server,
        "GET",
        "/admin/v1/license",
        &[("Authorization", auth.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200, "{body}");
    serde_json::from_str(&body).unwrap()
}

/// A license signed by a test key: well formed, but not by a key this binary trusts.
pub(crate) fn untrusted_license() -> Vec<u8> {
    let keys = TestKeys::load().unwrap();
    let key = keys.key("lic-test-a").unwrap();
    let now = Timestamp::now();
    let payload = serde_json::to_vec(&json!({
        "license_id": Ulid::new().to_string(),
        "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
        "issued_at": (now - DAY).to_string(),
        "not_before": (now - DAY * 200).to_string(),
        "expires_at": (now + DAY * 100).to_string(),
        "grace_days": 14,
        "features": ["saml_sso"],
        "limits": json!({}),
    }))
    .unwrap();
    sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_steps_include_license_evaluation_in_order() {
    let fx = Fixture::new("server_p6_steps");
    let server = fx.spawn("server_p6_steps", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let steps = startup_steps(&server);
    assert_eq!(steps, STARTUP_STEPS);
    let position = |name: &str| steps.iter().position(|step| step == name).unwrap();
    assert_eq!(
        position("license_evaluation"),
        position("backlog_drain") + 1,
        "the evaluation follows the configuration's last step"
    );
    assert_eq!(
        position("scheduler"),
        position("license_evaluation") + 1,
        "and precedes the scheduler"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn license_evaluation_publishes_into_the_runtime_handle() {
    let fx = Fixture::new("server_p6_evaluates");
    let server = fx.spawn("server_p6_evaluates", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let view = license_view(&server).await;
    assert_eq!(view["state"], json!("community"));
    assert_ne!(
        view["t_eval"],
        json!(EPOCH),
        "an evaluation that was never published still reads the epoch"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn license_failure_only_warns_and_ready_stays_true() {
    let fx = Fixture::new("server_p6_license_rejected");
    let dir = litellm_test_suite::dist_dir("server_p6_license_rejected_file").unwrap();
    let file = dir.join("license.json");
    std::fs::write(&file, untrusted_license()).unwrap();
    let mut config = with_master_key(&fx);
    set(
        &mut config,
        "license.import_file",
        toml::Value::String(file.to_str().unwrap().to_owned()),
    );
    let mut server = fx.spawn("server_p6_license_rejected", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(
            |line| str_field(line, "event") == Some("license.rejected"),
            STARTUP,
        )
        .await
        .unwrap();
    let (status, body) = server.get("/health/ready").await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
    assert!(
        server.wait_exit(Duration::from_secs(2)).await.is_err(),
        "the server keeps running"
    );
    let view = license_view(&server).await;
    assert_eq!(view["state"], json!("community"));
    assert_eq!(
        view["effective"],
        Value::Null,
        "a license that does not verify takes no effect"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn one_time_license_import_is_deduplicated() {
    let db = TestDb::fresh("server_p6_license_import").unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-p6-license-import".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let keys = TestKeys::load().unwrap();
    let instance = || {
        LicenseService::new(
            PgLicenseRepo::new(&pools, Arc::new(UlidGen)),
            Ed25519Verifier::new(keys.trusted().unwrap()),
            LicenseHandle::new().0,
            Arc::new(GateCounters::default()),
            UlidGen,
        )
    };
    let (first, second) = (instance(), instance());
    let key = keys.key("lic-test-a").unwrap();
    let now = Timestamp::now();
    let payload = serde_json::to_vec(&json!({
        "license_id": Ulid::new().to_string(),
        "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
        "issued_at": (now - DAY).to_string(),
        "not_before": (now - DAY * 200).to_string(),
        "expires_at": (now + DAY * 100).to_string(),
        "grace_days": 14,
        "features": ["saml_sso"],
        "limits": json!({}),
    }))
    .unwrap();
    let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();

    let (a, b) = tokio::join!(
        first.import_bootstrap(&envelope),
        second.import_bootstrap(&envelope)
    );
    assert!(a.is_ok() && b.is_ok(), "{a:?} {b:?}");
    let restart = instance().import_bootstrap(&envelope).await;
    assert!(restart.is_ok(), "{restart:?}");

    let pool = db.pool().await.unwrap();
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM licenses"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        rows, 1,
        "the same file is one license however often it is imported"
    );
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'license.imported'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(audited, 1, "and is audited once");
    let actor = sqlx::query_scalar!(
        r#"SELECT actor_kind AS "kind!" FROM audit_log WHERE action = 'license.imported'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        actor, "system",
        "the startup import is the system's, not a person's"
    );
    pool.close().await;
    pools.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn bad_trusted_proxy_config_exits_2() {
    let fx = Fixture::new("server_p6_bad_proxy");
    let mut config = fx.config();
    set(
        &mut config,
        "server.trusted_proxies.xff_hops",
        toml::Value::Integer(9),
    );
    let mut server = fx.spawn("server_p6_bad_proxy", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    let error = str_field(&failed, "error").unwrap();
    assert!(error.contains("server.trusted_proxies.xff_hops"), "{error}");
    assert!(!error.contains("cidrs"), "{error}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn session_and_license_sections_are_checked_offline() {
    let fx = Fixture::new("server_p6_sections");
    let check = |case: &str, path: &str, value: toml::Value| {
        let mut config = fx.config();
        set(&mut config, path, value);
        check_config(case, &toml::to_string(&config).unwrap())
    };

    let (code, stderr) = check(
        "server_p6_secure_off",
        "session.secure",
        toml::Value::Boolean(false),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("session.secure"), "{stderr}");

    let mut local = fx.config();
    set(&mut local, "session.secure", toml::Value::Boolean(false));
    set(
        &mut local,
        "server.public_base_url",
        toml::Value::String("http://127.0.0.1:4000".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_p6_secure_off_local",
        &toml::to_string(&local).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");

    set(
        &mut local,
        "server.public_base_url",
        toml::Value::String("https://gw.example.test".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_p6_secure_off_public",
        &toml::to_string(&local).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");

    let (code, stderr) = check(
        "server_p6_cookie_domain",
        "session.cookie_domain",
        toml::Value::String("not a host".to_owned()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("session.cookie_domain"), "{stderr}");
    assert!(!stderr.contains("not a host"), "{stderr}");

    let (code, stderr) = check(
        "server_p6_return_default",
        "identity.login_return_default",
        toml::Value::String("//evil.example".to_owned()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("identity.login_return_default"), "{stderr}");

    let mut both = fx.config();
    set(
        &mut both,
        "license.import_file",
        toml::Value::String("/x/license.json".to_owned()),
    );
    set(
        &mut both,
        "license.import_secret_ref",
        toml::Value::String("secret://env/LICENSE".to_owned()),
    );
    let (code, stderr) = check_config("server_p6_license_both", &toml::to_string(&both).unwrap());
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("license.import_secret_ref"), "{stderr}");

    let (code, stderr) = check(
        "server_p6_license_ref",
        "license.import_secret_ref",
        toml::Value::String("not-a-reference".to_owned()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("license.import_secret_ref"), "{stderr}");
    assert!(!stderr.contains("not-a-reference"), "{stderr}");
}

/// The leader of `job`, once it has one.
async fn leader(pool: &sqlx::PgPool, job: &str) -> Option<sqlx::types::Uuid> {
    sqlx::query_scalar!(
        "SELECT leader_instance_id FROM job_runs WHERE job_name = $1",
        job
    )
    .fetch_optional(pool)
    .await
    .unwrap()
    .flatten()
}

async fn wait_for_leader(pool: &sqlx::PgPool, job: &str) -> sqlx::types::Uuid {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(found) = leader(pool, job).await {
            return found;
        }
        assert!(Instant::now() < deadline, "{job} was never elected");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn p6_jobs_are_elected_on_every_role() {
    let fx = Fixture::new("server_p6_jobs");
    let data_plane = fx.spawn(
        "server_p6_jobs_data",
        &fx.config(),
        &["--role", "data-plane"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    let data_plane_id = to_uuid(instance_id(&data_plane).await.ulid());
    let pool = fx.db.pool().await.unwrap();
    for job in [
        "license_clock_tick",
        "license_state_record",
        "domain_claim_verify",
    ] {
        assert_eq!(
            wait_for_leader(&pool, job).await,
            data_plane_id,
            "{job} runs on a data-plane instance"
        );
    }
    assert_eq!(
        leader(&pool, "license_usage_reconcile").await,
        None,
        "the daily recount is an admin job and no admin instance runs yet"
    );

    let admin = fx.spawn("server_p6_jobs_admin", &fx.config(), &["--role", "admin"]);
    admin.wait_ready(STARTUP).await.unwrap();
    let admin_id = to_uuid(instance_id(&admin).await.ulid());
    assert_eq!(
        wait_for_leader(&pool, "license_usage_reconcile").await,
        admin_id
    );
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_surfaces_absent_on_data_plane() {
    let fx = Fixture::new("server_p6_surfaces");
    let data_plane = fx.spawn(
        "server_p6_surfaces_data",
        &fx.config(),
        &["--role", "data-plane"],
    );
    let admin = fx.spawn(
        "server_p6_surfaces_admin",
        &fx.config(),
        &["--role", "admin"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    admin.wait_ready(STARTUP).await.unwrap();

    for path in [
        "/auth/v1/providers",
        "/admin/v1/license",
        "/scim/v2/ServiceProviderConfig",
    ] {
        let (status, _) = data_plane.get(path).await.unwrap();
        assert_eq!(
            status, 404,
            "{path} must not exist on a data-plane instance"
        );
    }
    let (status, body) = admin.get("/auth/v1/providers").await.unwrap();
    assert_eq!(status, 200, "{body}");
    let (status, _) = admin.get("/admin/v1/license").await.unwrap();
    assert_eq!(
        status, 401,
        "the management API is there and asks for credentials"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn invitation_creation_is_mounted_now_that_a_mail_channel_delivers() {
    let fx = Fixture::new("server_p6_invitations");
    let server = fx.spawn("server_p6_invitations", &with_master_key(&fx), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");

    let (status, body) = http(
        &server,
        "POST",
        "/admin/v1/invitations",
        &[
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        &json!({"org_id": Ulid::new().to_string(), "email": "nobody@example.test", "role": "member"})
            .to_string(),
    )
    .await;
    assert_ne!(
        status, 405,
        "the invitation create route is mounted once the platform mail channel delivers: {body}"
    );
    let (status, _) = http(
        &server,
        "GET",
        &format!("/admin/v1/invitations?org_id={}", Ulid::new()),
        &[("Authorization", auth.as_str())],
        "",
    )
    .await;
    assert_ne!(status, 405, "listing and revoking stay mounted");
}
