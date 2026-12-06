use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::revision::read_all;
use litellm_ports::config::RevisionVector;
use litellm_test_suite::dist_dir;
use litellm_test_suite::server::{ServerProcess, run};
use serial_test::serial;

use super::{Fixture, STARTUP, instance_id, set};

const API_KEY: &str = "sk-server-seed-secret-value";

/// Two credentials, one model group, two deployments (the first bound to a credential).
fn seed_text() -> String {
    format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{API_KEY}" }}

[[credentials]]
name = "bedrock"
kind = "aws"
payload = {{ access_key_id = "AKIAEXAMPLE", secret_access_key = "secret://env/SEED_AWS_SECRET" }}

[[model_groups]]
name = "gpt-4o"

[[deployments]]
model_group = "gpt-4o"
provider = "openai"
endpoint = {{ kind = "url", base_url = "https://api.openai.com/v1" }}
upstream_model = "gpt-4o"
credential = "openai-main"

[[deployments]]
model_group = "gpt-4o"
provider = "azure"
endpoint = {{ kind = "url", base_url = "https://example.openai.azure.com" }}
upstream_model = "gpt4o"
enabled = false
"#
    )
}

/// Writes `text` to `dist/test_suite/<case>_seed/seed.toml` (a directory of its own: `dist_dir`
/// recreates the directory of a case, which a server of the same case would wipe); the absolute
/// path.
fn write_seed(case: &str, text: &str) -> String {
    let path = dist_dir(&format!("{case}_seed")).unwrap().join("seed.toml");
    std::fs::write(&path, text).unwrap();
    path.to_str().unwrap().to_owned()
}

fn logged(server: &ServerProcess, message: &str) -> usize {
    server
        .log_lines()
        .iter()
        .filter(|line| line["message"] == message)
        .count()
}

async fn global_revision(pool: &sqlx::PgPool) -> u64 {
    let mut conn = pool.acquire().await.unwrap();
    read_all(&mut conn).await.unwrap().global
}

/// Waits until both instances report exactly the database's revision vector as applied.
async fn wait_applied(pool: &sqlx::PgPool, instances: [InstanceId; 2]) -> RevisionVector {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let expected = {
            let mut conn = pool.acquire().await.unwrap();
            read_all(&mut conn).await.unwrap()
        };
        let mut applied = BTreeSet::new();
        for instance in instances {
            let row = sqlx::query_scalar!(
                "SELECT applied_revisions FROM instance_heartbeats WHERE instance_id = $1",
                to_uuid(instance.ulid())
            )
            .fetch_one(pool)
            .await
            .unwrap();
            let vector: RevisionVector = serde_json::from_value(row).unwrap();
            applied.insert(vector == expected);
        }
        if applied == BTreeSet::from([true]) {
            return expected;
        }
        assert!(
            Instant::now() < deadline,
            "instances did not apply {expected:?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn concurrent_instances_import_seed_once() {
    let fx = Fixture::new("server_seed_once");
    let pool = fx.db.pool().await.unwrap();

    // A server without a seed activates the embedded catalog and fixes the baseline revision.
    let mut baseline = fx.spawn("server_seed_baseline", &fx.config(), &[]);
    baseline.wait_ready(STARTUP).await.unwrap();
    let before = global_revision(&pool).await;
    baseline.sigterm().unwrap();
    baseline.wait_exit(Duration::from_secs(10)).await.unwrap();

    let text = seed_text();
    let mut config = fx.config();
    set(
        &mut config,
        "seed.path",
        toml::Value::String(write_seed("server_seed_once", &text)),
    );
    let first = fx.spawn("server_seed_once_a", &config, &[]);
    let second = fx.spawn("server_seed_once_b", &config, &[]);
    first.wait_ready(STARTUP).await.unwrap();
    second.wait_ready(STARTUP).await.unwrap();

    assert_eq!(
        logged(&first, "seed_imported") + logged(&second, "seed_imported"),
        1
    );
    assert_eq!(
        logged(&first, "seed_already_imported") + logged(&second, "seed_already_imported"),
        1
    );
    for server in [&first, &second] {
        assert!(!server.output_text().contains(API_KEY));
    }

    let imports = sqlx::query!("SELECT seed_sha256 FROM seed_imports")
        .fetch_all(&pool)
        .await
        .unwrap();
    assert_eq!(imports.len(), 1);
    assert_eq!(
        imports[0].seed_sha256,
        litellm_app::config::seed::seed_sha256(&text)
    );

    let credentials = sqlx::query!("SELECT id, name FROM credentials")
        .fetch_all(&pool)
        .await
        .unwrap();
    let names: BTreeSet<_> = credentials.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, BTreeSet::from(["bedrock", "openai-main"]));
    let groups = sqlx::query!("SELECT id, name FROM model_groups")
        .fetch_all(&pool)
        .await
        .unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].name, "gpt-4o");
    let deployments =
        sqlx::query!("SELECT model_group_id, provider, credential_id FROM deployments")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(deployments.len(), 2);
    let openai_credential = credentials
        .iter()
        .find(|c| c.name == "openai-main")
        .unwrap()
        .id;
    for deployment in &deployments {
        assert_eq!(deployment.model_group_id, groups[0].id);
        match deployment.provider.as_str() {
            "openai" => assert_eq!(deployment.credential_id, Some(openai_credential)),
            "azure" => assert_eq!(deployment.credential_id, None),
            other => panic!("unexpected provider {other}"),
        }
    }

    // The import bumped the global revision once, and both instances applied it.
    let applied = wait_applied(
        &pool,
        [instance_id(&first).await, instance_id(&second).await],
    )
    .await;
    assert_eq!(applied.global, before + 1);
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn invalid_seed_refuses_to_start() {
    let fx = Fixture::new("server_seed_invalid_start");
    let mut config = fx.config();
    set(
        &mut config,
        "seed.path",
        toml::Value::String(write_seed(
            "server_seed_invalid_start",
            "[[model_groups]]\nname = \"g\"\n[[model_groups]]\nname = \"g\"\n",
        )),
    );
    let mut server = fx.spawn("server_seed_invalid_start", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(super::str_field(&failed, "step"), Some("bootstrap_config"));
    assert!(super::str_field(&failed, "error").unwrap().contains("`g`"));
}

/// `check-config <file> --seed <seed>` with no environment at all: it must not need PostgreSQL.
fn check_seed(case: &str, config: &str, seed: &str) -> (Option<i32>, String, String) {
    let seed_path = write_seed(case, seed);
    let config_path = dist_dir(case).unwrap().join("litellm.toml");
    std::fs::write(&config_path, config).unwrap();
    let out = run(
        &[
            "check-config",
            config_path.to_str().unwrap(),
            "--seed",
            &seed_path,
        ],
        &[],
    )
    .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_validates_seed_offline() {
    let fx = Fixture::new("server_seed_check");
    let config = toml::to_string(&fx.config()).unwrap();

    let (code, stdout, stderr) = check_seed("server_seed_check_ok", &config, &seed_text());
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("configuration ok"), "{stdout}");

    let bad_payload = format!(
        "[[credentials]]\nname = \"broken-key\"\nkind = \"api_key\"\npayload = {{ api_key = \"{API_KEY}\", extra = 1 }}\n"
    );
    let (code, _, stderr) = check_seed("server_seed_check_payload", &config, &bad_payload);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("broken-key"), "{stderr}");
    assert!(!stderr.contains(API_KEY), "{stderr}");

    let unknown_group = "[[deployments]]\nmodel_group = \"ghost-group\"\nprovider = \"openai\"\nendpoint = { kind = \"url\", base_url = \"https://a.example\" }\nupstream_model = \"m\"\n";
    let (code, _, stderr) = check_seed("server_seed_check_group", &config, unknown_group);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("ghost-group"), "{stderr}");

    let duplicate = "[[model_groups]]\nname = \"twin\"\n[[model_groups]]\nname = \"twin\"\n";
    let (code, _, stderr) = check_seed("server_seed_check_duplicate", &config, duplicate);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("twin"), "{stderr}");

    for (case, text) in [
        (
            "server_seed_check_secret_payload",
            format!("[[credentials]]\nname = \"c\"\nkind = \"api_key\"\npayload = \"{API_KEY}\"\n"),
        ),
        (
            "server_seed_check_secret_kind",
            format!("[[credentials]]\nname = \"c\"\nkind = \"{API_KEY}\"\npayload = {{}}\n"),
        ),
    ] {
        let (code, _, stderr) = check_seed(case, &config, &text);
        assert_eq!(code, Some(2), "{stderr}");
        assert!(stderr.contains("`c`"), "{stderr}");
        assert!(!stderr.contains(API_KEY), "{stderr}");
    }

    let (code, _, stderr) = check_seed("server_seed_check_syntax", &config, "not toml [");
    assert_eq!(code, Some(2), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn secret_in_seed_never_reaches_startup_output() {
    let fx = Fixture::new("server_seed_secret_start");
    let mut config = fx.config();
    let text =
        format!("[[credentials]]\nname = \"c\"\nkind = \"{API_KEY}\"\npayload = \"{API_KEY}\"\n");
    set(
        &mut config,
        "seed.path",
        toml::Value::String(write_seed("server_seed_secret_start", &text)),
    );
    let mut server = fx.spawn("server_seed_secret_start", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    assert!(!server.output_text().contains(API_KEY));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn pre_existing_name_refuses_to_start_with_a_conflict() {
    let fx = Fixture::new("server_seed_conflict");
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, 'gpt-4o')",
        to_uuid(ulid::Ulid::new())
    )
    .execute(&pool)
    .await
    .unwrap();
    pool.close().await;
    let mut config = fx.config();
    set(
        &mut config,
        "seed.path",
        toml::Value::String(write_seed("server_seed_conflict", &seed_text())),
    );
    let mut server = fx.spawn("server_seed_conflict", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        super::str_field(&failed, "error_kind"),
        Some("seed_conflict")
    );
    assert!(
        super::str_field(&failed, "error")
            .unwrap()
            .contains("gpt-4o")
    );
    assert!(!server.output_text().contains(API_KEY));
}

/// A seed video deployment (a model the embedded catalog prices for video seconds) without
/// `failed_job_billing`: one group and one deployment, the deployment the file's last table.
const UNDECLARED_VIDEO_SEED: &str = "[[model_groups]]\nname = \"video-main\"\n[[deployments]]\nmodel_group = \"video-main\"\nprovider = \"openai\"\nendpoint = { kind = \"url\", base_url = \"https://api.openai.com/v1\" }\nupstream_model = \"sora-2\"\n";

/// `check-config --seed` refuses a video deployment that does not declare how a failed job is
/// billed with exit 2 (user ruling 76), and passes once it declares it.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn check_config_refuses_seed_video_deployment_without_failed_job_billing() {
    let fx = Fixture::new("server_seed_check_video");
    let config = toml::to_string(&fx.config()).unwrap();
    let (code, _, stderr) = check_seed(
        "server_seed_check_video_undeclared",
        &config,
        UNDECLARED_VIDEO_SEED,
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("failed_job_billing"), "{stderr}");
    assert!(stderr.contains("video-main"), "{stderr}");
    let declared = format!("{UNDECLARED_VIDEO_SEED}failed_job_billing = \"free\"\n");
    let (code, stdout, stderr) = check_seed("server_seed_check_video_declared", &config, &declared);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("configuration ok"), "{stdout}");
}

/// Startup refuses a seed video deployment without `failed_job_billing` at the bootstrap step,
/// exit 2, before anything is imported (user ruling 76).
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn seed_video_deployment_without_failed_job_billing_refuses_to_start() {
    let fx = Fixture::new("server_seed_video_start");
    let mut config = fx.config();
    set(
        &mut config,
        "seed.path",
        toml::Value::String(write_seed("server_seed_video_start", UNDECLARED_VIDEO_SEED)),
    );
    let mut server = fx.spawn("server_seed_video_start", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(super::str_field(&failed, "step"), Some("bootstrap_config"));
    assert!(
        super::str_field(&failed, "error")
            .unwrap()
            .contains("failed_job_billing")
    );
}
