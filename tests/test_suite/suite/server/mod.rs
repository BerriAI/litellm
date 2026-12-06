//! `litellm-server` as a child process (plan D26, D29, D30). Every test here is in the
//! `pg_heavy` serial group: each server holds about eight PostgreSQL connections.

mod code_exec_config;
mod config;
mod db_init;
mod mcp_assembly;
mod mcp_wiring;
pub(crate) mod metrics_port;
mod p10_maintenance;
mod p10_wiring;
mod p2_wiring;
pub(crate) mod p3_wiring;
pub(crate) mod p4_wiring;
mod p5_tokenizer_wiring;
pub(crate) mod p6_wiring;
mod p8_wiring;
pub(crate) mod p9_wiring;
mod probe;
mod probe_and_unserved_routes;
mod roles;
mod seed;
mod startup;
mod task_supervision;

use std::path::PathBuf;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::ids::InstanceId;
use litellm_test_suite::env::TestEnv;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::server::ServerProcess;
use rand::RngCore;
use serde_json::Value;

/// Startup of a server against a fresh database stays well below this.
pub(crate) const STARTUP: Duration = Duration::from_secs(60);

const STARTUP_STEPS: [&str; 11] = [
    "bootstrap_config",
    "secrets_kek",
    "postgres",
    "redis",
    "listen",
    "snapshot_load",
    "backlog_drain",
    "license_evaluation",
    "scheduler",
    "http_listen",
    "ready",
];

/// The file name of the PostgreSQL URL among a fixture's secret files.
const PG_URL_SECRET: &str = "litellm_pg_url";
/// The file name of the material of the KEK `k1` among a fixture's secret files.
const KEK_SECRET: &str = "litellm_kek_k1";

/// The services and secrets one test hands to its server processes. The secrets reach a server
/// only as test-only files it reads through `secret://file/` (ruling 54); no configuration or
/// secret travels in an environment variable.
pub(crate) struct Fixture {
    pub(crate) db: TestDb,
    redis: TestRedis,
    /// Base64 KEK material of `k1`, in the secret file `litellm_kek_k1`.
    kek: String,
    /// Password carried in the PostgreSQL URL; the local server does not ask for it (socket
    /// trust), so it only serves to prove that the URL never reaches the output.
    pg_password: String,
    /// `dist/test_suite/<case>_secrets/` as a canonical path (a `secret://file/` reference refuses
    /// dot segments); not the directory of a server case, which a spawn recreates.
    secrets: PathBuf,
}

impl Fixture {
    pub(crate) fn new(case: &str) -> Fixture {
        Fixture::with_db(case, TestDb::fresh(case).unwrap())
    }

    /// A fixture whose servers run on `db`, a database prepared by the caller.
    pub(crate) fn with_db(case: &str, db: TestDb) -> Fixture {
        let mut key = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut key);
        let secrets = litellm_test_suite::dist_dir(&format!("{case}_secrets")).unwrap();
        let fx = Fixture {
            db,
            redis: TestRedis::new(case).unwrap(),
            kek: STANDARD.encode(key),
            pg_password: format!("pw{}", ulid::Ulid::new()).to_lowercase(),
            secrets: std::fs::canonicalize(secrets).unwrap(),
        };
        fx.secret_file(PG_URL_SECRET, &fx.pg_url());
        fx.secret_file(KEK_SECRET, &fx.kek);
        fx
    }

    /// This fixture with the KEK `k1` of another one: a database restored from that fixture's
    /// backup holds secrets wrapped under it, so its servers must run with the same material.
    pub(crate) fn with_kek(mut self, material: &str) -> Fixture {
        self.kek = material.to_owned();
        self.secret_file(KEK_SECRET, material);
        self
    }

    /// The base64 key material of the KEK `k1` the fixture hands to its servers (test only).
    pub(crate) fn kek_material(&self) -> &str {
        &self.kek
    }

    fn pg_url(&self) -> String {
        format!("{}&password={}", self.db.url(), self.pg_password)
    }

    /// The `secret://file/` reference of the fixture's secret file `name` (a plain file name),
    /// whether or not it was written.
    pub(crate) fn secret_ref(&self, name: &str) -> String {
        format!("secret://file{}", self.secrets.join(name).to_str().unwrap())
    }

    /// Writes `value` to the fixture's secret file `name` (replacing it) and returns its
    /// reference.
    pub(crate) fn secret_file(&self, name: &str, value: &str) -> String {
        std::fs::write(self.secrets.join(name), value).unwrap();
        self.secret_ref(name)
    }

    /// The reference of the material of the KEK `k1`.
    pub(crate) fn kek_ref(&self) -> String {
        self.secret_ref(KEK_SECRET)
    }

    /// The reference of the PostgreSQL URL: a platform secret every server of the fixture holds.
    pub(crate) fn pg_url_ref(&self) -> String {
        self.secret_ref(PG_URL_SECRET)
    }

    /// `oauth.signing_keys` with one fresh Ed25519 key under `kid`: its PKCS#8 PEM is the
    /// fixture's secret file `oauth_signing_key`, which the bootstrap view of the resolver reads.
    pub(crate) fn oauth_signing_keys(&self, kid: &str) -> toml::Value {
        use ed25519_dalek::pkcs8::EncodePrivateKey as _;
        let mut seed = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut seed);
        let pem = ed25519_dalek::SigningKey::from_bytes(&seed)
            .to_pkcs8_pem(rsa::pkcs8::LineEnding::LF)
            .unwrap()
            .to_string();
        let mut entry = toml::Table::new();
        entry.insert("kid".to_owned(), kid.into());
        entry.insert(
            "secret_ref".to_owned(),
            self.secret_file("oauth_signing_key", &pem).into(),
        );
        toml::Value::Array(vec![toml::Value::Table(entry)])
    }

    /// A complete configuration with test-sized pools and fast loops; `durability` is
    /// `single_node_dev`.
    pub(crate) fn config(&self) -> toml::Table {
        let sizes = test_pool_sizes();
        let text = format!(
            r#"
[server]
shutdown_grace = "5s"

[log]
level = "info"

[postgres]
url = "{pg_url}"
listen_url = "{pg_url}"
durability = "single_node_dev"

[postgres.pools]
auth = {auth}
admission = {admission}
admin = {admin}
jobs = {jobs}
analytics = {analytics}

[redis]
mode = "single"
url = "{redis_url}"
key_prefix = "{prefix}"

[[kek]]
id = "k1"
source = "{kek}"

[heartbeat]
interval = "1s"

[readiness]
probe_interval = "1s"
"#,
            auth = sizes.auth,
            admission = sizes.admission,
            admin = sizes.admin,
            jobs = sizes.jobs,
            analytics = sizes.analytics,
            redis_url = TestEnv::get().unwrap().redis_url,
            prefix = self.redis.prefix(),
            pg_url = self.pg_url_ref(),
            kek = self.kek_ref(),
        );
        toml::from_str(&text).unwrap()
    }

    pub(crate) fn spawn(&self, case: &str, config: &toml::Table, args: &[&str]) -> ServerProcess {
        ServerProcess::spawn(case, &toml::to_string(config).unwrap(), args, &[]).unwrap()
    }

    /// As [`Fixture::spawn`], with the given server binary (a previous release).
    pub(crate) fn spawn_binary(
        &self,
        binary: &std::path::Path,
        case: &str,
        config: &toml::Table,
        args: &[&str],
    ) -> ServerProcess {
        ServerProcess::spawn_binary(binary, case, &toml::to_string(config).unwrap(), args, &[])
            .unwrap()
    }
}

/// Sets `table.path = value` (creating intermediate tables).
pub(crate) fn set(config: &mut toml::Table, path: &str, value: toml::Value) {
    let mut keys: Vec<&str> = path.split('.').collect();
    let last = keys.pop().unwrap();
    let mut table = config;
    for key in keys {
        table = table
            .entry(key)
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
            .unwrap();
    }
    table.insert(last.to_owned(), value);
}

/// Removes `table.path`.
fn unset(config: &mut toml::Table, path: &str) {
    let mut keys: Vec<&str> = path.split('.').collect();
    let last = keys.pop().unwrap();
    let mut table = config;
    for key in keys {
        table = table.get_mut(key).unwrap().as_table_mut().unwrap();
    }
    table.remove(last).unwrap();
}

pub(crate) fn str_field<'a>(line: &'a Value, field: &str) -> Option<&'a str> {
    line.get("fields")?.get(field)?.as_str()
}

pub(crate) fn is_step(line: &Value, step: &str) -> bool {
    str_field(line, "startup_step") == Some(step)
}

/// The instance id the server logged with its `ready` step.
async fn instance_id(server: &ServerProcess) -> InstanceId {
    let line = server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    str_field(&line, "instance_id").unwrap().parse().unwrap()
}

/// `/health/ready` as status code and parsed body.
async fn readiness(server: &ServerProcess) -> (u16, Value) {
    let (status, body) = server.get("/health/ready").await.unwrap();
    (status, serde_json::from_str(&body).unwrap())
}
