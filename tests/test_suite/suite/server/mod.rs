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

/// The services and secrets one test hands to its server processes.
pub(crate) struct Fixture {
    pub(crate) db: TestDb,
    redis: TestRedis,
    /// Base64 KEK material of `k1`, passed only through the environment.
    kek: String,
    /// Password carried in the PostgreSQL URL; the local server does not ask for it (socket
    /// trust), so it only serves to prove that the URL never reaches the output.
    pg_password: String,
}

impl Fixture {
    pub(crate) fn new(case: &str) -> Fixture {
        Fixture::with_db(case, TestDb::fresh(case).unwrap())
    }

    /// A fixture whose servers run on `db`, a database prepared by the caller.
    pub(crate) fn with_db(case: &str, db: TestDb) -> Fixture {
        let mut key = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut key);
        Fixture {
            db,
            redis: TestRedis::new(case).unwrap(),
            kek: STANDARD.encode(key),
            pg_password: format!("pw{}", ulid::Ulid::new()).to_lowercase(),
        }
    }

    /// This fixture with the KEK `k1` of another one: a database restored from that fixture's
    /// backup holds secrets wrapped under it, so its servers must run with the same material.
    pub(crate) fn with_kek(mut self, material: &str) -> Fixture {
        self.kek = material.to_owned();
        self
    }

    /// The base64 key material of the KEK `k1` the fixture hands to its servers (test only).
    pub(crate) fn kek_material(&self) -> &str {
        &self.kek
    }

    fn pg_url(&self) -> String {
        format!("{}&password={}", self.db.url(), self.pg_password)
    }

    /// The child's whole environment: the PostgreSQL URL and the KEK, by reference.
    pub(crate) fn env(&self) -> Vec<(&'static str, String)> {
        vec![
            ("LITELLM_PG_URL", self.pg_url()),
            ("LITELLM_KEK_K1", self.kek.clone()),
        ]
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
url = "secret://env/LITELLM_PG_URL"
listen_url = "secret://env/LITELLM_PG_URL"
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
source = "secret://env/LITELLM_KEK_K1"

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
        );
        toml::from_str(&text).unwrap()
    }

    pub(crate) fn spawn(&self, case: &str, config: &toml::Table, args: &[&str]) -> ServerProcess {
        let env = self.env();
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        ServerProcess::spawn(case, &toml::to_string(config).unwrap(), args, &env).unwrap()
    }

    /// As [`Fixture::spawn`], with the given server binary (a previous release).
    pub(crate) fn spawn_binary(
        &self,
        binary: &std::path::Path,
        case: &str,
        config: &toml::Table,
        args: &[&str],
    ) -> ServerProcess {
        let env = self.env();
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        ServerProcess::spawn_binary(binary, case, &toml::to_string(config).unwrap(), args, &env)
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
