//! Per-test Redis key namespaces under the `lgwtest:` prefix.

use crate::{SupportError, check_case, env::TestEnv};

/// `SCAN` page size for prefix cleanup.
const SCAN_COUNT: u32 = 500;

/// A unique key prefix; every key under it is removed when the value is dropped.
///
/// Lua scripts are not covered: they live in the server-wide script cache and `SCRIPT FLUSH`
/// is global (forbidden on the shared server). Tests use fixed-source scripts; only a test
/// of the NOSCRIPT path may use a unique one, which leaves one cached script per run.
#[derive(Debug)]
pub struct TestRedis {
    client: ::redis::Client,
    prefix: String,
}

impl TestRedis {
    /// Allocates `lgwtest:<wstag>:<case>:<ulid>:`; `case` must be one plain path component.
    pub fn new(case: &str) -> Result<TestRedis, SupportError> {
        check_case(case)?;
        let env = TestEnv::get()?;
        Ok(TestRedis {
            client: ::redis::Client::open(env.redis_url.as_str())?,
            prefix: format!(
                "lgwtest:{}:{case}:{}:",
                env.workspace_tag,
                ulid::Ulid::new()
            ),
        })
    }

    /// The key prefix owned by this value.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Opens a new multiplexed connection bound to the caller's runtime.
    pub async fn connection(&self) -> Result<::redis::aio::MultiplexedConnection, SupportError> {
        Ok(self.client.get_multiplexed_async_connection().await?)
    }

    /// `SCAN MATCH` pattern covering exactly this prefix.
    fn scan_pattern(&self) -> String {
        format!("{}*", escape_glob(&self.prefix))
    }

    fn cleanup(&self) -> Result<(), ::redis::RedisError> {
        let mut conn = self.client.get_connection()?;
        let pattern = self.scan_pattern();
        let mut cursor: u64 = 0;
        loop {
            let (next, keys): (u64, Vec<String>) = ::redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH")
                .arg(&pattern)
                .arg("COUNT")
                .arg(SCAN_COUNT)
                .query(&mut conn)?;
            if !keys.is_empty() {
                ::redis::cmd("UNLINK").arg(&keys).query::<i64>(&mut conn)?;
            }
            if next == 0 {
                return Ok(());
            }
            cursor = next;
        }
    }
}

fn escape_glob(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

impl Drop for TestRedis {
    fn drop(&mut self) {
        if let Err(err) = self.cleanup() {
            eprintln!("failed to clean redis prefix {}: {err}", self.prefix);
        }
    }
}

/// `CLIENT KILL ID <client_id>`: drops exactly one connection (one the test opened and learned
/// by `CLIENT ID`), never by address, type or user. A miss (no such client) is an error.
pub async fn kill_client(redis: &TestRedis, client_id: i64) -> Result<(), SupportError> {
    let mut conn = redis.connection().await?;
    let killed: i64 = ::redis::cmd("CLIENT")
        .arg("KILL")
        .arg("ID")
        .arg(client_id)
        .query_async(&mut conn)
        .await?;
    if killed == 1 {
        Ok(())
    } else {
        Err(SupportError::Command(format!(
            "CLIENT KILL ID {client_id} killed {killed} clients"
        )))
    }
}

/// Removes every key under this case's own prefix (`SCAN MATCH <prefix>* COUNT 500` + `UNLINK`)
/// and returns how many keys were unlinked. Keys of other prefixes are never matched.
pub async fn unlink_case_keys(redis: &TestRedis) -> Result<u64, SupportError> {
    let mut conn = redis.connection().await?;
    let pattern = redis.scan_pattern();
    let mut unlinked: u64 = 0;
    let mut cursor: u64 = 0;
    loop {
        let (next, keys): (u64, Vec<String>) = ::redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(&pattern)
            .arg("COUNT")
            .arg(SCAN_COUNT)
            .query_async(&mut conn)
            .await?;
        if !keys.is_empty() {
            unlinked += ::redis::cmd("UNLINK")
                .arg(&keys)
                .query_async::<u64>(&mut conn)
                .await?;
        }
        if next == 0 {
            return Ok(unlinked);
        }
        cursor = next;
    }
}
