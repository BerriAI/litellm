//! Per-test Redis key namespaces under the `lgwtest:` prefix.

use crate::{SupportError, check_case, env::TestEnv};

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

    fn cleanup(&self) -> Result<(), ::redis::RedisError> {
        let mut conn = self.client.get_connection()?;
        let pattern = format!("{}*", escape_glob(&self.prefix));
        let mut cursor: u64 = 0;
        loop {
            let (next, keys): (u64, Vec<String>) = ::redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH")
                .arg(&pattern)
                .arg("COUNT")
                .arg(200)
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
