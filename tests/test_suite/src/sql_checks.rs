//! SQL checks of the adr_007 gates that read database state (G9). A check only reads, and the
//! target must pass `xtask::bench_outbox::check_target` for the chosen policy.

use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use url::Url;
use xtask::bench_outbox::{TargetPolicy, check_target};

use crate::SupportError;

pub const USAGE: &str =
    "usage: bench_sql_checks backlog --db-url <url> [--policy bench|owned-test-case]";

/// Counts behind the adr_007 G9 gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backlog {
    /// Operations in the `uncertain` state.
    pub uncertain: i64,
    /// Operations in a non-terminal state older than ten minutes.
    pub old_non_terminal: i64,
}

impl Backlog {
    pub fn to_toml(self) -> String {
        format!(
            "uncertain = {}\nold_non_terminal = {}\n",
            self.uncertain, self.old_non_terminal
        )
    }
}

/// Parsed command line of `bench_sql_checks backlog`.
#[derive(Clone)]
pub struct BacklogArgs {
    pub db_url: Url,
    pub policy: TargetPolicy,
}

impl BacklogArgs {
    pub fn parse(flags: &[String]) -> Result<BacklogArgs, SupportError> {
        let usage = || SupportError::Fixture(USAGE.to_owned());
        let (command, rest) = flags.split_first().ok_or_else(usage)?;
        if command != "backlog" {
            return Err(usage());
        }
        let mut db_url = None;
        let mut policy = TargetPolicy::BenchDatabase;
        let mut iter = rest.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(usage)?;
            match flag.as_str() {
                "--db-url" => db_url = Some(Url::parse(value)?),
                "--policy" => policy = parse_policy(value).ok_or_else(usage)?,
                _ => return Err(usage()),
            }
        }
        Ok(BacklogArgs {
            db_url: db_url.ok_or_else(usage)?,
            policy,
        })
    }
}

pub fn parse_policy(value: &str) -> Option<TargetPolicy> {
    match value {
        "bench" => Some(TargetPolicy::BenchDatabase),
        "owned-test-case" => Some(TargetPolicy::OwnedTestCase),
        _ => None,
    }
}

pub async fn backlog(pool: &PgPool) -> Result<Backlog, SupportError> {
    let row = sqlx::query!(
        r#"SELECT
             count(*) FILTER (WHERE state = 'uncertain') AS "uncertain!",
             count(*) FILTER (
               WHERE state IN ('reserved','dispatched','async_pending')
                 AND created_at < clock_timestamp() - interval '10 minutes'
             ) AS "old_non_terminal!"
           FROM billing_operations"#
    )
    .fetch_one(pool)
    .await?;
    Ok(Backlog {
        uncertain: row.uncertain,
        old_non_terminal: row.old_non_terminal,
    })
}

pub async fn run_backlog(args: &BacklogArgs) -> Result<Backlog, SupportError> {
    check_target(&args.db_url, args.policy)?;
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(args.db_url.as_str())
        .await?;
    let result = backlog(&pool).await;
    pool.close().await;
    result
}
