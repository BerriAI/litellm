//! `--check_migrations_against_existing_data`: each pending migration runs for real in its own transaction that
//! always rolls back, so PostgreSQL itself says whether this database's rows and schema take it. Each migration
//! holds the locks the real upgrade will and releases them before the next one runs.

use std::{borrow::Cow, sync::LazyLock, time::Duration};

use regex::Regex;
use tokio::time::Instant;

use crate::{
    Connector, DbError, Error, LedgerFault, MigrationSource, Session,
    attempt::{DO_BLOCK, REDACTOR},
    conn::{self, Conn, Fault},
    ledger::Ledger,
    session::identifier,
    source::Script,
};

/// What startup and the dry run tell an operator whose database has LiteLLM tables but no migration history.
pub const BASELINE_REQUIRED: &str = "The database has LiteLLM tables but no migration history, and LiteLLM no longer \
    baselines a database on its own. Confirm the schema matches this release, then record every migration this \
    release ships as applied, for example with `prisma migrate resolve --applied <name>` for each folder in \
    litellm_proxy_extras/migrations, and start the proxy again.";

/// The SQLSTATEs of a statement that refers to something an earlier pending migration creates.
const UNDEFINED_OBJECT: [&str; 4] = ["42703", "42P01", "42704", "42883"];

static CONCURRENTLY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b((?:CREATE\s+(?:UNIQUE\s+)?INDEX|DROP\s+INDEX|REINDEX\s+\w+)\s+)CONCURRENTLY\s+",
    )
    .expect("the CONCURRENTLY pattern compiles")
});

/// The migration as it can run inside a transaction: `CONCURRENTLY` index statements become plain ones.
pub fn transactional(sql: &str) -> Cow<'_, str> {
    CONCURRENTLY.replace_all(sql, "$1")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Applied {
    pub name: String,
    pub elapsed: Duration,
    pub replayed: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejected {
    pub name: String,
    pub error: String,
    pub elapsed: Duration,
}

/// The outcome of one dry run. A database with tables but no history needs a baseline, which the boot refuses
/// rather than replaying every migration over existing tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DryRun {
    NeedsBaseline,
    Ran {
        applied: Vec<Applied>,
        rejected: Option<Rejected>,
    },
}

fn timing(applied: &Applied) -> String {
    let replay = match applied.replayed.is_empty() {
        true => String::new(),
        false => format!(
            " (depends on {}, replayed in front of it)",
            applied.replayed.join(", ")
        ),
    };
    format!(
        "\n  {}: {:.1} s{replay}",
        applied.name,
        applied.elapsed.as_secs_f64()
    )
}

impl DryRun {
    pub fn ok(&self) -> bool {
        matches!(self, Self::Ran { rejected: None, .. })
    }

    /// What the operator reads: the time each migration will hold its locks in the real upgrade, or the migration
    /// PostgreSQL rejected in its own words. Nothing was applied either way.
    pub fn report(&self) -> String {
        let Self::Ran { applied, rejected } = self else {
            return BASELINE_REQUIRED.to_owned();
        };
        let timings: String = applied.iter().map(timing).collect();
        match rejected {
            None if applied.is_empty() => {
                "No pending migrations, this database is on this version's schema.".to_owned()
            }
            None => format!(
                "{} pending migration(s) applied one at a time in a dry run, each rolled back before the next so its \
                 locks are released, nothing changed:{timings}",
                applied.len()
            ),
            Some(rejected) => {
                let before = match timings.is_empty() {
                    true => String::new(),
                    false => format!("\nApplied before it in the dry run:{timings}"),
                };
                format!(
                    "Migration {} fails on this database after {:.1} s, nothing was applied.\n{}{before}",
                    rejected.name,
                    rejected.elapsed.as_secs_f64(),
                    rejected.error
                )
            }
        }
    }
}

/// A host failure inside the attempt is the migration's answer, a timeout or a malformed reply is the run's.
fn answer<T>(result: Result<T, Fault>) -> Result<Result<T, DbError>, Error> {
    match result {
        Ok(value) => Ok(Ok(value)),
        Err(Fault::Db(error)) => Ok(Err(error)),
        Err(Fault::Timeout) => Err(Error::Timeout),
    }
}

async fn run_chain<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    chain: &[&Script],
) -> Result<Result<(), DbError>, Error> {
    let exists = answer(
        conn.exists(
            "SELECT ''::text FROM pg_namespace WHERE nspname = $1::text",
            &[Some(schema)],
        )
        .await,
    )?;
    match exists {
        Err(error) => return Ok(Err(error)),
        Ok(false) => {
            if let Err(error) = answer(
                conn.batch(&format!("CREATE SCHEMA {}", identifier(schema)))
                    .await,
            )? {
                return Ok(Err(error));
            }
        }
        Ok(true) => {}
    }
    if let Err(error) = answer(
        conn.batch(&format!("SET LOCAL search_path TO {}", identifier(schema)))
            .await,
    )? {
        return Ok(Err(error));
    }
    for script in chain {
        let sql = transactional(script.sql.trim_start_matches('\u{feff}'));
        let wrapped = match answer(conn.scalar(DO_BLOCK, &[Some(&sql)]).await)? {
            Ok(Some(wrapped)) => wrapped,
            Ok(None) => return Err(LedgerFault::MalformedRow.into()),
            Err(error) => return Ok(Err(error)),
        };
        if let Err(error) = answer(conn.batch(&wrapped).await)? {
            return Ok(Err(error));
        }
    }
    Ok(Ok(()))
}

/// The chain in one transaction that always rolls back, with how long it held its locks.
async fn attempt<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    chain: &[&Script],
) -> Result<(Duration, Option<DbError>), Error> {
    let started = Instant::now();
    conn.batch("BEGIN").await?;
    let outcome = run_chain(conn, schema, chain).await?;
    let elapsed = started.elapsed();
    conn.batch("ROLLBACK").await?;
    Ok((elapsed, outcome.err()))
}

fn rejected(name: &str, error: &DbError, elapsed: Duration) -> Rejected {
    Rejected {
        name: name.to_owned(),
        error: REDACTOR.redact(&error.message).trim().to_owned(),
        elapsed,
    }
}

/// Applies every pending migration in order, each in its own transaction that rolls back before the next starts.
/// A migration that fails on something an earlier pending migration creates is rerun with those replayed in front
/// of it. The first migration PostgreSQL rejects ends the run.
pub async fn dry_run<C: Connector>(
    connector: &C,
    source: &impl MigrationSource,
    schema: &str,
    timeout: Duration,
) -> Result<DryRun, Error> {
    let mut conn = conn::open(Instant::now() + timeout, connector.coordinator()).await?;
    let Some(pending) = Ledger::new(schema).read_pending(&mut conn, source).await? else {
        return Ok(DryRun::NeedsBaseline);
    };
    let mut applied = Vec::with_capacity(pending.len());
    for (position, script) in pending.iter().enumerate() {
        let (elapsed, error) = attempt(&mut conn, schema, &[script]).await?;
        let Some(error) = error else {
            applied.push(Applied {
                name: script.name.clone(),
                elapsed,
                replayed: Vec::new(),
            });
            continue;
        };
        let undefined = error
            .sqlstate
            .as_ref()
            .is_some_and(|state| UNDEFINED_OBJECT.contains(&state.to_string().as_str()));
        if !undefined || position == 0 {
            return Ok(DryRun::Ran {
                applied,
                rejected: Some(rejected(&script.name, &error, elapsed)),
            });
        }
        let chain: Vec<&Script> = pending[..=position].iter().collect();
        let (chained_elapsed, chained_error) = attempt(&mut conn, schema, &chain).await?;
        if let Some(chained_error) = chained_error {
            return Ok(DryRun::Ran {
                applied,
                rejected: Some(rejected(&script.name, &chained_error, chained_elapsed)),
            });
        }
        applied.push(Applied {
            name: script.name.clone(),
            elapsed: chained_elapsed,
            replayed: pending[..position]
                .iter()
                .map(|earlier| earlier.name.clone())
                .collect(),
        });
    }
    Ok(DryRun::Ran {
        applied,
        rejected: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    const INDEX: &str = r#"CREATE INDEX IF NOT EXISTS "a_idx" ON "T"("c")"#;

    fn applied(name: &str, millis: u64, replayed: &[&str]) -> Applied {
        Applied {
            name: name.into(),
            elapsed: Duration::from_millis(millis),
            replayed: replayed.iter().map(|name| (*name).to_owned()).collect(),
        }
    }

    #[rstest]
    #[case::concurrently(
        r#"CREATE INDEX CONCURRENTLY IF NOT EXISTS "a_idx" ON "T"("c")"#,
        INDEX
    )]
    #[case::unique_lowercase(
        r#"create unique index concurrently "u" on "T"("d")"#,
        r#"create unique index "u" on "T"("d")"#
    )]
    #[case::drop(r#"DROP INDEX CONCURRENTLY "x""#, r#"DROP INDEX "x""#)]
    #[case::reindex(r#"REINDEX INDEX CONCURRENTLY "y""#, r#"REINDEX INDEX "y""#)]
    #[case::plain_index(INDEX, INDEX)]
    #[case::alter(
        r#"ALTER TABLE "T" ALTER COLUMN "c" SET NOT NULL"#,
        r#"ALTER TABLE "T" ALTER COLUMN "c" SET NOT NULL"#
    )]
    #[case::word_in_comment(
        "-- built CONCURRENTLY by the index job\nCREATE INDEX x ON t (c)",
        "-- built CONCURRENTLY by the index job\nCREATE INDEX x ON t (c)"
    )]
    fn only_concurrent_index_statements_change(#[case] sql: &str, #[case] expected: &str) {
        assert_eq!(transactional(sql), expected);
    }

    #[rstest]
    fn a_clean_run_lists_each_migration_with_the_time_it_holds_its_locks() {
        let run = DryRun::Ran {
            applied: vec![
                applied("20270101000000_a", 40, &[]),
                applied("20270102000000_b", 12_345, &[]),
            ],
            rejected: None,
        };
        assert!(run.ok());
        assert_eq!(
            run.report(),
            "2 pending migration(s) applied one at a time in a dry run, each rolled back before the next so its \
             locks are released, nothing changed:\n  20270101000000_a: 0.0 s\n  20270102000000_b: 12.3 s"
        );
    }

    #[rstest]
    fn no_pending_migration_is_said_plainly() {
        let run = DryRun::Ran {
            applied: Vec::new(),
            rejected: None,
        };
        assert_eq!(
            run.report(),
            "No pending migrations, this database is on this version's schema."
        );
    }

    #[rstest]
    fn a_rejection_quotes_postgres_and_lists_what_ran_before_it() {
        let error = r#"column "team_alias" of relation "LiteLLM_TeamTable" contains null values"#;
        let run = DryRun::Ran {
            applied: vec![applied("20270101000000_a", 500, &[])],
            rejected: Some(Rejected {
                name: "20270102000000_b".into(),
                error: error.into(),
                elapsed: Duration::from_millis(3_250),
            }),
        };
        assert!(!run.ok());
        assert_eq!(
            run.report(),
            format!(
                "Migration 20270102000000_b fails on this database after 3.2 s, nothing was applied.\n{error}\nApplied \
                 before it in the dry run:\n  20270101000000_a: 0.5 s"
            )
        );
    }

    #[rstest]
    fn a_rejection_of_the_first_migration_lists_nothing_before_it() {
        let run = DryRun::Ran {
            applied: Vec::new(),
            rejected: Some(Rejected {
                name: "20270101000000_a".into(),
                error: r#"syntax error at or near "NOPE""#.into(),
                elapsed: Duration::ZERO,
            }),
        };
        assert_eq!(
            run.report(),
            "Migration 20270101000000_a fails on this database after 0.0 s, nothing was applied.\nsyntax error at or \
             near \"NOPE\""
        );
    }

    #[rstest]
    fn a_migration_that_needed_an_earlier_one_says_which_were_replayed() {
        let run = DryRun::Ran {
            applied: vec![
                applied("20270101000000_a", 100, &[]),
                applied("20270102000000_b", 400, &["20270101000000_a"]),
            ],
            rejected: None,
        };
        assert!(run.report().ends_with(
            "\n  20270101000000_a: 0.1 s\n  20270102000000_b: 0.4 s (depends on 20270101000000_a, replayed in front \
             of it)"
        ));
    }

    #[rstest]
    fn a_database_without_history_fails_with_the_baseline_steps() {
        assert!(!DryRun::NeedsBaseline.ok());
        assert_eq!(DryRun::NeedsBaseline.report(), BASELINE_REQUIRED);
    }
}
