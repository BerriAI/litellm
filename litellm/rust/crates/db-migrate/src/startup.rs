//! The whole startup migration a proxy or the migration job runs: warn when a newer build migrated the database,
//! create a missing database when the role may, deploy with retries and recovery, then the post-deploy steps the
//! caller asks for. Each failure the deploy reports is classified once by `decide`, and only a failure that leaves
//! an operator something to do stops startup.

use std::{ops::RangeInclusive, time::Duration};

use rand::Rng;
use tokio::time::{Instant, sleep};

use crate::{
    BuildSettings, Connector, DbError, Error, MigrationSource, SqlState, Target,
    conn::{self, Conn},
    deploy, index_build,
    ledger::{Ledger, fields},
    policy, recover, repair_invalid_indexes, replica_identity,
    session::{Maintenance, Session, identifier},
};

/// Deploy attempts that make no progress before startup gives up.
pub const DEPLOY_ATTEMPTS: u32 = 4;
const DIAGNOSTIC_TIMEOUT: Duration = Duration::from_secs(5);
const CREATE_DATABASE_TIMEOUT: Duration = Duration::from_secs(120);
const LOCK_HOLDERS_SHOWN: u32 = 10;
const NEWER_SHOWN: usize = 5;

/// What one startup run does besides applying the migrations.
#[derive(Clone, Debug)]
pub struct Startup<'a> {
    pub target: Target<'a>,
    pub deploy_timeout: Duration,
    pub repair_lock_timeout: Duration,
    /// Set when the operator asked for REPLICA IDENTITY FULL, with the time one statement may take.
    pub replica_identity_timeout: Option<Duration>,
    /// Set for the migration job, which builds the request-log indexes before it exits.
    pub index_build: Option<BuildSettings>,
    /// The pause between deploy attempts that made no progress, drawn uniformly from this range.
    pub retry_pause: RangeInclusive<Duration>,
}

impl<'a> Startup<'a> {
    pub fn new(target: Target<'a>, deploy_timeout: Duration) -> Self {
        Self {
            target,
            deploy_timeout,
            repair_lock_timeout: Duration::from_secs(30),
            replica_identity_timeout: None,
            index_build: None,
            retry_pause: Duration::from_secs(5)..=Duration::from_secs(15),
        }
    }
}

/// What the engine does after one deploy attempt failed.
#[derive(Debug)]
enum Decision {
    Stop(Error),
    CreateDatabase(DbError),
    /// Settle the attempt and deploy again with a fresh attempt budget, or stop with `stop` when it cannot be.
    Recover {
        name: String,
        started_at: Option<String>,
        stop: Error,
    },
    Retry(Retry),
}

#[derive(Debug)]
enum Retry {
    LockWait { name: String, source: DbError },
    Failed { name: String, source: DbError },
    TimedOut,
}

fn decide(error: Error) -> Decision {
    match error {
        Error::ExistingSchema { schema } => Decision::Stop(Error::BaselineRequired { schema }),
        Error::MissingDatabase(source) => Decision::CreateDatabase(source),
        Error::Unfinished {
            name,
            started_at,
            logs,
        } => Decision::Recover {
            name: name.clone(),
            started_at: Some(started_at.clone()),
            stop: Error::UnverifiedCompletion {
                name,
                started_at,
                logs,
            },
        },
        Error::MigrationFailed { name, source } => match &source.sqlstate {
            Some(SqlState::InsufficientPrivilege) => {
                Decision::Stop(Error::PermissionDenied { name, source })
            }
            Some(SqlState::LockNotAvailable) => Decision::Retry(Retry::LockWait { name, source }),
            Some(state) if state.is_retryable() => Decision::Retry(Retry::Failed { name, source }),
            _ => Decision::Recover {
                name: name.clone(),
                started_at: None,
                stop: Error::Unrecoverable { name, source },
            },
        },
        Error::Timeout => Decision::Retry(Retry::TimedOut),
        other => Decision::Stop(other),
    }
}

/// The relations a migration names, the way Prisma quotes them: every `"LiteLLM_…"` identifier, once, sorted.
fn named_relations(sql: &str) -> Vec<String> {
    let mut relations: Vec<String> = sql
        .match_indices("\"LiteLLM_")
        .filter_map(|(start, _)| {
            let rest = &sql[start + 1..];
            let name = &rest[..rest.find('"')?];
            let word = name.len() > "LiteLLM_".len()
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            word.then(|| name.to_owned())
        })
        .collect();
    relations.sort_unstable();
    relations.dedup();
    relations
}

fn newer_warning(newer: &[String]) -> String {
    let shown = newer[..newer.len().min(NEWER_SHOWN)].join(", ");
    let more = if newer.len() > NEWER_SHOWN {
        " ..."
    } else {
        ""
    };
    format!(
        "Database has {} migration(s) applied that are NEWER than any migration this LiteLLM version ships. This \
         usually means the database was migrated by a newer LiteLLM deployment. Some API endpoints may fail because \
         this proxy's Prisma client does not know about those schema changes. Consider upgrading this deployment. \
         Unknown: {shown}{more}",
        newer.len()
    )
}

fn pause(range: &RangeInclusive<Duration>) -> Duration {
    rand::thread_rng().gen_range(range.clone())
}

/// Logs a warning when history holds finished migrations newer than every one this build ships. Informational:
/// a database it cannot read is not an error.
async fn warn_if_newer<C: Connector>(connector: &C, source: &impl MigrationSource, schema: &str) {
    let Ok(bundled) = source.names() else {
        return;
    };
    tracing::info!("Found {} migrations", bundled.len());
    let finished = async {
        let mut conn = conn::open(
            Instant::now() + DIAGNOSTIC_TIMEOUT,
            connector.coordinator(),
        )
        .await?;
        let table = Ledger::new(schema).table;
        if !conn
            .exists(
                "SELECT ''::text WHERE to_regclass($1::text) IS NOT NULL",
                &[Some(&table)],
            )
            .await?
        {
            return Ok(Vec::new());
        }
        conn.query(
            &format!(
                "SELECT migration_name FROM {table} WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL"
            ),
            &[],
        )
        .await?
        .into_iter()
        .map(|row| fields::<1>(row).map(|[name]| name).map_err(Error::from))
        .collect::<Result<Vec<_>, Error>>()
    }
    .await;
    let Ok(finished) = finished else {
        return;
    };
    let bundled: Vec<String> = bundled.into_iter().collect();
    let newer = policy::newer_than_build(&bundled, &finished);
    if !newer.is_empty() {
        tracing::warn!("{}", newer_warning(&newer));
    }
}

/// Logs who holds locks on the tables a migration that timed out on a lock touches. Best effort.
async fn log_lock_holders<C: Connector>(
    connector: &C,
    source: &impl MigrationSource,
    schema: &str,
    name: &str,
) {
    let Ok(Some(sql)) = source.read(name) else {
        return;
    };
    let relations = named_relations(&String::from_utf8_lossy(&sql));
    if relations.is_empty() {
        return;
    }
    let holders = async {
        let mut conn = conn::open(
            Instant::now() + DIAGNOSTIC_TIMEOUT,
            connector.coordinator(),
        )
        .await?;
        conn.batch("SET statement_timeout = 5000").await?;
        let rows = conn
            .query(
                &format!(
                    "SELECT l.pid::text, c.relname::text, l.mode, coalesce(a.state, ''), \
                     coalesce(a.application_name, ''), \
                     coalesce(date_trunc('second', now() - a.xact_start)::text, '') \
                     FROM pg_locks l JOIN pg_class c ON c.oid = l.relation \
                     JOIN pg_namespace n ON n.oid = c.relnamespace JOIN pg_stat_activity a ON a.pid = l.pid \
                     WHERE l.granted AND n.nspname = $1::text \
                     AND c.relname = ANY(string_to_array($2::text, ',')) AND l.pid <> pg_backend_pid() \
                     ORDER BY a.xact_start NULLS LAST LIMIT {LOCK_HOLDERS_SHOWN}"
                ),
                &[Some(schema), Some(&relations.join(","))],
            )
            .await?;
        rows.into_iter()
            .map(|row| fields::<6>(row).map_err(Error::from))
            .collect::<Result<Vec<_>, Error>>()
    }
    .await;
    let Ok(holders) = holders else {
        return;
    };
    if holders.is_empty() {
        tracing::warn!(
            "Migration {name} timed out waiting for a lock, but no current lock holder was found on {}; the holder \
             has likely since committed or rolled back",
            relations.join(", ")
        );
        return;
    }
    for [pid, relation, mode, state, application, age] in holders {
        tracing::warn!(
            "Migration {name} timed out waiting for a lock on {relation} held by pid {pid} (mode {mode}, state \
             {state}, application {application}, transaction open for {age})"
        );
    }
}

async fn database_exists<S: Session>(conn: &mut Conn<S>, database: &str) -> Result<bool, Error> {
    Ok(conn
        .exists(
            "SELECT ''::text FROM pg_database WHERE datname = $1::text",
            &[Some(database)],
        )
        .await?)
}

/// Creates the database the connector targets from a maintenance database, `postgres` or else `template1`. A
/// concurrent replica creating it first is not an error.
async fn create_database<C: Maintenance>(connector: &C) -> Result<(), Error> {
    let database = connector.database().to_owned();
    let deadline = Instant::now() + CREATE_DATABASE_TIMEOUT;
    let maintenance = if database == "postgres" {
        conn::open(deadline, connector.maintenance("template1")).await
    } else {
        match conn::open(deadline, connector.maintenance("postgres")).await {
            Err(Error::MissingDatabase(_)) => {
                conn::open(deadline, connector.maintenance("template1")).await
            }
            other => other,
        }
    };
    let creating = |source| Error::CreateDatabase {
        database: database.clone(),
        source,
    };
    let mut conn = maintenance.map_err(|error| match error {
        Error::Connection(source) | Error::MissingDatabase(source) => creating(source),
        other => other,
    })?;
    if database_exists(&mut conn, &database).await? {
        return Ok(());
    }
    tracing::info!("Creating the missing database {database}");
    match conn
        .batch(&format!("CREATE DATABASE {}", identifier(&database)))
        .await
    {
        Ok(()) => Ok(()),
        Err(conn::Fault::Db(error))
            if matches!(
                error.sqlstate,
                Some(SqlState::DuplicateDatabase | SqlState::UniqueViolation)
            ) =>
        {
            Ok(())
        }
        Err(conn::Fault::Db(error)) => Err(creating(error)),
        Err(conn::Fault::Timeout) => Err(Error::Timeout),
    }
}

fn retrying(name: &str, source: &DbError) {
    tracing::warn!(
        "Retrying migration {name} after PostgreSQL error {}: {}",
        source
            .sqlstate
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default(),
        source.message
    );
}

async fn deploy_with_retries<C: Maintenance>(
    connector: &C,
    migrations: &impl MigrationSource,
    startup: &Startup<'_>,
) -> Result<(), Error> {
    let mut created = false;
    'rounds: loop {
        for attempt in 1..=DEPLOY_ATTEMPTS {
            let error = match deploy(
                connector,
                migrations,
                &startup.target,
                startup.deploy_timeout,
            )
            .await
            {
                Ok(_) => return Ok(()),
                Err(error) => error,
            };
            match decide(error) {
                Decision::Stop(error) => return Err(error),
                Decision::CreateDatabase(_) if !created => {
                    create_database(connector).await?;
                    created = true;
                    continue 'rounds;
                }
                Decision::CreateDatabase(missing) => return Err(Error::MissingDatabase(missing)),
                Decision::Recover {
                    name,
                    started_at,
                    stop,
                } => {
                    if !recover(
                        connector,
                        migrations,
                        &startup.target,
                        &name,
                        started_at.as_deref(),
                    )
                    .await?
                    {
                        return Err(stop);
                    }
                    continue 'rounds;
                }
                Decision::Retry(Retry::TimedOut) => {
                    tracing::warn!("SQL migration attempt {attempt} timed out");
                }
                Decision::Retry(Retry::LockWait { name, source }) => {
                    tracing::warn!("Migration {name} timed out waiting for a table lock");
                    log_lock_holders(connector, migrations, startup.target.schema, &name).await;
                    retrying(&name, &source);
                }
                Decision::Retry(Retry::Failed { name, source }) => retrying(&name, &source),
            }
            if attempt < DEPLOY_ATTEMPTS {
                sleep(pause(&startup.retry_pause)).await;
            }
        }
        return Err(Error::NoProgress {
            attempts: DEPLOY_ATTEMPTS,
        });
    }
}

/// Runs the whole startup migration. The answer says whether the post-deploy steps left everything in place; a
/// failure is an error only when the migrations themselves could not be applied.
pub async fn run_startup<C: Maintenance>(
    connector: &C,
    source: &impl MigrationSource,
    startup: &Startup<'_>,
) -> Result<bool, Error> {
    let schema = startup.target.schema;
    warn_if_newer(connector, source, schema).await;
    deploy_with_retries(connector, source, startup).await?;
    repair_invalid_indexes(connector, schema, startup.repair_lock_timeout).await;
    if let Some(timeout) = startup.replica_identity_timeout {
        replica_identity::apply_replica_identity_full(connector, schema, timeout).await;
    }
    Ok(match startup.index_build {
        Some(settings) => {
            index_build::build_all_request_log_indexes(connector, schema, settings).await
        }
        None => true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn failed(code: &str) -> Error {
        Error::MigrationFailed {
            name: "020_b".into(),
            source: DbError {
                sqlstate: Some(code.parse().unwrap()),
                message: "boom".into(),
            },
        }
    }

    fn kind(decision: &Decision) -> &'static str {
        match decision {
            Decision::Stop(Error::BaselineRequired { .. }) => "baseline",
            Decision::Stop(Error::PermissionDenied { .. }) => "permission",
            Decision::Stop(_) => "stop",
            Decision::CreateDatabase(_) => "create",
            Decision::Recover {
                started_at: Some(_),
                ..
            } => "recover-attempt",
            Decision::Recover { .. } => "recover-any",
            Decision::Retry(Retry::LockWait { .. }) => "retry-lock",
            Decision::Retry(Retry::Failed { .. }) => "retry",
            Decision::Retry(Retry::TimedOut) => "timed-out",
        }
    }

    #[rstest]
    #[case::existing_schema(Error::ExistingSchema { schema: "public".into() }, "baseline")]
    #[case::missing_database(Error::MissingDatabase(DbError { sqlstate: None, message: String::new() }), "create")]
    #[case::unfinished(Error::Unfinished { name: "020_b".into(), started_at: "t".into(), logs: String::new() }, "recover-attempt")]
    #[case::permission(failed("42501"), "permission")]
    #[case::lock_timeout(failed("55P03"), "retry-lock")]
    #[case::deadlock(failed("40P01"), "retry")]
    #[case::canceled(failed("57014"), "retry")]
    #[case::syntax(failed("42601"), "recover-any")]
    #[case::deploy_timeout(Error::Timeout, "timed-out")]
    #[case::connection(Error::Connection(DbError { sqlstate: None, message: String::new() }), "stop")]
    #[case::lock_wait(Error::LockTimeout { waited: Duration::from_secs(1) }, "stop")]
    fn classifies_each_deploy_failure(#[case] error: Error, #[case] expected: &str) {
        assert_eq!(kind(&decide(error)), expected);
    }

    #[rstest]
    fn an_unfinished_attempt_that_cannot_be_settled_names_its_start_and_logs() {
        let Decision::Recover {
            stop, started_at, ..
        } = decide(Error::Unfinished {
            name: "020_b".into(),
            started_at: "2026-01-01 00:00:00+00:00".into(),
            logs: "it broke".into(),
        })
        else {
            panic!("expected a recovery");
        };
        let message = stop.to_string();
        assert_eq!(started_at.as_deref(), Some("2026-01-01 00:00:00+00:00"));
        assert!(
            message.starts_with("Migration completion could not be verified"),
            "{message}"
        );
        assert!(
            message.contains(
                "`020_b` migration started at 2026-01-01 00:00:00+00:00 failed. it broke"
            ),
            "{message}"
        );
    }

    #[rstest]
    #[case::quoted_tables(
        r#"ALTER TABLE "LiteLLM_SpendLogs" ADD x int; CREATE INDEX "idx" ON "LiteLLM_SpendLogs"("x"); UPDATE "LiteLLM_TeamTable""#,
        &["LiteLLM_SpendLogs", "LiteLLM_TeamTable"]
    )]
    #[case::after_an_odd_quote(
        r#"COMMENT ON TABLE "LiteLLM_A" IS 'say "hi'; ALTER TABLE "LiteLLM_B" ADD x int"#,
        &["LiteLLM_A", "LiteLLM_B"]
    )]
    #[case::not_identifiers(r#"SELECT 'LiteLLM_SpendLogs', "LiteLLM_" , "LiteLLM_a-b", "Other""#, &[])]
    fn names_the_quoted_litellm_relations_a_migration_touches(
        #[case] sql: &str,
        #[case] expected: &[&str],
    ) {
        assert_eq!(named_relations(sql), expected);
    }

    #[rstest]
    #[case::few(&["030_a", "030_b"], "Unknown: 030_a, 030_b")]
    #[case::five(&["1", "2", "3", "4", "5"], "Unknown: 1, 2, 3, 4, 5")]
    #[case::many(&["1", "2", "3", "4", "5", "6"], "Unknown: 1, 2, 3, 4, 5 ...")]
    fn the_newer_build_warning_names_at_most_five(#[case] newer: &[&str], #[case] tail: &str) {
        let newer: Vec<String> = newer.iter().map(|name| (*name).to_owned()).collect();
        let warning = newer_warning(&newer);
        assert!(
            warning.starts_with(&format!("Database has {} migration(s)", newer.len())),
            "{warning}"
        );
        assert!(warning.ends_with(tail), "{warning}");
    }

    #[rstest]
    #[case::fixed(Duration::ZERO..=Duration::ZERO)]
    #[case::range(Duration::from_secs(5)..=Duration::from_secs(15))]
    fn pauses_within_the_range(#[case] range: RangeInclusive<Duration>) {
        let paused = pause(&range);
        assert!(range.contains(&paused), "{paused:?}");
    }
}
