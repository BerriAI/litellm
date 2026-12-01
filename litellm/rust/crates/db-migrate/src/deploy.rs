//! Takes the migration lock shared with Prisma and older LiteLLM builds.

use std::time::Duration;

use tokio::time::{Instant, sleep_until};
use uuid::Uuid;

use crate::{
    Connector, Error, MigrationSource, Session, WriterRoute, attempt,
    conn::{self, Conn, Fault},
    ledger::Ledger,
};

/// The advisory lock key `prisma migrate` takes.
const PRISMA_LOCK: &str = "72707369";
const DIAGNOSTIC_TIMEOUT: Duration = Duration::from_secs(5);
const LOCK_POLL: Duration = Duration::from_millis(250);
const TRY_LOCK: &str = "SELECT ''::text WHERE pg_try_advisory_xact_lock($1::bigint)";

/// The schema to migrate and how long to wait for another migration to finish.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub schema: &'a str,
    pub lock_timeout: Duration,
}

/// The coordinator in an open transaction that holds Prisma's migration lock.
pub(crate) async fn acquire<C: Connector>(
    connector: &C,
    limit: Duration,
) -> Result<Conn<C::Session>, Error> {
    tracing::info!(timeout = ?limit, "waiting for the migration lock");
    let deadline = Instant::now() + limit;
    let mut coordinator = conn::open(deadline, connector.coordinator()).await?;
    loop {
        match try_lock(&mut coordinator).await {
            Ok(true) => {
                tracing::info!("acquired the migration lock");
                coordinator.set_deadline(Instant::now() + limit);
                return Ok(coordinator);
            }
            Ok(false) if Instant::now() < deadline => {
                sleep_until((Instant::now() + LOCK_POLL).min(deadline)).await;
            }
            Ok(false) | Err(Fault::Timeout) => return Err(Error::LockTimeout { waited: limit }),
            Err(fault) => return Err(fault.into()),
        }
    }
}

async fn try_lock<S: Session>(coordinator: &mut Conn<S>) -> Result<bool, Fault> {
    coordinator
        .batch("BEGIN ISOLATION LEVEL READ COMMITTED")
        .await?;
    let locked = coordinator.exists(TRY_LOCK, &[Some(PRISMA_LOCK)]).await?;
    if !locked {
        coordinator.batch("ROLLBACK").await?;
    }
    Ok(locked)
}

/// A random advisory lock the coordinator holds. The writer failing to take it proves both reached one server.
struct Witness(String);

impl Witness {
    fn new() -> Self {
        Self((Uuid::new_v4().as_u128() as i64 | i64::MIN).to_string())
    }

    async fn take<S: Session>(&self, conn: &mut Conn<S>) -> Result<bool, Error> {
        Ok(conn.exists(TRY_LOCK, &[Some(&self.0)]).await?)
    }
}

/// Applies every migration of `source` history does not record as finished, in name order, and returns how
/// many ran.
pub async fn deploy<C: Connector>(
    connector: &C,
    source: &impl MigrationSource,
    target: &Target<'_>,
    timeout: Duration,
) -> Result<usize, Error> {
    let mut coordinator = acquire(connector, target.lock_timeout).await?;
    let deadline = Instant::now() + timeout;
    coordinator.set_deadline(deadline);
    let witness = Witness::new();
    if !witness.take(&mut coordinator).await? {
        return Err(Error::TargetMismatch);
    }
    let route = WriterRoute::new(target.schema);
    let mut writer = conn::open(deadline, connector.writer(&route)).await?;
    if witness.take(&mut writer).await? {
        return Err(Error::TargetMismatch);
    }
    let ledger = Ledger::new(target.schema);
    let scripts = ledger.plan(&mut writer, source).await?;
    for script in &scripts {
        let apply = attempt::apply(
            &ledger,
            &route,
            &mut writer,
            &mut coordinator,
            script,
            deadline,
        );
        tokio::pin!(apply);
        tokio::select! {
            result = &mut apply => result?,
            () = log_blockers(connector, &route.application_name, &script.name) => apply.await?,
        }
    }
    coordinator.batch("COMMIT").await?;
    Ok(scripts.len())
}

async fn log_blockers<C: Connector>(connector: &C, writer: &str, name: &str) {
    tokio::time::sleep(Duration::from_millis(100)).await;
    let Ok(mut conn) =
        conn::open(Instant::now() + DIAGNOSTIC_TIMEOUT, connector.coordinator()).await
    else {
        return;
    };
    let Ok(rows) = conn.query(
        "SELECT b.pid::text, coalesce(c.relname, ''), l.mode, coalesce(b.state, ''), coalesce(b.application_name, ''),
                coalesce(date_trunc('second', now() - b.xact_start)::text, '')
         FROM pg_stat_activity w JOIN pg_locks l ON l.pid = w.pid AND NOT l.granted
         JOIN pg_stat_activity b ON b.pid = ANY(pg_blocking_pids(w.pid))
         LEFT JOIN pg_class c ON c.oid = l.relation
         WHERE w.datname = current_database() AND w.application_name = $1::text LIMIT 10",
        &[Some(writer)],
    ).await else {
        return;
    };
    for row in rows {
        if let Ok([pid, relation, mode, state, application, age]) = crate::ledger::fields(row) {
            tracing::warn!(
                "Migration {name} waiting for {mode} on {relation} is blocked by pid {pid} (state {state}, application {application}, transaction open for {age})"
            );
        }
    }
}
