//! Per-test PostgreSQL databases inside the owned `litellm_rust_*` namespace.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use litellm_infra_postgres::pools::PoolSizes;
use sqlx::{Connection, PgConnection, PgPool, postgres::PgPoolOptions};
use url::Url;
use xtask::db::{DbKind, DbTarget, owned_db_name};

use crate::{SupportError, check_case, env::TestEnv, workspace_root};

/// The template clones of this process, set once the template has been rebuilt (per process
/// only: concurrent test processes of one workspace share the template name, so run one suite at
/// a time). The lock is held only while the template is rebuilt and the clone workers start.
/// Clones run outside it: `createdb -T` needs the template to have no open connection, not
/// exclusive use, so several clones of the same template run at once.
static PREFETCH: Mutex<Option<Arc<Prefetch>>> = Mutex::new(None);

/// The queue of databases to drop in the background, set by the first `TestDb` of the process.
static DROPS: Mutex<Option<Sender<DbTarget>>> = Mutex::new(None);

/// Template clones kept ready ahead of `TestDb::fresh`, so a test does not wait for `createdb`.
const PREFETCH_DEPTH: usize = 4;

/// Threads keeping the ready clones topped up.
const CLONE_WORKERS: usize = 2;

/// Pause after a failed background clone before the next attempt; `TestDb::fresh` clones on its
/// own thread meanwhile, so the error also reaches the test.
const CLONE_RETRY: Duration = Duration::from_secs(1);

/// Threads dropping released databases. `DROP DATABASE` waits for a forced checkpoint, so it
/// runs off the test thread.
const DROP_WORKERS: usize = 4;

/// Case databases of this workspace whose ULID is older than this when the first `TestDb` of a
/// process is made are leftovers of an interrupted run (the drop queue does not outlive the
/// process) and are dropped. No test holds a database this long, and a ready clone of a running
/// process is used within seconds, so a concurrent process never loses a live database.
const SWEEP_MIN_AGE: Duration = Duration::from_secs(3600);

/// Connection cap per test pool; the shared server has a limited `max_connections` budget.
const POOL_MAX_CONNECTIONS: u32 = 2;

/// Longest a test pool waits for a connection before failing instead of hanging.
const POOL_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(10);

/// A freshly created database, dropped when the value is dropped.
#[derive(Debug)]
pub struct TestDb {
    target: DbTarget,
}

impl TestDb {
    /// Creates an empty uniquely named database; `case` must be one plain path component.
    pub fn empty(case: &str) -> Result<TestDb, SupportError> {
        check_case(case)?;
        let env = TestEnv::get()?;
        start_drop_queue(env)?;
        let target = case_target(&env.pg_admin_url, &env.workspace_tag);
        xtask::db::create(&target, None)?;
        Ok(TestDb { target })
    }

    /// A uniquely named database cloned from the template holding `scripts/schema.sql`, taken
    /// from the clones made ahead in the background (or cloned on this thread when none is ready).
    /// The first call in a process rebuilds the template from the current schema file.
    pub fn fresh(case: &str) -> Result<TestDb, SupportError> {
        check_case(case)?;
        let env = TestEnv::get()?;
        start_drop_queue(env)?;
        let target = prefetch(env)?.take()?;
        Ok(TestDb { target })
    }

    /// A pool of at most two connections to this database.
    pub async fn pool(&self) -> Result<PgPool, SupportError> {
        Ok(PgPoolOptions::new()
            .max_connections(POOL_MAX_CONNECTIONS)
            .acquire_timeout(POOL_ACQUIRE_TIMEOUT)
            .connect(self.target.url().as_str())
            .await?)
    }

    /// Connection URL of this database.
    pub fn url(&self) -> String {
        self.target.url().to_string()
    }

    /// Database name.
    pub fn name(&self) -> &str {
        &self.target.name
    }

    /// Closes this database to new connections (`CONNECTION LIMIT 0`) over one held
    /// connection, then terminates every other backend of the current role in it, so each
    /// client sees its connections fail until [`ClosedDb::reopen`]. Refuses (and changes
    /// nothing) unless the connection is to this owned database and the role is not a
    /// superuser (the limit does not bind one). Returns the number of backends signalled.
    pub async fn close_to_new_connections(&self) -> Result<(ClosedDb, u64), SupportError> {
        xtask::db::assert_owned_name(self.name())?;
        let mut conn = PgConnection::connect(self.target.url().as_str()).await?;
        let role = sqlx::query!(
            r#"SELECT current_database() AS "database!", rolsuper AS "superuser!"
                 FROM pg_roles WHERE rolname = current_user"#
        )
        .fetch_one(&mut conn)
        .await?;
        if role.database != self.name() || role.superuser {
            return Err(SupportError::Command(format!(
                "refusing to close `{}`: connected to `{}`, superuser {}",
                self.name(),
                role.database,
                role.superuser
            )));
        }
        sqlx::query!(
            "DO $$ BEGIN
               EXECUTE format('ALTER DATABASE %I CONNECTION LIMIT 0', current_database());
             END $$"
        )
        .execute(&mut conn)
        .await?;
        let killed = sqlx::query_scalar!(
            r#"SELECT count(pg_terminate_backend(pid)) AS "n!"
               FROM pg_stat_activity
               WHERE datname = current_database()
                 AND usename = current_user
                 AND pid <> pg_backend_pid()"#
        )
        .fetch_one(&mut conn)
        .await?;
        let killed = u64::try_from(killed)
            .map_err(|_| SupportError::Command(format!("negative count {killed}")))?;
        Ok((ClosedDb { conn }, killed))
    }
}

/// A database closed by [`TestDb::close_to_new_connections`]; dropping it without
/// [`ClosedDb::reopen`] leaves the limit, which the database's drop does not need lifted: a
/// failed test relies on `TestDb::drop` removing the database through the maintenance database.
#[derive(Debug)]
pub struct ClosedDb {
    conn: PgConnection,
}

impl ClosedDb {
    /// Lifts the connection limit and closes the held connection.
    pub async fn reopen(mut self) -> Result<(), SupportError> {
        sqlx::query!(
            "DO $$ BEGIN
               EXECUTE format('ALTER DATABASE %I CONNECTION LIMIT -1', current_database());
             END $$"
        )
        .execute(&mut self.conn)
        .await?;
        self.conn.close().await?;
        Ok(())
    }
}

/// Hands the database to the background drop queue; it is dropped on this thread only when the
/// queue is unavailable.
impl Drop for TestDb {
    fn drop(&mut self) {
        let queue = DROPS.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let unsent = match queue {
            Some(queue) => queue.send(self.target.clone()).err().map(|e| e.0),
            None => Some(self.target.clone()),
        };
        if let Some(target) = unsent {
            drop_now(&target);
        }
    }
}

/// A new case database name of the workspace tagged `tag`.
fn case_target(admin_url: &Url, tag: &str) -> DbTarget {
    DbTarget {
        admin_url: admin_url.clone(),
        name: owned_db_name(tag, &DbKind::Case(ulid::Ulid::new())),
    }
}

/// Clones of the template made ahead of use by background threads.
struct Prefetch {
    template: DbTarget,
    tag: String,
    ready: Mutex<VecDeque<DbTarget>>,
    wanted: Condvar,
}

impl Prefetch {
    /// Starts the clone workers; they run for the rest of the process.
    fn start(template: DbTarget, tag: String) -> Result<Arc<Prefetch>, SupportError> {
        let prefetch = Arc::new(Prefetch {
            template,
            tag,
            ready: Mutex::new(VecDeque::new()),
            wanted: Condvar::new(),
        });
        for worker in 0..CLONE_WORKERS {
            let filler = Arc::clone(&prefetch);
            thread::Builder::new()
                .name(format!("test-db-clone-{worker}"))
                .spawn(move || filler.fill())?;
        }
        Ok(prefetch)
    }

    /// A ready clone, or a new one made on the calling thread when none is ready.
    fn take(&self) -> Result<DbTarget, SupportError> {
        let ready = self
            .ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front();
        self.wanted.notify_one();
        match ready {
            Some(target) => Ok(target),
            None => self.clone_template(),
        }
    }

    fn clone_template(&self) -> Result<DbTarget, SupportError> {
        let target = case_target(&self.template.admin_url, &self.tag);
        xtask::db::create(&target, Some(&self.template.name))?;
        Ok(target)
    }

    /// Keeps up to `PREFETCH_DEPTH` clones ready.
    fn fill(&self) {
        loop {
            {
                let mut ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
                while ready.len() >= PREFETCH_DEPTH {
                    ready = self
                        .wanted
                        .wait(ready)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
            match self.clone_template() {
                Ok(target) => self
                    .ready
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push_back(target),
                Err(err) => {
                    eprintln!(
                        "background clone of {} failed: {err}",
                        self.template.name
                    );
                    thread::sleep(CLONE_RETRY);
                }
            }
        }
    }
}

/// The template clones of this process; the first call rebuilds the template.
fn prefetch(env: &TestEnv) -> Result<Arc<Prefetch>, SupportError> {
    let mut slot = PREFETCH.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(prefetch) = slot.as_ref() {
        return Ok(Arc::clone(prefetch));
    }
    let template = DbTarget {
        admin_url: env.pg_admin_url.clone(),
        name: owned_db_name(&env.workspace_tag, &DbKind::Template),
    };
    xtask::db::reset(&workspace_root(), &template)?;
    let prefetch = Prefetch::start(template, env.workspace_tag.clone())?;
    *slot = Some(Arc::clone(&prefetch));
    Ok(prefetch)
}

/// Starts the drop workers once per process and queues the leftovers of earlier runs.
fn start_drop_queue(env: &TestEnv) -> Result<(), SupportError> {
    let mut slot = DROPS.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.is_some() {
        return Ok(());
    }
    let (queue, released) = mpsc::channel();
    let released = Arc::new(Mutex::new(released));
    for worker in 0..DROP_WORKERS {
        let released = Arc::clone(&released);
        thread::Builder::new()
            .name(format!("test-db-drop-{worker}"))
            .spawn(move || drop_worker(&released))?;
    }
    sweep_leftovers(env, &queue)?;
    *slot = Some(queue);
    Ok(())
}

/// Drops queued databases until every sender is gone.
fn drop_worker(released: &Mutex<Receiver<DbTarget>>) {
    loop {
        let next = released
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recv();
        match next {
            Ok(target) => drop_now(&target),
            Err(mpsc::RecvError) => return,
        }
    }
}

fn drop_now(target: &DbTarget) {
    if let Err(err) = xtask::db::drop(target) {
        eprintln!("failed to drop test database {}: {err}", target.name);
    }
}

/// Queues the case databases of this workspace older than `SWEEP_MIN_AGE`.
fn sweep_leftovers(env: &TestEnv, queue: &Sender<DbTarget>) -> Result<(), SupportError> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| SupportError::Command(format!("system clock before 1970: {err}")))?;
    let cutoff = now.saturating_sub(SWEEP_MIN_AGE).as_millis();
    for name in xtask::db::list_case_databases(&env.pg_admin_url, &env.workspace_tag)? {
        let Some((_, id)) = name.rsplit_once("_t_") else {
            continue;
        };
        let Ok(id) = ulid::Ulid::from_string(&id.to_uppercase()) else {
            continue;
        };
        if u128::from(id.timestamp_ms()) < cutoff {
            queue
                .send(DbTarget {
                    admin_url: env.pg_admin_url.clone(),
                    name,
                })
                .map_err(|_| SupportError::Command("test database drop queue closed".into()))?;
        }
    }
    Ok(())
}

/// Pool sizes for every test `PgPools`: about six connections in total, so parallel tests stay
/// inside the shared server's connection budget.
pub fn test_pool_sizes() -> PoolSizes {
    PoolSizes {
        auth: 1,
        admission: 2,
        admin: 1,
        jobs: 1,
        analytics: 1,
        logging: 1,
    }
}

/// Terminates every other backend of `db` that carries `application_name`. Refuses (and
/// touches nothing) unless the connected database is exactly `db` and `db` is an owned
/// `litellm_rust_*` name; the filter also pins `usename = current_user`, so no other database
/// or role is ever affected. Returns the number of backends signalled.
pub async fn terminate_own_backends(
    db: &TestDb,
    application_name: &str,
) -> Result<u64, SupportError> {
    xtask::db::assert_owned_name(db.name())?;
    let pool = db.pool().await?;
    let connected = sqlx::query_scalar!(r#"SELECT current_database() AS "name!""#)
        .fetch_one(&pool)
        .await?;
    if connected != db.name() {
        return Err(SupportError::Command(format!(
            "refusing to terminate backends: connected to `{connected}`, expected `{}`",
            db.name()
        )));
    }
    let killed = sqlx::query_scalar!(
        r#"SELECT count(pg_terminate_backend(pid)) AS "n!"
           FROM pg_stat_activity
           WHERE datname = current_database()
             AND usename = current_user
             AND application_name = $1
             AND pid <> pg_backend_pid()"#,
        application_name
    )
    .fetch_one(&pool)
    .await?;
    u64::try_from(killed).map_err(|_| SupportError::Command(format!("negative count {killed}")))
}

/// The SQLSTATE code of `err` when it is a database error.
pub fn sqlstate(err: sqlx::Error) -> Option<String> {
    err.as_database_error()
        .and_then(|e| e.code())
        .map(|c| c.into_owned())
}
