//! Per-test PostgreSQL databases inside the owned `litellm_rust_*` namespace.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use litellm_infra_postgres::pools::PoolSizes;
use sqlx::{Connection, PgConnection, PgPool, postgres::PgPoolOptions};
use xtask::db::{DbKind, DbTarget, owned_db_name};

use crate::{SupportError, check_case, env::TestEnv, workspace_root};

/// Whether this process already rebuilt the template database (per process only: concurrent
/// test processes of one workspace share the template name, so run one suite at a time). The lock
/// is held only while the template is checked and rebuilt. Case databases are cloned after it is
/// released: `createdb -T` needs the template to have no open connection, not exclusive use, so
/// several clones of the same template run at once.
static TEMPLATE_BUILT: Mutex<bool> = Mutex::new(false);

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
        let target = DbTarget {
            admin_url: env.pg_admin_url.clone(),
            name: owned_db_name(&env.workspace_tag, &DbKind::Case(ulid::Ulid::new())),
        };
        xtask::db::create(&target, None)?;
        Ok(TestDb { target })
    }

    /// Creates a uniquely named database cloned from the template holding `scripts/schema.sql`.
    /// The first call in a process rebuilds the template from the current schema file.
    pub fn fresh(case: &str) -> Result<TestDb, SupportError> {
        check_case(case)?;
        let env = TestEnv::get()?;
        let template = DbTarget {
            admin_url: env.pg_admin_url.clone(),
            name: owned_db_name(&env.workspace_tag, &DbKind::Template),
        };
        let target = DbTarget {
            admin_url: env.pg_admin_url.clone(),
            name: owned_db_name(&env.workspace_tag, &DbKind::Case(ulid::Ulid::new())),
        };
        {
            let mut built = TEMPLATE_BUILT
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !*built {
                xtask::db::reset(&workspace_root(), &template)?;
                *built = true;
            }
        }
        xtask::db::create(&target, Some(&template.name))?;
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

impl Drop for TestDb {
    fn drop(&mut self) {
        if let Err(err) = xtask::db::drop(&self.target) {
            eprintln!("failed to drop test database {}: {err}", self.target.name);
        }
    }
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
