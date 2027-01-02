use std::{
    io,
    pin::Pin,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use litellm_circuit_breaker::{Breaker, Config, Failure};
use sqlx::{PgConnection, PgPool, Postgres, pool::PoolConnection, postgres::PgConnectOptions};
use tokio::{
    net::TcpStream,
    sync::{Mutex as AsyncMutex, OnceCell},
};

use crate::{ConnectOptions, Error, Schema};

const RECOVERY: Duration = Duration::from_secs(30);
/// How long an acquire runs before it checks that the server accepts connections at all. sqlx retries a
/// refused connection and waits on an unanswered one until the acquire timeout, Prisma's `pool_timeout`
/// (60s by default), while Prisma fails the first at once and the second at its `connect_timeout`, so
/// without this check a database that is down stalls every lookup instead of failing it.
// TODO: bound the pool's own connect once sqlx has a per-connect timeout. sqlx-core 0.9.0 bounds it only
// by the acquire deadline, so this dial sees an unanswered TCP handshake but not a stalled TLS or startup.
const DIAL_AFTER: Duration = Duration::from_millis(100);
const DIAL_REUSE: Duration = Duration::from_secs(1);

type Connection = PoolConnection<Postgres>;

#[derive(Default)]
struct Recycled(Mutex<Option<Instant>>);

impl Recycled {
    fn mark(&self, now: Instant) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(now);
    }

    fn predates(&self, now: Instant, age: Duration) -> bool {
        let Some(recycled_at) = *self.0.lock().unwrap_or_else(PoisonError::into_inner) else {
            return false;
        };
        now.checked_sub(age)
            .is_none_or(|opened_at| opened_at <= recycled_at)
    }
}

type Dialing = Pin<Box<dyn Future<Output = io::Result<()>> + Send>>;
type Dial = Box<dyn Fn() -> Dialing + Send + Sync>;

fn tcp(host: String, port: u16) -> Dial {
    Box::new(move || {
        let host = host.clone();
        Box::pin(async move { TcpStream::connect((host.as_str(), port)).await.map(drop) })
    })
}

fn refusal(dialed: io::Result<()>) -> Option<io::ErrorKind> {
    dialed
        .err()
        .map(|error| error.kind())
        .filter(|kind| *kind == io::ErrorKind::ConnectionRefused)
}

struct ConnectWatch {
    dial: Dial,
    connect_timeout: Option<Duration>,
    last: AsyncMutex<Option<(Instant, Option<io::ErrorKind>)>>,
}

impl ConnectWatch {
    fn of(endpoint: &ConnectOptions) -> Result<Option<Self>, Error> {
        if endpoint.socket.is_some() {
            return Ok(None);
        }
        Ok(Some(Self {
            dial: tcp(endpoint.host.clone(), endpoint.port),
            connect_timeout: endpoint.connect_timeout()?,
            last: AsyncMutex::default(),
        }))
    }

    async fn wait_for_failure(&self) -> io::Error {
        loop {
            tokio::time::sleep(DIAL_AFTER).await;
            if let Some(kind) = self.failure().await {
                return kind.into();
            }
        }
    }

    async fn failure(&self) -> Option<io::ErrorKind> {
        let mut last = self.last.lock().await;
        if let Some((dialed_at, failure)) = *last
            && dialed_at.elapsed() < DIAL_REUSE
        {
            return failure;
        }
        let failure = match self.connect_timeout {
            Some(limit) => tokio::time::timeout(limit, (self.dial)())
                .await
                .map_or(Some(io::ErrorKind::TimedOut), refusal),
            None => refusal((self.dial)().await),
        };
        *last = Some((Instant::now(), failure));
        failure
    }
}

struct FailFastPool {
    pool: PgPool,
    watch: Option<Arc<ConnectWatch>>,
}

impl FailFastPool {
    async fn acquire(&self) -> Result<Connection, Error> {
        let Some(watch) = &self.watch else {
            return self.pool.acquire().await.map_err(Error::from);
        };
        tokio::select! {
            biased;
            acquired = self.pool.acquire() => acquired.map_err(Error::from),
            failure = watch.wait_for_failure() => Err(Error::ConnectProbe(failure)),
        }
    }
}

/// Counts a connection as checked out of its pool until dropped.
struct Lease(Arc<AtomicU32>);

impl Lease {
    fn take(checked_out: &Arc<AtomicU32>) -> Self {
        checked_out.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(checked_out))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// How one pool side selects the schema of an operation. Only an endpoint whose schema Prisma sets per session
/// holds an answer about the pooler, and it holds it for as long as the side lives, so a replay never moves.
enum Selection {
    Unpinned,
    Pinned(String),
    Session {
        name: String,
        retained: OnceCell<bool>,
    },
}

impl From<&Schema> for Selection {
    fn from(schema: &Schema) -> Self {
        match schema {
            Schema::Unpinned => Self::Unpinned,
            Schema::Pinned(name) => Self::Pinned(name.clone()),
            Schema::Session(name) => Self::Session {
                name: name.clone(),
                retained: OnceCell::new(),
            },
        }
    }
}

impl Selection {
    fn for_models(&self) -> &str {
        match self {
            Self::Unpinned => Schema::DEFAULT,
            Self::Pinned(name) | Self::Session { name, .. } => name,
        }
    }

    async fn for_raw_sql(
        &self,
        retains_session_settings: impl AsyncFnOnce() -> Result<bool, Error>,
    ) -> Result<Option<&str>, Error> {
        Ok(match self {
            Self::Unpinned => None,
            Self::Pinned(name) => Some(name),
            Self::Session { name, retained } => retained
                .get_or_try_init(|| retains_session_settings())
                .await?
                .then_some(name.as_str()),
        })
    }
}

const PROBE_ROUNDS: usize = 64;

/// Whether a session setting outlives a transaction on this pooler. Each round is one implicit transaction that
/// reads the marker and then sets it. A marker that is there outlived a transaction. A backend this probe marked
/// that no longer has it was reset. A backend seen once says nothing, since a transaction pooler hands each
/// statement to whichever backend is free.
async fn retains_session_settings(connection: &mut PgConnection) -> Result<bool, Error> {
    use sqlx::{Executor, Row};
    let mut marked = Vec::new();
    for _ in 0..PROBE_ROUNDS {
        let row = connection
            .fetch_one(
                "WITH seen AS MATERIALIZED (
                     SELECT pg_catalog.current_setting('litellm.schema_session', true) AS marker
                 )
                 SELECT marker, pg_catalog.pg_backend_pid(),
                        pg_catalog.set_config('litellm.schema_session', 'on', false)
                 FROM seen",
            )
            .await?;
        if row.try_get::<Option<&str>, _>(0)? == Some("on") {
            return Ok(true);
        }
        let backend: i32 = row.try_get(1)?;
        if marked.contains(&backend) {
            return Ok(false);
        }
        marked.push(backend);
    }
    Err(Error::SessionProbeInconclusive)
}

/// A connection and the schema selection of the endpoint that supplied it.
pub struct Checkout<'a> {
    pub connection: Connection,
    schema: &'a Selection,
    _lease: Option<Lease>,
}

impl Checkout<'static> {
    /// A connection from a pool other than [`Pools`], which no health check counts as busy.
    pub fn unpooled(connection: Connection) -> Self {
        static UNPINNED: Selection = Selection::Unpinned;
        Self {
            connection,
            schema: &UNPINNED,
            _lease: None,
        }
    }
}

impl<'a> Checkout<'a> {
    /// The schema a Prisma model operation runs in.
    pub fn model_schema(&self) -> &'a str {
        self.schema.for_models()
    }

    /// The schema an unqualified raw query runs in, or `None` to keep the connection's own search path.
    pub async fn raw_sql_schema(&mut self) -> Result<Option<&'a str>, Error> {
        let schema = self.schema;
        let connection = &mut *self.connection;
        schema
            .for_raw_sql(async || retains_session_settings(connection).await)
            .await
    }
}

struct Side {
    schema: Selection,
    pool: FailFastPool,
    breaker: Breaker,
    recycled: Arc<Recycled>,
    checked_out: Arc<AtomicU32>,
    connect_timeout: Option<Duration>,
}

impl Side {
    fn new(endpoint: &ConnectOptions) -> Result<Self, Error> {
        let recycled = Arc::new(Recycled::default());
        let pool = endpoint
            .pool_options()?
            .before_acquire({
                let recycled = Arc::clone(&recycled);
                move |_, metadata| {
                    let fresh = !recycled.predates(Instant::now(), metadata.age);
                    Box::pin(async move { Ok(fresh) })
                }
            })
            .connect_lazy_with(PgConnectOptions::from(endpoint));
        Ok(Self {
            pool: FailFastPool {
                pool,
                watch: ConnectWatch::of(endpoint)?.map(Arc::new),
            },
            schema: Selection::from(&endpoint.schema),
            recycled,
            checked_out: Arc::default(),
            connect_timeout: endpoint.connect_timeout()?,
            breaker: Breaker::new(
                Config {
                    failure_threshold: 1,
                    recovery_timeout: RECOVERY,
                    ..Config::default()
                },
                Box::new(|_| {}),
            ),
        })
    }

    fn checkout(&self, connection: Connection) -> Checkout<'_> {
        Checkout {
            connection,
            schema: &self.schema,
            _lease: Some(Lease::take(&self.checked_out)),
        }
    }

    async fn acquire_unless_skipped(&self) -> Option<Checkout<'_>> {
        let admission = self.breaker.admit(Instant::now()).ok()?;
        match self.pool.acquire().await {
            Ok(connection) => {
                admission.record_success();
                Some(self.checkout(connection))
            }
            Err(_) => {
                admission.record_failure(Failure::Hard, Instant::now());
                None
            }
        }
    }

    async fn acquire(&self) -> Result<Checkout<'_>, Error> {
        let result = self.pool.acquire().await;
        if result.is_err() {
            self.breaker.record_failure(Failure::Hard, Instant::now());
        }
        result.map(|connection| self.checkout(connection))
    }

    async fn acquire_within_connect_timeout(&self) -> Result<Checkout<'_>, Error> {
        let Some(limit) = self.connect_timeout else {
            return self.acquire().await;
        };
        tokio::time::timeout(limit, self.acquire())
            .await
            .unwrap_or_else(|_| {
                self.breaker.record_failure(Failure::Hard, Instant::now());
                Err(Error::ConnectProbe(io::ErrorKind::TimedOut.into()))
            })
    }
}

async fn acquire_preferring<'a>(
    preferred: &'a Side,
    fallback: Option<&'a Side>,
) -> Result<Checkout<'a>, Error> {
    let Some(fallback) = fallback else {
        return preferred.acquire().await;
    };
    match preferred.acquire_unless_skipped().await {
        Some(connection) => Ok(connection),
        None => fallback.acquire().await,
    }
}

#[derive(Clone)]
pub struct Pools {
    writer: Arc<Side>,
    reader: Option<Arc<Side>>,
    health_check_connecting: Arc<AtomicBool>,
}

/// Held while a health check opens a writer connection on its own task. Dropping it lets the next check start one.
pub(crate) struct HealthCheckConnecting(Arc<AtomicBool>);

impl Drop for HealthCheckConnecting {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Pools {
    pub fn new(writer: &ConnectOptions, reader: Option<&ConnectOptions>) -> Result<Self, Error> {
        Ok(Self {
            writer: Arc::new(Side::new(writer)?),
            reader: reader.map(Side::new).transpose()?.map(Arc::new),
            health_check_connecting: Arc::default(),
        })
    }

    pub(crate) fn start_health_check_connecting(&self) -> Option<HealthCheckConnecting> {
        self.health_check_connecting
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| HealthCheckConnecting(Arc::clone(&self.health_check_connecting)))
    }

    pub fn writer(&self) -> &PgPool {
        &self.writer.pool.pool
    }

    pub fn reader_pool(&self) -> Option<&PgPool> {
        self.reader.as_ref().map(|reader| &reader.pool.pool)
    }

    pub async fn read(&self) -> Result<Checkout<'_>, Error> {
        match &self.reader {
            Some(reader) => acquire_preferring(reader, Some(&self.writer)).await,
            None => self.writer.acquire().await,
        }
    }

    pub async fn read_after_write(&self) -> Result<Checkout<'_>, Error> {
        acquire_preferring(&self.writer, self.reader.as_deref()).await
    }

    /// A connection from the writer alone, failing while the writer is down rather than serving a read
    /// replica that may lag behind its latest commit.
    pub async fn writer_only(&self) -> Result<Checkout<'_>, Error> {
        self.writer.acquire().await
    }

    /// [`Self::writer_only`] for a caller that keeps waiting after its own deadline, given up at the connect timeout.
    /// sqlx bounds a connect only by the pool timeout, so a server that accepts and then never answers would
    /// otherwise keep the slot that long after the database is back.
    pub(crate) async fn writer_only_within_connect_timeout(&self) -> Result<Checkout<'_>, Error> {
        self.writer.acquire_within_connect_timeout().await
    }

    /// Every writer slot holds a connection checked out to a caller. A slot sqlx is still connecting counts toward
    /// its pool size, so the size alone would call a server that never finished a connect busy.
    pub fn writer_is_saturated(&self) -> bool {
        self.writer.checked_out.load(Ordering::Acquire)
            >= self.writer().options().get_max_connections()
    }

    pub fn recycle_after(&self, error: &Error) -> bool {
        if !error.needs_fresh_connections() {
            return false;
        }
        let now = Instant::now();
        self.writer.recycled.mark(now);
        if let Some(reader) = &self.reader {
            reader.recycled.mark(now);
        }
        true
    }

    pub async fn close(&self) {
        self.writer.pool.pool.close().await;
        if let Some(reader) = &self.reader {
            reader.pool.pool.close().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        error::Error as StdError,
        time::{Duration, Instant},
    };

    use rstest::rstest;
    use sqlx::{Connection as _, PgConnection, postgres::PgConnectOptions};

    use super::{ConnectWatch, Dial, FailFastPool, Pools, Recycled, Selection};
    use crate::{
        ConnectOptions, Error, ErrorKind, PoolLimits, Schema,
        test_support::{database_connect_options, local_connect_options},
    };

    #[rstest]
    #[case::nothing_pinned(Schema::Unpinned, true, "public", None)]
    #[case::a_pinned_public(Schema::Pinned("public".into()), false, "public", Some("public"))]
    #[case::a_pinned_custom_schema(Schema::Pinned("foo".into()), false, "foo", Some("foo"))]
    #[case::a_session_the_pooler_keeps(Schema::Session("tenant".into()), true, "tenant", Some("tenant"))]
    #[case::a_session_the_pooler_resets(Schema::Session("tenant".into()), false, "tenant", None)]
    #[tokio::test]
    async fn an_endpoint_selects_the_schema_of_model_and_raw_operations(
        #[case] schema: Schema,
        #[case] retained: bool,
        #[case] models: &str,
        #[case] raw_sql: Option<&str>,
    ) -> Result<(), Error> {
        let selection = Selection::from(&schema);

        assert_eq!(selection.for_models(), models);
        assert_eq!(selection.for_raw_sql(async || Ok(retained)).await?, raw_sql);
        assert_eq!(
            selection.for_raw_sql(async || Ok(!retained)).await?,
            raw_sql
        );
        Ok(())
    }

    #[rstest]
    #[case::never_recycled(None, 5, false)]
    #[case::opened_before_the_recycle(Some(10), 30, true)]
    #[case::opened_after_the_recycle(Some(10), 5, false)]
    fn discards_connections_opened_before_a_recycle(
        #[case] recycled_seconds_ago: Option<u64>,
        #[case] age_seconds: u64,
        #[case] stale: bool,
    ) {
        let now = Instant::now() + Duration::from_secs(60);
        let recycled = Recycled::default();
        if let Some(ago) = recycled_seconds_ago {
            recycled.mark(now - Duration::from_secs(ago));
        }

        assert_eq!(
            recycled.predates(now, Duration::from_secs(age_seconds)),
            stale
        );
    }

    async fn backend_pid(pools: &Pools) -> Result<i32, sqlx::Error> {
        #[expect(clippy::disallowed_methods, reason = "A probe query needs no schema")]
        sqlx::query_scalar("SELECT pg_backend_pid()")
            .fetch_one(&mut *pools.writer().acquire().await?)
            .await
    }

    async fn raised(pools: &Pools, code: &str) -> Result<Error, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Test query must raise the requested SQLSTATE"
        )]
        let error = sqlx::query(sqlx::AssertSqlSafe(format!(
            "DO $$ BEGIN RAISE EXCEPTION USING ERRCODE = '{code}'; END $$"
        )))
        .execute(pools.writer())
        .await
        .expect_err("PostgreSQL must raise the requested error");
        Ok(Error::from(error))
    }

    #[rstest]
    #[case::read_only_writer("25006", true)]
    #[case::lock_timeout("55P03", false)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn recycles_pooled_connections_only_after_errors_that_poison_them(
        #[case] code: &str,
        #[case] recycled: bool,
    ) -> Result<(), Box<dyn StdError>> {
        let pools = Pools::new(&database_connect_options()?, None)?;
        let before = backend_pid(&pools).await?;

        assert_eq!(pools.recycle_after(&raised(&pools, code).await?), recycled);

        assert_eq!(backend_pid(&pools).await? != before, recycled);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_schema_change_under_a_cached_plan_is_recovered_by_a_recycle()
    -> Result<(), Box<dyn StdError>> {
        let endpoint = database_connect_options()?;
        let pools = Pools::new(
            &ConnectOptions {
                pool: PoolLimits {
                    max_connections: 1,
                    ..endpoint.pool
                },
                ..endpoint.clone()
            },
            None,
        )?;
        let table = format!("native_stale_plan_probe_{}", std::process::id());
        let select = format!("SELECT * FROM {table}");
        #[expect(clippy::disallowed_methods, reason = "A scratch table needs no schema")]
        let run = |sql: &str| sqlx::query(sqlx::AssertSqlSafe(sql.to_owned()));
        let mut admin = PgConnection::connect_with(&PgConnectOptions::from(&endpoint)).await?;
        run(&format!("CREATE TABLE {table} (id int)"))
            .execute(&mut admin)
            .await?;

        let outcome = async {
            run(&select).fetch_all(pools.writer()).await?;
            run(&format!("ALTER TABLE {table} ADD COLUMN extra int"))
                .execute(&mut admin)
                .await?;
            let before = backend_pid(&pools).await?;
            let mut transaction = pools.writer().begin().await?;
            let stale = Error::from(
                run(&select)
                    .fetch_all(&mut *transaction)
                    .await
                    .expect_err("the cached plan must be stale"),
            );
            drop(transaction);
            let recycled = pools.recycle_after(&stale);
            let replaced = backend_pid(&pools).await? != before;
            run(&select).fetch_all(pools.writer()).await?;
            Ok::<_, Box<dyn StdError>>((stale.kind(), recycled, replaced))
        }
        .await;
        run(&format!("DROP TABLE {table}"))
            .execute(&mut admin)
            .await?;

        assert_eq!(outcome?, (ErrorKind::StalePlan, true, true));
        Ok(())
    }

    fn read_only(endpoint: &ConnectOptions) -> ConnectOptions {
        ConnectOptions {
            options: vec![("default_transaction_read_only".to_owned(), "on".to_owned())],
            ..endpoint.clone()
        }
    }

    fn unreachable(endpoint: &ConnectOptions) -> ConnectOptions {
        ConnectOptions {
            host: "127.0.0.1".to_owned(),
            port: 1,
            pool: PoolLimits {
                acquire_timeout_seconds: Some(2.0),
                ..endpoint.pool
            },
            ..endpoint.clone()
        }
    }

    async fn is_read_only(connection: &mut PgConnection) -> Result<bool, sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Session settings are not part of the compile-checked schema"
        )]
        let setting: String = sqlx::query_scalar("SHOW default_transaction_read_only")
            .fetch_one(connection)
            .await?;
        Ok(setting == "on")
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_go_to_the_reader_and_read_after_write_to_the_writer()
    -> Result<(), Box<dyn StdError>> {
        let writer = database_connect_options()?;
        let pools = Pools::new(&writer, Some(&read_only(&writer)))?;

        assert!(is_read_only(&mut pools.read().await?.connection).await?);
        assert!(!is_read_only(&mut pools.read_after_write().await?.connection).await?);
        assert!(!is_read_only(&mut *pools.writer().acquire().await?).await?);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn writes_sent_to_the_reader_fail_read_only() -> Result<(), Box<dyn StdError>> {
        let writer = database_connect_options()?;
        let pools = Pools::new(&writer, Some(&read_only(&writer)))?;
        let mut connection = pools.read().await?.connection;

        #[expect(clippy::disallowed_methods, reason = "A scratch table needs no schema")]
        let error = sqlx::query("CREATE TABLE native_reader_write_probe (id int)")
            .execute(&mut *connection)
            .await
            .expect_err("a read-only session must reject writes");

        assert_eq!(
            error.as_database_error().and_then(|error| error.code()),
            Some("25006".into())
        );
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn every_read_uses_the_writer_without_a_reader() -> Result<(), Box<dyn StdError>> {
        let pools = Pools::new(&database_connect_options()?, None)?;

        assert!(pools.reader_pool().is_none());
        assert!(!is_read_only(&mut pools.read().await?.connection).await?);
        assert!(!is_read_only(&mut pools.read_after_write().await?.connection).await?);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn unreachable_reader_falls_back_once_then_skips_it() -> Result<(), Box<dyn StdError>> {
        let writer = database_connect_options()?;
        let pools = Pools::new(&writer, Some(&unreachable(&writer)))?;

        assert!(!is_read_only(&mut pools.read().await?.connection).await?);
        let started = Instant::now();
        assert!(!is_read_only(&mut pools.read().await?.connection).await?);

        assert!(started.elapsed().as_secs_f64() < 1.0);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn reads_stay_on_the_reader_while_the_writer_is_down() -> Result<(), Box<dyn StdError>> {
        let reader = read_only(&database_connect_options()?);
        let pools = Pools::new(&unreachable(&reader), Some(&reader))?;

        assert!(is_read_only(&mut pools.read().await?.connection).await?);
        assert!(pools.writer().acquire().await.is_err());
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn read_after_write_yields_to_the_reader_while_the_writer_is_down()
    -> Result<(), Box<dyn StdError>> {
        let reader = read_only(&database_connect_options()?);
        let pools = Pools::new(&unreachable(&reader), Some(&reader))?;

        assert!(is_read_only(&mut pools.read_after_write().await?.connection).await?);
        let started = Instant::now();
        assert!(is_read_only(&mut pools.read_after_write().await?.connection).await?);

        assert!(started.elapsed().as_secs_f64() < 1.0);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn writer_only_fails_while_the_writer_is_down_despite_a_healthy_reader()
    -> Result<(), Box<dyn StdError>> {
        let reader = read_only(&database_connect_options()?);
        let pools = Pools::new(&unreachable(&reader), Some(&reader))?;

        assert!(pools.writer_only().await.is_err());
        assert!(pools.writer_only().await.is_err());
        assert!(is_read_only(&mut pools.read().await?.connection).await?);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn writer_only_uses_the_writer_when_a_reader_is_configured()
    -> Result<(), Box<dyn StdError>> {
        let writer = database_connect_options()?;
        let pools = Pools::new(&writer, Some(&read_only(&writer)))?;

        assert!(!is_read_only(&mut pools.writer_only().await?.connection).await?);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn concurrent_waiters_share_one_refusal_probe() -> Result<(), Box<dyn StdError>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let accepted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&accepted);
        let server = tokio::spawn(async move {
            while listener.accept().await.is_ok() {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        });
        let watch =
            ConnectWatch::of(&local_connect_options(port))?.ok_or("a TCP endpoint has a watch")?;

        let verdicts = futures_util::future::join_all((0..20).map(|_| watch.failure())).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        server.abort();

        assert!(verdicts.iter().all(Option::is_none));
        assert_eq!(accepted.load(std::sync::atomic::Ordering::SeqCst), 1);
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn a_waiter_fails_once_the_server_starts_refusing() -> Result<(), Box<dyn StdError>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let watch =
            ConnectWatch::of(&local_connect_options(port))?.ok_or("a TCP endpoint has a watch")?;
        let started = Instant::now();
        let waiter = tokio::spawn(async move { watch.wait_for_failure().await });

        tokio::time::sleep(Duration::from_millis(300)).await;
        drop(listener);
        let refused = tokio::time::timeout(Duration::from_secs(5), waiter).await??;

        assert_eq!(refused.kind(), std::io::ErrorKind::ConnectionRefused);
        assert!(started.elapsed() > Duration::from_millis(300));
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusing_server_fails_the_acquire_long_before_its_timeout()
    -> Result<(), Box<dyn StdError>> {
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let refusing = local_connect_options(closed_port);
        let pools = Pools::new(&refusing, None)?;
        let started = Instant::now();

        let error = pools
            .writer_only()
            .await
            .err()
            .ok_or("a refusing server handed out a connection")?;

        assert_eq!(error.kind(), ErrorKind::Unreachable);
        assert!(started.elapsed() < Duration::from_secs(5));
        Ok(())
    }

    fn never_answers() -> Dial {
        Box::new(|| Box::pin(std::future::pending()))
    }

    fn silent(connect_timeout_seconds: Option<f64>) -> Result<ConnectWatch, Box<dyn StdError>> {
        let endpoint = local_connect_options(1);
        let watch = ConnectWatch::of(&ConnectOptions {
            pool: PoolLimits {
                connect_timeout_seconds,
                ..endpoint.pool
            },
            ..endpoint
        })?
        .ok_or("a TCP endpoint has a watch")?;
        Ok(ConnectWatch {
            dial: never_answers(),
            ..watch
        })
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn an_unanswered_handshake_fails_the_waiter_at_the_connect_timeout()
    -> Result<(), Box<dyn StdError>> {
        let watch = silent(Some(5.0))?;
        let started = tokio::time::Instant::now();

        let failure = watch.wait_for_failure().await;

        assert_eq!(failure.kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(
            started.elapsed(),
            super::DIAL_AFTER + Duration::from_secs(5)
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn an_unanswered_handshake_keeps_waiting_without_a_connect_timeout()
    -> Result<(), Box<dyn StdError>> {
        let watch = silent(None)?;

        let waited =
            tokio::time::timeout(Duration::from_secs(3600), watch.wait_for_failure()).await;

        assert!(waited.is_err());
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    async fn an_unanswered_handshake_fails_the_acquire_as_unreachable_long_before_its_timeout()
    -> Result<(), Box<dyn StdError>> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let pool = FailFastPool {
            pool: local_connect_options(listener.local_addr()?.port()).pool()?,
            watch: Some(std::sync::Arc::new(silent(Some(0.2))?)),
        };
        let started = Instant::now();

        let error = pool
            .acquire()
            .await
            .err()
            .ok_or("a server that never answers handed out a connection")?;

        assert_eq!(error.kind(), ErrorKind::Unreachable);
        assert!(error.is_requeue_safe());
        assert!(started.elapsed() < Duration::from_secs(5));
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn read_after_write_fails_when_the_only_database_is_down() -> Result<(), Box<dyn StdError>>
    {
        let pools = Pools::new(&unreachable(&database_connect_options()?), None)?;

        assert!(pools.read_after_write().await.is_err());
        Ok(())
    }
}
