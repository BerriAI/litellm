use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use redis::{
    AsyncConnectionConfig, Cmd, ErrorKind, RedisFuture, RedisResult, ServerErrorKind, Value,
    aio::{ConnectionLike, MultiplexedConnection},
    cluster::ClusterClientBuilder,
    cluster_async::ClusterConnection,
};
use tokio::sync::Notify;
use tokio::task::AbortHandle;

use crate::config::{RedisConfig, RedisMode};
use crate::error::RedisError;
use crate::keys::hash_tag;
use crate::script::Script;

const BACKOFF_START: Duration = Duration::from_millis(500);
const BACKOFF_MAX: Duration = Duration::from_secs(30);

/// Whether the client currently holds a connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RedisStatus {
    /// Connected.
    Up,
    /// Not connected; a background task keeps retrying with exponential backoff.
    Down {
        /// When the connection was lost (or the client was created).
        since: jiff::Timestamp,
        /// The most recent failure as fixed category text (never driver message text).
        error: String,
    },
}

#[derive(Clone)]
enum Connection {
    Single(MultiplexedConnection),
    Cluster(ClusterConnection),
}

impl ConnectionLike for Connection {
    fn req_packed_command<'a>(&'a mut self, cmd: &'a Cmd) -> RedisFuture<'a, Value> {
        match self {
            Self::Single(conn) => conn.req_packed_command(cmd),
            Self::Cluster(conn) => conn.req_packed_command(cmd),
        }
    }

    fn req_packed_commands<'a>(
        &'a mut self,
        pipeline: &'a redis::Pipeline,
        offset: usize,
        count: usize,
    ) -> RedisFuture<'a, Vec<Value>> {
        match self {
            Self::Single(conn) => conn.req_packed_commands(pipeline, offset, count),
            Self::Cluster(conn) => conn.req_packed_commands(pipeline, offset, count),
        }
    }

    fn get_db(&self) -> i64 {
        match self {
            Self::Single(conn) => conn.get_db(),
            Self::Cluster(conn) => conn.get_db(),
        }
    }
}

struct State {
    connection: Option<Connection>,
    /// Bumped per established connection; a failure report only counts for its own connection.
    generation: u64,
    status: RedisStatus,
}

struct Shared {
    config: RedisConfig,
    state: Mutex<State>,
    reconnect: Notify,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_up(&self, connection: Connection) -> u64 {
        let mut state = self.lock();
        state.generation += 1;
        state.connection = Some(connection);
        state.status = RedisStatus::Up;
        state.generation
    }

    /// Records a failed connect attempt, keeping the original `since` of an ongoing outage.
    fn set_down(&self, error: String) {
        Self::mark_down(&mut self.lock(), error);
    }

    fn mark_down(state: &mut State, error: String) {
        state.connection = None;
        let since = match &state.status {
            RedisStatus::Down { since, .. } => *since,
            RedisStatus::Up => jiff::Timestamp::now(),
        };
        state.status = RedisStatus::Down { since, error };
    }

    /// Drops connection `generation` if it is still the current one; `false` when a newer
    /// connection has replaced it (a late failure of the old one must not tear down the new).
    /// The check and the drop happen under one lock acquisition, so a connection established in
    /// between can never be torn down by the old one's failure.
    fn drop_connection(&self, generation: u64, error: &str) -> bool {
        let mut state = self.lock();
        let current = state.connection.is_some() && state.generation == generation;
        if current {
            Self::mark_down(&mut state, error.to_owned());
        }
        current
    }

    /// Reports a broken connection from a command and wakes the supervisor to replace it.
    fn connection_lost(&self, generation: u64, error: &str) {
        if self.drop_connection(generation, error) {
            self.reconnect.notify_one();
        }
    }

    /// Pings the live connection; any failure drops it so the supervisor reconnects.
    async fn health_check(&self, mut connection: Connection, generation: u64) -> bool {
        let timeout = self.config.response_timeout;
        let reply = tokio::time::timeout(
            timeout,
            redis::cmd("PING").query_async::<String>(&mut connection),
        )
        .await;
        let failure = match reply {
            Ok(Ok(_)) => return true,
            Ok(Err(error)) => category(&error),
            Err(_) => "timed out",
        };
        self.drop_connection(generation, failure);
        false
    }

    async fn connect(&self) -> RedisResult<Connection> {
        let connect_timeout = self.config.connect_timeout;
        let response_timeout = self.config.response_timeout;
        match &self.config.mode {
            RedisMode::Single { url } => {
                let client = redis::Client::open(url.expose())?;
                let config = AsyncConnectionConfig::new()
                    .set_connection_timeout(Some(connect_timeout))
                    .set_response_timeout(Some(response_timeout));
                Ok(Connection::Single(
                    client
                        .get_multiplexed_async_connection_with_config(&config)
                        .await?,
                ))
            }
            RedisMode::Cluster { urls } => {
                let client = ClusterClientBuilder::new(urls.iter().map(|url| url.expose()))
                    .connection_timeout(connect_timeout)
                    .response_timeout(response_timeout)
                    .build()?;
                Ok(Connection::Cluster(client.get_async_connection().await?))
            }
        }
    }

    /// Returns when the connection is reported lost or fails a periodic health ping, which is
    /// what detects a silent partition (no reset, no reply).
    async fn watch(&self, connection: Connection, generation: u64) {
        loop {
            tokio::select! {
                () = self.reconnect.notified() => return,
                () = tokio::time::sleep(self.config.health_interval) => {
                    if !self.health_check(connection.clone(), generation).await {
                        return;
                    }
                }
            }
        }
    }

    /// Keeps one connection alive: reconnects with 0.5 s to 30 s exponential backoff.
    async fn supervise(self: Arc<Self>) {
        let mut delay = BACKOFF_START;
        loop {
            match self.connect().await {
                Ok(connection) => {
                    let generation = self.set_up(connection.clone());
                    delay = BACKOFF_START;
                    self.watch(connection, generation).await;
                }
                Err(error) => {
                    self.set_down(category(&error).to_owned());
                    tokio::time::sleep(delay).await;
                    delay = (delay * 2).min(BACKOFF_MAX);
                }
            }
        }
    }
}

struct Inner {
    shared: Arc<Shared>,
    supervisor: Option<AbortHandle>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some(handle) = &self.supervisor {
            handle.abort();
        }
    }
}

/// Redis client that connects in the background and reports its state instead of failing.
#[derive(Clone)]
pub struct RedisClient {
    inner: Arc<Inner>,
}

impl fmt::Debug for RedisClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisClient")
            .field("config", &self.inner.shared.config)
            .field("status", &self.status())
            .finish()
    }
}

impl RedisClient {
    /// Returns immediately; a task on the current tokio runtime connects and reconnects. Without
    /// a runtime no task can run and the client stays `Down`.
    pub fn connect_lazy(config: RedisConfig) -> RedisClient {
        let shared = Arc::new(Shared {
            config,
            state: Mutex::new(State {
                connection: None,
                generation: 0,
                status: RedisStatus::Down {
                    since: jiff::Timestamp::now(),
                    error: "not connected yet".to_owned(),
                },
            }),
            reconnect: Notify::new(),
        });
        let supervisor = match tokio::runtime::Handle::try_current() {
            Ok(runtime) => Some(
                runtime
                    .spawn(Arc::clone(&shared).supervise())
                    .abort_handle(),
            ),
            Err(_) => {
                shared.set_down("no tokio runtime to connect on".to_owned());
                None
            }
        };
        RedisClient {
            inner: Arc::new(Inner { shared, supervisor }),
        }
    }

    /// Current connection state.
    pub fn status(&self) -> RedisStatus {
        self.inner.shared.lock().status.clone()
    }

    /// Round-trip time of `PING`.
    pub async fn ping(&self) -> Result<Duration, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let started = Instant::now();
        let reply: RedisResult<String> = redis::cmd("PING").query_async(&mut connection).await;
        reply.map_err(|error| self.fail(&error, generation))?;
        Ok(started.elapsed())
    }

    /// Publishes `message` on `channel` (`PUBLISH`); how many subscribers heard it is not reported.
    pub async fn publish(&self, channel: &str, message: &[u8]) -> Result<(), RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<i64> = redis::cmd("PUBLISH")
            .arg(channel)
            .arg(message)
            .query_async(&mut connection)
            .await;
        reply
            .map(drop)
            .map_err(|error| self.fail(&error, generation))
    }

    /// The messages published on `channel` from now on, read over a connection of their own (a
    /// subscribed connection cannot run commands). In cluster mode the first seed node is
    /// subscribed: classic publish/subscribe reaches every node. The stream ends when the
    /// connection is lost.
    pub async fn subscribe(
        &self,
        channel: &str,
    ) -> Result<BoxStream<'static, Vec<u8>>, RedisError> {
        let config = &self.inner.shared.config;
        let url = match &config.mode {
            RedisMode::Single { url } => url,
            RedisMode::Cluster { urls } => urls.first().ok_or(RedisError::InvalidUrl)?,
        };
        let client = redis::Client::open(url.expose()).map_err(|_| RedisError::InvalidUrl)?;
        let opened = tokio::time::timeout(config.connect_timeout, async {
            let mut pubsub = client.get_async_pubsub().await?;
            pubsub.subscribe(channel).await?;
            Ok::<_, redis::RedisError>(pubsub)
        })
        .await
        .map_err(|_| RedisError::Timeout)?;
        let pubsub = opened.map_err(|error| {
            if error.is_io_error() || error.is_connection_refusal() {
                RedisError::Down
            } else {
                RedisError::Command(category(&error).to_owned())
            }
        })?;
        let (sink, messages) = pubsub.split();
        Ok(messages
            .map(move |message| {
                let _connection = &sink;
                message.get_payload_bytes().to_vec()
            })
            .boxed())
    }

    /// Id of the connection that serves the next command (`CLIENT ID`).
    pub async fn connection_id(&self) -> Result<i64, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<i64> = redis::cmd("CLIENT")
            .arg("ID")
            .query_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error, generation))
    }

    /// Runs `script` via `EVALSHA`, loading it first when the server does not know it. Keys
    /// without one shared hash tag are rejected before anything is sent.
    pub async fn eval(
        &self,
        script: &Script,
        keys: &[String],
        args: &[Vec<u8>],
    ) -> Result<Value, RedisError> {
        ensure_one_slot(keys)?;
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<Value> = script
            .invocation(keys, args)
            .invoke_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error, generation))
    }

    fn connection(&self) -> Result<(Connection, u64), RedisError> {
        let state = self.inner.shared.lock();
        state
            .connection
            .clone()
            .map(|connection| (connection, state.generation))
            .ok_or(RedisError::Down)
    }

    /// Maps a driver error to a fixed category; a broken connection is dropped so the
    /// supervisor replaces it. A timeout leaves the connection to the health check.
    fn fail(&self, error: &redis::RedisError, generation: u64) -> RedisError {
        if error.is_timeout() {
            return RedisError::Timeout;
        }
        let message = category(error);
        if error.is_io_error() || error.is_connection_dropped() {
            self.inner.shared.connection_lost(generation, message);
            return RedisError::Down;
        }
        RedisError::Command(message.to_owned())
    }
}

/// Fixed description of a driver error. Driver message text is never passed on: it can echo
/// connection details such as the user name or password from the URL.
fn category(error: &redis::RedisError) -> &'static str {
    if error.is_timeout() {
        return "timed out";
    }
    if error.is_connection_refusal() {
        return "connection refused";
    }
    match error.kind() {
        ErrorKind::Io => "connection failed",
        ErrorKind::AuthenticationFailed => "authentication failed",
        ErrorKind::InvalidClientConfig => "invalid client configuration",
        ErrorKind::Parse | ErrorKind::UnexpectedReturnType => "unexpected reply",
        ErrorKind::Server(ServerErrorKind::NoScript) => "script not loaded",
        ErrorKind::Server(ServerErrorKind::CrossSlot) => "keys span slots",
        ErrorKind::Server(ServerErrorKind::NoPerm) => "permission denied",
        ErrorKind::Server(ServerErrorKind::BusyLoading) => "server loading",
        ErrorKind::Server(ServerErrorKind::ReadOnly) => "server read-only",
        ErrorKind::Server(ServerErrorKind::ResponseError | ServerErrorKind::ExecAbort) => {
            "server rejected command"
        }
        ErrorKind::Server(_) => "server error",
        _ => "redis error",
    }
}

/// Keys hash to one slot only when they share a hash tag (an untagged key is its own tag).
fn ensure_one_slot(keys: &[String]) -> Result<(), RedisError> {
    let mut tags = keys.iter().map(|key| hash_tag(key).unwrap_or(key.as_str()));
    match tags.next() {
        Some(first) if tags.any(|tag| tag != first) => Err(RedisError::CrossSlot {
            keys: keys.to_vec(),
        }),
        _ => Ok(()),
    }
}
