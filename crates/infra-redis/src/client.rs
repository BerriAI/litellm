use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use redis::{
    AsyncConnectionConfig, Cmd, RedisFuture, RedisResult, Value,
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
        /// The most recent failure, with connection URLs removed.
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

    fn set_up(&self, connection: Connection) {
        let mut state = self.lock();
        state.connection = Some(connection);
        state.status = RedisStatus::Up;
    }

    /// Records a failed connect attempt, keeping the original `since` of an ongoing outage.
    fn set_down(&self, error: String) {
        let mut state = self.lock();
        state.connection = None;
        let since = match &state.status {
            RedisStatus::Down { since, .. } => *since,
            RedisStatus::Up => jiff::Timestamp::now(),
        };
        state.status = RedisStatus::Down { since, error };
    }

    /// Drops a broken connection and wakes the supervisor; only the Up to Down transition wakes it.
    fn connection_lost(&self, error: String) {
        let was_up = self.lock().connection.is_some();
        if was_up {
            self.set_down(error);
            self.reconnect.notify_one();
        }
    }

    /// Error text with every configured URL removed (URLs may carry a password).
    fn redact(&self, message: &str) -> String {
        self.config
            .secrets()
            .into_iter()
            .filter(|secret| !secret.expose().is_empty())
            .fold(message.to_owned(), |text, secret| {
                text.replace(secret.expose(), "[REDACTED]")
            })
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

    /// Keeps one connection alive: reconnects with 0.5 s to 30 s exponential backoff.
    async fn supervise(self: Arc<Self>) {
        let mut delay = BACKOFF_START;
        loop {
            match self.connect().await {
                Ok(connection) => {
                    self.set_up(connection);
                    delay = BACKOFF_START;
                    self.reconnect.notified().await;
                }
                Err(error) => {
                    self.set_down(self.redact(&error.to_string()));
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
        let mut connection = self.connection()?;
        let started = Instant::now();
        let reply: RedisResult<String> = redis::cmd("PING").query_async(&mut connection).await;
        reply.map_err(|error| self.fail(&error))?;
        Ok(started.elapsed())
    }

    /// Id of the connection that serves the next command (`CLIENT ID`).
    pub async fn connection_id(&self) -> Result<i64, RedisError> {
        let mut connection = self.connection()?;
        let reply: RedisResult<i64> = redis::cmd("CLIENT")
            .arg("ID")
            .query_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error))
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
        let mut connection = self.connection()?;
        let reply: RedisResult<Value> = script
            .invocation(keys, args)
            .invoke_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error))
    }

    fn connection(&self) -> Result<Connection, RedisError> {
        self.inner
            .shared
            .lock()
            .connection
            .clone()
            .ok_or(RedisError::Down)
    }

    /// Maps a driver error; a broken connection is dropped so the supervisor replaces it.
    fn fail(&self, error: &redis::RedisError) -> RedisError {
        let shared = &self.inner.shared;
        if error.is_timeout() {
            return RedisError::Timeout;
        }
        let message = shared.redact(&error.to_string());
        if error.is_io_error() || error.is_connection_dropped() {
            shared.connection_lost(message);
            return RedisError::Down;
        }
        RedisError::Command(message)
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
