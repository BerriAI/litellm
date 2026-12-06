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

    /// The longest the client waits for a reply before it reports a timeout.
    pub fn response_timeout(&self) -> Duration {
        self.inner.shared.config.response_timeout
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

    /// Runs `script` once per `(keys, args)` call in one pipeline, one round trip, and returns the
    /// replies in call order. The pipeline sends `EVAL` with the source, so no call can fail with
    /// `NOSCRIPT` halfway. Every key of every call must share one hash tag, so the whole pipeline
    /// goes to one cluster slot; otherwise nothing is sent.
    pub async fn eval_pipeline(
        &self,
        script: &Script,
        calls: &[(Vec<String>, Vec<Vec<u8>>)],
    ) -> Result<Vec<Value>, RedisError> {
        let keys: Vec<String> = calls.iter().flat_map(|(keys, _)| keys.clone()).collect();
        ensure_one_slot(&keys)?;
        let mut pipeline = redis::pipe();
        for (keys, args) in calls {
            pipeline
                .cmd("EVAL")
                .arg(script.source())
                .arg(keys.len())
                .arg(keys.as_slice())
                .arg(args.as_slice());
        }
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<Vec<Value>> = pipeline.query_async(&mut connection).await;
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

/// One entry of a Redis stream: its id and its field-value pairs.
#[derive(Clone, PartialEq, Eq)]
pub struct StreamEntry {
    pub id: String,
    pub fields: Vec<(String, Vec<u8>)>,
}

impl fmt::Debug for StreamEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamEntry")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

pub(crate) fn text(value: &Value) -> Option<String> {
    match value {
        Value::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        Value::SimpleString(text) => Some(text.clone()),
        _ => None,
    }
}

fn parse_entry(value: &Value) -> Option<StreamEntry> {
    let Value::Array(parts) = value else {
        return None;
    };
    let [id, Value::Array(flat)] = parts.as_slice() else {
        return None;
    };
    let fields = flat
        .chunks(2)
        .map(|pair| match pair {
            [name, Value::BulkString(bytes)] => Some((text(name)?, bytes.clone())),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(StreamEntry {
        id: text(id)?,
        fields,
    })
}

fn parse_entries(value: &Value) -> Result<Vec<StreamEntry>, RedisError> {
    let Value::Array(items) = value else {
        return Err(RedisError::Command("unexpected reply".to_owned()));
    };
    items
        .iter()
        .map(|item| {
            parse_entry(item).ok_or_else(|| RedisError::Command("unexpected reply".to_owned()))
        })
        .collect()
}

fn parse_xread(value: &Value) -> Result<Vec<StreamEntry>, RedisError> {
    match value {
        Value::Nil => Ok(Vec::new()),
        Value::Array(streams) => match streams.as_slice() {
            [Value::Array(stream)] => match stream.as_slice() {
                [_, entries] => parse_entries(entries),
                _ => Err(RedisError::Command("unexpected reply".to_owned())),
            },
            _ => Err(RedisError::Command("unexpected reply".to_owned())),
        },
        _ => Err(RedisError::Command("unexpected reply".to_owned())),
    }
}

impl RedisClient {
    /// `XRANGE key (after + COUNT count`: the entries strictly after `after`.
    pub async fn xrange_after(
        &self,
        key: &str,
        after: &str,
        count: usize,
    ) -> Result<Vec<StreamEntry>, RedisError> {
        self.xrange(key, &format!("({after}"), "+", count).await
    }

    /// `XRANGE key - + COUNT count`: the oldest entries of the stream.
    pub async fn xrange_from_start(
        &self,
        key: &str,
        count: usize,
    ) -> Result<Vec<StreamEntry>, RedisError> {
        self.xrange(key, "-", "+", count).await
    }

    /// The entry with exactly this id, if it is still in the stream.
    pub async fn xrange_one(&self, key: &str, id: &str) -> Result<Option<StreamEntry>, RedisError> {
        Ok(self.xrange(key, id, id, 1).await?.into_iter().next())
    }

    async fn xrange(
        &self,
        key: &str,
        start: &str,
        end: &str,
        count: usize,
    ) -> Result<Vec<StreamEntry>, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<Value> = redis::cmd("XRANGE")
            .arg(key)
            .arg(start)
            .arg(end)
            .arg("COUNT")
            .arg(count)
            .query_async(&mut connection)
            .await;
        parse_entries(&reply.map_err(|error| self.fail(&error, generation))?)
    }

    /// A connection of its own for blocking reads: a blocked command would stall every other
    /// command multiplexed onto the shared connection.
    pub async fn blocking_reader(&self) -> Result<BlockingReader, RedisError> {
        let shared = &self.inner.shared;
        let opened = tokio::time::timeout(shared.config.connect_timeout, shared.connect())
            .await
            .map_err(|_| RedisError::Timeout)?;
        let connection = opened.map_err(|error| {
            if error.is_io_error() || error.is_connection_refusal() {
                RedisError::Down
            } else {
                RedisError::Command(category(&error).to_owned())
            }
        })?;
        Ok(BlockingReader {
            connection,
            max_block: shared.config.response_timeout / 2,
        })
    }
}

/// A dedicated connection for `XREAD BLOCK`.
pub struct BlockingReader {
    connection: Connection,
    max_block: Duration,
}

impl BlockingReader {
    /// `XREAD COUNT count BLOCK block STREAMS key after`: waits for entries after `after`. The
    /// wait is capped below the response timeout; an empty result means nothing arrived.
    pub async fn xread_block(
        &mut self,
        key: &str,
        after: &str,
        block: Duration,
        count: usize,
    ) -> Result<Vec<StreamEntry>, RedisError> {
        let block = block.min(self.max_block);
        let reply: RedisResult<Value> = redis::cmd("XREAD")
            .arg("COUNT")
            .arg(count)
            .arg("BLOCK")
            .arg(u64::try_from(block.as_millis()).unwrap_or(u64::MAX))
            .arg("STREAMS")
            .arg(key)
            .arg(after)
            .query_async(&mut self.connection)
            .await;
        match reply {
            Ok(value) => parse_xread(&value),
            Err(error) if error.is_timeout() => Err(RedisError::Timeout),
            Err(error) if error.is_io_error() || error.is_connection_dropped() => {
                Err(RedisError::Down)
            }
            Err(error) => Err(RedisError::Command(category(&error).to_owned())),
        }
    }
}

impl RedisClient {
    /// The text of `INFO <section>` (in cluster mode, of the node that answers).
    pub async fn info(&self, section: &str) -> Result<String, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<String> = redis::cmd("INFO")
            .arg(section)
            .query_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error, generation))
    }

    /// Number of keys of the database (`DBSIZE`; in cluster mode, of the node that answers).
    pub async fn db_size(&self) -> Result<u64, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<u64> = redis::cmd("DBSIZE").query_async(&mut connection).await;
        reply.map_err(|error| self.fail(&error, generation))
    }
}

impl RedisClient {
    /// `SET key 1 NX PX ttl`: `true` when this call created the key, `false` when it exists.
    pub async fn set_if_absent(&self, key: &str, ttl: Duration) -> Result<bool, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
        let reply: RedisResult<Option<String>> = redis::cmd("SET")
            .arg(key)
            .arg(1)
            .arg("NX")
            .arg("PX")
            .arg(ttl_ms)
            .query_async(&mut connection)
            .await;
        reply
            .map(|set| set.is_some())
            .map_err(|error| self.fail(&error, generation))
    }

    /// Milliseconds the key still lives (`PTTL`); `None` when it is absent or has no expiry.
    pub async fn remaining_ms(&self, key: &str) -> Result<Option<u64>, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<i64> = redis::cmd("PTTL")
            .arg(key)
            .query_async(&mut connection)
            .await;
        reply
            .map(|ms| u64::try_from(ms).ok())
            .map_err(|error| self.fail(&error, generation))
    }
}

impl RedisClient {
    /// `DEL key`: how many keys went (0 or 1).
    pub async fn del(&self, key: &str) -> Result<u64, RedisError> {
        let (mut connection, generation) = self.connection()?;
        let reply: RedisResult<u64> = redis::cmd("DEL")
            .arg(key)
            .query_async(&mut connection)
            .await;
        reply.map_err(|error| self.fail(&error, generation))
    }
}
