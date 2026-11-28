pub(crate) mod fake_idp;
pub(crate) mod guardrail_world;
pub(crate) mod license_kit;
pub(crate) mod saml_idp;
pub(crate) mod scim_replay;

use std::sync::{Arc, Mutex, PoisonError};
use std::{error::Error, io};

use bytes::{Bytes, BytesMut};
use futures_util::{Stream, stream};
use tokio_util::codec::Encoder;
use tracing_subscriber::fmt::MakeWriter;

pub fn encode_all<C, I>(mut codec: C, items: impl IntoIterator<Item = I>) -> Vec<u8>
where
    C: Encoder<I>,
    C::Error: std::fmt::Debug,
{
    let mut wire = BytesMut::new();
    for item in items {
        codec.encode(item, &mut wire).unwrap();
    }
    wire.to_vec()
}

pub fn cut_at(bytes: &[u8], offsets: impl IntoIterator<Item = usize>) -> Vec<Bytes> {
    let mut sorted: Vec<usize> = offsets
        .into_iter()
        .filter(|offset| *offset <= bytes.len())
        .collect();
    sorted.sort_unstable();
    sorted.dedup();
    let bounds = std::iter::once(0)
        .chain(sorted)
        .chain(std::iter::once(bytes.len()))
        .collect::<Vec<_>>();
    bounds
        .windows(2)
        .map(|pair| Bytes::copy_from_slice(&bytes[pair[0]..pair[1]]))
        .collect()
}

pub fn every(bytes: &[u8], size: usize) -> Vec<Bytes> {
    bytes
        .chunks(size.max(1))
        .map(Bytes::copy_from_slice)
        .collect()
}

pub fn input(pieces: Vec<Bytes>) -> impl Stream<Item = Result<Bytes, io::Error>> + Send {
    stream::iter(pieces.into_iter().map(Ok))
}

pub fn body_cause<T: Error + 'static>(body: &io::Error) -> Option<&T> {
    body.get_ref()?.downcast_ref::<T>()
}

pub fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
}

/// Runs a PG-touching test body and fails it after 45 seconds, so a deadlock never holds the
/// shared compile lock.
pub async fn bounded<F: std::future::Future>(body: F) -> F::Output {
    let limit = std::time::Duration::from_secs(45);
    match tokio::time::timeout(limit, body).await {
        Ok(out) => out,
        Err(_) => panic!("test body exceeded {limit:?}"),
    }
}

/// The embedded real price catalog with `model` removed: a valid, distinct derivative (its
/// content digest differs from the original).
pub fn catalog_without(model: &str) -> Vec<u8> {
    let mut entries: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG).unwrap();
    assert!(
        entries.remove(model).is_some(),
        "{model} is not in the embedded catalog"
    );
    serde_json::to_vec(&entries).unwrap()
}

/// Moves an instance's `last_seen_at` to `ago` before the database's `now()` (`register` and
/// `beat` always write `now()`).
pub async fn backdate_heartbeat(
    pool: &sqlx::PgPool,
    instance: litellm_domain::ids::InstanceId,
    ago: std::time::Duration,
) {
    let updated = sqlx::query!(
        "UPDATE instance_heartbeats \
         SET last_seen_at = now() - $2::bigint * interval '1 microsecond' WHERE instance_id = $1",
        litellm_infra_postgres::ids::to_uuid(instance.ulid()),
        i64::try_from(ago.as_micros()).unwrap()
    )
    .execute(pool)
    .await
    .unwrap()
    .rows_affected();
    assert_eq!(updated, 1);
}

/// Waits (up to 10 s) until at least `count` sessions of the database behind `pool` wait on a
/// lock: proof that a concurrent transaction is blocked, without a fixed sleep.
pub async fn wait_for_lock_waiters(pool: &sqlx::PgPool, count: i64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let waiting = sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM pg_stat_activity \
             WHERE datname = current_database() AND wait_event_type = 'Lock'"
        )
        .fetch_one(pool)
        .await
        .unwrap();
        if waiting >= count {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "only {waiting} of {count} sessions waited on a lock within 10s"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// A `tracing` writer that keeps what a test logs, for assertions on log lines.
#[derive(Clone, Default)]
pub struct LogBuf(Arc<Mutex<Vec<u8>>>);

pub struct LogWriter(Arc<Mutex<Vec<u8>>>);

impl io::Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuf {
    type Writer = LogWriter;

    fn make_writer(&'a self) -> LogWriter {
        LogWriter(Arc::clone(&self.0))
    }
}

impl LogBuf {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap_or_else(PoisonError::into_inner)).into_owned()
    }
}

/// The thread's log lines (DEBUG and above) while the guard lives; the tasks a current-thread
/// runtime spawns log on this thread too.
pub fn capture_logs() -> (LogBuf, tracing::subscriber::DefaultGuard) {
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .finish();
    (
        logs,
        litellm_test_suite::spans::set_thread_default(subscriber),
    )
}

/// Waits (up to 5 s) until `needle` was logged `count` times (background work logs late).
pub async fn logged_times(logs: &LogBuf, needle: &str, count: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let text = logs.text();
        if text.matches(needle).count() >= count {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "`{needle}` not logged {count}x: {text}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// As [`capture_logs`], with every span's opening and closing (and so its fields) written as a
/// line too, for assertions that no span field or log line carries a secret.
pub fn capture_traces() -> (LogBuf, tracing::subscriber::DefaultGuard) {
    let logs = LogBuf::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .with_span_events(
            tracing_subscriber::fmt::format::FmtSpan::NEW
                | tracing_subscriber::fmt::format::FmtSpan::CLOSE,
        )
        .finish();
    (
        logs,
        litellm_test_suite::spans::set_thread_default(subscriber),
    )
}
