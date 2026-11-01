use std::future::Future;
use std::time::Duration;

mod pools;
mod revision;
mod schema;
mod snapshot;

/// Runs a PG-touching test body and fails it after 45 seconds, so a deadlock never holds the
/// shared compile lock.
async fn bounded<F: Future>(body: F) -> F::Output {
    let limit = Duration::from_secs(45);
    match tokio::time::timeout(limit, body).await {
        Ok(out) => out,
        Err(_) => panic!("test body exceeded {limit:?}"),
    }
}
