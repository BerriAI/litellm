use std::time::Duration;

use litellm_redis_store::{
    ErrorKind,
    transaction_buffer::{LegacySpendBatch, Queue, TransactionBuffer},
};
use pyo3::prelude::*;

use super::{RedisStoreError, Spelled, kind_error, redis_async};
use crate::redis::client::PyRedisClient;

/// The transaction buffer's lists, behind `TransactionBufferStore`. Without a client every op
/// fails as a transport error, which is how `RedisCache` failed it once its command connected.
#[pyclass(frozen, name = "TransactionBuffer")]
pub(crate) struct PyTransactionBuffer(Option<TransactionBuffer>);

impl PyTransactionBuffer {
    fn store(&self) -> PyResult<TransactionBuffer> {
        self.0.clone().ok_or_else(|| {
            let kind: &'static str = ErrorKind::Transport.into();
            RedisStoreError::new_err((kind, "the Rust Redis client could not be built"))
        })
    }
}

fn queues<T>(entries: Vec<(Spelled<Queue>, T)>) -> Vec<(Queue, T)> {
    entries
        .into_iter()
        .map(|(queue, entry)| (queue.0, entry))
        .collect()
}

#[pymethods]
impl PyTransactionBuffer {
    #[new]
    fn new(client: Option<PyRef<'_, PyRedisClient>>) -> Self {
        Self(client.map(|client| TransactionBuffer::new(client.client.clone())))
    }

    fn push<'py>(
        &self,
        py: Python<'py>,
        queue: Spelled<Queue>,
        values: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let queue = queue.0;
        redis_async(py, "async_rpush", kind_error, async move {
            store.push(queue, &values).await
        })
    }

    #[pyo3(signature = (queue, values, max_len, ttl=0))]
    fn push_trimmed<'py>(
        &self,
        py: Python<'py>,
        queue: Spelled<Queue>,
        values: Vec<String>,
        max_len: usize,
        ttl: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let queue = queue.0;
        redis_async(py, "async_rpush_and_trim", kind_error, async move {
            store
                .push_bounded(queue, &values, max_len, Duration::from_secs(ttl))
                .await
        })
    }

    #[pyo3(signature = (entries, max_len=0, ttl=0))]
    fn push_all<'py>(
        &self,
        py: Python<'py>,
        entries: Vec<(Spelled<Queue>, Vec<String>)>,
        max_len: usize,
        ttl: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let entries = queues(entries);
        redis_async(py, "async_rpush_pipeline", kind_error, async move {
            store
                .push_all_bounded(&entries, max_len, Duration::from_secs(ttl))
                .await
        })
    }

    fn lengths<'py>(
        &self,
        py: Python<'py>,
        queues: Vec<Spelled<Queue>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let queues: Vec<_> = queues.into_iter().map(|queue| queue.0).collect();
        redis_async(py, "async_llen_pipeline", kind_error, async move {
            store.lengths(&queues).await
        })
    }

    #[pyo3(signature = (delivery, entries, max_len=10_000, ttl=86_400))]
    fn publish_legacy<'py>(
        &self,
        py: Python<'py>,
        delivery: String,
        entries: Vec<(Spelled<Queue>, String)>,
        max_len: usize,
        ttl: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?.with_limits(max_len, Duration::from_secs(ttl));
        let batch = LegacySpendBatch::delivered(delivery, queues(entries));
        redis_async(py, "async_rpush_pipeline", kind_error, async move {
            store.publish_legacy(&batch).await
        })
    }

    fn pop<'py>(
        &self,
        py: Python<'py>,
        queue: Spelled<Queue>,
        count: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let queue = queue.0;
        redis_async(py, "async_lpop", kind_error, async move {
            store.pop(queue, count).await
        })
    }

    fn pop_all<'py>(
        &self,
        py: Python<'py>,
        takes: Vec<(Spelled<Queue>, usize)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store()?;
        let takes = queues(takes);
        redis_async(py, "async_lpop_pipeline", kind_error, async move {
            store.pop_all(&takes).await
        })
    }
}
