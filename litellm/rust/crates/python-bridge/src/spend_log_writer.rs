//! Python binding for the Rust spend log writer (`litellm-spend-log-writer`).
//!
//! The proxy installs one writer per Prisma client on the ledger-on path. Python hands rows over
//! once, as `json.dumps` text, and its spend log monitor calls `flush` for each pass, so rows are
//! written straight from the Rust queue. Rows come back to Python only to be parked in Redis.

use std::sync::Arc;

use litellm_host_python::release_gil;
use litellm_repositories::SpendLogRepository;
use litellm_spend_log_row::SpendLogRow;
use litellm_spend_log_writer::{
    FlushError, PgLedgerStore, QueuedSpendLog, Retention, SpendLogFlusher, SpendLogWriter,
    WriterSettings,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::db::NativeDatabase;

type RetentionFields = (Option<Vec<String>>, Option<Vec<String>>);

/// The fields of a written log that `process_spend_logs_guardrail_usage` reads, for a log whose
/// metadata carries guardrail results.
#[derive(Serialize)]
struct GuardrailUsageRow {
    request_id: String,
    #[serde(rename = "startTime")]
    start_time: String,
    team_id: String,
    api_key: String,
    metadata: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    accounting_payload: Option<Map<String, Value>>,
}

#[derive(Serialize)]
struct SuppressedGuardrailUsage {
    #[serde(rename = "startTime")]
    start_time: String,
    metadata: SuppressedGuardrailMetadata,
}

#[derive(Deserialize, Serialize)]
struct SuppressedGuardrailMetadata {
    #[serde(alias = "standard_logging_guardrail_information")]
    guardrail_information: Vec<SuppressedGuardrailEvaluation>,
}

#[derive(Deserialize, Serialize)]
struct SuppressedGuardrailEvaluation {
    guardrail_id: Option<String>,
    guardrail_name: Option<String>,
    guardrail_status: Option<String>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum FlushRows {
    Written(Vec<GuardrailUsageRow>),
    WithSuppressed(Vec<GuardrailUsageRow>, Vec<SuppressedGuardrailUsage>),
}

impl SuppressedGuardrailUsage {
    fn from_row(row: &SpendLogRow) -> Option<Self> {
        let metadata = serde_json::from_str(&row.metadata).ok()?;
        Some(Self {
            start_time: row.start_time.clone(),
            metadata,
        })
    }
}

fn guardrail_usage_rows(rows: &[QueuedSpendLog]) -> Vec<GuardrailUsageRow> {
    rows.iter()
        .filter_map(|entry| {
            let row = entry.row()?;
            row.metadata
                .contains("guardrail_information")
                .then(|| GuardrailUsageRow {
                    request_id: row.request_id.clone(),
                    start_time: row.start_time.clone(),
                    team_id: row.team_id.clone(),
                    api_key: row.api_key.clone(),
                    metadata: row.metadata.clone(),
                    accounting_payload: entry.charge().map(|charge| charge.payload.clone()),
                })
        })
        .collect()
}

enum PassError {
    Database(FlushError, Vec<SuppressedGuardrailUsage>),
    Aborted(String),
}

fn map_pass_error(error: PassError) -> PyErr {
    match error {
        PassError::Database(FlushError { error, pass }, suppressed) => {
            let failure = crate::db::map_error(error);
            Python::attach(|py| {
                let result = (|| {
                    let value = failure.value(py);
                    value.setattr("failed_spend_log_pass", pass)?;
                    if !suppressed.is_empty() {
                        value.setattr(
                            "suppressed_guardrail_usage",
                            litellm_host_python::to_py(py, &suppressed)?,
                        )?;
                    }
                    Ok::<_, PyErr>(())
                })();
                result.err().unwrap_or(failure)
            })
        }
        PassError::Aborted(reason) => PyRuntimeError::new_err(reason),
    }
}

/// The Rust spend log queue and writer the proxy uses on the ledger-on path.
#[pyclass(frozen, name = "RustSpendLogWriter")]
pub struct RustSpendLogWriter {
    writer: Arc<SpendLogWriter<PgLedgerStore>>,
}

impl RustSpendLogWriter {
    /// The installed writer, for the Rust spend logger that enqueues rows into it.
    pub(crate) fn shared(&self) -> Arc<SpendLogWriter<PgLedgerStore>> {
        Arc::clone(&self.writer)
    }
}

#[pymethods]
impl RustSpendLogWriter {
    /// `on_flush_request` is called, with the GIL, whenever a row asks to be written at once; the
    /// proxy passes a callable that wakes its spend log monitor from any thread.
    #[new]
    #[pyo3(signature = (database, *, queue_max_bytes, write_batch_max_bytes, write_batch_max_rows, on_flush_request))]
    fn new(
        database: PyRef<'_, NativeDatabase>,
        queue_max_bytes: usize,
        write_batch_max_bytes: usize,
        write_batch_max_rows: usize,
        on_flush_request: Py<PyAny>,
    ) -> PyResult<Self> {
        let settings = WriterSettings {
            queue_max_bytes,
            write_batch_max_bytes,
            write_batch_max_rows,
            ..WriterSettings::default()
        };
        let store = PgLedgerStore::new(
            SpendLogRepository::new(database.repository_database()?),
            settings.transaction_timeout,
        );
        let wake = move || {
            Python::attach(|py| {
                if let Err(error) = on_flush_request.call0(py) {
                    tracing::warn!(
                        "Spend tracking - could not request a spend log flush: {}",
                        error
                    );
                }
            });
        };
        Ok(Self {
            writer: Arc::new(SpendLogWriter::new(
                SpendLogFlusher::new(store, settings),
                wake,
            )),
        })
    }

    /// Queues rows Python built, each as its `json.dumps` text, within `max_bytes`. A row the
    /// writer cannot hold is logged and dropped, keeping its charge. Returns how many of the
    /// oldest queued rows were dropped to stay within the budget.
    fn enqueue(&self, py: Python<'_>, rows: Vec<String>, at_head: bool, max_bytes: usize) -> usize {
        let logger = crate::logger::capture(py);
        let writer = Arc::clone(&self.writer);
        release_gil(py, move || {
            logger.scope(|| {
                let queued = rows
                    .iter()
                    .filter_map(|text| match QueuedSpendLog::from_python(text) {
                        Ok(entry) => Some(entry),
                        Err(rejected) => {
                            tracing::error!(
                                "Spend tracking - dropping malformed spend log row. request_id={} error={}",
                                rejected.request_id.as_deref().unwrap_or("None"),
                                rejected.error
                            );
                            rejected.charge.map(|charge| *charge)
                        }
                    })
                    .collect();
                writer.enqueue_within(queued, at_head, max_bytes)
            })
        })
    }

    /// Writes one pass of up to `limit` rows from the head of the queue, cutting each logged row's
    /// metadata to `retention` (`include`, `exclude`). The pass runs to the end even when the
    /// awaiting task is cancelled, and a failed pass requeues its rows at the head before it
    /// raises `NativeDatabaseFailure`. Returns the written logs the guardrail usage rollup reads.
    #[pyo3(signature = (limit, retention=None, *, disable_spend_logs=false, disable_error_logs=false, collect_suppressed_guardrail_usage=false))]
    fn flush<'py>(
        &self,
        py: Python<'py>,
        limit: usize,
        retention: Option<RetentionFields>,
        disable_spend_logs: bool,
        disable_error_logs: bool,
        collect_suppressed_guardrail_usage: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let retention = retention.map(|(include, exclude)| Retention { include, exclude });
        let writer = Arc::clone(&self.writer);
        let pass = Box::pin(crate::db::for_caller(
            py,
            crate::logger::capture(py).instrument(async move {
                let mut suppressed = Vec::new();
                let result = Box::pin(writer.flush_observing_suppressed(
                    limit,
                    retention.as_ref(),
                    disable_spend_logs,
                    disable_error_logs,
                    |row| {
                        if collect_suppressed_guardrail_usage {
                            suppressed.extend(SuppressedGuardrailUsage::from_row(row));
                        }
                    },
                ))
                .await;
                match result {
                    Ok(rows) => Ok((guardrail_usage_rows(&rows), suppressed)),
                    Err(error) => Err(PassError::Database(error, suppressed)),
                }
            }),
        )?);
        crate::execution::run_async(
            py,
            async move {
                match litellm_call_scope::spawn_detached(pass).await {
                    Ok(result) => result.map(|(written, suppressed)| {
                        if collect_suppressed_guardrail_usage {
                            FlushRows::WithSuppressed(written, suppressed)
                        } else {
                            FlushRows::Written(written)
                        }
                    }),
                    Err(error) => Err(PassError::Aborted(error.to_string())),
                }
            },
            map_pass_error,
        )
    }

    /// Waits until no pass is writing, so rows a pass whose caller was cancelled puts back are in
    /// the queue before shutdown drains or parks it.
    fn wait_idle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let writer = Arc::clone(&self.writer);
        crate::execution::run_async(
            py,
            async move {
                writer.idle().await;
                Ok::<(), PassError>(())
            },
            map_pass_error,
        )
    }

    /// Takes up to `limit` rows off the head without writing them, as the JSON objects Python's
    /// queue holds, for the proxy to park in Redis.
    fn dequeue(&self, limit: usize) -> Vec<String> {
        self.writer
            .take(limit)
            .iter()
            .map(QueuedSpendLog::to_json)
            .collect()
    }

    /// Takes the failed pass's queued rows without taking other pending work.
    #[pyo3(signature = (pass_id, /))]
    fn dequeue_failed_pass(&self, pass_id: u64) -> Vec<String> {
        self.writer
            .take_failed_pass(pass_id)
            .iter()
            .map(QueuedSpendLog::to_json)
            .collect()
    }

    fn __len__(&self) -> usize {
        self.writer.len()
    }
}
