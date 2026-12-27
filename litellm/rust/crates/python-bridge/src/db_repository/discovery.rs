use super::{json_document, record_json};
use crate::db::{RustDatabase, map_error};
use chrono::{DateTime, Utc};
use litellm_repositories::{
    DiscoveryCompletion, DiscoveryEdit, DiscoveryRepository, NewDiscoverySource, ObservedAgent,
};
use pyo3::prelude::*;
use std::sync::Arc;
use uuid::Uuid;

type NewDiscoverySourceArgs = (
    Uuid,
    String,
    String,
    String,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    i32,
    DateTime<Utc>,
);
type DiscoveryEditArgs = (String, i32, String, String, bool, DateTime<Utc>, Uuid);
type DiscoveryCompletionArgs = (
    String,
    Option<String>,
    DateTime<Utc>,
    i32,
    i32,
    Option<DateTime<Utc>>,
    bool,
    bool,
    Uuid,
);

#[pyclass(frozen)]
pub(crate) struct RustDiscoveryRepository(Arc<DiscoveryRepository>);

#[pymethods]
impl RustDiscoveryRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(
            DiscoveryRepository::new(database.repository_database()?).map_err(map_error)?,
        )))
    }

    fn load<'py>(
        &self,
        py: Python<'py>,
        key: String,
        read: bool,
        setup: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .load(&key, read, setup)
                    .await
                    .map_err(map_error)
                    .map(|state| {
                        (
                            state.setting.map(record_json),
                            state.initialized,
                            state
                                .sources
                                .into_iter()
                                .map(record_json)
                                .collect::<Vec<_>>(),
                            state.now,
                        )
                    })
            })?,
        )
    }

    fn inventory<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<Uuid>,
        missing: bool,
        after_source: Option<Uuid>,
        after_agent: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .inventory(&ids, missing, after_source, after_agent.as_deref())
                    .await
                    .map_err(map_error)
                    .map(|page| {
                        (
                            page.agents.into_iter().map(record_json).collect::<Vec<_>>(),
                            page.counts,
                        )
                    })
            })?,
        )
    }

    fn observe<'py>(
        &self,
        py: Python<'py>,
        agents: Vec<(String, String, Option<String>)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let agents: Vec<_> = agents
                    .into_iter()
                    .map(|(external_id, name, version)| ObservedAgent {
                        external_id,
                        name,
                        version,
                    })
                    .collect();
                repository.observe(&agents).await.map_err(map_error)
            })?,
        )
    }

    fn publish<'py>(
        &self,
        py: Python<'py>,
        now: DateTime<Utc>,
        source_id: Uuid,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.publish(now, source_id).await.map_err(map_error)
            })?,
        )
    }

    fn held<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .held()
                    .await
                    .map_err(map_error)
                    .map(|row| row.map(record_json))
            })?,
        )
    }

    fn end_scan<'py>(
        &self,
        py: Python<'py>,
        completion: DiscoveryCompletionArgs,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (outcome, failure, due, failures, crashes, retry_after, pause, succeeded, source_id) =
            completion;
        let completion = DiscoveryCompletion {
            outcome,
            failure,
            due,
            failures,
            crashes,
            retry_after,
            pause,
            succeeded,
            source_id,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.end_scan(&completion).await.map_err(map_error)
            })?,
        )
    }

    fn claim<'py>(
        &self,
        py: Python<'py>,
        scan_id: Uuid,
        expires: DateTime<Utc>,
        attempted: DateTime<Utc>,
        source_id: Uuid,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .claim(scan_id, expires, attempted, source_id)
                    .await
                    .map_err(map_error)
                    .map(|row| row.map(record_json))
            })?,
        )
    }

    fn renew<'py>(
        &self,
        py: Python<'py>,
        seconds: f64,
        source_id: Uuid,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .renew(seconds, source_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn live<'py>(&self, py: Python<'py>, source_id: Uuid) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.live(source_id).await.map_err(map_error)
            })?,
        )
    }

    fn back_off<'py>(
        &self,
        py: Python<'py>,
        until: DateTime<Utc>,
        source_id: Uuid,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .back_off(until, source_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn purge<'py>(&self, py: Python<'py>, cutoff: DateTime<Utc>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.purge(cutoff).await.map_err(map_error)
            })?,
        )
    }

    fn create<'py>(
        &self,
        py: Python<'py>,
        source: NewDiscoverySourceArgs,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (
            source_id,
            name,
            credential_name,
            scope,
            provider,
            account,
            project,
            region,
            project_number,
            interval_seconds,
            due,
        ) = source;
        let source = NewDiscoverySource {
            source_id,
            name,
            credential_name,
            scope,
            provider,
            account,
            project,
            region,
            project_number,
            interval_seconds,
            due,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .create(&source)
                    .await
                    .map_err(map_error)
                    .map(|row| row.map(record_json))
            })?,
        )
    }

    fn edit<'py>(&self, py: Python<'py>, edit: DiscoveryEditArgs) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (name, interval_seconds, credential_name, state, moved, due, source_id) = edit;
        let edit = DiscoveryEdit {
            name,
            interval_seconds,
            credential_name,
            state,
            moved,
            due,
            source_id,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .edit(&edit)
                    .await
                    .map_err(map_error)
                    .map(|row| row.map(record_json))
            })?,
        )
    }

    fn set_switch<'py>(
        &self,
        py: Python<'py>,
        setting: String,
        key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let setting = json_document("setting", setting)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .set_switch(&setting, &key)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn schedule<'py>(
        &self,
        py: Python<'py>,
        due: DateTime<Utc>,
        source_id: Uuid,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.schedule(due, source_id).await.map_err(map_error)
            })?,
        )
    }

    fn schedule_all<'py>(
        &self,
        py: Python<'py>,
        now: DateTime<Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.schedule_all(now).await.map_err(map_error)
            })?,
        )
    }

    fn registrations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .registrations()
                    .await
                    .map_err(map_error)
                    .map(|rows| rows.into_iter().map(record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
