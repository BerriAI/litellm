use std::sync::Arc;

use litellm_repositories::AlertRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAlertRepository(Arc<AlertRepository>);

#[pymethods]
impl RustAlertRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AlertRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (id_value, *, use_writer=false))]
    fn record_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_id(id_value, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (detection_key, *, use_writer=false))]
    fn record_by_detection_key<'py>(
        &self,
        py: Python<'py>,
        detection_key: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_detection_key(&detection_key, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (id_value, status, updated_by))]
    fn set_alert_status<'py>(
        &self,
        py: Python<'py>,
        id_value: i64,
        status: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_alert_status(id_value, &status, updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn alert_history<'py>(
        &self,
        py: Python<'py>,
        requested: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let requested = super::json_document("requested", requested)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .alert_history(&requested)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn latest_alert_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.latest_alert_id().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn alert_recipients<'py>(&self, py: Python<'py>, after: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .alert_recipients(&after)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (status, actor, alert_type, categories))]
    fn set_open_status<'py>(
        &self,
        py: Python<'py>,
        status: String,
        actor: String,
        alert_type: Option<String>,
        categories: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_open_status(&status, &actor, alert_type.as_deref(), &categories)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn alert_summaries<'py>(
        &self,
        py: Python<'py>,
        after: i64,
        through: i64,
        categories: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .alert_summaries(after, through, &categories)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (rows, remaining))]
    fn record_detections<'py>(
        &self,
        py: Python<'py>,
        rows: String,
        remaining: Option<i64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_detections(&rows, remaining)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (status, before, categories, limit))]
    fn alert_page<'py>(
        &self,
        py: Python<'py>,
        status: String,
        before: Option<i64>,
        categories: Option<Vec<String>>,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .alert_page(&status, before, categories.as_deref(), limit)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn create_alert<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.create_alert(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
}
