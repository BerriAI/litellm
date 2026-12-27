use std::sync::Arc;

use litellm_repositories::GuardrailRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustGuardrailRepository(Arc<GuardrailRepository>);

#[pymethods]
impl RustGuardrailRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(GuardrailRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (guardrail_id, *, use_writer=false))]
    fn record_by_guardrail_id<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_guardrail_id(&guardrail_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (guardrail_name, *, use_writer=false))]
    fn record_by_guardrail_name<'py>(
        &self,
        py: Python<'py>,
        guardrail_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_guardrail_name(&guardrail_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (status, *, use_writer=false))]
    fn records_by_status_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_status_by_created_at_desc(&status, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (guardrail_name_in, status, *, use_writer=false))]
    fn records_by_guardrail_name_in_and_status<'py>(
        &self,
        py: Python<'py>,
        guardrail_name_in: Vec<String>,
        status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_guardrail_name_in_and_status(
                        &guardrail_name_in,
                        &status,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_guardrail_id<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_guardrail_id(&guardrail_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn update_rows_litellm_params_by_guardrail_id_and_updated_at<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        updated_at: chrono::DateTime<chrono::Utc>,
        litellm_params: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let litellm_params = super::json_document("litellm_params", litellm_params)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_litellm_params_by_guardrail_id_and_updated_at(
                        &guardrail_id,
                        updated_at,
                        &litellm_params,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (guardrail_name, status, *, use_writer=false))]
    fn first_record_by_guardrail_name_and_status<'py>(
        &self,
        py: Python<'py>,
        guardrail_name: String,
        status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_guardrail_name_and_status(
                        &guardrail_name,
                        &status,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn insert_guardrail<'py>(
        &self,
        py: Python<'py>,
        values: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_guardrail(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn review_submission<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .review_submission(&guardrail_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn review_if_pending<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        changes: String,
        expected: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .review_if_pending(&guardrail_id, &changes, expected)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (teams, *, use_writer=false))]
    fn team_submissions<'py>(
        &self,
        py: Python<'py>,
        teams: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_submissions(teams.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn save_if_older<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        changes: String,
        expected: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_if_older(&guardrail_id, &changes, expected)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn save_if_current<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        changes: String,
        expected: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_if_current(&guardrail_id, &changes, expected)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn save_version<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_version(&guardrail_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
