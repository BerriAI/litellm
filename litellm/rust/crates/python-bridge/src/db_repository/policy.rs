use std::sync::Arc;

use litellm_repositories::PolicyRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustPolicyRepository(Arc<PolicyRepository>);

#[pymethods]
impl RustPolicyRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(PolicyRepository::new(
            database.repository_database()?,
        ))))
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

    #[pyo3(signature = (policy_id, *, use_writer=false))]
    fn record_by_policy_id<'py>(
        &self,
        py: Python<'py>,
        policy_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_policy_id(&policy_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (policy_name, version_status, *, use_writer=false))]
    fn first_record_by_policy_name_and_version_status<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
        version_status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_policy_name_and_version_status(
                        &policy_name,
                        &version_status,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (policy_name, *, use_writer=false))]
    fn first_record_by_policy_name_by_version_number_desc<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_policy_name_by_version_number_desc(
                        &policy_name,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (policy_name, *, use_writer=false))]
    fn records_by_policy_name_by_version_number_desc<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_policy_name_by_version_number_desc(
                        &policy_name,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (version_status_in, *, use_writer=false))]
    fn records_by_version_status_in_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        version_status_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_version_status_in_by_created_at_desc(
                        &version_status_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn update_rows_is_latest_by_policy_name<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
        is_latest: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_is_latest_by_policy_name(&policy_name, is_latest)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_rows_by_policy_name<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_policy_name(&policy_name)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_by_policy_id<'py>(
        &self,
        py: Python<'py>,
        policy_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_policy_id(&policy_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (policy_id, version_status, published_at, updated_at, updated_by))]
    fn publish_version<'py>(
        &self,
        py: Python<'py>,
        policy_id: String,
        version_status: String,
        published_at: Option<chrono::DateTime<chrono::Utc>>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_version(
                        &policy_id,
                        &version_status,
                        published_at,
                        updated_at,
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (policy_name, version_status, new_version_status, updated_at, updated_by))]
    fn retire_versions<'py>(
        &self,
        py: Python<'py>,
        policy_name: String,
        version_status: String,
        new_version_status: String,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .retire_versions(
                        &policy_name,
                        &version_status,
                        &new_version_status,
                        updated_at,
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (policy_id, version_status, production_at, updated_at, updated_by))]
    fn promote_version<'py>(
        &self,
        py: Python<'py>,
        policy_id: String,
        version_status: String,
        production_at: Option<chrono::DateTime<chrono::Utc>>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .promote_version(
                        &policy_id,
                        &version_status,
                        production_at,
                        updated_at,
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
