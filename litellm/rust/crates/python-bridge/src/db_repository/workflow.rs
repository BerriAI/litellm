use std::sync::Arc;

use litellm_repositories::WorkflowRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustWorkflowRepository(Arc<WorkflowRepository>);

#[pymethods]
impl RustWorkflowRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(WorkflowRepository::new(
            database.repository_database()?,
        ))))
    }

    fn create<'py>(
        &self,
        py: Python<'py>,
        workflow_type: String,
        created_by: String,
        input_json: Option<String>,
        metadata: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let input_json = input_json
            .map(|text| super::json_document("input_json", text))
            .transpose()?;
        let metadata = metadata
            .map(|text| super::json_document("metadata", text))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .create(
                        &workflow_type,
                        &created_by,
                        input_json.as_deref(),
                        metadata.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&row)
            })?,
        )
    }

    fn find<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        latest: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.find(&run_id, latest).await.map_err(map_error)?;
                super::json(row.as_ref())
            })?,
        )
    }

    fn runs<'py>(
        &self,
        py: Python<'py>,
        workflow_type: Option<String>,
        statuses: Option<Vec<String>>,
        owner: Option<String>,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .runs(
                        workflow_type.as_deref(),
                        statuses.as_deref(),
                        owner.as_deref(),
                        limit,
                    )
                    .await
                    .map_err(map_error)?;
                super::json_list(&row)
            })?,
        )
    }

    fn update<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        status: Option<String>,
        output: Option<String>,
        metadata: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let output = output
            .map(|text| super::json_document("output", text))
            .transpose()?;
        let metadata = metadata
            .map(|text| super::json_document("metadata", text))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update(
                        &run_id,
                        status.as_deref(),
                        output.as_deref(),
                        metadata.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                super::json(row.as_ref())
            })?,
        )
    }

    fn append_event<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        event_type: String,
        step_name: String,
        data: Option<String>,
        status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let data = data
            .map(|text| super::json_document("data", text))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_event(
                        &run_id,
                        &event_type,
                        &step_name,
                        data.as_deref(),
                        status.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&row)
            })?,
        )
    }

    fn append_message<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        role: String,
        content: String,
        session_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_message(&run_id, &role, &content, session_id.as_deref())
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&row)
            })?,
        )
    }

    fn events<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.events(&run_id, limit).await.map_err(map_error)?;
                super::json_list(&row)
            })?,
        )
    }

    fn messages<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .messages(&run_id, limit)
                    .await
                    .map_err(map_error)?;
                super::json_list(&row)
            })?,
        )
    }
}
