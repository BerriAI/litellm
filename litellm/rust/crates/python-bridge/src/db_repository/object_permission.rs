use std::sync::Arc;

use litellm_repositories::ObjectPermissionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The object permission repository. `find_by_object_permission_id` answers an object permission as JSON text, or `None`.
#[pyclass(frozen)]
pub(crate) struct RustObjectPermissionRepository(Arc<ObjectPermissionRepository>);

#[pymethods]
impl RustObjectPermissionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ObjectPermissionRepository::new(
            database.repository_database()?,
        ))))
    }

    fn has_app_grants<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .has_app_grants(&object_permission_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (object_permission_id, *, use_writer=false))]
    fn find_by_object_permission_id<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = super::side(use_writer);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let permission = repository
                    .find_by_object_permission_id(&object_permission_id, side)
                    .await
                    .map_err(map_error)?;
                super::json(permission.as_ref())
            })?,
        )
    }

    #[pyo3(signature = (object_permission_id, *, use_writer=false))]
    fn record_by_object_permission_id<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_object_permission_id(&object_permission_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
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

    #[pyo3(signature = (blocked_tools_has, *, use_writer=false))]
    fn records_by_blocked_tools_has_with_verification_tokens_and_teams<'py>(
        &self,
        py: Python<'py>,
        blocked_tools_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_blocked_tools_has_with_verification_tokens_and_teams(
                        &blocked_tools_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn update_blocked_tools_by_object_permission_id<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
        blocked_tools: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_blocked_tools_by_object_permission_id(
                        &object_permission_id,
                        &blocked_tools,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_object_permission_id<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_object_permission_id(&object_permission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (object_permission_id_in, *, use_writer=false))]
    fn records_by_object_permission_id_in<'py>(
        &self,
        py: Python<'py>,
        object_permission_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_object_permission_id_in(
                        &object_permission_id_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_permission_for_agent_grant<'py>(
        &self,
        py: Python<'py>,
        permission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_permission_for_agent_grant(&permission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn create_agent_grant<'py>(
        &self,
        py: Python<'py>,
        permission_id: String,
        agent_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .create_agent_grant(&permission_id, &agent_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn append_agent_grant<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        permission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_agent_grant(&agent_id, &permission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn create_permissions<'py>(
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
                    .create_permissions(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn edit_permissions<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .edit_permissions(&object_permission_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (agent_ids, *, use_writer=false))]
    fn permissions_for_agents<'py>(
        &self,
        py: Python<'py>,
        agent_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .permissions_for_agents(&agent_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn replace_agent_grants<'py>(
        &self,
        py: Python<'py>,
        permission_id: String,
        snapshot: Vec<String>,
        translated: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_agent_grants(&permission_id, &snapshot, &translated)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_permission<'py>(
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
                    .insert_permission(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn change_permission<'py>(
        &self,
        py: Python<'py>,
        object_permission_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_permission(&object_permission_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_permission<'py>(
        &self,
        py: Python<'py>,
        insert_values: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let insert_values = super::json_document("insert_values", insert_values)?;
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_permission(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn write_profile_grants<'py>(
        &self,
        py: Python<'py>,
        grants: String,
        permission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let grants = super::json_document("grants", grants)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .write_profile_grants(&grants, &permission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
