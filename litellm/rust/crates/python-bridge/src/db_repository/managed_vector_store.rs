use std::sync::Arc;

use litellm_repositories::ManagedVectorStoreRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustManagedVectorStoreRepository(Arc<ManagedVectorStoreRepository>);

#[pymethods]
impl RustManagedVectorStoreRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ManagedVectorStoreRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (unified_resource_id, *, use_writer=false))]
    fn first_record_by_unified_resource_id<'py>(
        &self,
        py: Python<'py>,
        unified_resource_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_resource_id(
                        &unified_resource_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_unified_resource_id<'py>(
        &self,
        py: Python<'py>,
        unified_resource_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_unified_resource_id(&unified_resource_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (scope, cursor, filters, take, *, use_writer=false))]
    fn visible_resources<'py>(
        &self,
        py: Python<'py>,
        scope: (bool, Option<String>, Option<String>),
        cursor: Option<String>,
        filters: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (admin, creator, team) = scope;
        let filters = filters
            .map(|s| super::json_document("filters", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_resources(
                        litellm_repositories::VisibleResourcesParams {
                            admin,
                            creator: creator.as_deref(),
                            team: team.as_deref(),
                            cursor: cursor.as_deref(),
                            filters: filters.as_deref(),
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn store_resource<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .store_resource(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn repoint_store_owner<'py>(
        &self,
        py: Python<'py>,
        previous_owner: String,
        new_owner: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .repoint_store_owner(&previous_owner, &new_owner)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
