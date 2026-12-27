use std::sync::Arc;

use litellm_repositories::AppCustomerOrgRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAppCustomerOrgRepository(Arc<AppCustomerOrgRepository>);

#[pymethods]
impl RustAppCustomerOrgRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AppCustomerOrgRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (app_id, customer_org_id, *, use_writer=false))]
    fn association<'py>(
        &self,
        py: Python<'py>,
        app_id: String,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .association(&app_id, &customer_org_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn save_association<'py>(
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
                    .save_association(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn lock_association<'py>(
        &self,
        py: Python<'py>,
        app_id: String,
        customer_org_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_association(&app_id, &customer_org_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    #[pyo3(signature = (app_id, customer_org_id, *, use_writer=false))]
    fn record_by_app_id_and_customer_org_id<'py>(
        &self,
        py: Python<'py>,
        app_id: String,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_app_id_and_customer_org_id(
                        &app_id,
                        &customer_org_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn increment_spend<'py>(
        &self,
        py: Python<'py>,
        app_id: String,
        customer_org_id: String,
        cost: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .increment_spend(&app_id, &customer_org_id, cost)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
