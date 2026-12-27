use std::sync::Arc;

use litellm_repositories::VerifiedSubjectRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustVerifiedSubjectRepository(Arc<VerifiedSubjectRepository>);

#[pymethods]
impl RustVerifiedSubjectRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(VerifiedSubjectRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (issuer, tenant_id, oid, *, use_writer=false))]
    fn record_by_issuer_and_tenant_id_and_oid<'py>(
        &self,
        py: Python<'py>,
        issuer: String,
        tenant_id: String,
        oid: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_issuer_and_tenant_id_and_oid(
                        &issuer,
                        &tenant_id,
                        &oid,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn enroll_interactive_human<'py>(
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
                    .enroll_interactive_human(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
