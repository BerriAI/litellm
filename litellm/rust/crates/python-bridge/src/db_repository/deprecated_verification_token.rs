use std::sync::Arc;

use litellm_repositories::DeprecatedVerificationTokenRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDeprecatedVerificationTokenRepository(
    Arc<DeprecatedVerificationTokenRepository>,
);

#[pymethods]
impl RustDeprecatedVerificationTokenRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DeprecatedVerificationTokenRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (token, *, use_writer=false))]
    fn record_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_token(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_rows_by_revoke_at_lt<'py>(
        &self,
        py: Python<'py>,
        revoke_at_lt: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_revoke_at_lt(revoke_at_lt)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn save_grace_period<'py>(
        &self,
        py: Python<'py>,
        old_token: String,
        new_token: String,
        revoke_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_grace_period(&old_token, &new_token, revoke_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
