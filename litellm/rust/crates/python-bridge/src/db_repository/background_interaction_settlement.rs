use std::sync::Arc;

use litellm_repositories::BackgroundInteractionSettlementRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustBackgroundInteractionSettlementRepository(
    Arc<BackgroundInteractionSettlementRepository>,
);

#[pymethods]
impl RustBackgroundInteractionSettlementRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(
            BackgroundInteractionSettlementRepository::new(database.repository_database()?),
        )))
    }
    #[pyo3(signature = (interaction_id, claimed_by, now, expired_before))]
    fn claim_interaction<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        claimed_by: String,
        now: chrono::DateTime<chrono::Utc>,
        expired_before: Option<chrono::DateTime<chrono::Utc>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_interaction(&interaction_id, &claimed_by, now, expired_before)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (interaction_id, *, use_writer=false))]
    fn interaction_settlement<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .interaction_settlement(&interaction_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn settle_interaction<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        now: chrono::DateTime<chrono::Utc>,
        outcome: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .settle_interaction(&interaction_id, now, &outcome)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn register_interaction<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        provider: String,
        create_context: String,
        created_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let create_context = super::json_document("create_context", create_context)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .register_interaction(&interaction_id, &provider, &create_context, created_at)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn renew_interaction<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        claimed_by: String,
        now: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .renew_interaction(&interaction_id, &claimed_by, now)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn unsettled_interactions<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unsettled_interactions(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
