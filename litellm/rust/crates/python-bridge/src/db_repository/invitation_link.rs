use std::sync::Arc;

use litellm_repositories::InvitationLinkRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustInvitationLinkRepository(Arc<InvitationLinkRepository>);

#[pymethods]
impl RustInvitationLinkRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(InvitationLinkRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn records_by_user_id_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_by_created_at_desc(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (id_value, *, use_writer=false))]
    fn record_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_id(&id_value, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_id<'py>(&self, py: Python<'py>, id_value: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_id(&id_value)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn first_record_by_user_id_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_user_id_by_created_at_desc(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn insert_invitation<'py>(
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
                    .insert_invitation(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn release_onboarding_claim<'py>(
        &self,
        py: Python<'py>,
        invite: String,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .release_onboarding_claim(&invite, updated_at, &updated_by)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn claim_onboarding_link<'py>(
        &self,
        py: Python<'py>,
        invite: String,
        expires: chrono::DateTime<chrono::Utc>,
        updated_at: chrono::DateTime<chrono::Utc>,
        updated_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_onboarding_link(&invite, expires, updated_at, &updated_by)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn complete_onboarding<'py>(
        &self,
        py: Python<'py>,
        invite: String,
        accepted_at: chrono::DateTime<chrono::Utc>,
        updated_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .complete_onboarding(&invite, accepted_at, &updated_by)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn set_invitation_acceptance<'py>(
        &self,
        py: Python<'py>,
        invite: String,
        accepted: bool,
        accepted_at: chrono::DateTime<chrono::Utc>,
        updated_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_invitation_acceptance(&invite, accepted, accepted_at, &updated_by)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn remove_user_invitations<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_user_invitations(&user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
