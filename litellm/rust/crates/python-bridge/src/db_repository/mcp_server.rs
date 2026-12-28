use std::sync::Arc;

use litellm_repositories::McpServerRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMcpServerRepository(Arc<McpServerRepository>);

#[pymethods]
impl RustMcpServerRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(McpServerRepository::new(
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

    #[pyo3(signature = (server_id, *, use_writer=false))]
    fn record_by_server_id<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_server_id(&server_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (server_id_in, *, use_writer=false))]
    fn records_by_server_id_in<'py>(
        &self,
        py: Python<'py>,
        server_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_server_id_in(&server_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, *, use_writer=false))]
    fn records_by_submitted_at_set_by_submitted_at_desc_take<'py>(
        &self,
        py: Python<'py>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_submitted_at_set_by_submitted_at_desc_take(
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (auth_type, *, use_writer=false))]
    fn records_by_auth_type_and_oauth2_flow_null<'py>(
        &self,
        py: Python<'py>,
        auth_type: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_auth_type_and_oauth2_flow_null(&auth_type, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (updated_by, auth_type_in, *, use_writer=false))]
    fn records_by_updated_by_and_auth_type_in<'py>(
        &self,
        py: Python<'py>,
        updated_by: String,
        auth_type_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_updated_by_and_auth_type_in(
                        &updated_by,
                        &auth_type_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (auth_type, *, use_writer=false))]
    fn first_record_by_auth_type<'py>(
        &self,
        py: Python<'py>,
        auth_type: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_auth_type(&auth_type, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (server_id_in, oauth2_flow, updated_by))]
    fn assign_missing_oauth_flow<'py>(
        &self,
        py: Python<'py>,
        server_id_in: Vec<String>,
        oauth2_flow: Option<String>,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .assign_missing_oauth_flow(
                        &server_id_in,
                        oauth2_flow.as_deref(),
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (server_id, issuer, updated_by))]
    fn set_issuer<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        issuer: Option<String>,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_issuer(&server_id, issuer.as_deref(), updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn stored_profiles<'py>(
        &self,
        py: Python<'py>,
        server_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .stored_profiles(&server_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn account_profile_columns<'py>(
        &self,
        py: Python<'py>,
        server_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .account_profile_columns(&server_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn stored_server_ids<'py>(
        &self,
        py: Python<'py>,
        server_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .stored_server_ids(&server_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (key_hash, user_id, pinned_team_id, pinned_org_id))]
    fn policy_fingerprint<'py>(
        &self,
        py: Python<'py>,
        key_hash: Option<String>,
        user_id: Option<String>,
        pinned_team_id: Option<String>,
        pinned_org_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .policy_fingerprint(
                        key_hash.as_deref(),
                        user_id.as_deref(),
                        pinned_team_id.as_deref(),
                        pinned_org_id.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (identifiers, *, use_writer=false))]
    fn matching_identifiers<'py>(
        &self,
        py: Python<'py>,
        identifiers: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_identifiers(&identifiers, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (groups, *, use_writer=false))]
    fn servers_for_groups<'py>(
        &self,
        py: Python<'py>,
        groups: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .servers_for_groups(&groups, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_auth_profiles<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_auth_profiles(&server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn save_auth_profiles<'py>(
        &self,
        py: Python<'py>,
        profiles: String,
        server_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let profiles = super::json_document("profiles", profiles)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_auth_profiles(&profiles, &server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (draft, *, use_writer=false))]
    fn saved_servers<'py>(
        &self,
        py: Python<'py>,
        draft: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .saved_servers(&draft, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (status, *, use_writer=false))]
    fn servers_by_status<'py>(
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
                    .servers_by_status(&status, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (submitted_by, status, *, use_writer=false))]
    fn servers_by_submitter<'py>(
        &self,
        py: Python<'py>,
        submitted_by: String,
        status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .servers_by_submitter(&submitted_by, &status, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (server_id, status, cutoff, *, use_writer=false))]
    fn recent_draft<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        status: String,
        cutoff: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .recent_draft(&server_id, &status, cutoff, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn change_server<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_server(&server_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn remove_server<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_server(&server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_server<'py>(&self, py: Python<'py>, server_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_server(&server_id).await.map_err(map_error)
            })?,
        )
    }

    fn lock_server_identifier<'py>(
        &self,
        py: Python<'py>,
        lock_id: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_server_identifier(lock_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (draft, exclude, identifier, *, use_writer=false))]
    fn identifier_conflict<'py>(
        &self,
        py: Python<'py>,
        draft: String,
        exclude: Option<String>,
        identifier: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .identifier_conflict(
                        &draft,
                        exclude.as_deref(),
                        &identifier,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn change_matching_revision<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        changes: String,
        expected_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .change_matching_revision(&server_id, &changes, expected_at)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn create_server<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.create_server(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn runtime_servers<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .runtime_servers(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn granted_identifiers<'py>(
        &self,
        py: Python<'py>,
        identifiers: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .granted_identifiers(&identifiers)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn saved_server_names<'py>(
        &self,
        py: Python<'py>,
        leaving_out: String,
        draft: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .saved_server_names(&leaving_out, &draft)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn servers_with_accounts<'py>(
        &self,
        py: Python<'py>,
        server_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .servers_with_accounts(&server_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
