use std::sync::Arc;

use litellm_repositories::{NewUserDefaults, Side, SignIn, UserRepository};
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The user repository. A user is answered with its organization memberships, as JSON text, or `None`.
#[pyclass(frozen)]
pub(crate) struct RustUserRepository(Arc<UserRepository>);

#[pymethods]
impl RustUserRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(UserRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (
        user_id,
        *,
        sso_user_id=None,
        user_email=None,
        email_verified=None,
        links_any_user,
        use_writer=false,
        read_only=false
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Each argument is one keyword of the Python call"
    )]
    fn resolve<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        sso_user_id: Option<String>,
        user_email: Option<String>,
        email_verified: Option<bool>,
        links_any_user: bool,
        use_writer: bool,
        read_only: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let sign_in = SignIn {
            user_id,
            sso_user_id,
            user_email,
            email_verified,
            links_any_user,
        };
        let side = if use_writer { Side::Writer } else { Side::Read };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let user = if read_only {
                    repository.find(&sign_in, side).await
                } else {
                    repository.resolve(&sign_in, side).await
                };
                super::json(user.map_err(map_error)?.as_ref())
            })?,
        )
    }

    fn email_belongs_to_another_user<'py>(
        &self,
        py: Python<'py>,
        user_email: String,
        user_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .email_belongs_to_another_user(&user_email, &user_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (user_id, user_email, *, links_any_user))]
    fn backfill_email<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        user_email: String,
        links_any_user: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .backfill_email(&user_id, &user_email, links_any_user)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn deactivate<'py>(&self, py: Python<'py>, user_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let metadata = repository.deactivate(&user_id).await.map_err(map_error)?;
                Ok(metadata.map(|value| Box::<str>::from(value.0).into_string()))
            })?,
        )
    }

    /// The Lens privacy settings of the user as JSON text, or `None` when no row has that id.
    fn lens_privacy<'py>(&self, py: Python<'py>, user_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let privacy = repository.lens_privacy(&user_id).await.map_err(map_error)?;
                super::json(privacy.as_ref())
            })?,
        )
    }

    /// The settings as stored after setting those given, as JSON text, or `None` when no row has that id.
    #[pyo3(signature = (user_id, *, opted_out=None, excluded=None))]
    fn set_lens_privacy<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        opted_out: Option<bool>,
        excluded: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let privacy = repository
                    .set_lens_privacy(&user_id, opted_out, excluded)
                    .await
                    .map_err(map_error)?;
                super::json(privacy.as_ref())
            })?,
        )
    }

    fn lens_exclusions<'py>(
        &self,
        py: Python<'py>,
        cursor: Option<String>,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lens_exclusions(cursor.as_deref(), limit)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn blocked_lens_owners<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .blocked_lens_owners(&user_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// The user with its role set to `user_role`, or `None` when no row has that id.
    fn set_role<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        user_role: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json(
                    repository
                        .set_role(&user_id, &user_role)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    /// `(created, user)`: whether this call created the user, then the user now stored. `budget_reset_at` is
    /// epoch seconds and `budget_limits` JSON text.
    #[pyo3(signature = (
        user_id,
        *,
        sso_user_id=None,
        user_email=None,
        links_any_user,
        user_role=None,
        max_budget=None,
        budget_duration=None,
        budget_reset_at=None,
        models=None,
        budget_limits=None,
        tpm_limit=None,
        rpm_limit=None,
        max_parallel_requests=None,
        user_alias=None,
        team_id=None,
        organization_id=None,
        object_permission_id=None,
        password_reset_required=None,
        metadata=None,
        allowed_cache_controls=None,
        policies=None,
        model_max_budget=None
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Each argument is one keyword of the Python call"
    )]
    fn insert<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        sso_user_id: Option<String>,
        user_email: Option<String>,
        links_any_user: bool,
        user_role: Option<String>,
        max_budget: Option<f64>,
        budget_duration: Option<String>,
        budget_reset_at: Option<f64>,
        models: Option<Vec<String>>,
        budget_limits: Option<String>,
        tpm_limit: Option<i64>,
        rpm_limit: Option<i64>,
        max_parallel_requests: Option<i32>,
        user_alias: Option<String>,
        team_id: Option<String>,
        organization_id: Option<String>,
        object_permission_id: Option<String>,
        password_reset_required: Option<bool>,
        metadata: Option<String>,
        allowed_cache_controls: Option<Vec<String>>,
        policies: Option<Vec<String>>,
        model_max_budget: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let sign_in = SignIn {
            user_id,
            sso_user_id,
            user_email,
            email_verified: None,
            links_any_user,
        };
        let defaults = NewUserDefaults {
            user_role,
            max_budget,
            budget_duration,
            budget_reset_at: budget_reset_at.map(crate::auth::convert::timestamp),
            models,
            budget_limits: json_argument("budget_limits", budget_limits.as_deref())?,
            tpm_limit,
            rpm_limit,
            max_parallel_requests,
            user_alias,
            team_id,
            organization_id,
            object_permission_id,
            password_reset_required,
            metadata: json_argument("metadata", metadata.as_deref())?,
            allowed_cache_controls,
            policies,
            model_max_budget: json_argument("model_max_budget", model_max_budget.as_deref())?,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::inserted_json(
                    repository
                        .insert(&sign_in, &defaults)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn record_by_user_id<'py>(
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
                    .record_by_user_id(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn record_by_user_id_with_organization_memberships<'py>(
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
                    .record_by_user_id_with_organization_memberships(
                        &user_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn count_records<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (take, skip, *, use_writer=false))]
    fn records_by_created_at_desc_take_skip<'py>(
        &self,
        py: Python<'py>,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_created_at_desc_take_skip(take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id_in, *, use_writer=false))]
    fn records_by_user_id_in<'py>(
        &self,
        py: Python<'py>,
        user_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_in(&user_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn record_by_user_id_with_object_permission<'py>(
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
                    .record_by_user_id_with_object_permission(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn first_record_by_user_id<'py>(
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
                    .first_record_by_user_id(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (user_email, *, use_writer=false))]
    fn first_record_by_user_email<'py>(
        &self,
        py: Python<'py>,
        user_email: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_user_email(&user_email, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_created_at_desc(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records_by_password_set<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_password_set(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id_in, user_email, *, use_writer=false))]
    fn records_by_user_id_in_and_user_email<'py>(
        &self,
        py: Python<'py>,
        user_id_in: Vec<String>,
        user_email: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_in_and_user_email(
                        &user_id_in,
                        &user_email,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, password))]
    fn update_password_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        password: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_password_by_user_id(&user_id, password.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn update_rows_metadata_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        metadata: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let metadata = super::json_document("metadata", metadata)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_metadata_by_user_id(&user_id, &metadata)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_id, user_role))]
    fn update_user_role_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        user_role: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_user_role_by_user_id(&user_id, user_role.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (user_id, budget_reset_at, spend))]
    fn update_rows_budget_reset_at_and_spend_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        budget_reset_at: Option<chrono::DateTime<chrono::Utc>>,
        spend: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_budget_reset_at_and_spend_by_user_id(
                        &user_id,
                        budget_reset_at,
                        spend,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn chat_user<'py>(&self, py: Python<'py>, user_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.chat_user(&user_id).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (cursor, page_size, *, use_writer=false))]
    fn gateway_user_page<'py>(
        &self,
        py: Python<'py>,
        cursor: Option<String>,
        page_size: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .gateway_user_page(cursor.as_deref(), page_size, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (field, value, take, skip, *, use_writer=false))]
    fn scim_users<'py>(
        &self,
        py: Python<'py>,
        field: Option<String>,
        value: Option<String>,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scim_users(
                        field.as_deref(),
                        value.as_deref(),
                        take,
                        skip,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (field, value, *, use_writer=false))]
    fn count_scim_users<'py>(
        &self,
        py: Python<'py>,
        field: Option<String>,
        value: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_scim_users(field.as_deref(), value.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_inviter<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_inviter(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn lock_user_allowlists<'py>(
        &self,
        py: Python<'py>,
        model_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_user_allowlists(&model_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn increment_spend<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        cost: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .increment_spend(&user_id, cost)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (email, *, use_writer=false))]
    fn records_by_email_insensitive<'py>(
        &self,
        py: Python<'py>,
        email: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_email_insensitive(&email, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (cursor, take, *, use_writer=false))]
    fn window_limits_page<'py>(
        &self,
        py: Python<'py>,
        cursor: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .window_limits_page(&cursor, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn current_window_limits<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .current_window_limits(&row_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn compare_window_limits<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
        expected_json: String,
        updated_json: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .compare_window_limits(&row_id, &expected_json, &updated_json)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn reset_spend_page<'py>(
        &self,
        py: Python<'py>,
        rows: String,
        guarded: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reset_spend_page(&rows, guarded)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_artifact_owner<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_artifact_owner(&user_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_ids, within_own_orgs))]
    fn invitable_users<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        within_own_orgs: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .invitable_users(&user_ids, within_own_orgs.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (search, within_own_orgs, exclude_user, take))]
    fn match_invitee<'py>(
        &self,
        py: Python<'py>,
        search: String,
        within_own_orgs: Option<String>,
        exclude_user: String,
        take: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .match_invitee(&search, within_own_orgs.as_deref(), &exclude_user, take)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (search, within_own_orgs, exclude_user, take))]
    fn suggest_invitees<'py>(
        &self,
        py: Python<'py>,
        search: String,
        within_own_orgs: Option<String>,
        exclude_user: String,
        take: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .suggest_invitees(&search, within_own_orgs.as_deref(), &exclude_user, take)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (user_ids, *, use_writer=false))]
    fn member_addresses<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .member_addresses(&user_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn set_onboarding_password<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        hashed: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_onboarding_password(&user_id, &hashed)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (*, use_writer=false))]
    fn billable_users<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .billable_users(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (emails, *, use_writer=false))]
    fn records_by_emails<'py>(
        &self,
        py: Python<'py>,
        emails: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_emails(&emails, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (sso_user_id, *, use_writer=false))]
    fn record_by_sso_user_id<'py>(
        &self,
        py: Python<'py>,
        sso_user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_sso_user_id(&sso_user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn shadowing_placeholders<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .shadowing_placeholders()
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn create_user_record<'py>(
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
                    .create_user_record(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn insert_user_if_new<'py>(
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
                    .insert_user_if_new(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_free_sso_seats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.lock_free_sso_seats().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (sso_user_id, *, use_writer=false))]
    fn record_by_sso_user_id_with_organization_memberships<'py>(
        &self,
        py: Python<'py>,
        sso_user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_sso_user_id_with_organization_memberships(
                        &sso_user_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn matching_users<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_users(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_email, *, use_writer=false))]
    fn records_by_user_email<'py>(
        &self,
        py: Python<'py>,
        user_email: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_email(&user_email, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (reset_at, take, *, use_writer=false))]
    fn due_for_reset<'py>(
        &self,
        py: Python<'py>,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .due_for_reset(reset_at, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, skip, *, use_writer=false))]
    fn users_and_key_aliases<'py>(
        &self,
        py: Python<'py>,
        take: Option<i64>,
        skip: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .users_and_key_aliases(take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn first_matching_record<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_matching_record(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_user<'py>(
        &self,
        py: Python<'py>,
        insert_values: String,
        changes: String,
        operations: std::collections::BTreeMap<String, String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let insert_values = super::json_document("insert_values", insert_values)?;
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_user(&insert_values, &changes, &operations)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
    #[pyo3(signature = (email, *, use_writer=false))]
    fn login_by_email<'py>(
        &self,
        py: Python<'py>,
        email: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .login_by_email(&email, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn note_breach_check<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .note_breach_check(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn replace_password<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_password(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn refresh_sso_profile<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .refresh_sso_profile(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_id, changes, subject))]
    fn refresh_if_subject_matches<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
        subject: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .refresh_if_subject_matches(&user_id, &changes, subject.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (identities, *, use_writer=false))]
    fn records_by_sso_user_id_in<'py>(
        &self,
        py: Python<'py>,
        identities: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_sso_user_id_in(&identities, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn count_listed_users<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_listed_users(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (criteria, ordering, take, skip, *, use_writer=false))]
    fn listed_users<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        ordering: Vec<String>,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .listed_users(&criteria, &ordering, take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (identity, membership, window, sorting, *, use_writer=false))]
    fn sorted_user_ids<'py>(
        &self,
        py: Python<'py>,
        identity: (Option<String>, Option<Vec<String>>, Option<String>),
        membership: (Option<String>, bool, Vec<String>, Vec<String>),
        window: (Option<String>, i64, i64),
        sorting: (String, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (role, ids, user_email) = identity;
        let (team, all_subjects, sso_ids, org_ids) = membership;
        let (search, take, skip) = window;
        let (excluded_team, sort_key) = sorting;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .sorted_user_ids(
                        litellm_repositories::SortedUserIdsParams {
                            role: role.as_deref(),
                            ids: ids.as_deref(),
                            user_email: user_email.as_deref(),
                            team: team.as_deref(),
                            all_subjects,
                            sso_ids: &sso_ids,
                            org_ids: &org_ids,
                            search: search.as_deref(),
                            take,
                            skip,
                            excluded_team: &excluded_team,
                            sort_key: &sort_key,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_all_users<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_all_users().await.map_err(map_error)
            })?,
        )
    }

    fn patch_all_users<'py>(
        &self,
        py: Python<'py>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .patch_all_users(&changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn patch_user_windows<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .patch_user_windows(&user_ids, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn patch_scim_user<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .patch_scim_user(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (ids, subjects, *, use_writer=false))]
    fn scim_identities<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        subjects: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scim_identities(&ids, &subjects, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (subject, take, *, use_writer=false))]
    fn scim_member_candidates<'py>(
        &self,
        py: Python<'py>,
        subject: String,
        take: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scim_member_candidates(&subject, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_roster_users<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_roster_users(&user_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn set_scim_roles<'py>(
        &self,
        py: Python<'py>,
        role: String,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_scim_roles(&role, &user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_deleted_team_members<'py>(
        &self,
        py: Python<'py>,
        team_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_deleted_team_members(&team_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn strip_deleted_teams<'py>(
        &self,
        py: Python<'py>,
        team_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .strip_deleted_teams(&team_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (user_ids, team_id, *, use_writer=false))]
    fn missing_team<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .missing_team(&user_ids, &team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn append_team_if_missing<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        team_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_team_if_missing(&user_ids, &team_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn detach_team<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .detach_team(&team_id, &user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_rows_by_user_id_in<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_user_id_in(&user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_ids, emails, *, use_writer=false))]
    fn users_by_ids_or_exact_emails<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        emails: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .users_by_ids_or_exact_emails(&user_ids, &emails, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (emails, *, use_writer=false))]
    fn users_by_exact_emails<'py>(
        &self,
        py: Python<'py>,
        emails: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .users_by_exact_emails(&emails, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_new_user_ids<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_new_user_ids(&user_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn set_teams<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        teams: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_teams(&user_id, &teams)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn create_users<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.create_users(&rows).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn update_uncapped_user<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_uncapped_user(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_user_rollover<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_user_rollover(&user_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_user_window_settings<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_user_window_settings(&row_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (teams_has, *, use_writer=false))]
    fn records_by_teams_has<'py>(
        &self,
        py: Python<'py>,
        teams_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_teams_has(&teams_has, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (organization_id, *, use_writer=false))]
    fn records_by_organization_id<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_organization_id(&organization_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_user_id(&user_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn update_user<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_user(&user_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}

fn json_argument(name: &str, text: Option<&str>) -> PyResult<Option<serde_json::Value>> {
    text.map(|text| litellm_host_python::json_parse(name, text))
        .transpose()
}
