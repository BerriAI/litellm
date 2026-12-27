use std::sync::Arc;

use litellm_repositories::{
    MemberAdd, MemberBudget, NewMemberBudget, Side, TeamMembershipRepository,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// A member's own budget as Python passes it: `(allowed_models, budget_duration, budget_reset_at, created_by,
/// updated_by)`, with the reset time in epoch seconds.
type OwnBudget = (Vec<String>, Option<String>, Option<f64>, String, String);

/// The team membership repository. A membership is answered with its member budget as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustTeamMembershipRepository(Arc<TeamMembershipRepository>);

#[pymethods]
impl RustTeamMembershipRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(TeamMembershipRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (user_id, team_id, *, use_writer=false))]
    fn find_with_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = if use_writer { Side::Writer } else { Side::Read };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let membership = repository
                    .find_with_budget(&user_id, &team_id, side)
                    .await
                    .map_err(map_error)?;
                super::json(membership.as_ref())
            })?,
        )
    }

    /// `(outcome, membership, roster)`. The outcome is `added`, `already_member`, `team_missing` or
    /// `user_missing`, and only `added` carries the membership and the team's roster as now stored.
    /// `own_budget` is inserted under `budget_id` in the same transaction.
    #[pyo3(signature = (user_id, team_id, *, budget_id=None, own_budget=None))]
    fn add_member<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        budget_id: Option<String>,
        own_budget: Option<OwnBudget>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let new_budget = own_budget
            .map(
                |(allowed_models, budget_duration, budget_reset_at, created_by, updated_by)| {
                    Ok::<_, PyErr>(NewMemberBudget {
                        budget_id: budget_id.clone().ok_or_else(|| {
                            PyValueError::new_err(
                                "own_budget needs the budget_id to insert it under",
                            )
                        })?,
                        allowed_models,
                        budget_duration,
                        budget_reset_at: budget_reset_at.map(crate::auth::convert::timestamp),
                        created_by,
                        updated_by,
                    })
                },
            )
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let budget = match (&new_budget, &budget_id) {
                    (Some(new_budget), _) => MemberBudget::New(new_budget),
                    (None, Some(budget_id)) => MemberBudget::Existing(budget_id),
                    (None, None) => MemberBudget::None,
                };
                let added = repository
                    .add_member(&user_id, &team_id, budget)
                    .await
                    .map_err(map_error)?;
                Ok(match added {
                    MemberAdd::Added(added) => (
                        "added",
                        super::json(Some(&added.membership))?,
                        Some(added.roster.to_string()),
                    ),
                    MemberAdd::AlreadyMember => ("already_member", None, None),
                    MemberAdd::TeamMissing => ("team_missing", None, None),
                    MemberAdd::UserMissing => ("user_missing", None, None),
                })
            })?,
        )
    }

    #[pyo3(signature = (team_id, *, use_writer=false))]
    fn records_by_team_id<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id(&team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, budget_id_not, *, use_writer=false))]
    fn records_by_team_id_and_budget_id_not_with_budget<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        budget_id_not: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_and_budget_id_not_with_budget(
                        &team_id,
                        budget_id_not.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id_in, user_id, *, use_writer=false))]
    fn records_by_team_id_in_and_user_id_with_budget<'py>(
        &self,
        py: Python<'py>,
        team_id_in: Vec<String>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_in_and_user_id_with_budget(
                        &team_id_in,
                        &user_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, budget_id))]
    fn update_rows_budget_id_by_team_id<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        budget_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_budget_id_by_team_id(&team_id, budget_id.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn reset_member_spend<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        reset_to: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reset_member_spend(&user_id, &team_id, reset_to)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (user_id, team_id, *, use_writer=false))]
    fn record_by_user_id_and_team_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_user_id_and_team_id(&user_id, &team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (user_id, team_id, *, use_writer=false))]
    fn record_by_user_id_and_team_id_with_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_user_id_and_team_id_with_budget(
                        &user_id,
                        &team_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (team_ids, user_ids, *, use_writer=false))]
    fn memberships_by_team_and_users<'py>(
        &self,
        py: Python<'py>,
        team_ids: Vec<String>,
        user_ids: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .memberships_by_team_and_users(
                        &team_ids,
                        user_ids.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_team<'py>(&self, py: Python<'py>, team_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_team(&team_id).await.map_err(map_error)
            })?,
        )
    }

    fn apply_member_charges<'py>(
        &self,
        py: Python<'py>,
        members: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let members = super::json_document("members", members)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .apply_member_charges(&members)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (budget_ids, *, use_writer=false))]
    fn rows_for_spend_reset<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .rows_for_spend_reset(&budget_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn reset_linked_spend<'py>(
        &self,
        py: Python<'py>,
        budgets: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let budgets = super::json_document("budgets", budgets)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reset_linked_spend(&budgets)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_reset_rows<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_reset_rows(&budget_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn repair_member_spend<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .repair_member_spend(&budget_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn add_missing_memberships<'py>(
        &self,
        py: Python<'py>,
        rows: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_missing_memberships(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_id, team_id, budget_id, clear_credit))]
    fn restore_default_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        budget_id: Option<String>,
        clear_credit: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .restore_default_budget(&user_id, &team_id, budget_id.as_deref(), clear_credit)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_rows_by_team_id_in<'py>(
        &self,
        py: Python<'py>,
        team_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_team_id_in(&team_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn remove_team_memberships<'py>(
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
                    .remove_team_memberships(&team_id, &user_ids)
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

    #[pyo3(signature = (user_ids, *, use_writer=false))]
    fn records_by_user_id_in<'py>(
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
                    .records_by_user_id_in(&user_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn link_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .link_budget(&user_id, &team_id, &budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn unlink_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unlink_budget(&user_id, &team_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (budget_ids, *, use_writer=false))]
    fn shared_budget_ids<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .shared_budget_ids(&budget_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_id, team_id, budget_id))]
    fn insert_membership<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        budget_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_membership(&user_id, &team_id, budget_id.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
