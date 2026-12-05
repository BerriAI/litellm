use std::sync::Arc;

use litellm_budget_scopes::{GroupBy, ScopeMatch};
use litellm_repositories::{
    BudgetScopeRepository, NewScope, PersonalSpendFilter, ScopeLimit, SpendFilter,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::db::{RustDatabase, map_error};

fn new_scope(
    scope_id: String,
    budget_id: String,
    matches: &str,
    per_member: bool,
) -> PyResult<NewScope> {
    let matches: ScopeMatch =
        serde_json::from_str(matches).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(NewScope {
        scope_id,
        budget_id,
        matches,
        group_by: per_member.then_some(GroupBy::UserId).into_iter().collect(),
    })
}

fn limit(limit: Option<(f64, String)>) -> Option<ScopeLimit> {
    limit.map(|(max_budget, budget_duration)| ScopeLimit {
        max_budget,
        budget_duration,
    })
}

/// The budget scope repository. Scopes are answered as JSON text, one per scope.
#[pyclass(frozen)]
pub(crate) struct RustBudgetScopeRepository(Arc<BudgetScopeRepository>);

#[pymethods]
impl RustBudgetScopeRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(BudgetScopeRepository::new(
            database.repository_database()?,
        ))))
    }

    fn find<'py>(&self, py: Python<'py>, scope_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json(
                    repository
                        .find(&scope_id)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    fn of_user<'py>(&self, py: Python<'py>, user_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.of_user(&user_id).await.map_err(map_error)?)
            })?,
        )
    }

    fn of_team<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        org_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(
                    &repository
                        .of_team(&team_id, org_id.as_deref())
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }

    fn of_budget<'py>(&self, py: Python<'py>, budget_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.of_budget(&budget_id).await.map_err(map_error)?)
            })?,
        )
    }

    fn list<'py>(
        &self,
        py: Python<'py>,
        team_id: Option<String>,
        org_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(
                    &repository
                        .list(team_id.as_deref(), org_id.as_deref())
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }

    /// `(found, organization_id)` for the team `team_id`.
    fn team_organization<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let organization = repository
                    .team_organization(&team_id)
                    .await
                    .map_err(map_error)?;
                Ok((organization.is_some(), organization.flatten()))
            })?,
        )
    }

    /// Stores a scope whose `matches` is its match as JSON text. `new_budget` is the
    /// `(max_budget, budget_duration)` of a budget to create under `budget_id` first.
    #[pyo3(signature = (scope_id, budget_id, matches, per_member, actor, new_budget=None))]
    #[expect(clippy::too_many_arguments, reason = "one argument per stored column")]
    fn create<'py>(
        &self,
        py: Python<'py>,
        scope_id: String,
        budget_id: String,
        matches: &str,
        per_member: bool,
        actor: String,
        new_budget: Option<(f64, String)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let scope = new_scope(scope_id, budget_id, matches, per_member)?;
        let new_budget = limit(new_budget);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .create(&scope, new_budget.as_ref(), &actor)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// Replaces the scope `scope_id`, and sets its budget to `budget_limit` when given. Answers
    /// whether the scope was there.
    #[pyo3(signature = (scope_id, new_scope_id, budget_id, matches, per_member, actor, budget_limit=None))]
    #[expect(clippy::too_many_arguments, reason = "one argument per stored column")]
    fn replace<'py>(
        &self,
        py: Python<'py>,
        scope_id: String,
        new_scope_id: String,
        budget_id: String,
        matches: &str,
        per_member: bool,
        actor: String,
        budget_limit: Option<(f64, String)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let scope = new_scope(new_scope_id, budget_id, matches, per_member)?;
        let budget_limit = limit(budget_limit);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .replace(&scope_id, &scope, budget_limit.as_ref(), &actor)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// Deletes the scopes and answers what each matched, as JSON text.
    fn delete<'py>(&self, py: Python<'py>, scope_ids: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.delete(&scope_ids).await.map_err(map_error)?)
            })?,
        )
    }

    /// Spend per AI tool and member over the ISO dates `[start, end)`, as JSON text rows.
    #[pyo3(signature = (start, end, *, team_ids=None, org_id=None, user_ids=None, ai_tools=None, excluded_users=Vec::new(), untagged=false))]
    #[expect(clippy::too_many_arguments, reason = "one argument per filter")]
    fn spend<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        team_ids: Option<Vec<String>>,
        org_id: Option<String>,
        user_ids: Option<Vec<String>>,
        ai_tools: Option<Vec<String>>,
        excluded_users: Vec<String>,
        untagged: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filter = SpendFilter {
            start,
            end,
            team_ids,
            org_id,
            user_ids,
            ai_tools,
            excluded_users,
            untagged,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.spend(&filter).await.map_err(map_error)?)
            })?,
        )
    }

    /// Spend per AI tool on `user_id`'s keys with no team and no project over the ISO dates
    /// `[start, end)`, as JSON text rows.
    #[pyo3(signature = (start, end, user_id, *, ai_tools=None, untagged=false))]
    fn personal_spend<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        user_id: String,
        ai_tools: Option<Vec<String>>,
        untagged: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filter = PersonalSpendFilter {
            start,
            end,
            user_id,
            ai_tools,
            untagged,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(
                    &repository
                        .personal_spend(&filter)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }
}
