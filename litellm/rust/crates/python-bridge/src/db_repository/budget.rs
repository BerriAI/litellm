use std::sync::Arc;

use litellm_repositories::{BudgetRepository, Side};
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The budget repository. Each lookup answers the budget row as JSON text, or `None`.
#[pyclass(frozen)]
pub(crate) struct RustBudgetRepository(Arc<BudgetRepository>);

#[pymethods]
impl RustBudgetRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(BudgetRepository::new(
            database.repository_database()?,
        ))))
    }

    fn find_end_user_default_budget<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json(
                    repository
                        .find_end_user_default(&budget_id)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    #[pyo3(signature = (budget_id, *, use_writer=false))]
    fn find_team_member_default_budget<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = if use_writer { Side::Writer } else { Side::Read };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let budget = repository
                    .find_team_member_default(&budget_id, side)
                    .await
                    .map_err(map_error)?;
                super::json(budget.as_ref())
            })?,
        )
    }

    #[pyo3(signature = (budget_id, *, use_writer=false))]
    fn first_record_by_budget_id<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_budget_id(&budget_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (budget_id_in, *, use_writer=false))]
    fn records_by_budget_id_in<'py>(
        &self,
        py: Python<'py>,
        budget_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_budget_id_in(&budget_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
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

    #[pyo3(signature = (budget_id, *, use_writer=false))]
    fn record_by_budget_id<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_budget_id(&budget_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_budget_id<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_budget_id(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_budget_group<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_budget_group(&ids).await.map_err(map_error)
            })?,
        )
    }

    fn lock_templates<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_templates(&customer_org_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn lock_window_limits<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_window_limits(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn unsupported_references<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unsupported_references(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn unlink_team_default<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unlink_team_default(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_unused_budgets<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_unused_budgets(&budget_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_unattached_customer_budget<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_unattached_customer_budget(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_values<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.insert_values(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn change_values<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_values(&budget_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_rollover_memberships<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_rollover_memberships(&budget_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn clear_membership_rollover<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .clear_membership_rollover(&budget_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn change_uncapped<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_uncapped(&budget_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (budget_ids, *, use_writer=false))]
    fn count_unused_budgets<'py>(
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
                    .count_unused_budgets(&budget_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (budget_id, project_id, *, use_writer=false))]
    fn count_exclusive_project_budget<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        project_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_exclusive_project_budget(
                        &budget_id,
                        &project_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (budget_ids, due_before, *, use_writer=false))]
    fn due_tier_windows<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
        due_before: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .due_tier_windows(&budget_ids, due_before, super::side(use_writer))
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

    #[pyo3(signature = (budget_id, carry_overage, reset_at, expected_reset_at, expected_duration))]
    fn advance_member_credit_window<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        carry_overage: bool,
        reset_at: String,
        expected_reset_at: Option<String>,
        expected_duration: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_member_credit_window(
                        &budget_id,
                        carry_overage,
                        &reset_at,
                        expected_reset_at.as_deref(),
                        &expected_duration,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn advance_reset_windows<'py>(
        &self,
        py: Python<'py>,
        windows: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let windows = super::json_document("windows", windows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_reset_windows(&windows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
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

    fn upsert_budget<'py>(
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
                    .upsert_budget(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
    #[pyo3(signature = (filters, *, use_writer=false))]
    fn count_listed_budgets<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_listed_budgets(&filters, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (filters, ordering, page, digits, *, use_writer=false))]
    fn listed_budgets<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        ordering: Vec<String>,
        page: (i64, i64),
        digits: (String, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (take, skip) = page;
        let (decimal_digits, ascii_digits) = digits;
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .listed_budgets(
                        litellm_repositories::ListedBudgetsParams {
                            filters: &filters,
                            ordering: &ordering,
                            take,
                            skip,
                            decimal_digits: &decimal_digits,
                            ascii_digits: &ascii_digits,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn set_member_windows<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_member_windows(&budget_ids, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn create_member_budgets<'py>(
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
                    .create_member_budgets(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_budget_window_settings<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_budget_window_settings(&row_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
