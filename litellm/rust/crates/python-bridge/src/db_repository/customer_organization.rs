use std::sync::Arc;

use litellm_repositories::CustomerOrganizationRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCustomerOrganizationRepository(Arc<CustomerOrganizationRepository>);

#[pymethods]
impl RustCustomerOrganizationRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CustomerOrganizationRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (customer_org_id, *, use_writer=false))]
    fn record_by_customer_org_id_with_budget<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_customer_org_id_with_budget(
                        &customer_org_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (budget_template_ids_has, *, use_writer=false))]
    fn count_records_by_budget_template_ids_has<'py>(
        &self,
        py: Python<'py>,
        budget_template_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_budget_template_ids_has(
                        &budget_template_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (budget_id, *, use_writer=false))]
    fn records_by_budget_id<'py>(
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
                    .records_by_budget_id(&budget_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (customer_org_id, *, use_writer=false))]
    fn record_by_customer_org_id<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_customer_org_id(&customer_org_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (customer_org_id, *, use_writer=false))]
    fn record_by_customer_org_id_with_apps<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_customer_org_id_with_apps(&customer_org_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_customer_org_id<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_customer_org_id(&customer_org_id)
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

    #[pyo3(signature = (alias, take, *, use_writer=false))]
    fn records_by_alias_take<'py>(
        &self,
        py: Python<'py>,
        alias: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_alias_take(alias.as_deref(), take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (budget_template_ids_has_some, *, use_writer=false))]
    fn records_by_budget_template_ids_has_some<'py>(
        &self,
        py: Python<'py>,
        budget_template_ids_has_some: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_budget_template_ids_has_some(
                        &budget_template_ids_has_some,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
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

    #[pyo3(signature = (alias, excluded, *, use_writer=false))]
    fn conflicting_alias<'py>(
        &self,
        py: Python<'py>,
        alias: String,
        excluded: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .conflicting_alias(&alias, excluded.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (pattern, *, use_writer=false))]
    fn matching_count<'py>(
        &self,
        py: Python<'py>,
        pattern: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_count(&pattern, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (pattern, skip, take, *, use_writer=false))]
    fn matching_page<'py>(
        &self,
        py: Python<'py>,
        pattern: String,
        skip: i64,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_page(&pattern, skip, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn limit_capacity_lock_wait<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .limit_capacity_lock_wait()
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn lock_capacity<'py>(&self, py: Python<'py>, lock_key: i64) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_capacity(lock_key).await.map_err(map_error)
            })?,
        )
    }

    fn lock_scoped_capacity<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        lock_key: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_scoped_capacity(&scope, lock_key)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn capacity_counts<'py>(
        &self,
        py: Python<'py>,
        team_limit: i64,
        member_limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .capacity_counts(team_limit, member_limit)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn member_counts<'py>(
        &self,
        py: Python<'py>,
        organization_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .member_counts(&organization_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_organization<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_organization(&customer_org_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn lock_member_parent<'py>(
        &self,
        py: Python<'py>,
        customer_member_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_member_parent(&customer_member_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn lock_identities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.lock_identities().await.map_err(map_error)
            })?,
        )
    }

    fn lock_team_parent<'py>(
        &self,
        py: Python<'py>,
        customer_team_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_team_parent(&customer_team_id)
                    .await
                    .map_err(map_error)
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
        customer_org_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_values(&customer_org_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (customer_org_id_in, *, use_writer=false))]
    fn records_by_customer_org_id_in<'py>(
        &self,
        py: Python<'py>,
        customer_org_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_customer_org_id_in(&customer_org_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn increment_spend<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
        cost: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .increment_spend(&customer_org_id, cost)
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
}
