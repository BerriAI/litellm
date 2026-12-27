use std::sync::Arc;

use litellm_repositories::ConfigRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustConfigRepository(Arc<ConfigRepository>);

#[pymethods]
impl RustConfigRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ConfigRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (param_name, *, use_writer=false))]
    fn record_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_param_name(&param_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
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

    #[pyo3(signature = (param_name, *, use_writer=false))]
    fn first_record_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_param_name(&param_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn find_many<'py>(
        &self,
        py: Python<'py>,
        param_names: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let rows = repository
                    .find_many(&param_names)
                    .await
                    .map_err(map_error)?;
                Ok(rows
                    .into_iter()
                    .map(|row| {
                        (
                            row.param_name,
                            row.param_value.map(super::record_json),
                            row.reload_revision,
                        )
                    })
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (param_name, param_value))]
    fn upsert_setting<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        param_value: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_setting(&param_name, param_value.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (param_name, last_run_at, param_value, new_last_run_at))]
    fn claim_reload_if_unchanged<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
        param_value: Option<String>,
        new_last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_reload_if_unchanged(
                        &param_name,
                        last_run_at,
                        param_value.as_deref(),
                        new_last_run_at,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (param_name, param_value))]
    fn update_rows_param_value_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        param_value: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_param_value_by_param_name(&param_name, param_value.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (param_name, last_run_at, reload_revision, new_reload_revision))]
    fn advance_reload_revision<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
        reload_revision: i64,
        new_reload_revision: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_reload_revision(
                        &param_name,
                        last_run_at,
                        reload_revision,
                        new_reload_revision,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (param_name, last_run_at))]
    fn update_rows_last_run_at_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_last_run_at_by_param_name(&param_name, last_run_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (param_name, param_value))]
    fn update_param_value_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        param_value: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_param_value_by_param_name(&param_name, param_value.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (param_name, param_value))]
    fn insert_if_absent<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        param_value: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_if_absent(&param_name, param_value.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (param_name, param_value, new_param_value))]
    fn upsert_setting_with_replacement<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        param_value: Option<String>,
        new_param_value: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let param_value = param_value
            .map(|s| super::json_document("param_value", s))
            .transpose()?;
        let new_param_value = new_param_value
            .map(|s| super::json_document("new_param_value", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_setting_with_replacement(
                        &param_name,
                        param_value.as_deref(),
                        new_param_value.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn delete_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_param_name(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_app_definition<'py>(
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
                    .lock_app_definition(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn collection_settings<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .collection_settings(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn clear_collection_rule<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        rule: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .clear_collection_rule(&param_name, &rule)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn save_collection_rule<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        rule: String,
        enabled: bool,
        capacity: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_collection_rule(&param_name, &rule, enabled, capacity)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn merge_collection_settings<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        change: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let change = super::json_document("change", change)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .merge_collection_settings(&param_name, &change)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn remove_expired_roi_states<'py>(
        &self,
        py: Python<'py>,
        prefix: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_expired_roi_states(&prefix)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn consume_roi_state<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .consume_roi_state(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn acquire_roi_sync<'py>(
        &self,
        py: Python<'py>,
        sync_key: String,
        initial: String,
        interval: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let initial = super::json_document("initial", initial)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .acquire_roi_sync(&sync_key, &initial, &interval)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn cancel_roi_sync<'py>(
        &self,
        py: Python<'py>,
        sync_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cancel_roi_sync(&sync_key)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn remove_roi_report<'py>(
        &self,
        py: Python<'py>,
        report_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_roi_report(&report_key)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (sync_key, owner, status, report, report_key))]
    fn finish_roi_sync<'py>(
        &self,
        py: Python<'py>,
        sync_key: String,
        owner: String,
        status: String,
        report: Option<String>,
        report_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let status = super::json_document("status", status)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .finish_roi_sync(&sync_key, &owner, &status, report.as_deref(), &report_key)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn heartbeat_roi_sync<'py>(
        &self,
        py: Python<'py>,
        sync_key: String,
        owner: String,
        status: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let status = super::json_document("status", status)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .heartbeat_roi_sync(&sync_key, &owner, &status)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn roi_sync_status<'py>(
        &self,
        py: Python<'py>,
        sync_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .roi_sync_status(&sync_key)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn insert_instance_setting<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        candidate: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_instance_setting(&param_name, &candidate)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn instance_setting<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .instance_setting(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn save_telemetry_settings<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        payload: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let payload = super::json_document("payload", payload)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_telemetry_settings(&param_name, &payload)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn telemetry_settings<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .telemetry_settings(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn external_budget_reference<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .external_budget_reference(&budget_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_config_param<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_config_param(&param_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_stale_params<'py>(
        &self,
        py: Python<'py>,
        prefix: String,
        before: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_stale_params(&prefix, before)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn initialize_revision<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        value: String,
        revision: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let value = super::json_document("value", value)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .initialize_revision(&param_name, &value, revision)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn change_revision<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        value: String,
        revision: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let value = super::json_document("value", value)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_revision(&param_name, &value, revision)
                    .await
                    .map_err(map_error)?;
                Ok(row)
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
}
