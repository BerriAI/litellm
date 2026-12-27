use std::sync::Arc;

use litellm_repositories::ManagedObjectRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustManagedObjectRepository(Arc<ManagedObjectRepository>);

#[pymethods]
impl RustManagedObjectRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ManagedObjectRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (file_purpose, batch_processed, *, use_writer=false))]
    fn first_record_by_file_purpose_and_batch_processed<'py>(
        &self,
        py: Python<'py>,
        file_purpose: String,
        batch_processed: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_file_purpose_and_batch_processed(
                        &file_purpose,
                        batch_processed,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, file_purpose, *, use_writer=false))]
    fn first_record_by_model_object_id_and_file_purpose<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        file_purpose: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_model_object_id_and_file_purpose(
                        &model_object_id,
                        &file_purpose,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, file_purpose, *, use_writer=false))]
    fn first_record_by_unified_object_id_and_file_purpose<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        file_purpose: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_object_id_and_file_purpose(
                        &unified_object_id,
                        &file_purpose,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (status_in, file_purpose, take, *, use_writer=false))]
    fn records_by_status_in_and_file_purpose_by_created_at_asc_take<'py>(
        &self,
        py: Python<'py>,
        status_in: Vec<String>,
        file_purpose: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_status_in_and_file_purpose_by_created_at_asc_take(
                        &status_in,
                        &file_purpose,
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (file_purpose, batch_processed, status_not_in, take, *, use_writer=false))]
    fn records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take<
        'py,
    >(
        &self,
        py: Python<'py>,
        file_purpose: String,
        batch_processed: bool,
        status_not_in: Vec<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(&file_purpose, batch_processed, &status_not_in, take, super::side(use_writer)).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, *, use_writer=false))]
    fn first_record_by_unified_object_id<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_object_id(&unified_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (file_purpose, created_by_in, *, use_writer=false))]
    fn records_by_file_purpose_and_created_by_in<'py>(
        &self,
        py: Python<'py>,
        file_purpose: String,
        created_by_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_file_purpose_and_created_by_in(
                        &file_purpose,
                        &created_by_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, *, use_writer=false))]
    fn record_by_model_object_id<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_model_object_id(&model_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, *, use_writer=false))]
    fn first_record_by_model_object_id<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_model_object_id(&model_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (id_value, batch_processed, new_batch_processed, status, file_object))]
    fn set_batch_status_if_unprocessed<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        batch_processed: bool,
        new_batch_processed: bool,
        status: Option<String>,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_batch_status_if_unprocessed(
                        &id_value,
                        batch_processed,
                        new_batch_processed,
                        status.as_deref(),
                        &file_object,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_value, status, file_object))]
    fn update_status_and_file_object_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status: Option<String>,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_status_and_file_object_by_id(&id_value, status.as_deref(), &file_object)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (id_value, status_in, status))]
    fn update_rows_status_by_id_and_status_in<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status_in: Vec<String>,
        status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_and_status_in(
                        &id_value,
                        &status_in,
                        status.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn update_rows_model_object_id_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        model_object_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_model_object_id_by_id(&id_value, &model_object_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_value, status, new_status))]
    fn update_rows_status_by_id_and_status<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status: Option<String>,
        new_status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_and_status(
                        &id_value,
                        status.as_deref(),
                        new_status.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_in, status))]
    fn update_rows_status_by_id_in<'py>(
        &self,
        py: Python<'py>,
        id_in: Vec<String>,
        status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_in(&id_in, status.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, unified_object_id, file_object, updated_by))]
    fn update_container_owner<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        unified_object_id: String,
        file_object: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_container_owner(
                        &model_object_id,
                        &unified_object_id,
                        &file_object,
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, file_object, updated_by))]
    fn update_file_object<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        file_object: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_file_object(&unified_object_id, &file_object, updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, updated_by))]
    fn touch_object<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .touch_object(&unified_object_id, updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn expire_stale_responses<'py>(
        &self,
        py: Python<'py>,
        cutoff: chrono::DateTime<chrono::Utc>,
        batch_size: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .expire_stale_responses(cutoff, batch_size)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (all_owners, creator, team, cursor, *, use_writer=false))]
    fn batch_cursor<'py>(
        &self,
        py: Python<'py>,
        all_owners: bool,
        creator: Option<String>,
        team: Option<String>,
        cursor: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .batch_cursor(
                        all_owners,
                        creator.as_deref(),
                        team.as_deref(),
                        &cursor,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (owner, cursor, take, *, use_writer=false))]
    fn visible_batch_page<'py>(
        &self,
        py: Python<'py>,
        owner: (bool, Option<String>, Option<String>),
        cursor: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (all_owners, creator, team) = owner;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_batch_page(
                        litellm_repositories::VisibleBatchPageParams {
                            all_owners,
                            creator: creator.as_deref(),
                            team: team.as_deref(),
                            cursor: cursor.as_deref(),
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (object_id, *, use_writer=false))]
    fn first_by_either_object_id<'py>(
        &self,
        py: Python<'py>,
        object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_by_either_object_id(&object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn refresh_stored_object<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .refresh_stored_object(&unified_object_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn store_object<'py>(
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
                    .store_object(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn track_background_response<'py>(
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
                    .track_background_response(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (criteria, window, cursor, take, *, use_writer=false))]
    fn legacy_polling_batches<'py>(
        &self,
        py: Python<'py>,
        criteria: (Vec<String>, Option<String>),
        window: (
            chrono::DateTime<chrono::Utc>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        cursor: (Option<chrono::DateTime<chrono::Utc>>, Option<String>),
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (excluded_statuses, prefix) = criteria;
        let (through, since) = window;
        let (after_time, after_id) = cursor;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_polling_batches(
                        litellm_repositories::LegacyPollingBatchesParams {
                            excluded_statuses: &excluded_statuses,
                            prefix: prefix.as_deref(),
                            through,
                            since,
                            after_time,
                            after_id: after_id.as_deref(),
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn legacy_expire_unfinished_batch<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        updated_at: chrono::DateTime<chrono::Utc>,
        terminal: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_expire_unfinished_batch(&record_id, updated_at, &terminal)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn legacy_finalize_unbilled_batch<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        updated_at: chrono::DateTime<chrono::Utc>,
        status: String,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_finalize_unbilled_batch(&record_id, updated_at, &status, &file_object)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn legacy_retire_batch<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_retire_batch(&record_id, updated_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (criteria, window, cursor, take, *, use_writer=false))]
    fn polling_batches<'py>(
        &self,
        py: Python<'py>,
        criteria: (Vec<String>, Option<String>),
        window: (
            chrono::DateTime<chrono::Utc>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        cursor: (Option<chrono::DateTime<chrono::Utc>>, Option<String>),
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (excluded_statuses, prefix) = criteria;
        let (through, since) = window;
        let (after_time, after_id) = cursor;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .polling_batches(
                        litellm_repositories::PollingBatchesParams {
                            excluded_statuses: &excluded_statuses,
                            prefix: prefix.as_deref(),
                            through,
                            since,
                            after_time,
                            after_id: after_id.as_deref(),
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn expire_unfinished_batch<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        terminal: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .expire_unfinished_batch(&record_id, &terminal)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn finalize_unbilled_batch<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        status: String,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .finalize_unbilled_batch(&record_id, &status, &file_object)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn retire_batch<'py>(&self, py: Python<'py>, record_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .retire_batch(&record_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (batch_id, guard, changes))]
    fn advance_batch_if_unchanged<'py>(
        &self,
        py: Python<'py>,
        batch_id: String,
        guard: (Option<String>, Option<chrono::DateTime<chrono::Utc>>),
        changes: (String, String, Option<String>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (expected_status, before) = guard;
        let (file_object, status, updated_by) = changes;
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_batch_if_unchanged(
                        litellm_repositories::AdvanceBatchIfUnchangedParams {
                            batch_id: &batch_id,
                            expected_status: expected_status.as_deref(),
                            before,
                            file_object: &file_object,
                            status: &status,
                            updated_by: updated_by.as_deref(),
                        },
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_container<'py>(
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
                    .insert_container(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn repoint_object_owner<'py>(
        &self,
        py: Python<'py>,
        previous_owner: String,
        new_owner: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .repoint_object_owner(&previous_owner, &new_owner)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (all_owners, creator, team, cursor, *, use_writer=false))]
    fn object_cursor<'py>(
        &self,
        py: Python<'py>,
        all_owners: bool,
        creator: Option<String>,
        team: Option<String>,
        cursor: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .object_cursor(
                        all_owners,
                        creator.as_deref(),
                        team.as_deref(),
                        &cursor,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (owner, provider_marker, cursor, take, *, use_writer=false))]
    fn passthrough_page<'py>(
        &self,
        py: Python<'py>,
        owner: (bool, Option<String>, Option<String>),
        provider_marker: String,
        cursor: (Option<chrono::DateTime<chrono::Utc>>, Option<String>, bool),
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (all_owners, creator, team) = owner;
        let (cursor_time, cursor_id, ascending) = cursor;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .passthrough_page(
                        litellm_repositories::PassthroughPageParams {
                            all_owners,
                            creator: creator.as_deref(),
                            team: team.as_deref(),
                            provider_marker: &provider_marker,
                            cursor_time,
                            cursor_id: cursor_id.as_deref(),
                            ascending,
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (batch_id, status, file_object, updated_at))]
    fn retire_completed_batch<'py>(
        &self,
        py: Python<'py>,
        batch_id: String,
        status: Option<String>,
        file_object: String,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .retire_completed_batch(&batch_id, status.as_deref(), &file_object, updated_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (batch_id, status, file_object, updated_at))]
    fn save_batch_response<'py>(
        &self,
        py: Python<'py>,
        batch_id: String,
        status: Option<String>,
        file_object: String,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_batch_response(&batch_id, status.as_deref(), &file_object, updated_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
