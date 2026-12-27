use std::sync::Arc;

use litellm_repositories::ManagedFileRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustManagedFileRepository(Arc<ManagedFileRepository>);

#[pymethods]
impl RustManagedFileRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ManagedFileRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (unified_file_id, *, use_writer=false))]
    fn first_record_by_unified_file_id<'py>(
        &self,
        py: Python<'py>,
        unified_file_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_file_id(&unified_file_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn first_record_by_flat_model_file_ids_has<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_flat_model_file_ids_has(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn records_by_flat_model_file_ids_has<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_flat_model_file_ids_has(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn records_by_flat_model_file_ids_has_by_created_at_asc<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_flat_model_file_ids_has_by_created_at_asc(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (unified_file_id_in, *, use_writer=false))]
    fn records_by_unified_file_id_in<'py>(
        &self,
        py: Python<'py>,
        unified_file_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_unified_file_id_in(&unified_file_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_unified_file_id<'py>(
        &self,
        py: Python<'py>,
        unified_file_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_unified_file_id(&unified_file_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_rows_by_unified_file_id_in<'py>(
        &self,
        py: Python<'py>,
        unified_file_id_in: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_unified_file_id_in(&unified_file_id_in)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (all_owners, creator, team, cursor, *, use_writer=false))]
    fn file_cursor<'py>(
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
                    .file_cursor(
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

    #[pyo3(signature = (owner, model_keys, page, *, use_writer=false))]
    fn visible_file_page<'py>(
        &self,
        py: Python<'py>,
        owner: (bool, Option<String>, Option<String>),
        model_keys: Option<Vec<String>>,
        page: (Option<String>, bool, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (all_owners, creator, team) = owner;
        let (cursor, ascending, take) = page;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_file_page(
                        litellm_repositories::VisibleFilePageParams {
                            all_owners,
                            creator: creator.as_deref(),
                            team: team.as_deref(),
                            model_keys: model_keys.as_deref(),
                            cursor: cursor.as_deref(),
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

    #[pyo3(signature = (spellings, *, use_writer=false))]
    fn by_any_file_id<'py>(
        &self,
        py: Python<'py>,
        spellings: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .by_any_file_id(&spellings, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (all_owners, creator, team, provider_ids, *, use_writer=false))]
    fn owned_provider_files<'py>(
        &self,
        py: Python<'py>,
        all_owners: bool,
        creator: Option<String>,
        team: Option<String>,
        provider_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owned_provider_files(
                        all_owners,
                        creator.as_deref(),
                        team.as_deref(),
                        &provider_ids,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (spellings, *, use_writer=false))]
    fn provider_files<'py>(
        &self,
        py: Python<'py>,
        spellings: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .provider_files(&spellings, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn store_file<'py>(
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
                    .store_file(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
    #[pyo3(signature = (file_id, expected, replacement))]
    fn replace_contents_if_unchanged<'py>(
        &self,
        py: Python<'py>,
        file_id: String,
        expected: Option<String>,
        replacement: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let expected = expected
            .map(|s| super::json_document("expected", s))
            .transpose()?;
        let replacement = super::json_document("replacement", replacement)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_contents_if_unchanged(&file_id, expected.as_deref(), &replacement)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn repoint_file_owner<'py>(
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
                    .repoint_file_owner(&previous_owner, &new_owner)
                    .await
                    .map_err(map_error)?;
                Ok(row)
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
}
