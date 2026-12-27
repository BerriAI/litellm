use std::sync::Arc;

use litellm_repositories::ChatUiMessageRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustChatUiMessageRepository(Arc<ChatUiMessageRepository>);

#[pymethods]
impl RustChatUiMessageRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ChatUiMessageRepository::new(
            database.repository_database()?,
        ))))
    }

    fn append_messages<'py>(
        &self,
        py: Python<'py>,
        chat_id: String,
        start: i32,
        messages: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let messages = super::json_document("messages", messages)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_messages(&chat_id, start, &messages)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn load_messages<'py>(&self, py: Python<'py>, chat_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .load_messages(&chat_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
