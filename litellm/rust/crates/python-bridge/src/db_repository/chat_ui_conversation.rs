use std::sync::Arc;

use litellm_repositories::ChatUiConversationRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustChatUiConversationRepository(Arc<ChatUiConversationRepository>);

#[pymethods]
impl RustChatUiConversationRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ChatUiConversationRepository::new(
            database.repository_database()?,
        ))))
    }

    fn chat_page<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        cursor: String,
        page_size: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .chat_page(&owner, &cursor, page_size)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_chats_for_principals<'py>(
        &self,
        py: Python<'py>,
        owners: Vec<String>,
        key_hashes: Vec<String>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_chats_for_principals(&owners, &key_hashes, &user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
