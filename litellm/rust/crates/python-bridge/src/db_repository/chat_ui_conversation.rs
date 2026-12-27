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

    fn chat_for_update<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        chat_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .chat_for_update(&owner, &chat_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn chat_for_share<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        chat_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .chat_for_share(&owner, &chat_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_owned_chat<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        chat_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_owned_chat(&owner, &chat_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (identity, metadata, state, activity))]
    fn save_chat<'py>(
        &self,
        py: Python<'py>,
        identity: (String, String),
        metadata: (String, Option<String>, Option<String>),
        state: (bool, bool, i32),
        activity: (Option<String>, Option<String>, Option<String>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (owner, chat_id) = identity;
        let (title, default_model, agent_id) = metadata;
        let (pinned, archived, revision) = state;
        let (context_id, task_id, active) = activity;
        let active = active
            .map(|s| super::json_document("active", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_chat(litellm_repositories::SaveChatParams {
                        owner: &owner,
                        chat_id: &chat_id,
                        title: &title,
                        default_model: default_model.as_deref(),
                        agent_id: agent_id.as_deref(),
                        pinned,
                        archived,
                        revision,
                        context_id: context_id.as_deref(),
                        task_id: task_id.as_deref(),
                        active: active.as_deref(),
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
