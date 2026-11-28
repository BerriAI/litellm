//! rmcp `SessionStore` over the Redis session record (design §8.10.5, adr_008): the original
//! `initialize` request lives in the record's `init` field.

use std::sync::Arc;

use litellm_domain::mcp::session::SessionId;
use litellm_ports::mcp::{McpSessionStore, McpStoreError};
use rmcp::transport::streamable_http_server::session::store::{
    SessionState, SessionStore, SessionStoreError,
};

#[derive(Debug, thiserror::Error)]
pub enum SessionStoreFault {
    #[error("not a valid session id")]
    InvalidSessionId,
    #[error(transparent)]
    Store(#[from] McpStoreError),
}

pub struct GatewaySessionStore<S> {
    sessions: Arc<S>,
}

impl<S> GatewaySessionStore<S> {
    pub fn new(sessions: Arc<S>) -> GatewaySessionStore<S> {
        GatewaySessionStore { sessions }
    }
}

fn session_id(raw: &str) -> Result<SessionId, SessionStoreFault> {
    SessionId::new(raw).ok_or(SessionStoreFault::InvalidSessionId)
}

#[async_trait::async_trait]
impl<S: McpSessionStore + 'static> SessionStore for GatewaySessionStore<S> {
    async fn load(&self, session_id_raw: &str) -> Result<Option<SessionState>, SessionStoreError> {
        let Some(sid) = SessionId::new(session_id_raw) else {
            return Ok(None);
        };
        let Some(init) = self
            .sessions
            .load_init(&sid)
            .await
            .map_err(SessionStoreFault::from)?
        else {
            return Ok(None);
        };
        serde_json::from_slice(&init)
            .map(Some)
            .map_err(|_| SessionStoreFault::Store(McpStoreError::Corrupt).into())
    }

    async fn store(
        &self,
        session_id_raw: &str,
        state: &SessionState,
    ) -> Result<(), SessionStoreError> {
        let sid = session_id(session_id_raw)?;
        let init = serde_json::to_vec(state)
            .map_err(|_| SessionStoreFault::Store(McpStoreError::Corrupt))?;
        Ok(self
            .sessions
            .replace_init(&sid, &init)
            .await
            .map_err(SessionStoreFault::from)?)
    }

    async fn delete(&self, session_id_raw: &str) -> Result<(), SessionStoreError> {
        let sid = session_id(session_id_raw)?;
        Ok(self
            .sessions
            .terminate(&sid)
            .await
            .map_err(SessionStoreFault::from)?)
    }
}
