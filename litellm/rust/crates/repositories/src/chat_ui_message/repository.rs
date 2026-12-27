use super::queries;
use crate::Database;

pub struct ChatUiMessageRepository {
    database: Database,
}

impl ChatUiMessageRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn append_messages(
        &self,
        chat_id: &str,
        start: i32,
        messages: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::append_messages(db, chat_id, start, messages).await,
                )
            })
            .await
    }

    pub async fn load_messages(
        &self,
        chat_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::load_messages(db, chat_id).await,
                )
            })
            .await
    }
}
