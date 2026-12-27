use super::queries;
use crate::Database;

pub struct ChatUiConversationRepository {
    database: Database,
}

impl ChatUiConversationRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn chat_page(
        &self,
        owner: &str,
        cursor: &str,
        page_size: i64,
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
                    async |db| queries::chat_page(db, owner, cursor, page_size).await,
                )
            })
            .await
    }

    pub async fn delete_chats_for_principals(
        &self,
        owners: &[String],
        key_hashes: &[String],
        user_ids: &[String],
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
                    async |db| {
                        queries::delete_chats_for_principals(db, owners, key_hashes, user_ids).await
                    },
                )
            })
            .await
    }
}
