use super::queries;
use crate::Database;

pub struct AutoRouterSessionRepository {
    database: Database,
}

impl AutoRouterSessionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_api_key_and_session_id_by_last_turn_at_desc(
        &self,
        api_key: &str,
        session_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_AutoRouterSession"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                            db, api_key, session_id,
                        )
                        .await
                    })
            })
            .await
    }
}
