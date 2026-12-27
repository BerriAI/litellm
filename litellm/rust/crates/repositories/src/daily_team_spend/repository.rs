use super::queries;
use crate::Database;

pub struct DailyTeamSpendRepository {
    database: Database,
}

impl DailyTeamSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_api_key_and_date(
        &self,
        api_key: &str,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_api_key_and_date(db, api_key, start, end).await
                    })
            })
            .await
    }
}
