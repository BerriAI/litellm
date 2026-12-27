use super::queries;
use crate::Database;

pub struct AgentRevisionRepository {
    database: Database,
}

impl AgentRevisionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn open_team_agent_ids(
        &self,
        agent_ids: &[String],
        team_ids: &[String],
        user_id: Option<&str>,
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
                    async |db| queries::open_team_agent_ids(db, agent_ids, team_ids, user_id).await,
                )
            })
            .await
    }
}
