use super::queries;
use crate::Database;

pub struct DeletedTeamRepository {
    database: Database,
}

impl DeletedTeamRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_team_id_by_deleted_at_desc(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_DeletedTeamTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_team_id_by_deleted_at_desc(db, team_id).await
                    })
            })
            .await
    }
}
