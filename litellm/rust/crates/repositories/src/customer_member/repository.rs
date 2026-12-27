use super::queries;
use crate::Database;

pub struct CustomerMemberRepository {
    database: Database,
}

impl CustomerMemberRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_parent_team_ids_has_some(
        &self,
        parent_team_ids_has_some: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_parent_team_ids_has_some(db, parent_team_ids_has_some)
                            .await
                    })
            })
            .await
    }
}
