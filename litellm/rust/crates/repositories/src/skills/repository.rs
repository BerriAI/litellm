use super::queries;
use crate::Database;

pub struct SkillsRepository {
    database: Database,
}

impl SkillsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_skill_id(
        &self,
        skill_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_SkillsTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_skill_id(db, skill_id).await
                    })
            })
            .await
    }

    pub async fn delete_by_skill_id(
        &self,
        skill_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_SkillsTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_skill_id(db, skill_id).await,
                )
            })
            .await
    }
}
