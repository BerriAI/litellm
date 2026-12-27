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
    pub async fn create_skill(
        &self,
        values: &serde_json::value::RawValue,
        file_content: Option<&[u8]>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_SkillsTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_skill(db, values, file_content).await,
                )
            })
            .await
    }

    pub async fn skills_by_creators(
        &self,
        owners: Option<&[String]>,
        skip: Option<i64>,
        take: Option<i64>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SkillsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::skills_by_creators(db, owners, skip, take).await
                    })
            })
            .await
    }
}
