use super::queries;
use crate::Database;

pub struct ShadowEvalJobRepository {
    database: Database,
}

impl ShadowEvalJobRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_stopped_at_null_and_ends_at_gt(
        &self,
        ends_at_gt: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_stopped_at_null_and_ends_at_gt(db, ends_at_gt).await
                    })
            })
            .await
    }

    pub async fn records_by_group_id(
        &self,
        group_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_group_id(db, group_id).await
                    })
            })
            .await
    }
}
