use super::queries;
use crate::Database;

pub struct ArtifactRepository {
    database: Database,
}

impl ArtifactRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn count_records_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ArtifactTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_user_id(db, user_id).await
                    })
            })
            .await
    }
}
