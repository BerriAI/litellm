use super::queries;
use crate::Database;

pub struct SkillSubmissionRepository {
    database: Database,
}

impl SkillSubmissionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn scan_result(
        &self,
        submission_id: &str,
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
                    async |db| queries::scan_result(db, submission_id).await,
                )
            })
            .await
    }
}
