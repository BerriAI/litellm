use super::queries;
use crate::Database;

pub struct ShadowEvalAttemptRepository {
    database: Database,
}

impl ShadowEvalAttemptRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn first_record_by_job_id_in_and_outcome_by_created_at_desc(
        &self,
        job_id_in: &[String],
        outcome: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_ShadowEvalAttempt"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_job_id_in_and_outcome_by_created_at_desc(
                            db, job_id_in, outcome,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn attempts_by_job(
        &self,
        jobs: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_ShadowEvalAttempt"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::attempts_by_job(db, jobs).await
                    })
            })
            .await
    }

    pub async fn record_attempt(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ShadowEvalAttempt"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::record_attempt(db, values).await,
                )
            })
            .await
    }
}
