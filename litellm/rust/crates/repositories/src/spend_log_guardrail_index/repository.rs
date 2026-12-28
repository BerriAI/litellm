use super::queries;
use crate::Database;

pub struct SpendLogGuardrailIndexRepository {
    database: Database,
}

impl SpendLogGuardrailIndexRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn usage_logs(
        &self,
        guardrail_ids: Option<&[String]>,
        policy_id: Option<&str>,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        page: (i64, i64),
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogGuardrailIndex"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::usage_logs(
                            db,
                            guardrail_ids,
                            policy_id,
                            start,
                            end,
                            page.0,
                            page.1,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn usage_action_page(
        &self,
        guardrail_ids: Option<&[String]>,
        policy_id: Option<&str>,
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        action: &str,
        page: (i64, i64),
        side: crate::Side,
    ) -> Result<(Vec<(String, String)>, i64), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_SpendLogGuardrailIndex"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::usage_action_page(
                            db,
                            guardrail_ids,
                            policy_id,
                            window,
                            action,
                            page,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn usage_log_count(
        &self,
        guardrail_ids: Option<&[String]>,
        policy_id: Option<&str>,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_SpendLogGuardrailIndex"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::usage_log_count(db, guardrail_ids, policy_id, start, end).await
                    })
            })
            .await
    }
    pub async fn index_guardrails(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_SpendLogGuardrailIndex"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::index_guardrails(db, rows).await,
                )
            })
            .await
    }
}
