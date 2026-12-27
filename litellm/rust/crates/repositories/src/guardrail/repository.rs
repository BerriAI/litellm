use super::queries;
use crate::Database;

pub struct GuardrailRepository {
    database: Database,
}

impl GuardrailRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_guardrail_id(
        &self,
        guardrail_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_guardrail_id(db, guardrail_id).await
                    })
            })
            .await
    }

    pub async fn record_by_guardrail_name(
        &self,
        guardrail_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_guardrail_name(db, guardrail_name).await
                    })
            })
            .await
    }

    pub async fn records_by_status_by_created_at_desc(
        &self,
        status: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_status_by_created_at_desc(db, status).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_guardrail_name_in_and_status(
        &self,
        guardrail_name_in: &[String],
        status: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_guardrail_name_in_and_status(
                            db,
                            guardrail_name_in,
                            status,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn delete_by_guardrail_id(
        &self,
        guardrail_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_guardrail_id(db, guardrail_id).await,
                )
            })
            .await
    }

    pub async fn update_rows_litellm_params_by_guardrail_id_and_updated_at(
        &self,
        guardrail_id: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
        litellm_params: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_litellm_params_by_guardrail_id_and_updated_at(
                            db,
                            guardrail_id,
                            updated_at,
                            litellm_params,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn first_record_by_guardrail_name_and_status(
        &self,
        guardrail_name: &str,
        status: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_GuardrailsTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_guardrail_name_and_status(
                            db,
                            guardrail_name,
                            status,
                        )
                        .await
                    })
            })
            .await
    }
}
