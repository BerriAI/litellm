use super::queries;
use crate::Database;

pub struct BackgroundInteractionSettlementRepository {
    database: Database,
}

impl BackgroundInteractionSettlementRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn claim_interaction(
        &self,
        interaction_id: &str,
        claimed_by: &str,
        now: chrono::DateTime<chrono::Utc>,
        expired_before: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::claim_interaction(
                            db,
                            interaction_id,
                            claimed_by,
                            now,
                            expired_before,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn interaction_settlement(
        &self,
        interaction_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::interaction_settlement(db, interaction_id).await
                    })
            })
            .await
    }

    pub async fn settle_interaction(
        &self,
        interaction_id: &str,
        now: chrono::DateTime<chrono::Utc>,
        outcome: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::settle_interaction(db, interaction_id, now, outcome).await,
                )
            })
            .await
    }

    pub async fn register_interaction(
        &self,
        interaction_id: &str,
        provider: &str,
        create_context: &serde_json::value::RawValue,
        created_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::register_interaction(
                            db,
                            interaction_id,
                            provider,
                            create_context,
                            created_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn renew_interaction(
        &self,
        interaction_id: &str,
        claimed_by: &str,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::renew_interaction(db, interaction_id, claimed_by, now).await
                    },
                )
            })
            .await
    }

    pub async fn unsettled_interactions(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BackgroundInteractionSettlement"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::unsettled_interactions(db).await
                    })
            })
            .await
    }
}
