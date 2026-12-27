use super::queries;
use crate::Database;

pub struct BackgroundResponseCreatorRepository {
    database: Database,
}

impl BackgroundResponseCreatorRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn response_creator(
        &self,
        response_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::response_creator(db, response_id).await
                    })
            })
            .await
    }

    pub async fn forget_creator(&self, response_id: &str) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::forget_creator(db, response_id).await,
                )
            })
            .await
    }

    pub async fn prune_creators(
        &self,
        created_before: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::prune_creators(db, created_before).await,
                )
            })
            .await
    }

    pub async fn register_creator(
        &self,
        response_id: &str,
        upstream_url: &str,
        create_context: &serde_json::value::RawValue,
        poll_lease_expires_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::register_creator(
                            db,
                            response_id,
                            upstream_url,
                            create_context,
                            poll_lease_expires_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn renew_lease(
        &self,
        response_id: &str,
        until: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::renew_lease(db, response_id, until).await,
                )
            })
            .await
    }

    pub async fn take_lease(
        &self,
        response_id: &str,
        now: chrono::DateTime<chrono::Utc>,
        until: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::take_lease(db, response_id, now, until).await,
                )
            })
            .await
    }

    pub async fn unleased_creators(
        &self,
        created_after: chrono::DateTime<chrono::Utc>,
        now: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BackgroundResponseCreator"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::unleased_creators(db, created_after, now).await
                    })
            })
            .await
    }
}
