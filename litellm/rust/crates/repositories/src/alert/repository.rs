use super::queries;
use crate::Database;

pub struct AlertRepository {
    database: Database,
}

impl AlertRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_id(
        &self,
        id_value: i64,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_Alert"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }

    pub async fn record_by_detection_key(
        &self,
        detection_key: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_Alert"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_detection_key(db, detection_key).await
                    })
            })
            .await
    }

    pub async fn set_alert_status(
        &self,
        id_value: i64,
        status: &str,
        updated_by: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_Alert"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_alert_status(db, id_value, status, updated_by).await,
                )
            })
            .await
    }
}
