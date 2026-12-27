use super::queries;
use crate::Database;

pub struct SpendLogDeliveryRepository {
    database: Database,
}

impl SpendLogDeliveryRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn has_delivery(
        &self,
        delivery_id: &str,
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
                    async |db| queries::has_delivery(db, delivery_id).await,
                )
            })
            .await
    }
    pub async fn reclaim_deliveries(
        &self,
        snapshot: &serde_json::value::RawValue,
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
                    async |db| queries::reclaim_deliveries(db, snapshot).await,
                )
            })
            .await
    }

    pub async fn defer_deliveries(
        &self,
        snapshot: &serde_json::value::RawValue,
        error_label: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::defer_deliveries(db, snapshot, error_label).await,
                )
            })
            .await
    }

    pub async fn record_failure(
        &self,
        snapshot: &serde_json::value::RawValue,
        error_label: &str,
        max_attempts: i32,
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
                    async |db| {
                        queries::record_failure(db, snapshot, error_label, max_attempts).await
                    },
                )
            })
            .await
    }

    pub async fn claim_retries(
        &self,
        batch_size: i32,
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
                    async |db| queries::claim_retries(db, batch_size).await,
                )
            })
            .await
    }

    pub async fn claim_fresh(
        &self,
        batch_size: i32,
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
                    async |db| queries::claim_fresh(db, batch_size).await,
                )
            })
            .await
    }

    pub async fn park_undecodable(
        &self,
        delivery_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::park_undecodable(db, delivery_ids).await,
                )
            })
            .await
    }

    pub async fn backlog(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::backlog(db).await,
                )
            })
            .await
    }

    pub async fn cleanup_applied(
        &self,
        retention_days: i32,
        batch_size: i32,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::cleanup_applied(db, retention_days, batch_size).await,
                )
            })
            .await
    }

    pub async fn storage(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::storage(db).await,
                )
            })
            .await
    }

    pub async fn mark_applied(&self, delivery_ids: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::mark_applied(db, delivery_ids).await,
                )
            })
            .await
    }

    pub async fn limit_rollup_lock_wait(
        &self,
        timeout_ms: i32,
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
                    async |db| queries::limit_rollup_lock_wait(db, timeout_ms).await,
                )
            })
            .await
    }
}
