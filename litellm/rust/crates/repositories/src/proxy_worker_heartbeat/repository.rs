use super::queries;
use crate::Database;

pub struct ProxyWorkerHeartbeatRepository {
    database: Database,
}

impl ProxyWorkerHeartbeatRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn beat(
        &self,
        worker_id: &str,
        hostname: &str,
        newest_migration: Option<&str>,
        liveness_seconds: i32,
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
                    async |db| {
                        queries::beat(db, worker_id, hostname, newest_migration, liveness_seconds)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn prune_heartbeats(&self, retention_seconds: f64) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::prune_heartbeats(db, retention_seconds).await,
                )
            })
            .await
    }

    pub async fn deregister_worker(&self, worker_id: &str) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::deregister_worker(db, worker_id).await,
                )
            })
            .await
    }

    pub async fn live_worker_count(
        &self,
        liveness_seconds: f64,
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
                    async |db| queries::live_worker_count(db, liveness_seconds).await,
                )
            })
            .await
    }
}
