use super::queries;
use crate::Database;

pub struct CronJobRepository {
    database: Database,
}

impl CronJobRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn acquire_drain_lock(
        &self,
        holder: &str,
        expiry: f64,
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
                    async |db| queries::acquire_drain_lock(db, holder, expiry).await,
                )
            })
            .await
    }

    pub async fn release_drain_lock(
        &self,
        holder: &str,
        taken_at: &str,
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
                    async |db| queries::release_drain_lock(db, holder, taken_at).await,
                )
            })
            .await
    }
}
