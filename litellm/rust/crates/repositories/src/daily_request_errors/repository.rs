use super::queries;
use crate::Database;

pub struct DailyRequestErrorsRepository {
    database: Database,
}

impl DailyRequestErrorsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn request_errors_by_date(
        &self,
        start_date: &str,
        end_date: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::request_errors_by_date(db, start_date, end_date).await,
                )
            })
            .await
    }

    pub async fn request_errors_by_entity(
        &self,
        start_date: &str,
        end_date: &str,
        entity_limit: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::request_errors_by_entity(db, start_date, end_date, entity_limit)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn request_errors_by_status(
        &self,
        start_date: &str,
        end_date: &str,
        entity_limit: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::request_errors_by_status(db, start_date, end_date, entity_limit)
                            .await
                    },
                )
            })
            .await
    }
}
