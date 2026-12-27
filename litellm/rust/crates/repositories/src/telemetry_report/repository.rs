use super::queries;
use crate::Database;

pub struct TelemetryReportRepository {
    database: Database,
}

impl TelemetryReportRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn prune_reports(&self, retention_days: i32) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::prune_reports(db, retention_days).await,
                )
            })
            .await
    }

    pub async fn reports_after(
        &self,
        window_end: f64,
        report_id: &str,
        page_size: i64,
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
                    async |db| queries::reports_after(db, window_end, report_id, page_size).await,
                )
            })
            .await
    }

    pub async fn save_report(
        &self,
        report_id: &str,
        window_start: f64,
        window_end: f64,
        payload: &serde_json::value::RawValue,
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
                        queries::save_report(db, report_id, window_start, window_end, payload).await
                    },
                )
            })
            .await
    }
}
