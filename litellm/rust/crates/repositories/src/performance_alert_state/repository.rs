use super::queries;
use crate::Database;

pub struct PerformanceAlertStateRepository {
    database: Database,
}

impl PerformanceAlertStateRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn count_new_alerts(&self, cap: i32, added: i32) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::count_new_alerts(db, cap, added).await,
                )
            })
            .await
    }

    pub async fn start_monitoring(&self) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::start_monitoring(db).await,
                )
            })
            .await
    }

    pub async fn initialize_alert_usage(
        &self,
        cap: i64,
        categories: &[String],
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
                    async |db| queries::initialize_alert_usage(db, cap, categories).await,
                )
            })
            .await
    }

    pub async fn advance_sweep(
        &self,
        input: AdvanceSweepParams<'_>,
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
                    async |db| queries::advance_sweep(db, input).await,
                )
            })
            .await
    }

    pub async fn index_ready(
        &self,
        index_name: &str,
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
                    async |db| queries::index_ready(db, index_name).await,
                )
            })
            .await
    }

    pub async fn set_monitoring(&self, enabled: bool) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::set_monitoring(db, enabled).await,
                )
            })
            .await
    }

    pub async fn claim_sweep(
        &self,
        owner: &str,
        duration: &str,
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
                    async |db| queries::claim_sweep(db, owner, duration).await,
                )
            })
            .await
    }

    pub async fn monitor(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::monitor(db).await,
                )
            })
            .await
    }

    pub async fn monitor_lock(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::monitor_lock(db).await,
                )
            })
            .await
    }

    pub async fn gateway_page(
        &self,
        day: &str,
        start: &str,
        limit: i32,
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
                    async |db| queries::gateway_page(db, day, start, limit).await,
                )
            })
            .await
    }

    pub async fn key_page(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::key_page(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn key_next(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::key_next(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn model_page(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::model_page(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn model_next(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::model_next(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn team_page(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::team_page(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn team_next(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::team_next(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn user_page(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::user_page(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn user_next(
        &self,
        day: &str,
        start: &str,
        limit: i32,
        cursor: &str,
        through: Option<&str>,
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
                    async |db| queries::user_next(db, day, start, limit, cursor, through).await,
                )
            })
            .await
    }

    pub async fn limit_scan_resources(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::limit_scan_resources(db).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct AdvanceSweepParams<'a> {
    pub owner: &'a str,
    pub day: &'a str,
    pub scope: &'a str,
    pub cursor: &'a str,
    pub wrapped: bool,
    pub checked: i32,
    pub skipped: i32,
    pub completed: bool,
    pub first_scope: Option<&'a str>,
    pub first_cursor: &'a str,
}
