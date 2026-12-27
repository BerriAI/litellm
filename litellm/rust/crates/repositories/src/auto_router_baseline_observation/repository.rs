use super::queries;
use crate::Database;

pub struct AutoRouterBaselineObservationRepository {
    database: Database,
}

impl AutoRouterBaselineObservationRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn observation_page(
        &self,
        scope: &str,
        after_revision: i64,
        cursor: Option<f64>,
        page_size: i32,
        withdraw_from: Option<f64>,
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
                        queries::observation_page(
                            db,
                            scope,
                            after_revision,
                            cursor,
                            page_size,
                            withdraw_from,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn create_comparison(
        &self,
        scope: &str,
        api_key: &str,
        session_id: &str,
        router_name: &str,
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
                        queries::create_comparison(db, scope, api_key, session_id, router_name)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn lock_comparison(
        &self,
        scope: &str,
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
                    async |db| queries::lock_comparison(db, scope).await,
                )
            })
            .await
    }

    pub async fn append_observation(
        &self,
        request_id: &str,
        scope: &str,
        started_at: f64,
        revision: i64,
        data: &str,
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
                        queries::append_observation(
                            db, request_id, scope, started_at, revision, data,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn flag_conflict(
        &self,
        request_id: &str,
        scope: &str,
        data: &serde_json::value::RawValue,
        revision: i64,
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
                    async |db| queries::flag_conflict(db, request_id, scope, data, revision).await,
                )
            })
            .await
    }

    pub async fn read_conflict(
        &self,
        request_id: &str,
        scope: &str,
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
                    async |db| queries::read_conflict(db, request_id, scope).await,
                )
            })
            .await
    }

    pub async fn advance_revision(
        &self,
        scope: &str,
        revision: i64,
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
                    async |db| queries::advance_revision(db, scope, revision).await,
                )
            })
            .await
    }

    pub async fn unpublished(&self, scope: &str) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::unpublished(db, scope).await,
                )
            })
            .await
    }

    pub async fn changed_since(
        &self,
        scope: &str,
        revision: i64,
        started_at: Option<f64>,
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
                    async |db| queries::changed_since(db, scope, revision, started_at).await,
                )
            })
            .await
    }

    pub async fn publish_revision(
        &self,
        scope: &str,
        history: &str,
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
                    async |db| queries::publish_revision(db, scope, history).await,
                )
            })
            .await
    }

    pub async fn retire_scopes(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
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
                    async |db| queries::retire_scopes(db, cutoff, batch_size).await,
                )
            })
            .await
    }

    pub async fn remove_observations(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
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
                    async |db| queries::remove_observations(db, cutoff, batch_size).await,
                )
            })
            .await
    }

    pub async fn claim_dirty(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::claim_dirty(db).await,
                )
            })
            .await
    }

    pub async fn publish_logs(
        &self,
        changes: &serde_json::value::RawValue,
        unstored: &serde_json::value::RawValue,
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
                    async |db| queries::publish_logs(db, changes, unstored).await,
                )
            })
            .await
    }

    pub async fn publish_sessions(
        &self,
        changes: &serde_json::value::RawValue,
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
                    async |db| queries::publish_sessions(db, changes).await,
                )
            })
            .await
    }

    pub async fn publish_user_sessions(
        &self,
        changes: &serde_json::value::RawValue,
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
                    async |db| queries::publish_user_sessions(db, changes).await,
                )
            })
            .await
    }

    pub async fn publish_days(
        &self,
        changes: &serde_json::value::RawValue,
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
                    async |db| queries::publish_days(db, changes).await,
                )
            })
            .await
    }

    pub async fn publish_observations(
        &self,
        changes: &serde_json::value::RawValue,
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
                    async |db| queries::publish_observations(db, changes).await,
                )
            })
            .await
    }
}
