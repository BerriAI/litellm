use super::queries;
use crate::Database;

pub struct ShadowEvalJobRepository {
    database: Database,
}

impl ShadowEvalJobRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_stopped_at_null_and_ends_at_gt(
        &self,
        ends_at_gt: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_stopped_at_null_and_ends_at_gt(db, ends_at_gt).await
                    })
            })
            .await
    }

    pub async fn records_by_group_id(
        &self,
        group_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_group_id(db, group_id).await
                    })
            })
            .await
    }
    pub async fn release_expired_claims(
        &self,
        target_ids: &[String],
        target_type: &str,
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
                    async |db| queries::release_expired_claims(db, target_ids, target_type).await,
                )
            })
            .await
    }

    pub async fn active_claims(
        &self,
        direction: &str,
        keys: &[String],
        teams: &[String],
        users: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::active_claims(db, direction, keys, teams, users).await
                    })
            })
            .await
    }

    pub async fn claim_legs(
        &self,
        legs: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::claim_legs(db, legs).await,
                )
            })
            .await
    }

    pub async fn seed_funnel(&self, job_ids: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_ShadowEvalJob"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::seed_funnel(db, job_ids).await,
                )
            })
            .await
    }

    pub async fn funnel_totals(
        &self,
        job_ids: &[String],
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
                    async |db| queries::funnel_totals(db, job_ids).await,
                )
            })
            .await
    }

    pub async fn jobs_by_target(
        &self,
        take: i32,
        target_type: &str,
        target_id: &str,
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
                    async |db| queries::jobs_by_target(db, take, target_type, target_id).await,
                )
            })
            .await
    }

    pub async fn latest_jobs(
        &self,
        take: i32,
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
                    async |db| queries::latest_jobs(db, take).await,
                )
            })
            .await
    }

    pub async fn stop_job(
        &self,
        job_id: &str,
        operator: &str,
        stopped_at: chrono::DateTime<chrono::Utc>,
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
                    async |db| queries::stop_job(db, job_id, operator, stopped_at).await,
                )
            })
            .await
    }
}
