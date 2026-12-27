use super::queries;
use crate::Database;

pub struct ScheduledJobRunRepository {
    database: Database,
}

impl ScheduledJobRunRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn finish_run(
        &self,
        run_id: &str,
        worker_id: &str,
        status: &str,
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
                    async |db| queries::finish_run(db, run_id, worker_id, status).await,
                )
            })
            .await
    }

    pub async fn prune_run_history(
        &self,
        job_name: &str,
        history_limit: i64,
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
                    async |db| queries::prune_run_history(db, job_name, history_limit).await,
                )
            })
            .await
    }

    pub async fn acquire_job_group(
        &self,
        lock_group: &str,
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
                    async |db| queries::acquire_job_group(db, lock_group).await,
                )
            })
            .await
    }

    pub async fn reap_run_leases(
        &self,
        lock_group: &str,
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
                    async |db| queries::reap_run_leases(db, lock_group).await,
                )
            })
            .await
    }

    pub async fn job_state(
        &self,
        job_name: &str,
        lock_group: &str,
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
                    async |db| queries::job_state(db, job_name, lock_group).await,
                )
            })
            .await
    }

    pub async fn pending_runs(
        &self,
        job_name: &str,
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
                    async |db| queries::pending_runs(db, job_name).await,
                )
            })
            .await
    }

    pub async fn cancel_run(&self, run_id: &str) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::cancel_run(db, run_id).await,
                )
            })
            .await
    }

    pub async fn claim_run(
        &self,
        run_id: &str,
        worker_id: &str,
        lease_seconds: f64,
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
                    async |db| queries::claim_run(db, run_id, worker_id, lease_seconds).await,
                )
            })
            .await
    }

    pub async fn schedule_run(
        &self,
        run_id: &str,
        job_name: &str,
        lock_group: &str,
        schedule: &str,
        scheduled_for: &str,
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
                        queries::schedule_run(
                            db,
                            run_id,
                            job_name,
                            lock_group,
                            schedule,
                            scheduled_for,
                        )
                        .await
                    },
                )
            })
            .await
    }
}
