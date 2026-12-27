use super::queries;
use crate::Database;

pub struct OrganizationBudgetEmailRepository {
    database: Database,
}

impl OrganizationBudgetEmailRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }
    pub async fn charged_organizations(
        &self,
        organization_ids: &[String],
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
                    async |db| queries::charged_organizations(db, organization_ids).await,
                )
            })
            .await
    }

    pub async fn clear_pending_recipient(
        &self,
        organization_id: &str,
        period: &str,
        percentage: &str,
        attempt: i32,
        digest: &str,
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
                        queries::clear_pending_recipient(
                            db,
                            organization_id,
                            period,
                            percentage,
                            attempt,
                            digest,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn record_crossings(
        &self,
        crossings: &serde_json::value::RawValue,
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
                    async |db| queries::record_crossings(db, crossings).await,
                )
            })
            .await
    }

    pub async fn renew_recipient(
        &self,
        organization_id: &str,
        period: &str,
        percentage: &str,
        attempt: i32,
        digest: &str,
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
                        queries::renew_recipient(
                            db,
                            organization_id,
                            period,
                            percentage,
                            attempt,
                            digest,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn prune_crossings(&self) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::prune_crossings(db).await,
                )
            })
            .await
    }

    pub async fn reserve_crossings(&self) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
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
                    async |db| queries::reserve_crossings(db).await,
                )
            })
            .await
    }
}
