use super::queries;
use crate::Database;

pub struct DailyTeamSpendRepository {
    database: Database,
}

impl DailyTeamSpendRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_api_key_and_date(
        &self,
        api_key: &str,
        start: &str,
        end: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_api_key_and_date(db, api_key, start, end).await
                    })
            })
            .await
    }
    pub async fn upsert_daily_team(
        &self,
        rows: &serde_json::value::RawValue,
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
                    async |db| queries::upsert_daily_team(db, rows).await,
                )
            })
            .await
    }

    pub async fn upsert_daily_team_wide(
        &self,
        rows: &serde_json::value::RawValue,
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
                    async |db| queries::upsert_daily_team_wide(db, rows).await,
                )
            })
            .await
    }
    pub async fn team_keys_in_window(
        &self,
        teams: &[String],
        first: &str,
        last: &str,
        take: i64,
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
                    async |db| queries::team_keys_in_window(db, teams, first, last, take).await,
                )
            })
            .await
    }
    pub async fn delete_deployment_day(
        &self,
        day: &str,
        api_key: &str,
        model: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_deployment_day(db, day, api_key, model).await,
                )
            })
            .await
    }

    pub async fn prune_unpriced_deployments(
        &self,
        day: &str,
        api_key: &str,
        cutoff: chrono::DateTime<chrono::Utc>,
        model_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::prune_unpriced_deployments(db, day, api_key, cutoff, model_ids)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn insert_deployment_charges(
        &self,
        day: &str,
        api_key: &str,
        model: &str,
        charges: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::insert_deployment_charges(db, day, api_key, model, charges).await
                    },
                )
            })
            .await
    }

    pub async fn upsert_deployment_charges(
        &self,
        day: &str,
        api_key: &str,
        model: &str,
        charges: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_DailyTeamSpend"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_deployment_charges(db, day, api_key, model, charges).await
                    },
                )
            })
            .await
    }
}
