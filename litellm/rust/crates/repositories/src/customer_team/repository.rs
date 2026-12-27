use super::queries;
use crate::Database;

pub struct CustomerTeamRepository {
    database: Database,
}

impl CustomerTeamRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn record_by_customer_team_id(
        &self,
        customer_team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerTeamTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_customer_team_id(db, customer_team_id).await
                    })
            })
            .await
    }

    pub async fn count_records_by_parent_org_id(
        &self,
        parent_org_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerTeamTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_parent_org_id(db, parent_org_id).await
                    })
            })
            .await
    }
}
