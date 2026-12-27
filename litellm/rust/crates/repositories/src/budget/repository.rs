//! The budget repository: `LiteLLM_BudgetTable` rows read by id, for an end user's default budget and a team's
//! default per-member budget

use litellm_db::Call;

use super::queries::{self, Budget};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const GET_DEFAULT_END_USER_BUDGET: Call = Call {
    call_type: "get_default_end_user_budget",
    table: None,
    operation: None,
};

const FIND_TEAM_MEMBER_DEFAULT_BUDGET: Call = Call {
    call_type: "get_team_member_default_budget",
    table: None,
    operation: None,
};

/// Reads `LiteLLM_BudgetTable`.
pub struct BudgetRepository {
    database: Database,
}

impl BudgetRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The budget row `budget_id`, reported as the end user default budget lookup it serves.
    pub async fn find_end_user_default(
        &self,
        budget_id: &str,
    ) -> Result<Option<Budget>, litellm_db::Error> {
        self.find_as(GET_DEFAULT_END_USER_BUDGET, budget_id, Side::Read)
            .await
    }

    /// The budget row `budget_id`, reported as the team member default budget lookup it serves. A member add
    /// reads it from `Side::Writer`, since it links the budget it finds.
    pub async fn find_team_member_default(
        &self,
        budget_id: &str,
        side: Side,
    ) -> Result<Option<Budget>, litellm_db::Error> {
        self.find_as(FIND_TEAM_MEMBER_DEFAULT_BUDGET, budget_id, side)
            .await
    }

    async fn find_as(
        &self,
        call: Call,
        budget_id: &str,
        side: Side,
    ) -> Result<Option<Budget>, litellm_db::Error> {
        self.database
            .run(call, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_budget(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn first_record_by_budget_id(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_budget_id(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn records_by_budget_id_in(
        &self,
        budget_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_budget_id_in(db, budget_id_in).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn record_by_budget_id(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_budget_id(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn delete_by_budget_id(
        &self,
        budget_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_budget_id(db, budget_id).await,
                )
            })
            .await
    }
}
