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
    pub async fn lock_budget_group(&self, ids: &[String]) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_budget_group(db, ids).await,
                )
            })
            .await
    }

    pub async fn lock_templates(&self, customer_org_id: &str) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_templates(db, customer_org_id).await,
                )
            })
            .await
    }

    pub async fn lock_window_limits(
        &self,
        budget_id: &str,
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
                    async |db| queries::lock_window_limits(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn unsupported_references(
        &self,
        budget_id: &str,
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
                    async |db| queries::unsupported_references(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn unlink_team_default(
        &self,
        budget_id: &str,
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
                    async |db| queries::unlink_team_default(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn delete_unused_budgets(
        &self,
        budget_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_unused_budgets(db, budget_ids).await,
                )
            })
            .await
    }

    pub async fn delete_unattached_customer_budget(
        &self,
        budget_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_unattached_customer_budget(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn insert_values(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_values(db, values).await,
                )
            })
            .await
    }

    pub async fn change_values(
        &self,
        budget_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_values(db, budget_id, changes).await,
                )
            })
            .await
    }
    pub async fn lock_rollover_memberships(
        &self,
        budget_id: &str,
    ) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_rollover_memberships(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn clear_membership_rollover(
        &self,
        budget_id: &str,
    ) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::clear_membership_rollover(db, budget_id).await,
                )
            })
            .await
    }

    pub async fn change_uncapped(
        &self,
        budget_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_uncapped(db, budget_id, changes).await,
                )
            })
            .await
    }
    pub async fn count_unused_budgets(
        &self,
        budget_ids: &[String],
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_unused_budgets(db, budget_ids).await
                    })
            })
            .await
    }
    pub async fn count_exclusive_project_budget(
        &self,
        budget_id: &str,
        project_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_exclusive_project_budget(db, budget_id, project_id).await
                    })
            })
            .await
    }

    pub async fn due_tier_windows(
        &self,
        budget_ids: &[String],
        due_before: chrono::DateTime<chrono::Utc>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::due_tier_windows(db, budget_ids, due_before).await
                    })
            })
            .await
    }
    pub async fn window_limits_page(
        &self,
        cursor: &str,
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
                    async |db| queries::window_limits_page(db, cursor, take).await,
                )
            })
            .await
    }

    pub async fn current_window_limits(
        &self,
        row_id: &str,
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
                    async |db| queries::current_window_limits(db, row_id).await,
                )
            })
            .await
    }

    pub async fn compare_window_limits(
        &self,
        row_id: &str,
        expected_json: &str,
        updated_json: &str,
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
                        queries::compare_window_limits(db, row_id, expected_json, updated_json)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn advance_member_credit_window(
        &self,
        budget_id: &str,
        carry_overage: bool,
        reset_at: &str,
        expected_reset_at: Option<&str>,
        expected_duration: &str,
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
                        queries::advance_member_credit_window(
                            db,
                            budget_id,
                            carry_overage,
                            reset_at,
                            expected_reset_at,
                            expected_duration,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn advance_reset_windows(
        &self,
        windows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::advance_reset_windows(db, windows).await,
                )
            })
            .await
    }
    pub async fn due_for_reset(
        &self,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::due_for_reset(db, reset_at, take).await
                    })
            })
            .await
    }

    pub async fn upsert_budget(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_budget(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn count_listed_budgets(
        &self,
        filters: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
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
                    async |db| queries::count_listed_budgets(db, filters).await,
                )
            })
            .await
    }

    pub async fn listed_budgets(
        &self,
        input: ListedBudgetsParams<'_>,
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
                    async |db| queries::listed_budgets(db, input).await,
                )
            })
            .await
    }
    pub async fn set_member_windows(
        &self,
        budget_ids: &[String],
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_member_windows(db, budget_ids, changes).await,
                )
            })
            .await
    }
    pub async fn create_member_budgets(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create_many",
            table: Some("LiteLLM_BudgetTable"),
            operation: Some("create_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_member_budgets(db, rows).await,
                )
            })
            .await
    }
    pub async fn lock_budget_window_settings(
        &self,
        row_id: &str,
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
                    async |db| queries::lock_budget_window_settings(db, row_id).await,
                )
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct ListedBudgetsParams<'a> {
    pub filters: &'a serde_json::value::RawValue,
    pub ordering: &'a [String],
    pub take: i64,
    pub skip: i64,
    pub decimal_digits: &'a str,
    pub ascii_digits: &'a str,
}
