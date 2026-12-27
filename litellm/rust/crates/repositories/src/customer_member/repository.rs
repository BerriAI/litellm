use super::queries;
use crate::Database;

pub struct CustomerMemberRepository {
    database: Database,
}

impl CustomerMemberRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn records_by_parent_team_ids_has_some(
        &self,
        parent_team_ids_has_some: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_parent_team_ids_has_some(db, parent_team_ids_has_some)
                            .await
                    })
            })
            .await
    }
    pub async fn record_by_customer_member_id(
        &self,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_customer_member_id(db, customer_member_id).await
                    })
            })
            .await
    }

    pub async fn record_by_customer_member_id_with_budget_and_budget_override(
        &self,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_customer_member_id_with_budget_and_budget_override(
                            db,
                            customer_member_id,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn record_by_customer_member_id_with_apps(
        &self,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_customer_member_id_with_apps(db, customer_member_id)
                            .await
                    })
            })
            .await
    }

    pub async fn records_by_customer_member_id_in_with_budgets(
        &self,
        customer_member_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_customer_member_id_in_with_budgets(
                            db,
                            customer_member_id_in,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn count_records_by_parent_org_id(
        &self,
        parent_org_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_parent_org_id(db, parent_org_id).await
                    })
            })
            .await
    }

    pub async fn delete_ids(&self, ids: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_ids(db, ids).await,
                )
            })
            .await
    }

    pub async fn delete_by_customer_member_id(
        &self,
        customer_member_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_customer_member_id(db, customer_member_id).await,
                )
            })
            .await
    }

    pub async fn count_records_by_parent_team_ids_has(
        &self,
        parent_team_ids_has: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_parent_team_ids_has(db, parent_team_ids_has).await
                    })
            })
            .await
    }

    pub async fn count_records_by_budget_id(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records_by_budget_id(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn records_by_parent_team_ids_has(
        &self,
        parent_team_ids_has: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_parent_team_ids_has(db, parent_team_ids_has).await
                    })
            })
            .await
    }

    pub async fn records_by_parent_org_id(
        &self,
        parent_org_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_parent_org_id(db, parent_org_id).await
                    })
            })
            .await
    }

    pub async fn records_by_parent_org_id_in(
        &self,
        parent_org_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_parent_org_id_in(db, parent_org_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_budget_id(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_budget_id(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn members_to_delete(
        &self,
        organization_id: Option<&str>,
        teams: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::members_to_delete(db, organization_id, teams, take).await
                    })
            })
            .await
    }

    pub async fn matching_count(
        &self,
        parent_org_id: Option<&str>,
        parent_team_id: Option<&str>,
        pattern: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_count(db, parent_org_id, parent_team_id, pattern).await
                    })
            })
            .await
    }

    pub async fn matching_page(
        &self,
        parent_org_id: Option<&str>,
        parent_team_id: Option<&str>,
        pattern: &str,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::matching_page(
                            db,
                            parent_org_id,
                            parent_team_id,
                            pattern,
                            skip,
                            take,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn lock_member(&self, customer_member_id: &str) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_member(db, customer_member_id).await,
                )
            })
            .await
    }

    pub async fn sort_candidates(
        &self,
        parent_org_id: Option<&str>,
        parent_team_id: Option<&str>,
        pattern: &str,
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
                        queries::sort_candidates(db, parent_org_id, parent_team_id, pattern).await
                    },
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
            table: Some("LiteLLM_CustomerMemberTable"),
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
        customer_member_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_values(db, customer_member_id, changes).await,
                )
            })
            .await
    }
    pub async fn count_budgets_in(
        &self,
        budget_id_in: &[String],
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_budgets_in(db, budget_id_in).await
                    })
            })
            .await
    }

    pub async fn affected_by_budget(
        &self,
        budget_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::affected_by_budget(db, budget_id).await
                    })
            })
            .await
    }

    pub async fn records_by_customer_member_id_in(
        &self,
        customer_member_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_customer_member_id_in(db, customer_member_id_in).await
                    })
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        customer_member_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, customer_member_id, cost).await,
                )
            })
            .await
    }
    pub async fn reset_window_spend(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_window_spend(db, rows).await,
                )
            })
            .await
    }

    pub async fn customer_reset_page(
        &self,
        budget_ids: &[String],
        now: chrono::DateTime<chrono::Utc>,
        cursor: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::customer_reset_page(db, budget_ids, now, cursor, take).await
                    })
            })
            .await
    }

    pub async fn affected_members_page(
        &self,
        cursor: Option<&str>,
        teams: bool,
        identities: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::affected_members_page(db, cursor, teams, identities, take).await
                    })
            })
            .await
    }
    pub async fn budget_alert_details(
        &self,
        customer_member_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_CustomerMemberTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::budget_alert_details(db, customer_member_id).await
                    })
            })
            .await
    }
}
