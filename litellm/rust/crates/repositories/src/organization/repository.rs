//! The organization repository: one organization by id, with its budget when asked, or the organizations sharing an
//! alias, read when the auth cache misses.

use litellm_db::Call;

use super::queries::{self, Organization};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_ORGANIZATION: Call = Call {
    call_type: "get_org_object",
    table: None,
    operation: None,
};

const FIND_ORGANIZATIONS_BY_ALIAS: Call = Call {
    call_type: "get_org_object_by_alias",
    table: None,
    operation: None,
};

/// Reads `LiteLLM_OrganizationTable`, joined to its `LiteLLM_BudgetTable` row on request.
pub struct OrganizationRepository {
    database: Database,
}

impl OrganizationRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The organization `organization_id`, carrying its budget when `include_budget_table` is set, or `None` when no
    /// row has that id.
    pub async fn find_with_optional_budget(
        &self,
        organization_id: &str,
        include_budget_table: bool,
        side: Side,
    ) -> Result<Option<Organization>, litellm_db::Error> {
        self.database
            .run(FIND_ORGANIZATION, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_organization(db, organization_id, include_budget_table).await
                    })
            })
            .await
    }

    /// Up to two organizations named `alias`, without budgets, so the caller can refuse an alias
    /// two organizations share.
    pub async fn find_up_to_two_by_alias(
        &self,
        alias: &str,
        side: Side,
    ) -> Result<Vec<Organization>, litellm_db::Error> {
        self.database
            .run(FIND_ORGANIZATIONS_BY_ALIAS, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_organizations_by_alias(db, alias).await
                    })
            })
            .await
    }

    pub async fn record_by_organization_id_with_budget(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_organization_id_with_budget(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn records_with_budget_by_created_at_desc_take_skip(
        &self,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_with_budget_by_created_at_desc_take_skip(db, take, skip)
                            .await
                    })
            })
            .await
    }

    pub async fn count_records(&self, side: crate::Side) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records(db).await
                    })
            })
            .await
    }

    pub async fn record_by_organization_id(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_organization_id(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn record_by_organization_id_with_budget_and_members_and_teams(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_organization_id_with_budget_and_members_and_teams(
                            db,
                            organization_id,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id_in(
        &self,
        organization_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id_in(db, organization_id_in).await
                    })
            })
            .await
    }

    pub async fn delete_by_organization_id(
        &self,
        organization_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_organization_id(db, organization_id).await,
                )
            })
            .await
    }
    pub async fn records_by_organization_id_in_with_budget(
        &self,
        organization_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id_in_with_budget(db, organization_id_in)
                            .await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn organizations_with_members_and_teams(
        &self,
        organization_ids: Option<&[String]>,
        alias: Option<&str>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::organizations_with_members_and_teams(db, organization_ids, alias)
                            .await
                    })
            })
            .await
    }
    pub async fn lock_org_allowlists(
        &self,
        model_name: &str,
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
                    async |db| queries::lock_org_allowlists(db, model_name).await,
                )
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        organization_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, organization_id, cost).await,
                )
            })
            .await
    }
    pub async fn organization_detail(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::organization_detail(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn insert_organization(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_organization(db, values).await,
                )
            })
            .await
    }

    pub async fn change_organization(
        &self,
        organization_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_organization(db, organization_id, changes).await,
                )
            })
            .await
    }
    pub async fn rows_for_spend_reset(
        &self,
        budget_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::rows_for_spend_reset(db, budget_ids).await
                    })
            })
            .await
    }

    pub async fn reset_linked_spend(
        &self,
        budgets: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_linked_spend(db, budgets).await,
                )
            })
            .await
    }

    pub async fn lock_reset_rows(&self, budget_ids: &[String]) -> Result<(), litellm_db::Error> {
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
                    async |db| queries::lock_reset_rows(db, budget_ids).await,
                )
            })
            .await
    }
    pub async fn count_by_id(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_by_id(db, organization_id).await
                    })
            })
            .await
    }
    pub async fn first_record_by_organization_alias(
        &self,
        organization_alias: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_organization_alias(db, organization_alias).await
                    })
            })
            .await
    }

    pub async fn create_organization(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_organization(db, values).await,
                )
            })
            .await
    }

    pub async fn update_organization(
        &self,
        organization_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_organization(db, organization_id, changes).await,
                )
            })
            .await
    }
    pub async fn delete_organization(
        &self,
        organization_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_OrganizationTable"),
            operation: Some("delete"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_organization(db, organization_id).await,
                )
            })
            .await
    }
}
