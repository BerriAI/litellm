//! The end user repository: one end user with its budget and object permission, and the bounded set of end users
//! whose row restricts something auth enforces.

use litellm_db::Call;

use super::queries::{self, EndUserRecord};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const GET_END_USER_OBJECT: Call = Call {
    call_type: "get_end_user_object",
    table: None,
    operation: None,
};

const FIND_RESTRICTED_END_USER_IDS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_EndUserTable"),
    operation: Some("find_many"),
};

/// Reads `LiteLLM_EndUserTable`.
pub struct EndUserRepository {
    database: Database,
}

impl EndUserRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The end user `end_user_id` with `litellm_budget_table` and `object_permission`, or `None`.
    pub async fn find_with_budget_and_object_permission(
        &self,
        end_user_id: &str,
    ) -> Result<Option<EndUserRecord>, litellm_db::Error> {
        self.database
            .run(GET_END_USER_OBJECT, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_end_user_record(db, end_user_id).await
                    })
            })
            .await
    }

    /// Ids of end users that restrict something, at most `limit` of them.
    pub async fn find_restricted_ids(&self, limit: i64) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(FIND_RESTRICTED_END_USER_IDS, || {
                self.database
                    .query(Side::Read, DefaultSchema::SearchPath, async |db| {
                        queries::find_restricted_end_user_ids(db, limit).await
                    })
            })
            .await
    }

    pub async fn record_by_user_id(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_user_id(db, user_id).await
                    })
            })
            .await
    }

    pub async fn records_by_user_id_in(
        &self,
        user_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_user_id_in(db, user_id_in).await
                    })
            })
            .await
    }

    pub async fn first_record_by_user_id_with_budget_and_object_permission(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_user_id_with_budget_and_object_permission(
                            db, user_id,
                        )
                        .await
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
            table: Some("LiteLLM_EndUserTable"),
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

    pub async fn first_record_by_user_id_with_budget(
        &self,
        user_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_user_id_with_budget(db, user_id).await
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
            table: Some("LiteLLM_EndUserTable"),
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

    pub async fn upsert_user_id_and_blocked(
        &self,
        user_id: &str,
        blocked: bool,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_user_id_and_blocked(db, user_id, blocked).await,
                )
            })
            .await
    }

    pub async fn delete_rows_by_user_id_in(
        &self,
        user_id_in: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_user_id_in(db, user_id_in).await,
                )
            })
            .await
    }
    pub async fn charge_user(&self, user_id: &str, cost: f64) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::charge_user(db, user_id, cost).await,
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
            table: Some("LiteLLM_EndUserTable"),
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

    pub async fn end_user_reset_page(
        &self,
        cursor: &str,
        budget_ids: &[String],
        include_unlinked: bool,
        only_spent: bool,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::end_user_reset_page(
                            db,
                            cursor,
                            budget_ids,
                            include_unlinked,
                            only_spent,
                            take,
                        )
                        .await
                    })
            })
            .await
    }
    pub async fn budget_metrics_page(
        &self,
        include_default: bool,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::budget_metrics_page(db, include_default, skip, take).await
                    })
            })
            .await
    }

    pub async fn budget_metrics_count(
        &self,
        include_default: bool,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::budget_metrics_count(db, include_default).await
                    })
            })
            .await
    }
    pub async fn upsert_end_user(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_end_user(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn end_user_page(
        &self,
        search: Option<&str>,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::end_user_page(db, search, take, skip).await
                    })
            })
            .await
    }

    pub async fn create_end_user(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_end_user(db, values).await,
                )
            })
            .await
    }

    pub async fn change_end_user(
        &self,
        user_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_end_user(db, user_id, changes).await,
                )
            })
            .await
    }

    pub async fn unblock_users(&self, user_ids: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_EndUserTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::unblock_users(db, user_ids).await,
                )
            })
            .await
    }
}
