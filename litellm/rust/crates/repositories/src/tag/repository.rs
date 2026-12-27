//! The tag repository: which tags have a row, and those rows with their budgets.

use litellm_db::Call;

use super::queries::{self, Tag};
use crate::database::DefaultSchema;

use crate::{Database, Side};

const TAG_NAMES: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_TagTable"),
    operation: Some("find_many"),
};

const FIND_TAGS: Call = Call {
    call_type: "get_tag_objects_batch",
    table: Some("LiteLLM_TagTable"),
    operation: Some("find_many"),
};

/// Reads `LiteLLM_TagTable` joined to the budget each tag names.
pub struct TagRepository {
    database: Database,
}

impl TagRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Up to `limit` tag names.
    pub async fn find_names(&self, limit: i64) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(TAG_NAMES, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_tag_names(db, limit).await
                    })
            })
            .await
    }

    /// The rows of whichever of `names` exist, in no particular order.
    pub async fn find_many_with_budgets(
        &self,
        names: &[String],
    ) -> Result<Vec<Tag>, litellm_db::Error> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        self.database
            .run(FIND_TAGS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_tags(db, names).await
                    })
            })
            .await
    }

    pub async fn records_by_tag_name_in_with_budget(
        &self,
        tag_name_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TagTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_tag_name_in_with_budget(db, tag_name_in).await
                    })
            })
            .await
    }

    pub async fn records_by_tag_name_in(
        &self,
        tag_name_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TagTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_tag_name_in(db, tag_name_in).await
                    })
            })
            .await
    }

    pub async fn delete_by_tag_name(
        &self,
        tag_name: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_TagTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_tag_name(db, tag_name).await,
                )
            })
            .await
    }
    pub async fn record_by_tag_name(
        &self,
        tag_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_TagTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_tag_name(db, tag_name).await
                    })
            })
            .await
    }
    pub async fn creation_times(
        &self,
        tag_names: &[String],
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
                    async |db| queries::creation_times(db, tag_names).await,
                )
            })
            .await
    }

    pub async fn increment_spend(
        &self,
        tag_name: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TagTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, tag_name, cost).await,
                )
            })
            .await
    }
    pub async fn tags_with_budgets(
        &self,
        names: Option<&[String]>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TagTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::tags_with_budgets(db, names).await
                    })
            })
            .await
    }

    pub async fn insert_tag(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_TagTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_tag(db, values).await,
                )
            })
            .await
    }

    pub async fn change_tag(
        &self,
        tag_name: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TagTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_tag(db, tag_name, changes).await,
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
            table: Some("LiteLLM_TagTable"),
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
            table: Some("LiteLLM_TagTable"),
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
}
