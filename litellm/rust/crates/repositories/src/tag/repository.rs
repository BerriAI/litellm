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
}
