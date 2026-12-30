//! The access group repository: one `LiteLLM_AccessGroupTable` row, the access object that grants models, MCP
//! servers, agents, skills and vector stores to the teams and keys it names.

use litellm_db::Call;

use super::queries::{self, AccessGroup};
use crate::database::DefaultSchema;

use crate::{Database, Side};

const FIND_ACCESS_GROUP: Call = Call {
    call_type: "get_access_object",
    table: Some("LiteLLM_AccessGroupTable"),
    operation: Some("find_unique"),
};

/// Reads `LiteLLM_AccessGroupTable`.
pub struct AccessGroupRepository {
    database: Database,
}

impl AccessGroupRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The access group with id `access_group_id` read from `side`, or `None` when there is none.
    pub async fn find_by_access_group_id(
        &self,
        access_group_id: &str,
        side: Side,
    ) -> Result<Option<AccessGroup>, litellm_db::Error> {
        self.database
            .run(FIND_ACCESS_GROUP, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_access_group(db, access_group_id).await
                    })
            })
            .await
    }
}
