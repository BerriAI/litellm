//! The config repository: the `LiteLLM_Config` rows for the settings sections a caller asks for.

use litellm_db::Call;

use super::queries::{self, ConfigParam};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_CONFIG_PARAMS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_Config"),
    operation: Some("find_many"),
};

/// Reads `LiteLLM_Config`.
pub struct ConfigRepository {
    database: Database,
}

impl ConfigRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The rows for whichever of `param_names` are stored, in no particular order, read from the replica when one
    /// is configured as Python's `prefetch_config_params` does.
    pub async fn find_many(
        &self,
        param_names: &[String],
    ) -> Result<Vec<ConfigParam>, litellm_db::Error> {
        if param_names.is_empty() {
            return Ok(Vec::new());
        }
        self.database
            .run(FIND_CONFIG_PARAMS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_config_params(db, param_names).await
                    })
            })
            .await
    }

    pub async fn record_by_param_name(
        &self,
        param_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_Config"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_param_name(db, param_name).await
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
            table: Some("LiteLLM_Config"),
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

    pub async fn first_record_by_param_name(
        &self,
        param_name: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_Config"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_param_name(db, param_name).await
                    })
            })
            .await
    }

    pub async fn records_by_param_name_in(
        &self,
        param_name_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_Config"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_param_name_in(db, param_name_in).await
                    })
            })
            .await
    }
}
