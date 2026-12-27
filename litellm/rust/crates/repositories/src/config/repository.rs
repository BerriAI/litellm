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

    pub async fn upsert_setting(
        &self,
        param_name: &str,
        param_value: Option<&serde_json::value::RawValue>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_Config"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_setting(db, param_name, param_value).await,
                )
            })
            .await
    }

    pub async fn claim_reload_if_unchanged(
        &self,
        param_name: &str,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
        param_value: Option<&serde_json::value::RawValue>,
        new_last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_Config"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::claim_reload_if_unchanged(
                            db,
                            param_name,
                            last_run_at,
                            param_value,
                            new_last_run_at,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_param_value_by_param_name(
        &self,
        param_name: &str,
        param_value: Option<&serde_json::value::RawValue>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_Config"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_param_value_by_param_name(db, param_name, param_value)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn advance_reload_revision(
        &self,
        param_name: &str,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
        reload_revision: i64,
        new_reload_revision: i64,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_Config"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::advance_reload_revision(
                            db,
                            param_name,
                            last_run_at,
                            reload_revision,
                            new_reload_revision,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_last_run_at_by_param_name(
        &self,
        param_name: &str,
        last_run_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_Config"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_last_run_at_by_param_name(db, param_name, last_run_at)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn update_param_value_by_param_name(
        &self,
        param_name: &str,
        param_value: Option<&serde_json::value::RawValue>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_Config"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_param_value_by_param_name(db, param_name, param_value).await
                    },
                )
            })
            .await
    }

    pub async fn insert_if_absent(
        &self,
        param_name: &str,
        param_value: Option<&serde_json::value::RawValue>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_Config"),
            operation: Some("create"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_if_absent(db, param_name, param_value).await,
                )
            })
            .await
    }

    pub async fn upsert_setting_with_replacement(
        &self,
        param_name: &str,
        param_value: Option<&serde_json::value::RawValue>,
        new_param_value: Option<&serde_json::value::RawValue>,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_Config"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_setting_with_replacement(
                            db,
                            param_name,
                            param_value,
                            new_param_value,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn delete_by_param_name(
        &self,
        param_name: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_Config"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_param_name(db, param_name).await,
                )
            })
            .await
    }
    pub async fn lock_app_definition(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_Config"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::lock_app_definition(db, insert_values, changes).await,
                )
            })
            .await
    }
}
