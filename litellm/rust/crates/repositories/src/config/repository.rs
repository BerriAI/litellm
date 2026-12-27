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
    pub async fn collection_settings(
        &self,
        param_name: &str,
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
                    async |db| queries::collection_settings(db, param_name).await,
                )
            })
            .await
    }

    pub async fn clear_collection_rule(
        &self,
        param_name: &str,
        rule: &str,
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
                    async |db| queries::clear_collection_rule(db, param_name, rule).await,
                )
            })
            .await
    }

    pub async fn save_collection_rule(
        &self,
        param_name: &str,
        rule: &str,
        enabled: bool,
        capacity: i64,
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
                        queries::save_collection_rule(db, param_name, rule, enabled, capacity).await
                    },
                )
            })
            .await
    }

    pub async fn merge_collection_settings(
        &self,
        param_name: &str,
        change: &serde_json::value::RawValue,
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
                    async |db| queries::merge_collection_settings(db, param_name, change).await,
                )
            })
            .await
    }

    pub async fn remove_expired_roi_states(&self, prefix: &str) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::remove_expired_roi_states(db, prefix).await,
                )
            })
            .await
    }

    pub async fn consume_roi_state(
        &self,
        param_name: &str,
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
                    async |db| queries::consume_roi_state(db, param_name).await,
                )
            })
            .await
    }

    pub async fn acquire_roi_sync(
        &self,
        sync_key: &str,
        initial: &serde_json::value::RawValue,
        interval: &str,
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
                    async |db| queries::acquire_roi_sync(db, sync_key, initial, interval).await,
                )
            })
            .await
    }

    pub async fn cancel_roi_sync(&self, sync_key: &str) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::cancel_roi_sync(db, sync_key).await,
                )
            })
            .await
    }

    pub async fn remove_roi_report(&self, report_key: &str) -> Result<u64, litellm_db::Error> {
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
                    async |db| queries::remove_roi_report(db, report_key).await,
                )
            })
            .await
    }

    pub async fn finish_roi_sync(
        &self,
        sync_key: &str,
        owner: &str,
        status: &serde_json::value::RawValue,
        report: Option<&str>,
        report_key: &str,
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
                        queries::finish_roi_sync(db, sync_key, owner, status, report, report_key)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn heartbeat_roi_sync(
        &self,
        sync_key: &str,
        owner: &str,
        status: &serde_json::value::RawValue,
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
                    async |db| queries::heartbeat_roi_sync(db, sync_key, owner, status).await,
                )
            })
            .await
    }

    pub async fn roi_sync_status(
        &self,
        sync_key: &str,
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
                    async |db| queries::roi_sync_status(db, sync_key).await,
                )
            })
            .await
    }

    pub async fn insert_instance_setting(
        &self,
        param_name: &str,
        candidate: &str,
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
                    async |db| queries::insert_instance_setting(db, param_name, candidate).await,
                )
            })
            .await
    }

    pub async fn instance_setting(
        &self,
        param_name: &str,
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
                    async |db| queries::instance_setting(db, param_name).await,
                )
            })
            .await
    }

    pub async fn save_telemetry_settings(
        &self,
        param_name: &str,
        payload: &serde_json::value::RawValue,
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
                    async |db| queries::save_telemetry_settings(db, param_name, payload).await,
                )
            })
            .await
    }

    pub async fn telemetry_settings(
        &self,
        param_name: &str,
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
                    async |db| queries::telemetry_settings(db, param_name).await,
                )
            })
            .await
    }
    pub async fn external_budget_reference(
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
                    async |db| queries::external_budget_reference(db, budget_id).await,
                )
            })
            .await
    }
    pub async fn lock_config_param(
        &self,
        param_name: &str,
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
                    async |db| queries::lock_config_param(db, param_name).await,
                )
            })
            .await
    }

    pub async fn delete_stale_params(
        &self,
        prefix: &str,
        before: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_Config"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_stale_params(db, prefix, before).await,
                )
            })
            .await
    }

    pub async fn initialize_revision(
        &self,
        param_name: &str,
        value: &serde_json::value::RawValue,
        revision: i32,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_Config"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::initialize_revision(db, param_name, value, revision).await,
                )
            })
            .await
    }

    pub async fn change_revision(
        &self,
        param_name: &str,
        value: &serde_json::value::RawValue,
        revision: i32,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_Config"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_revision(db, param_name, value, revision).await,
                )
            })
            .await
    }
    pub async fn first_matching_record(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_Config"),
            operation: Some("find_first"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_matching_record(db, criteria).await
                    })
            })
            .await
    }
}
