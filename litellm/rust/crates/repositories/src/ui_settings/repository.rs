//! The UI settings repository: the one `LiteLLM_UISettings` row the admin UI saves its settings to.

use litellm_db::Call;

use super::queries;
use crate::database::DefaultSchema;
use crate::{Database, RawJson, Side};

const FIND_UI_SETTINGS: Call = Call {
    call_type: "find_unique",
    table: Some("LiteLLM_UISettings"),
    operation: Some("find_unique"),
};

/// Reads `LiteLLM_UISettings`.
pub struct UiSettingsRepository {
    database: Database,
}

impl UiSettingsRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The `ui_settings` column of the `ui_settings` row exactly as stored, or `None` when the UI never saved one.
    /// Read from the replica when one is configured, as Python's `sync_ui_settings_to_general_settings` does at
    /// startup and on each config reload.
    pub async fn find(&self) -> Result<Option<RawJson>, litellm_db::Error> {
        self.database
            .run(FIND_UI_SETTINGS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_ui_settings(db).await
                    })
            })
            .await
    }

    pub async fn record_by_id(
        &self,
        id_value: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_UISettings"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_id(db, id_value).await
                    })
            })
            .await
    }
}
