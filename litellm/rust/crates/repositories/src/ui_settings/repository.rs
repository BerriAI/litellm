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
    pub async fn find(&self, side: Side) -> Result<Option<RawJson>, litellm_db::Error> {
        self.database
            .run(FIND_UI_SETTINGS, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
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

    pub async fn upsert_id_and_ui_settings_with_replacement(
        &self,
        id_value: &str,
        ui_settings: &serde_json::value::RawValue,
        new_ui_settings: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_UISettings"),
            operation: Some("upsert"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::upsert_id_and_ui_settings_with_replacement(
                            db,
                            id_value,
                            ui_settings,
                            new_ui_settings,
                        )
                        .await
                    },
                )
            })
            .await
    }
}
