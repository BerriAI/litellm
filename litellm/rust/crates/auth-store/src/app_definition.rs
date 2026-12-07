//! The proxy's one customer app definition, in the shape the auth cache holds it.

use std::sync::Arc;

use litellm_python_compat::{Value, json};
use litellm_redis_store::{FromValue, auth_cache::AppDefinitionEntry};
use litellm_repositories::{ConfigRepository, RawJson};

use crate::Error;

/// The `LiteLLM_Config` row the definition is stored under, `_DEFINITION_PARAM`.
const DEFINITION_PARAM: &str = "customer_app_definition";

/// The app definition as the database holds it, in the shape the auth cache holds it.
pub struct AppDefinitionDatabase {
    config: Arc<ConfigRepository>,
}

impl AppDefinitionDatabase {
    pub fn new(config: Arc<ConfigRepository>) -> Self {
        Self { config }
    }

    /// `AppStore._read_definition`: the stored definition, or the model's defaults when no row
    /// holds one.
    pub async fn find_definition(&self) -> Result<AppDefinitionEntry, Error> {
        let rows = self
            .config
            .find_many(&[DEFINITION_PARAM.to_owned()])
            .await?;
        match rows.into_iter().next() {
            None => Ok(AppDefinitionEntry {
                resource_type: None,
                auto_create_customers_without_app: true,
                unread: Vec::new(),
            }),
            Some(row) => row
                .param_value
                .as_ref()
                .ok_or_else(|| Error::row("param_value"))
                .and_then(definition_entry),
        }
    }
}

/// What `AppDefinition` dumps for the stored `_DefinitionState`, which is read from the JSON text
/// a string column holds and ignores every other field, `locked` among them.
fn definition_entry(raw: &RawJson) -> Result<AppDefinitionEntry, Error> {
    let stored = match json::loads(raw.get()) {
        Ok(Value::Str(text)) => json::loads(&text),
        stored => stored,
    };
    let entry = stored
        .ok()
        .and_then(|stored| AppDefinitionEntry::from_value(&stored).ok())
        .ok_or_else(|| Error::row("param_value"))?;
    Ok(AppDefinitionEntry {
        unread: Vec::new(),
        ..entry
    })
}
