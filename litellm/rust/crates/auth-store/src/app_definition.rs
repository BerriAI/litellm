//! The customer app definition as the database holds it, in the shape the auth cache holds it.

use std::sync::Arc;

use litellm_redis_store::auth_cache::AppDefinitionEntry;
use litellm_repositories::{ConfigParam, ConfigRepository};

use crate::{Error, column::nullable_or_text};

/// The `LiteLLM_Config` row the proxy keeps the definition in (`_DEFINITION_PARAM`).
const PARAM_NAME: &str = "customer_app_definition";

/// The `AppResourceType` values an app can be attached to.
const RESOURCE_TYPES: [&str; 3] = ["team", "project", "virtual_key"];

/// The definition every customer app shares, as `AppStore._read_definition` reads it.
pub struct AppDefinitionDatabase {
    config: Arc<ConfigRepository>,
}

impl AppDefinitionDatabase {
    pub fn new(config: Arc<ConfigRepository>) -> Self {
        Self { config }
    }

    /// The stored definition, or the default one when no row holds it, which attaches apps to
    /// nothing.
    pub async fn read(&self) -> Result<AppDefinitionEntry, Error> {
        let rows = self.config.find_many(&[PARAM_NAME.to_owned()]).await?;
        definition_entry(rows.into_iter().next())
    }
}

/// What `AppDefinition` dumps for `row`. The stored `_DefinitionState` also holds `locked`, which
/// the dump leaves out. A null value and a resource type `AppResourceType` does not name are
/// refused, as `_DefinitionState` refuses them.
fn definition_entry(row: Option<ConfigParam>) -> Result<AppDefinitionEntry, Error> {
    let stored = match row {
        None => None,
        Some(row) => Some(
            nullable_or_text::<AppDefinitionEntry>("param_value", row.param_value.as_ref())?
                .ok_or(Error::row("param_value"))?,
        ),
    };
    let Some(AppDefinitionEntry {
        resource_type,
        auto_create_customers_without_app,
        ..
    }) = stored
    else {
        return Ok(AppDefinitionEntry {
            resource_type: None,
            auto_create_customers_without_app: true,
            unread: Vec::new(),
        });
    };
    if resource_type
        .as_deref()
        .is_some_and(|resource_type| !RESOURCE_TYPES.contains(&resource_type))
    {
        return Err(Error::row("param_value"));
    }
    Ok(AppDefinitionEntry {
        resource_type,
        auto_create_customers_without_app,
        unread: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use litellm_repositories::RawJson;
    use rstest::rstest;
    use serde_json::value::RawValue;

    use super::*;

    fn row(param_value: Option<&str>) -> ConfigParam {
        ConfigParam {
            param_name: PARAM_NAME.to_owned(),
            param_value: param_value
                .map(|value| RawJson(RawValue::from_string(value.to_owned()).unwrap())),
            reload_revision: 0,
        }
    }

    #[rstest]
    #[case::no_row(None, None, true)]
    #[case::an_object(
        Some(row(Some(r#"{"resource_type": "team", "auto_create_customers_without_app": false, "locked": true}"#))),
        Some("team"),
        false
    )]
    #[case::json_text(
        Some(row(Some(r#""{\"resource_type\": \"virtual_key\"}""#))),
        Some("virtual_key"),
        true
    )]
    #[case::no_resource_type(Some(row(Some(r#"{"locked": true}"#))), None, true)]
    fn a_row_reads_as_the_definition_python_caches(
        #[case] row: Option<ConfigParam>,
        #[case] resource_type: Option<&str>,
        #[case] auto_create: bool,
    ) {
        let entry = definition_entry(row).unwrap();
        assert_eq!(
            (
                entry.resource_type.as_deref(),
                entry.auto_create_customers_without_app,
                entry.unread.len()
            ),
            (resource_type, auto_create, 0)
        );
    }

    #[rstest]
    #[case::a_null_value(row(None))]
    #[case::a_json_null(row(Some("null")))]
    #[case::a_resource_type_python_does_not_name(row(Some(r#"{"resource_type": "org"}"#)))]
    fn a_row_python_refuses_is_refused(#[case] row: ConfigParam) {
        let error = definition_entry(Some(row)).unwrap_err();
        assert!(matches!(
            error,
            Error::Row {
                column: "param_value",
                within: None
            }
        ));
    }
}
