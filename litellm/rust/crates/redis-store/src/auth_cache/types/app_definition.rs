use super::record::{Literal, record};

/// What an app is attached to, `AppResourceType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
pub enum AppResourceType {
    #[strum(serialize = "team")]
    Team,
    #[strum(serialize = "project")]
    Project,
    #[strum(serialize = "virtual_key")]
    VirtualKey,
}

impl Literal for AppResourceType {}

record! {
    /// `AppDefinition.model_dump(mode="json")`, the value `AppStore.definition` caches under
    /// [`AuthObject::CustomerAppDefinition`](crate::auth_cache::AuthObject::CustomerAppDefinition).
    pub struct AppDefinitionEntry {
        resource_type: Option<AppResourceType>,
        auto_create_customers_without_app: bool = true,
    }
}
