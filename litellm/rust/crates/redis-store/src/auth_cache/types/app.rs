use super::record::record;

record! {
    /// `AppDefinition.model_dump(mode="json")`, the value under
    /// [`AuthObject::CustomerAppDefinition`](crate::auth_cache::AuthObject::CustomerAppDefinition).
    /// `resource_type` names what an app is attached to, and no app applies while it is unset.
    pub struct AppDefinitionEntry {
        resource_type: Option<String>,
        auto_create_customers_without_app: bool = true,
    }
}
