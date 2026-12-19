use serde::{Deserialize, Serialize};

/// Identity of a deployment-wide or model-specific cooldown and its counters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CooldownId {
    Deployment(String),
    Model {
        deployment_id: String,
        model: String,
        batch: bool,
    },
}

impl From<&str> for CooldownId {
    fn from(id: &str) -> Self {
        Self::Deployment(id.to_owned())
    }
}

impl From<String> for CooldownId {
    fn from(id: String) -> Self {
        Self::Deployment(id)
    }
}

impl From<&CooldownId> for CooldownId {
    fn from(id: &CooldownId) -> Self {
        id.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The serde wire the contract fixes: a deployment id is a bare JSON string, a model scope an
    /// object. A string can never deserialize into the model variant, so the two never collide
    /// across the Python bridge either.
    #[test]
    fn deployment_is_a_string_and_a_model_scope_is_an_object() {
        let named = CooldownId::Deployment(r#"model-cooldown:["w1","openai/x"]"#.to_owned());
        let model = CooldownId::Model {
            deployment_id: "w1".to_owned(),
            model: "openai/x".to_owned(),
            batch: true,
        };
        assert_eq!(
            serde_json::to_value(&named).unwrap(),
            serde_json::json!(r#"model-cooldown:["w1","openai/x"]"#)
        );
        assert_eq!(
            serde_json::to_value(&model).unwrap(),
            serde_json::json!({"deployment_id": "w1", "model": "openai/x", "batch": true})
        );
        assert_eq!(
            serde_json::from_value::<CooldownId>(serde_json::to_value(&named).unwrap()).unwrap(),
            named
        );
        assert_eq!(
            serde_json::from_value::<CooldownId>(serde_json::to_value(&model).unwrap()).unwrap(),
            model
        );
    }
}
