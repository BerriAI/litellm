use litellm_python_compat::{Value, json::dumps_compact};
use litellm_router_types::CooldownId;

fn model_key(deployment_id: &str, model: &str, batch: bool) -> String {
    let mut parts = vec![
        Value::Str(deployment_id.to_owned()),
        Value::Str(model.to_owned()),
    ];
    if batch {
        parts.push(Value::Str("batch-calls".to_owned()));
    }
    dumps_compact(&Value::List(parts)).expect("strings serialize as JSON")
}

pub(super) fn cooldown(id: &CooldownId) -> String {
    match id {
        CooldownId::Deployment(id) => format!("deployment:{id}:cooldown"),
        CooldownId::Model {
            deployment_id,
            model,
            batch,
        } => {
            format!("model-cooldown:{}", model_key(deployment_id, model, *batch))
        }
    }
}

pub(super) fn cooldowns(ids: &[CooldownId]) -> Vec<String> {
    ids.iter().map(cooldown).collect()
}

pub(super) fn allowed_fails(id: &CooldownId, suffix: Option<&str>) -> String {
    let mut key = match id {
        CooldownId::Deployment(id) => format!("deployment:{id}:allowed_fails"),
        CooldownId::Model {
            deployment_id,
            model,
            batch,
        } => {
            format!(
                "model-allowed-fails:{}",
                model_key(deployment_id, model, *batch)
            )
        }
    };
    if let Some(suffix) = suffix.filter(|suffix| !suffix.is_empty()) {
        key.push(':');
        key.push_str(suffix);
    }
    key
}
