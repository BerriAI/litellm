//! Fireworks model id spellings: `resolve_fireworks_resource_name` in `litellm/llms/fireworks_ai/common_utils.py`

const PROVIDER_PREFIX: &str = "fireworks_ai/";
const AZURE_FOUNDRY_MODEL_ID_PREFIX: &str = "FW-";
const FIREROUTER: &str = "firerouter";
const ROUTER_SHORT_NAMES: [&str; 3] = [FIREROUTER, "auto", "auto-instant"];

/// The Fireworks resource path a model name stands for: an `accounts/` path or deployment id as written, a
/// `routers/` or `models/` path under the `fireworks` account, a router's short name under its routers, and any
/// other name under its models
pub fn resource_name(model: &str) -> String {
    let stripped = model.strip_prefix(PROVIDER_PREFIX).unwrap_or(model);
    if stripped.starts_with("accounts/")
        || stripped.starts_with(AZURE_FOUNDRY_MODEL_ID_PREFIX)
        || stripped.contains('#')
    {
        return stripped.to_owned();
    }
    if stripped.starts_with("routers/") || stripped.starts_with("models/") {
        return format!("accounts/fireworks/{stripped}");
    }
    let routes = stripped.ends_with("-fast")
        || ROUTER_SHORT_NAMES.contains(&stripped)
        || stripped
            .strip_prefix(FIREROUTER)
            .is_some_and(|rest| rest.starts_with('/'));
    match routes {
        true => format!("accounts/fireworks/routers/{stripped}"),
        false => format!("accounts/fireworks/models/{stripped}"),
    }
}

/// The cost map key Fireworks prices `model` under (`FireworksAIConfig.get_model_cost_key`)
pub fn model_cost_key(model: &str) -> String {
    format!("{PROVIDER_PREFIX}{}", resource_name(model))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::an_accounts_path(
        "fireworks_ai/accounts/acme/models/glm-9",
        "accounts/acme/models/glm-9"
    )]
    #[case::an_azure_foundry_id("FW-glm-9", "FW-glm-9")]
    #[case::a_deployment_id("glm-9#acme/dep-1", "glm-9#acme/dep-1")]
    #[case::a_models_path("models/glm-9", "accounts/fireworks/models/glm-9")]
    #[case::a_routers_path("routers/kimi", "accounts/fireworks/routers/kimi")]
    #[case::a_fast_router("glm-9-fast", "accounts/fireworks/routers/glm-9-fast")]
    #[case::a_router_short_name("auto-instant", "accounts/fireworks/routers/auto-instant")]
    #[case::under_firerouter("firerouter/coder", "accounts/fireworks/routers/firerouter/coder")]
    #[case::firerouter_prefix_without_a_slash(
        "firerouterx",
        "accounts/fireworks/models/firerouterx"
    )]
    #[case::a_bare_model("fireworks_ai/glm-9", "accounts/fireworks/models/glm-9")]
    fn a_model_name_resolves_to_its_resource_path(#[case] model: &str, #[case] expected: &str) {
        assert_eq!(resource_name(model), expected);
    }

    #[rstest]
    fn the_cost_key_is_the_resource_path_under_the_provider() {
        assert_eq!(
            model_cost_key("glm-9"),
            "fireworks_ai/accounts/fireworks/models/glm-9"
        );
    }
}
