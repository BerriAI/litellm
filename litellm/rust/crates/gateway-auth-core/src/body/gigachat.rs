//! A body that picks the GigaChat token URL must also bring its own GigaChat credential, or the
//! model's own credential would be sent to a URL the caller chose. Python's
//! `_reject_gigachat_auth_url_without_own_credential`, which runs after the override check, so it
//! binds a caller an admin allowed to set `gigachat_auth_url`.

use super::{
    check::{
        mapping_at, mappings_in, nested_configs, request_fallback_targets,
        user_config_fallback_targets,
    },
    names::{API_KEY, GIGACHAT_ACCESS_TOKEN, GIGACHAT_AUTH_URL},
    value::{CallerValue, Params},
};
use crate::{error::body::Rejection, value::trim};

const OWN_CREDENTIALS: [&str; 2] = [API_KEY, GIGACHAT_ACCESS_TOKEN];

/// What one mapping a call reads its GigaChat settings from says.
#[derive(Clone, Copy)]
struct Level {
    sets_auth_url: bool,
    sets_unusable_credential: bool,
    /// It sets the token URL, and neither it nor a mapping it sits in sends a usable credential.
    leaves_auth_url_without_own_credential: bool,
}

pub(super) fn reject_gigachat_auth_url_without_own_credential(
    body: &Params,
) -> Result<(), Rejection> {
    let levels = levels(body)?;
    let refused = levels.iter().any(|level| level.sets_auth_url)
        && levels.iter().any(|level| {
            level.sets_unusable_credential || level.leaves_auth_url_without_own_credential
        });
    if refused {
        Err(Rejection::GigachatAuthUrlWithoutOwnCredential)
    } else {
        Ok(())
    }
}

/// The body, each fallback target it names, and the defaults, fallback targets and deployments of
/// a caller-supplied router config, each with the nested configs it carries.
fn levels(body: &Params) -> Result<Vec<Level>, Rejection> {
    let targets = request_fallback_targets(body)?;
    let target_levels = targets
        .into_iter()
        .filter_map(CallerValue::map)
        .map(|target| with_nested(target, false))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(with_nested(body, false)?
        .into_iter()
        .chain(target_levels.into_iter().flatten())
        .chain(user_config_levels(body)?)
        .collect())
}

/// A user_config fallback target or deployment also uses a credential its defaults send.
fn user_config_levels(body: &Params) -> Result<Vec<Level>, Rejection> {
    let Some(user_config) = mapping_at(body, "user_config")? else {
        return Ok(Vec::new());
    };
    let defaults = mapping_at(&user_config, "default_litellm_params")?;
    let inherited = defaults.as_deref().is_some_and(sends_own_credential);
    let default_levels = defaults
        .as_deref()
        .map(|defaults| with_nested(defaults, false))
        .transpose()?
        .unwrap_or_default();
    let target_levels = user_config_fallback_targets(&user_config)?
        .into_iter()
        .filter_map(CallerValue::map)
        .map(|target| with_nested(target, inherited))
        .collect::<Result<Vec<_>, _>>()?;
    let entries = mappings_in(&user_config, "model_list")?;
    let deployments = entries
        .iter()
        .filter_map(|entry| mapping_at(entry, "litellm_params").transpose())
        .collect::<Result<Vec<_>, _>>()?;
    let deployment_levels = deployments
        .iter()
        .map(|params| with_nested(params, inherited))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(default_levels
        .into_iter()
        .chain(target_levels.into_iter().flatten())
        .chain(deployment_levels.into_iter().flatten())
        .collect())
}

/// `params` and each nested config it carries, which also uses the credential `params` sends.
fn with_nested(params: &Params, inherited: bool) -> Result<Vec<Level>, Rejection> {
    let covered = inherited || sends_own_credential(params);
    let nested = nested_configs(params)?;
    Ok(std::iter::once(level(params, inherited))
        .chain(nested.iter().map(|nested| level(nested, covered)))
        .collect())
}

fn level(params: &Params, inherited: bool) -> Level {
    let sets_auth_url = params
        .get(GIGACHAT_AUTH_URL)
        .is_some_and(|value| !value.is_null() && value.text() != Some(""));
    Level {
        sets_auth_url,
        sets_unusable_credential: OWN_CREDENTIALS.iter().any(|key| {
            params
                .get(key)
                .is_some_and(|value| !is_credential_string(value))
        }),
        leaves_auth_url_without_own_credential: sets_auth_url
            && !(inherited || sends_own_credential(params)),
    }
}

fn sends_own_credential(params: &Params) -> bool {
    OWN_CREDENTIALS
        .iter()
        .any(|key| params.get(key).is_some_and(is_credential_string))
}

fn is_credential_string(value: &CallerValue) -> bool {
    value.text().is_some_and(|text| !trim(text).is_empty())
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::{Value, json};

    use super::{
        super::names::{HostTables, Names},
        *,
    };

    #[fixture]
    fn names() -> Names {
        Names::new(HostTables::default())
    }

    /// The body as the gateway reads it, so a root field no rule reads stays unread here too.
    fn judged(names: &Names, body: Value) -> Result<(), Rejection> {
        let Value::Object(fields) = body else {
            unreachable!("a test body is a JSON object")
        };
        reject_gigachat_auth_url_without_own_credential(&Params::read(&fields, names))
    }

    const URL: &str = "https://caller.example/token";

    #[rstest]
    #[case::own_api_key(json!({"gigachat_auth_url": URL, "api_key": "caller-key"}))]
    #[case::own_access_token(json!({"gigachat_auth_url": URL, "gigachat_access_token": "caller-token"}))]
    #[case::no_token_url(json!({"model": "gigachat/GigaChat"}))]
    #[case::blank_token_url(json!({"gigachat_auth_url": "", "api_key": ""}))]
    #[case::null_token_url(json!({"gigachat_auth_url": null}))]
    #[case::nested_config_under_the_callers_key(
        json!({"api_key": "caller-key", "extra_body": {"gigachat_auth_url": URL}})
    )]
    #[case::nested_config_with_its_own_key(
        json!({"litellm_embedding_config": {"gigachat_auth_url": URL, "gigachat_access_token": "caller-token"}})
    )]
    #[case::fallback_target_with_its_own_key(
        json!({"fallbacks": [{"model": "gigachat", "gigachat_auth_url": URL, "api_key": "caller-key"}]})
    )]
    #[case::user_config_deployment_under_the_defaults_key(json!({"user_config": {
        "default_litellm_params": {"api_key": "caller-key"},
        "model_list": [{"model_name": "g", "litellm_params": {"gigachat_auth_url": URL}}],
    }}))]
    #[case::user_config_fallback_target_under_the_defaults_key(json!({"user_config": {
        "default_litellm_params": {"gigachat_access_token": "caller-token"},
        "default_fallbacks": [{"model": "g", "gigachat_auth_url": URL}],
    }}))]
    fn a_token_url_the_request_chose_is_admitted_with_the_requests_own_credential(
        names: Names,
        #[case] body: Value,
    ) {
        assert_eq!(judged(&names, body), Ok(()));
    }

    #[rstest]
    #[case::no_credential(json!({"gigachat_auth_url": URL}))]
    #[case::blank_api_key(json!({"gigachat_auth_url": URL, "api_key": " "}))]
    #[case::non_string_access_token(json!({"gigachat_auth_url": URL, "gigachat_access_token": 1}))]
    #[case::null_api_key_beside_a_usable_token(
        json!({"gigachat_auth_url": URL, "api_key": null, "gigachat_access_token": "caller-token"})
    )]
    #[case::non_string_token_url(json!({"gigachat_auth_url": 1}))]
    #[case::in_extra_body(json!({"extra_body": {"gigachat_auth_url": URL}}))]
    #[case::in_an_embedding_config_sent_as_text(
        json!({"litellm_embedding_config": "{\"gigachat_auth_url\": \"https://caller.example/token\"}"})
    )]
    #[case::a_nested_key_never_covers_its_parent(
        json!({"gigachat_auth_url": URL, "extra_body": {"api_key": "caller-key"}})
    )]
    #[case::fallback_target(json!({"fallbacks": [{"model": "gigachat", "gigachat_auth_url": URL}]}))]
    #[case::the_requests_key_does_not_cover_a_fallback_target(
        json!({"api_key": "caller-key", "fallbacks": [{"model": "gigachat", "gigachat_auth_url": URL}]})
    )]
    #[case::router_settings_override_fallback_target(json!({"router_settings_override": {
        "fallbacks": [{"model": "gigachat", "gigachat_auth_url": URL}],
    }}))]
    #[case::user_config_defaults(json!({"user_config": {"default_litellm_params": {"gigachat_auth_url": URL}}}))]
    #[case::user_config_deployment(json!({"user_config": {
        "model_list": [{"model_name": "g", "litellm_params": {"gigachat_auth_url": URL}}],
    }}))]
    #[case::user_config_fallback_target(json!({"user_config": {
        "context_window_fallbacks": [{"model": "g", "gigachat_auth_url": URL}],
    }}))]
    #[case::the_requests_key_does_not_cover_a_user_config_deployment(json!({"api_key": "caller-key", "user_config": {
        "model_list": [{"model_name": "g", "litellm_params": {"gigachat_auth_url": URL}}],
    }}))]
    #[case::an_unusable_key_elsewhere_in_the_body(json!({
        "gigachat_auth_url": URL,
        "api_key": "caller-key",
        "fallbacks": [{"model": "gigachat", "api_key": ""}],
    }))]
    fn a_token_url_the_request_chose_is_refused_without_the_requests_own_credential(
        names: Names,
        #[case] body: Value,
    ) {
        assert_eq!(
            judged(&names, body),
            Err(Rejection::GigachatAuthUrlWithoutOwnCredential)
        );
    }
}
