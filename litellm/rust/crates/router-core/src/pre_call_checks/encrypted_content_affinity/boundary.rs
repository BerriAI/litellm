//! A deployment's encryption boundary (`_EncryptionBoundary`): the account its encrypted reasoning
//! decrypts under, which any deployment sharing it can read back.
//!
//! This is the only place that decides whether two deployments share one. It decides as Python's
//! `EncryptedContentAffinityCheck` does for a deployment that says where it calls:
//!
//! - Two deployments that both declare `model_info.encrypted_content_boundary` share a boundary
//!   exactly when the names match.
//! - Otherwise they share one when each writes an `api_base` and an `api_key` of its own and both
//!   values match.
//!
//! Two things Python resolves are left out on purpose, and a deployment that depends on either
//! shares no boundary here:
//!
//! - The key and endpoint Python fills in from the provider's defaults for an OpenAI deployment
//!   that leaves one out. Python shares that boundary only with another OpenAI deployment of the
//!   same model, so it never reaches a deployment `/v1/messages` is served on natively.
//! - The `api_base` and `api_key` a `litellm_credential_name` stands for. The core reads only the
//!   params it is handed, so the credential counts where the host already filled its values in
//!   (the gateway does while `store_model_in_db` is on) and not otherwise. A deployment that names
//!   a credential and declares a boundary is matched by that name either way.

use litellm_secret_value::SecretValue;
use serde_json::Value;

use crate::registry::Deployment;

const DECLARED: &str = "encrypted_content_boundary";

pub(super) struct Boundary<'a> {
    declared: Option<&'a str>,
    endpoint: Option<(&'a str, &'a SecretValue)>,
}

impl<'a> Boundary<'a> {
    /// `_deployment_encryption_boundary`: none for a deployment that neither declares a boundary
    /// nor writes both its `api_base` and its `api_key`.
    pub(super) fn of(deployment: &'a Deployment) -> Option<Self> {
        let written = |text: &&str| !text.is_empty();
        let declared = deployment
            .model_info
            .raw
            .get(DECLARED)
            .and_then(Value::as_str)
            .filter(written);
        let params = &deployment.params;
        let api_base = params.api_base.as_deref().filter(written);
        let api_key = params
            .api_key
            .as_ref()
            .filter(|key| !key.expose().is_empty());
        let endpoint = api_base.zip(api_key);
        (declared.is_some() || endpoint.is_some()).then_some(Self { declared, endpoint })
    }

    /// `_EncryptionBoundary.is_shared_with`.
    pub(super) fn is_shared_with(&self, other: &Self) -> bool {
        match (self.declared, other.declared) {
            (Some(declared), Some(other)) => declared == other,
            _ => self.endpoint.is_some() && self.endpoint == other.endpoint,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::registry::DeploymentSpec;

    fn deployment(params: Value, model_info: Value) -> Deployment {
        let spec: DeploymentSpec = serde_json::from_value(json!({
            "model_name": "g",
            "litellm_params": params,
            "model_info": model_info,
        }))
        .unwrap();
        Deployment::from_spec(spec).unwrap()
    }

    fn calling(api_base: &str, api_key: &str) -> Value {
        json!({"model": "anthropic/claude", "api_base": api_base, "api_key": api_key})
    }

    #[rstest]
    #[case::the_same_endpoint_and_key(
        (calling("https://a.example", "key-a"), json!({})),
        (calling("https://a.example", "key-a"), json!({})),
        true
    )]
    #[case::another_key(
        (calling("https://a.example", "key-a"), json!({})),
        (calling("https://a.example", "key-b"), json!({})),
        false
    )]
    #[case::another_endpoint(
        (calling("https://a.example", "key-a"), json!({})),
        (calling("https://b.example", "key-a"), json!({})),
        false
    )]
    #[case::the_same_name_across_endpoints(
        (calling("https://a.example", "key-a"), json!({"encrypted_content_boundary": "account"})),
        (calling("https://b.example", "key-b"), json!({"encrypted_content_boundary": "account"})),
        true
    )]
    #[case::another_name_on_one_endpoint(
        (calling("https://a.example", "key-a"), json!({"encrypted_content_boundary": "account"})),
        (calling("https://a.example", "key-a"), json!({"encrypted_content_boundary": "other"})),
        false
    )]
    #[case::one_name_on_one_endpoint(
        (calling("https://a.example", "key-a"), json!({"encrypted_content_boundary": "account"})),
        (calling("https://a.example", "key-a"), json!({})),
        true
    )]
    #[case::one_name_and_no_endpoint(
        (json!({"model": "anthropic/claude"}), json!({"encrypted_content_boundary": "account"})),
        (calling("https://a.example", "key-a"), json!({})),
        false
    )]
    fn two_deployments_share_a_boundary_as_pythons_do(
        #[case] one: (Value, Value),
        #[case] other: (Value, Value),
        #[case] shared: bool,
    ) {
        let (one, other) = (deployment(one.0, one.1), deployment(other.0, other.1));
        let boundary = |deployment| Boundary::of(deployment).unwrap();

        assert_eq!(
            (
                boundary(&one).is_shared_with(&boundary(&other)),
                boundary(&other).is_shared_with(&boundary(&one)),
            ),
            (shared, shared)
        );
    }

    #[rstest]
    #[case::neither(json!({"model": "anthropic/claude"}))]
    #[case::no_key(json!({"model": "anthropic/claude", "api_base": "https://a.example"}))]
    #[case::no_endpoint(json!({"model": "anthropic/claude", "api_key": "key-a"}))]
    #[case::an_empty_key(calling("https://a.example", ""))]
    fn a_deployment_that_does_not_say_where_it_calls_has_no_boundary(#[case] params: Value) {
        let undeclared = deployment(params, json!({"encrypted_content_boundary": ""}));

        assert!(Boundary::of(&undeclared).is_none());
    }
}
