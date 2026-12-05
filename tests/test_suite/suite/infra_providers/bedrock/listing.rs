//! The bedrock adapter's model listing (design §8.4.2.4): the active system-defined inference
//! profiles, every `nextToken` page of them up to 20, and the on-demand foundation models, as
//! the reference lists them (`a713ed6bab:litellm/llms/bedrock/model_listing.py`), on the control
//! plane of the deployment's endpoint under the credential rules of every Bedrock call. The
//! upstream is the parent module's `Fake` (narrow D2 exception). The reply bodies follow the
//! ListFoundationModels and ListInferenceProfiles API references
//! (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_ListFoundationModels.html,
//! https://docs.aws.amazon.com/bedrock/latest/APIReference/API_ListInferenceProfiles.html, read
//! 2026-12-05): doc example, not recorded.

use litellm_ports::provider::{ListedModel, ModelListingProvider};

use super::p5_aws_services::{Rejecting, organization, unsent};
use super::*;

/// The reference's `INFERENCE_PROFILES_PAGE_CAP`.
const PROFILE_PAGE_CAP: usize = 20;
const REGION: (&str, &str) = ("region", "us-east-1");
const NEXT_TOKEN: &str = "page two+/==";

fn profiles(entries: &[(&str, &str)], next: Option<&str>) -> Behavior {
    let summaries: Vec<Value> = entries
        .iter()
        .map(|(id, status)| {
            json!({
                "inferenceProfileId": id,
                "inferenceProfileName": id,
                "inferenceProfileArn": format!("arn:aws:bedrock:us-east-1:123456789012:inference-profile/{id}"),
                "status": status,
                "type": "SYSTEM_DEFINED",
                "models": [],
            })
        })
        .collect();
    let mut body = json!({ "inferenceProfileSummaries": summaries });
    if let Some(next) = next {
        body["nextToken"] = json!(next);
    }
    json_reply(&body)
}

fn foundation_models(ids: &[&str]) -> Behavior {
    let summaries: Vec<Value> = ids
        .iter()
        .map(|id| {
            json!({
                "modelId": id,
                "modelArn": format!("arn:aws:bedrock:us-east-1::foundation-model/{id}"),
                "providerName": "Amazon",
                "inferenceTypesSupported": ["ON_DEMAND"],
            })
        })
        .collect();
    json_reply(&json!({ "modelSummaries": summaries }))
}

/// The canonical query string of SigV4: every pair decoded, sorted, and encoded again with every
/// byte but an unreserved one percent-encoded.
fn canonical_query(raw: &str) -> String {
    let encode = |text: &str| -> String {
        text.bytes()
            .map(|b| match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                    char::from(b).to_string()
                }
                other => format!("%{other:02X}"),
            })
            .collect()
    };
    let mut pairs: Vec<(String, String)> = url::form_urlencoded::parse(raw.as_bytes())
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect();
    pairs.sort();
    pairs
        .iter()
        .map(|(name, value)| format!("{}={}", encode(name), encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

fn query_pairs(recorded: &Recorded) -> Vec<(String, String)> {
    url::form_urlencoded::parse(recorded.query.as_deref().unwrap_or_default().as_bytes())
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect()
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

async fn list(
    target: &Target,
    credentials: &ResolvedCredentials,
) -> Result<Vec<ListedModel>, UpstreamError> {
    let view = target.view();
    target.adapter.list_models(&view, credentials).await
}

fn ids(models: &[ListedModel]) -> Vec<&str> {
    models.iter().map(|model| model.id.as_str()).collect()
}

#[tokio::test]
async fn listing_unions_active_system_profiles_and_on_demand_foundation_models_in_id_order() {
    let fake = Fake::start(vec![
        profiles(
            &[
                ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", "ACTIVE"),
                ("us.meta.llama3-2-1b-instruct-v1:0", "LEGACY"),
            ],
            Some(NEXT_TOKEN),
        ),
        profiles(&[("us.amazon.nova-lite-v1:0", "ACTIVE")], None),
        foundation_models(&[NOVA, CLAUDE, NOVA]),
    ])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[REGION]);

    let models = list(&target, &sigv4()).await.unwrap();

    assert_eq!(
        ids(&models),
        [
            NOVA,
            CLAUDE,
            "us.amazon.nova-lite-v1:0",
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
        ]
    );
    assert!(
        models
            .iter()
            .all(|model| model.created.is_none() && model.owned_by.is_none())
    );
    let seen = fake.requests();
    assert_eq!(seen.len(), 3, "{seen:?}");
    let profile_query = [("maxResults", "1000"), ("typeEquals", "SYSTEM_DEFINED")];
    assert_eq!(seen[0].path, "/inference-profiles");
    assert_eq!(query_pairs(&seen[0]), pairs(&profile_query));
    assert_eq!(seen[1].path, "/inference-profiles");
    assert_eq!(
        query_pairs(&seen[1]),
        pairs(&[
            ("maxResults", "1000"),
            ("typeEquals", "SYSTEM_DEFINED"),
            ("nextToken", NEXT_TOKEN),
        ])
    );
    assert_eq!(seen[2].path, "/foundation-models");
    assert_eq!(
        query_pairs(&seen[2]),
        pairs(&[("byInferenceType", "ON_DEMAND")])
    );
    for recorded in &seen {
        assert_eq!(recorded.method, "GET");
        assert!(recorded.body.is_empty());
        assert_eq!(recorded.headers["accept"], "application/json");
        let authorization = parse_authorization(&recorded.headers["authorization"]);
        assert_eq!(
            authorization.scope,
            "AKIDEXAMPLE/20261105/us-east-1/bedrock/aws4_request"
        );
        let query = canonical_query(recorded.query.as_deref().unwrap_or_default());
        assert_eq!(
            expected_signature(
                "GET",
                &recorded.path,
                &query,
                &recorded.headers,
                &recorded.body,
                SECRET_KEY,
                &authorization,
            ),
            authorization.signature,
            "{recorded:?}"
        );
    }
}

#[tokio::test]
async fn a_profile_list_that_does_not_end_within_the_page_cap_is_a_sent_server_error() {
    let fake = Fake::start(vec![profiles(
        &[("us.amazon.nova-lite-v1:0", "ACTIVE")],
        Some(NEXT_TOKEN),
    )])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[REGION]);

    let error = list(&target, &sigv4()).await.unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    let seen = fake.requests();
    assert_eq!(seen.len(), PROFILE_PAGE_CAP);
    assert!(
        seen.iter()
            .all(|recorded| recorded.path == "/inference-profiles")
    );
}

#[tokio::test]
async fn a_bedrock_api_key_is_sent_as_its_bearer_token() {
    let fake = Fake::start(vec![profiles(&[], None), foundation_models(&[NOVA])]).await;
    let target = Target::new(&fake.base, NOVA, &[]);
    let credentials = target
        .adapter
        .credentials_for(&SecretValue::new("bedrock-api-key-test"))
        .unwrap();

    let models = list(&target, &credentials).await.unwrap();

    assert_eq!(ids(&models), [NOVA]);
    for recorded in fake.requests() {
        assert_eq!(
            recorded.headers["authorization"],
            "Bearer bedrock-api-key-test"
        );
    }
}

#[tokio::test]
async fn an_upstream_refusal_is_a_sent_auth_failure_with_its_error_type() {
    let fake = Fake::start(vec![error_reply(
        403,
        "AccessDeniedException",
        "{\"message\":\"no\"}",
    )])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[REGION]);

    let error = list(&target, &sigv4()).await.unwrap_err();

    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, true));
    assert_eq!(
        error.provider_code.as_deref(),
        Some("AccessDeniedException")
    );
}

#[tokio::test]
async fn an_answer_that_is_not_a_model_list_is_a_sent_server_error() {
    let fake = Fake::start(vec![
        profiles(&[], None),
        json_reply(&json!({ "modelSummaries": "not a list" })),
    ])
    .await;
    let target = Target::new(&fake.base, CLAUDE, &[REGION]);

    let error = list(&target, &sigv4()).await.unwrap_err();

    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn an_organization_deployment_lists_only_on_the_control_host_of_its_official_endpoint() {
    let mut target = Target::new(
        "https://bedrock-runtime.us-west-2.amazonaws.com",
        CLAUDE,
        &[],
    );
    organization(&mut target);
    let (signer, credentials) = Rejecting::new();

    let error = list(&target, &credentials).await.unwrap_err();

    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert_eq!(
        signer.seen(),
        [(
            "bedrock".to_owned(),
            "us-west-2".to_owned(),
            "bedrock.us-west-2.amazonaws.com".to_owned()
        )]
    );
}

#[tokio::test]
async fn an_organization_deployment_with_its_own_endpoint_is_refused_before_signing() {
    for base in [
        "https://models.example.com",
        "http://bedrock-runtime.us-west-2.amazonaws.com",
    ] {
        let mut target = Target::new(base, CLAUDE, &[]);
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();

        let error = list(&target, &credentials).await.unwrap_err();

        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
        assert!(signer.seen().is_empty(), "{base}");
    }
}

#[tokio::test]
async fn an_organization_deployment_without_a_credential_is_refused() {
    let mut target = Target::new(
        "https://bedrock-runtime.us-west-2.amazonaws.com",
        CLAUDE,
        &[],
    );
    organization(&mut target);

    let error = list(&target, &ResolvedCredentials::None).await.unwrap_err();

    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
}

#[test]
fn the_adapter_registers_its_model_listing() {
    let ports = adapter().ports();

    let lister = ports.models.expect("bedrock lists its models");
    assert_eq!(lister.id(), ProviderId(PROVIDER_ID.to_owned()));
}
