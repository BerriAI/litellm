//! The `/v1/utils/*` tool endpoints (plan Task 22; design §8.2, appendix A.4.1): the token counter
//! counts with the tokenizer the deployment's adapter names and says it estimated, the request
//! preview and the parameter table need an inference key, and nothing they show carries a
//! deployment's URL or credential.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_app::SystemClock;
use litellm_app::auth::{AuthError, Credentials, Principal, RequestContext};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::count_tokens::CountTokens;
use litellm_app::inference::models::Models;
use litellm_app::inference::utils::Utils;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::tokenizer::Tokenizer;
use serde_json::{Value, json};

use super::count_tokens::limited;
use super::rig::{Api, Rig, STUB, TOKENIZING, closed_base};
use super::stream::quick;
use super::success::PRICED_MODEL;
use crate::support::bounded;

async fn group_of(rig: &mut Rig, name: &str, provider: &str, model: &str) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, provider, closed_base(), model).await;
    rig.publish().await;
}

fn unauthenticated(rig: &Rig, body: Value) -> litellm_app::inference::Inbound {
    let mut inbound = rig.inbound(body, &[]);
    inbound.creds = None;
    inbound
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_token_counter_uses_capability_tokenizer_and_marks_estimated() {
    bounded(async {
        let mut rig = Rig::open("utils_counter", limited(100)).await;
        group_of(&mut rig, "counted", TOKENIZING, "mistral-small-latest").await;
        let counting = CountTokens::new(rig.services());
        let tokenizer = TiktokenTokenizer::new(Encoding::O200kBase).unwrap();
        let messages = json!([{ "role": "user", "content": "the quick brown fox" }]);
        let counted = counting
            .run_token_counter(rig.inbound(
                json!({ "model": "counted", "messages": messages.clone() }),
                &[],
            ))
            .await
            .unwrap();
        assert!(counted.estimated);
        assert_eq!(counted.tokenizer, Some("o200k_base"));
        assert_eq!(
            counted.response.input_tokens,
            tokenizer.count(&messages.to_string()).unwrap(),
            "the named tokenizer counts the body's messages"
        );

        let media = counting
            .run_token_counter(rig.inbound(
                json!({ "model": "counted", "contents": [{ "role": "user", "parts": [
                    { "inlineData": { "mimeType": "image/png", "data": "AAAA" } }] }] }),
                &[],
            ))
            .await
            .unwrap();
        assert!(media.response.input_tokens > 0, "an inline image counts");

        let nothing = counting
            .run_token_counter(rig.inbound(json!({ "model": "counted" }), &[]))
            .await
            .unwrap_err();
        assert!(matches!(nothing, AppError::InvalidRequest { .. }));
        let unknown = counting
            .run_token_counter(
                rig.inbound(json!({ "model": "missing", "messages": messages }), &[]),
            )
            .await
            .unwrap_err();
        assert!(matches!(unknown, AppError::ModelNotFound));
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_transform_request_requires_inference_key() {
    bounded(async {
        let mut rig = Rig::open("utils_transform", limited(100)).await;
        group_of(&mut rig, "previewed", STUB, PRICED_MODEL).await;
        let utils = Utils::new(rig.services());
        let body =
            json!({ "model": "previewed", "messages": [{ "role": "user", "content": "hi" }] });

        let refused = utils
            .transform_request(&unauthenticated(&rig, body.clone()))
            .await
            .unwrap_err();
        assert!(matches!(
            refused,
            AppError::Auth(AuthError::Unauthenticated)
        ));
        let refused = utils
            .supported_params(&unauthenticated(&rig, json!({})), "previewed")
            .await
            .unwrap_err();
        assert!(matches!(
            refused,
            AppError::Auth(AuthError::Unauthenticated)
        ));

        let preview = utils
            .transform_request(&rig.inbound(body, &[]))
            .await
            .unwrap()
            .answer;
        assert_eq!(preview.protocol, "chat");
        assert_eq!(preview.bridge, None);
        assert_eq!(preview.upstream_model, PRICED_MODEL);
        let shown = serde_json::to_string(&preview).unwrap();
        assert!(!shown.contains("127.0.0.1"));
        assert!(!shown.contains("upstream-test-key"));

        let unknown = utils
            .transform_request(&rig.inbound(json!({ "model": "missing", "messages": [] }), &[]))
            .await
            .unwrap_err();
        assert!(matches!(unknown, AppError::ModelNotFound));
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_supported_params_is_the_intersection_inside_the_union() {
    bounded(async {
        let mut rig = Rig::open("utils_params", limited(100)).await;
        group_of(&mut rig, "tabled", TOKENIZING, "mistral-small-latest").await;
        let utils = Utils::new(rig.services());
        let table = utils
            .supported_params(&rig.inbound(json!({}), &[]), "tabled")
            .await
            .unwrap()
            .answer;
        assert_eq!(table.model, "tabled");
        let union: BTreeSet<_> = table.union.iter().collect();
        assert!(table.intersection.iter().all(|name| union.contains(name)));
        assert!(!table.union.is_empty());
        assert_eq!(table.unsupported_params, "reject");
        rig.close().await;
    })
    .await;
}

async fn principal(rig: &Rig) -> Arc<Principal> {
    let services = rig.services();
    let auth: &Api = &services.auth;
    auth.authenticate_inference(
        Some(&Credentials::Bearer(rig.key_secret().clone())),
        &RequestContext {
            peer: [127, 0, 0, 1].into(),
            client_ip: [127, 0, 0, 1].into(),
            route: "/utils/model_info".to_owned(),
            trusted_peer: false,
            identity_headers: std::collections::BTreeMap::new(),
            method: "POST".to_owned(),
            webhook_headers: std::collections::BTreeMap::new(),
        },
    )
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_model_info_hides_upstream_url_and_credentials() {
    bounded(async {
        let mut rig = Rig::open("utils_model_info", limited(100)).await;
        group_of(&mut rig, "described", STUB, PRICED_MODEL).await;
        let models = Models::new(
            rig.services().snapshot.clone(),
            Arc::new(PgDiscoveryRepo::new(rig.pools())),
            Arc::new(SystemClock),
        );
        let p = principal(&rig).await;
        let one = models.get(&p, "described", true).await.unwrap();
        let all = models.list(&p, true).await.unwrap();
        for shown in [
            serde_json::to_string(&one).unwrap(),
            serde_json::to_string(&all).unwrap(),
        ] {
            assert!(shown.contains("described"));
            assert!(!shown.contains("127.0.0.1"));
            assert!(!shown.contains("upstream-test-key") && !shown.contains("base_url"));
        }
        rig.close().await;
    })
    .await;
}
