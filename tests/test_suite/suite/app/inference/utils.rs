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
use litellm_domain::controls::ControlError;
use litellm_domain::controls::rules::{Capability, ControlRule};
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::tokenizer::Tokenizer;
use serde_json::{Value, json};

use super::count_tokens::limited;
use super::rig::{Api, Rig, STUB, STUB_MESSAGES, STUB_RESPONSES, TOKENIZING, closed_base};
use super::stream::quick;
use super::success::PRICED_MODEL;
use crate::support::bounded;

fn grant_transform_debug(rig: &Rig) {
    rig.caps
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(Capability::TransformDebug);
}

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
        grant_transform_debug(&rig);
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

const MESSAGES_MODEL: &str = "anthropic.claude-3-5-haiku-20241022-v1:0";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_transform_request_is_refused_without_the_transform_debug_capability() {
    bounded(async {
        let mut rig = Rig::open("utils_transform_gate", limited(100)).await;
        group_of(&mut rig, "gated", STUB, PRICED_MODEL).await;
        let utils = Utils::new(rig.services());
        let body = json!({ "model": "gated", "messages": [{ "role": "user", "content": "hi" }] });

        let refused = utils
            .transform_request(&rig.inbound(body.clone(), &[]))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &refused,
                AppError::Control(ControlError::NotPermitted { rule, .. })
                    if *rule == ControlRule::Capability(Capability::TransformDebug)
            ),
            "{refused:?}"
        );
        assert_eq!(
            rig.stack.operations().await,
            0,
            "a refused preview counts nothing"
        );

        // The other utils endpoints stay open to any inference key.
        assert!(
            utils
                .supported_params(&rig.inbound(json!({}), &[]), "gated")
                .await
                .is_ok()
        );

        // An unrelated capability does not open it; the one named does.
        rig.caps
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(Capability::Mock);
        assert!(
            utils
                .transform_request(&rig.inbound(body.clone(), &[]))
                .await
                .is_err()
        );
        grant_transform_debug(&rig);
        assert!(
            utils
                .transform_request(&rig.inbound(body, &[]))
                .await
                .is_ok()
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn utils_transform_request_previews_chat_and_bridged_requests_without_secrets() {
    bounded(async {
        let mut rig = Rig::open("utils_transform_bridged", limited(100)).await;
        group_of(&mut rig, "native-chat", STUB, PRICED_MODEL).await;
        group_of(&mut rig, "via-messages", STUB_MESSAGES, MESSAGES_MODEL).await;
        group_of(&mut rig, "via-responses", STUB_RESPONSES, PRICED_MODEL).await;
        grant_transform_debug(&rig);
        let utils = Utils::new(rig.services());
        let request = |model: &str| {
            json!({
                "model": model,
                "max_tokens": 64,
                "messages": [
                    { "role": "system", "content": "be brief" },
                    { "role": "user", "content": "hi" }
                ]
            })
        };

        let chat = utils
            .transform_request(&rig.inbound(request("native-chat"), &[]))
            .await
            .unwrap()
            .answer;
        assert_eq!((chat.bridge, chat.target_protocol), (None, "chat"));
        assert_eq!(chat.body["model"], PRICED_MODEL);
        assert!(chat.body["messages"].to_string().contains("hi"));

        let messages = utils
            .transform_request(&rig.inbound(request("via-messages"), &[]))
            .await
            .unwrap()
            .answer;
        assert_eq!(messages.bridge, Some("b1"));
        assert_eq!(messages.target_protocol, "messages");
        assert_eq!(messages.body["model"], MESSAGES_MODEL);
        assert_eq!(messages.body["max_tokens"], 64);
        assert!(
            messages.body["system"].to_string().contains("be brief"),
            "the bridge moves the system turn"
        );
        assert!(messages.body["messages"].is_array());

        let responses = utils
            .transform_request(&rig.inbound(request("via-responses"), &[]))
            .await
            .unwrap()
            .answer;
        assert_eq!(responses.bridge, Some("b2"));
        assert_eq!(responses.target_protocol, "responses");
        assert_eq!(responses.body["model"], PRICED_MODEL);

        // A field the bridge cannot carry is reported, or refused, exactly as the pipeline would.
        let mut odd = request("via-messages");
        odd["n"] = json!(2);
        let refused = utils
            .transform_request(&rig.inbound(odd, &[]))
            .await
            .unwrap_err();
        assert!(matches!(refused, AppError::Bridge(_)), "{refused:?}");

        for preview in [&chat, &messages, &responses] {
            let shown = serde_json::to_string(preview).unwrap();
            assert!(!shown.contains("127.0.0.1"), "{shown}");
            assert!(!shown.contains("upstream-test-key"), "{shown}");
            assert!(
                !shown.contains("base_url") && !shown.contains("authorization"),
                "{shown}"
            );
        }
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}
