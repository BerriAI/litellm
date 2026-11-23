//! The cloud vendor drivers (plan Task 50, design §8.20.5, §8.20.10) against the local fake
//! vendor: the request each driver builds, how it signs it, how it reads the answer and what it
//! refuses to be configured with. Endpoints and scopes come from what the driver declares, the
//! assertions are about our invariants.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, RequestFacts, TextPath, TextRef,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_cloud::bedrock::BedrockDriver;
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller,
    ResolvedGuardrail, UnitMeter,
};
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior, FakeGuardrailVendor, LoopbackEgressProvider,
};
use litellm_test_suite::sigv4::{SigV4Credentials, SignedRequest, verify};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

const REGION: &str = "test-region-1";
const ACCESS: &str = "AKIATESTONLY000000";
const SECRET: &str = "test-secret-key-not-a-real-credential";

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

fn bedrock_config(vendor: &FakeGuardrailVendor) -> Value {
    json!({
        "guardrail_id": "abc123def",
        "guardrail_version": "7",
        "region": REGION,
        "api_base": vendor.base().unwrap().to_string(),
    })
}

fn guardrail(config: Value, secrets: &[(&str, &str)]) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(1, 1)),
        driver: "bedrock".to_owned(),
        config,
        secrets: secrets
            .iter()
            .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn static_keys() -> Vec<(&'static str, &'static str)> {
    vec![("access_key_id", ACCESS), ("secret_access_key", SECRET)]
}

async fn run(
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    egress: &dyn Egress,
    direction: Direction,
    mode: Mode,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    let input = GuardrailInput {
        direction,
        texts: texts
            .iter()
            .enumerate()
            .map(|(i, text)| TextRef {
                path: TextPath::new(format!("/messages/{i}/content")),
                text: (*text).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let cx = GuardrailCx {
        cfg,
        mode,
        input: &input,
        egress,
        models: &NoModels,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::now(),
        units: &UnitMeter::default(),
    };
    driver.check(&cx).await
}

fn loopback(vendor: &FakeGuardrailVendor) -> Arc<dyn Egress> {
    LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, &vendor.base().unwrap(), None)
        .unwrap()
}

async fn bedrock(vendor: &FakeGuardrailVendor, texts: &[&str]) -> Result<Verdict, DriverFailure> {
    let cfg = guardrail(bedrock_config(vendor), &static_keys());
    run(
        &BedrockDriver::new(),
        &cfg,
        loopback(vendor).as_ref(),
        Direction::Request,
        Mode::PreCall,
        texts,
    )
    .await
}

#[tokio::test]
async fn sigv4_validates_in_the_fake_vendor_with_static_test_credentials() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    assert!(matches!(
        bedrock(&vendor, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
    let seen = vendor.requests().remove(0);
    let authorization = seen.headers["authorization"].to_str().unwrap().to_owned();
    let scope: Vec<&str> = authorization
        .split("Credential=")
        .nth(1)
        .and_then(|rest| rest.split(',').next())
        .unwrap()
        .split('/')
        .collect();
    let credentials = SigV4Credentials {
        access_key: ACCESS.to_owned(),
        secret_key: SECRET.to_owned(),
        region: REGION.to_owned(),
        service: scope[3].to_owned(),
    };
    verify(
        &credentials,
        &SignedRequest {
            method: "POST",
            uri: &seen.path,
            headers: &seen.headers,
            body: &seen.body,
        },
    )
    .unwrap();
    let wrong = SigV4Credentials {
        secret_key: "another-secret".to_owned(),
        ..credentials
    };
    assert!(
        verify(
            &wrong,
            &SignedRequest {
                method: "POST",
                uri: &seen.path,
                headers: &seen.headers,
                body: &seen.body,
            },
        )
        .is_err(),
        "the signature is bound to the secret key"
    );
    assert!(!authorization.contains(SECRET), "the secret never travels");
}

#[tokio::test]
async fn the_request_names_the_guardrail_and_carries_the_texts_as_blocks() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    bedrock(&vendor, &["first text", "second text"])
        .await
        .unwrap();
    let seen = vendor.requests().remove(0);
    assert!(
        seen.path.contains("abc123def") && seen.path.contains("/7/"),
        "{}",
        seen.path
    );
    assert!(seen.path.ends_with("/apply"), "{}", seen.path);
    let body: Value = serde_json::from_slice(&seen.body).unwrap();
    assert_eq!(body["source"], "INPUT");
    assert_eq!(body["content"][0]["text"]["text"], "first text");
    assert_eq!(body["content"][1]["text"]["text"], "second text");

    let cfg = guardrail(bedrock_config(&vendor), &static_keys());
    run(
        &BedrockDriver::new(),
        &cfg,
        loopback(&vendor).as_ref(),
        Direction::Response,
        Mode::PostCall,
        &["an answer"],
    )
    .await
    .unwrap();
    let body: Value = serde_json::from_slice(&vendor.requests()[1].body).unwrap();
    assert_eq!(
        body["source"], "OUTPUT",
        "what the model said is the output"
    );
}

#[tokio::test]
async fn a_guardrail_arn_stays_one_path_segment() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let mut config = bedrock_config(&vendor);
    config["guardrail_id"] =
        json!("arn:aws:bedrock:test-region-1:123456789012:guardrail/abc123def");
    let cfg = guardrail(config, &static_keys());
    run(
        &BedrockDriver::new(),
        &cfg,
        loopback(&vendor).as_ref(),
        Direction::Request,
        Mode::PreCall,
        &["x"],
    )
    .await
    .unwrap();
    let path = vendor.requests().remove(0).path;
    assert!(path.contains("%3A") && path.contains("%2F"), "{path}");
    assert_eq!(path.matches("/version/").count(), 1, "{path}");
}

#[tokio::test]
async fn the_vendor_answer_decides_and_anything_else_fails_closed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "GUARDRAIL_INTERVENED",
        "actionReason": "private words the caller never sees", "outputs": [{ "text": "x" }] })));
    let Ok(Verdict::Block(blocked)) = bedrock(&vendor, &["bad"]).await else {
        panic!("an intervention blocks");
    };
    assert!(
        !blocked.reason.contains("private words"),
        "the vendor's text is not repeated"
    );

    for (behavior, expected) in [
        (
            Behavior::Json(json!({ "action": "SOMETHING_NEW" })),
            DriverFailure::Error,
        ),
        (Behavior::Json(json!({})), DriverFailure::Error),
        (
            Behavior::Json(json!(["not an object"])),
            DriverFailure::Error,
        ),
        (Behavior::Raw(b"not json".to_vec()), DriverFailure::Error),
        (Behavior::Status(403), DriverFailure::Error),
        (Behavior::Status(429), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
        (Behavior::Truncated, DriverFailure::Unreachable),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(behavior.clone());
        assert_eq!(
            bedrock(&vendor, &["text"]).await.unwrap_err(),
            expected,
            "{behavior:?}"
        );
    }
}

#[tokio::test]
async fn an_empty_input_is_allowed_without_calling_the_vendor() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    assert!(matches!(
        bedrock(&vendor, &["", ""]).await,
        Ok(Verdict::Allow)
    ));
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn bedrock_config_refuses_what_it_cannot_sign_for() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let good = bedrock_config(&vendor);
    let driver = BedrockDriver::new();
    let refused = |config: Value, secrets: Vec<(&'static str, &'static str)>| {
        let cfg = guardrail(config, &secrets);
        let driver = &driver;
        async move { driver.validate(&cfg).await.is_err() }
    };
    assert!(!refused(good.clone(), static_keys()).await);
    let with = |key: &str, value: Value| {
        let mut config = good.clone();
        config[key] = value;
        config
    };
    for (what, config) in [
        ("empty id", with("guardrail_id", json!(""))),
        ("upper case id", with("guardrail_id", json!("ABC"))),
        ("path in id", with("guardrail_id", json!("abc/../x"))),
        ("version zero", with("guardrail_version", json!("0"))),
        ("version word", with("guardrail_version", json!("latest"))),
        ("region with dots", with("region", json!("a.b"))),
        ("region too long", with("region", json!("a".repeat(33)))),
        ("api_base not a url", with("api_base", json!("nonsense"))),
        ("api_base scheme", with("api_base", json!("file:///etc"))),
        (
            "unknown key",
            with("role_arn", json!("arn:aws:iam::1:role/x")),
        ),
    ] {
        assert!(refused(config, static_keys()).await, "{what}");
    }
    assert!(
        refused(good.clone(), vec![]).await,
        "no keys means no host identity fallback"
    );
    assert!(refused(good.clone(), vec![("access_key_id", ACCESS)]).await);
    assert!(
        refused(
            good.clone(),
            vec![("access_key_id", ""), ("secret_access_key", SECRET)]
        )
        .await
    );
    let mut with_token = static_keys();
    with_token.push(("session_token", "test-session-token"));
    assert!(!refused(good, with_token).await);
}
