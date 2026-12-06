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
    Direction, GuardrailInput, ImageRef, InlineImage, RequestFacts, TextPath, TextRef,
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

pub(super) fn bedrock_config(vendor: &FakeGuardrailVendor) -> Value {
    json!({
        "allow_insecure_http": true,
        "guardrail_id": "abc123def",
        "guardrail_version": "7",
        "region": REGION,
        "api_base": vendor.base().unwrap().to_string(),
    })
}

pub(super) fn guardrail(config: Value, secrets: &[(&str, &str)]) -> ResolvedGuardrail {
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

pub(super) fn static_keys() -> Vec<(&'static str, &'static str)> {
    vec![("access_key_id", ACCESS), ("secret_access_key", SECRET)]
}

pub(super) async fn run(
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    egress: &dyn Egress,
    direction: Direction,
    mode: Mode,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    run_metered(
        driver,
        cfg,
        egress,
        direction,
        mode,
        texts,
        &UnitMeter::default(),
    )
    .await
}

pub(super) async fn run_metered(
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    egress: &dyn Egress,
    direction: Direction,
    mode: Mode,
    texts: &[&str],
    units: &UnitMeter,
) -> Result<Verdict, DriverFailure> {
    run_as(
        driver,
        cfg,
        egress,
        (direction, mode),
        texts,
        (&RequestFacts::default(), units),
    )
    .await
}

pub(super) async fn run_as(
    driver: &dyn GuardrailDriver,
    cfg: &ResolvedGuardrail,
    egress: &dyn Egress,
    (direction, mode): (Direction, Mode),
    texts: &[&str],
    (request, units): (&RequestFacts, &UnitMeter),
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
        request,
        now: jiff::Timestamp::now(),
        units,
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    driver.check(&cx).await
}

pub(super) fn loopback(vendor: &FakeGuardrailVendor) -> Arc<dyn Egress> {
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

fn blocks(request: &litellm_test_suite::fake_guardrail_vendor::Received) -> Vec<String> {
    let body: Value = serde_json::from_slice(&request.body).unwrap();
    body["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["text"]["text"].as_str().unwrap().to_owned())
        .collect()
}

fn usage(content: u64, sensitive: u64) -> Value {
    json!({ "contentPolicyUnits": content, "sensitiveInformationPolicyUnits": sensitive })
}

#[tokio::test]
async fn bedrock_large_content_is_chunked_and_units_are_summed() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(
        json!({ "action": "NONE", "usage": usage(2, 1) }),
    ));
    let mut config = bedrock_config(&vendor);
    config["max_chunk_chars"] = json!(100);
    let cfg = guardrail(config, &static_keys());
    let meter = UnitMeter::default();
    let long = "a".repeat(250);
    let short = ["b".repeat(40), "c".repeat(40), "d".repeat(40)];
    let verdict = run_metered(
        &BedrockDriver::new(),
        &cfg,
        loopback(&vendor).as_ref(),
        Direction::Request,
        Mode::PreCall,
        &[
            long.as_str(),
            short[0].as_str(),
            short[1].as_str(),
            short[2].as_str(),
        ],
        &meter,
    )
    .await
    .unwrap();
    assert!(matches!(verdict, Verdict::Allow));
    let sent: Vec<Vec<String>> = vendor.requests().iter().map(blocks).collect();
    assert!(
        sent.iter()
            .all(|call| call.iter().map(|b| b.chars().count()).sum::<usize>() <= 100),
        "no call carries more than the bound: {sent:?}"
    );
    let flat: String = sent.iter().flatten().cloned().collect();
    assert_eq!(
        flat,
        format!("{long}{}{}{}", short[0], short[1], short[2]),
        "every character is sent once, in order"
    );
    assert!(sent.len() >= 4, "{sent:?}");
    let units = meter.take();
    let total = |name: &str| {
        units
            .iter()
            .find(|(unit, _)| unit.as_str() == name)
            .map(|(_, count)| *count)
    };
    let calls = u64::try_from(sent.len()).unwrap();
    assert_eq!(total("contentPolicyUnits"), Some(2 * calls));
    assert_eq!(total("sensitiveInformationPolicyUnits"), Some(calls));
    assert_eq!(
        total("wordPolicyUnits"),
        Some(0),
        "an unused unit is reported as zero"
    );
}

#[tokio::test]
async fn a_chunk_bound_outside_the_allowed_range_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for bad in [json!(0), json!(99), json!(1_000_001), json!("many")] {
        let mut config = bedrock_config(&vendor);
        config["max_chunk_chars"] = bad.clone();
        let cfg = guardrail(config, &static_keys());
        assert!(BedrockDriver::new().validate(&cfg).await.is_err(), "{bad}");
    }
}

#[tokio::test]
async fn the_units_the_driver_meters_are_all_priced_by_the_catalog_entry_it_names() {
    let cfg = guardrail(json!({}), &static_keys());
    let metering = BedrockDriver::new().metering(&cfg).metered().unwrap();
    let catalog: Value = serde_json::from_str(
        &std::fs::read_to_string(
            litellm_test_suite::workspace_root()
                .join("crates/infra-catalog/data/model_prices_and_context_window.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let entry = &catalog[format!("{}/{}", metering.provider, metering.model)];
    assert_eq!(entry["mode"], "guardrail");
    let priced = entry["guardrail_cost_per_unit"].as_object().unwrap();
    assert!(metering.in_spend);
    assert_eq!(metering.units.len(), priced.len());
    for rule in &metering.units {
        assert!(
            priced.contains_key(rule.unit.as_str()),
            "{}",
            rule.unit.as_str()
        );
    }
}

fn anonymized(output: &str) -> Value {
    json!({
        "action": "GUARDRAIL_INTERVENED",
        "assessments": [{ "sensitiveInformationPolicy": {
            "piiEntities": [{ "action": "ANONYMIZED", "detected": true, "type": "NAME", "match": "Bob" }],
            "regexes": [] } }],
        "outputs": [{ "text": output }],
    })
}

async fn mode_run(
    vendor: &FakeGuardrailVendor,
    mode: Mode,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    let cfg = guardrail(bedrock_config(vendor), &static_keys());
    run(
        &BedrockDriver::new(),
        &cfg,
        loopback(vendor).as_ref(),
        Direction::Request,
        mode,
        texts,
    )
    .await
}

#[tokio::test]
async fn bedrock_anonymized_output_becomes_modify_within_positions() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(anonymized("hello {NAME}")));
    let Ok(Verdict::Modify(edits)) = mode_run(&vendor, Mode::PreCall, &["hello Bob"]).await else {
        panic!("an anonymizing intervention rewrites the text");
    };
    assert_eq!(edits.texts.len(), 1);
    assert_eq!(edits.texts[0].path.as_str(), "/messages/0/content");
    assert_eq!(edits.texts[0].replacement, "hello {NAME}");

    let Ok(Verdict::Modify(edits)) = mode_run(&vendor, Mode::PostCall, &["hello Bob"]).await else {
        panic!("the answer of the model is rewritten the same way");
    };
    assert_eq!(edits.texts[0].replacement, "hello {NAME}");
}

#[tokio::test]
async fn an_anonymizing_intervention_is_only_flagged_where_nothing_can_be_edited() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(anonymized("hello {NAME}")));
    assert!(matches!(
        mode_run(&vendor, Mode::DuringCall, &["hello Bob"]).await,
        Ok(Verdict::Flag(_))
    ));
}

#[tokio::test]
async fn whatever_is_not_plainly_anonymized_blocks() {
    for (label, answer) in [
        (
            "a blocked entity beside an anonymized one",
            json!({ "action": "GUARDRAIL_INTERVENED", "outputs": [{ "text": "x" }],
                "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
                    { "action": "ANONYMIZED", "detected": true },
                    { "action": "BLOCKED", "detected": true }] } }] }),
        ),
        (
            "an action the reference does not list",
            json!({ "action": "GUARDRAIL_INTERVENED", "outputs": [{ "text": "x" }],
                "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
                    { "action": "REDACTED", "detected": true }] } }] }),
        ),
        (
            "another policy that blocked",
            json!({ "action": "GUARDRAIL_INTERVENED", "outputs": [{ "text": "x" }],
                "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
                    { "action": "ANONYMIZED", "detected": true }] },
                  "topicPolicy": { "topics": [{ "action": "BLOCKED", "detected": true }] } }] }),
        ),
        (
            "no assessment at all",
            json!({ "action": "GUARDRAIL_INTERVENED", "outputs": [{ "text": "x" }] }),
        ),
        (
            "outputs that do not line up with the blocks sent",
            json!({ "action": "GUARDRAIL_INTERVENED",
                "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
                    { "action": "ANONYMIZED", "detected": true }] } }],
                "outputs": [{ "text": "one" }, { "text": "two" }] }),
        ),
        (
            "outputs that are not text",
            json!({ "action": "GUARDRAIL_INTERVENED",
                "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
                    { "action": "ANONYMIZED", "detected": true }] } }],
                "outputs": [{ "image": "x" }] }),
        ),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Json(answer));
        assert!(
            matches!(
                mode_run(&vendor, Mode::PreCall, &["hello Bob"]).await,
                Ok(Verdict::Block(_))
            ),
            "{label}"
        );
    }
}

#[tokio::test]
async fn an_anonymized_long_text_is_rebuilt_from_its_chunks_and_a_block_stops_the_rest() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(anonymized("A")));
    vendor.then(Behavior::Json(json!({ "action": "NONE" })));
    vendor.then(Behavior::Json(anonymized("C")));
    let mut config = bedrock_config(&vendor);
    config["max_chunk_chars"] = json!(100);
    let cfg = guardrail(config, &static_keys());
    let text = "x".repeat(250);
    let Ok(Verdict::Modify(edits)) = run(
        &BedrockDriver::new(),
        &cfg,
        loopback(&vendor).as_ref(),
        Direction::Request,
        Mode::PreCall,
        &[text.as_str()],
    )
    .await
    else {
        panic!("anonymized chunks rewrite the text");
    };
    assert_eq!(
        edits.texts[0].replacement,
        format!("A{}C", "x".repeat(100)),
        "a chunk that was not touched keeps its text"
    );

    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(json!({ "action": "GUARDRAIL_INTERVENED",
        "assessments": [{ "contentPolicy": { "filters": [{ "action": "BLOCKED" }] } }] })));
    let mut config = bedrock_config(&vendor);
    config["max_chunk_chars"] = json!(100);
    let cfg = guardrail(config, &static_keys());
    let verdict = run(
        &BedrockDriver::new(),
        &cfg,
        loopback(&vendor).as_ref(),
        Direction::Request,
        Mode::PreCall,
        &[text.as_str()],
    )
    .await
    .unwrap();
    assert!(matches!(verdict, Verdict::Block(_)));
    assert_eq!(
        vendor.requests().len(),
        1,
        "after a block the other chunks are not sent"
    );
}

#[tokio::test]
async fn a_request_that_needs_more_calls_than_the_bound_makes_none() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let mut config = bedrock_config(&vendor);
    config["max_chunk_chars"] = json!(100);
    config["max_calls_per_request"] = json!(2);
    let cfg = guardrail(config, &static_keys());
    let check = |text: String| {
        let cfg = &cfg;
        let vendor = &vendor;
        async move {
            run(
                &BedrockDriver::new(),
                cfg,
                loopback(vendor).as_ref(),
                Direction::Request,
                Mode::PreCall,
                &[text.as_str()],
            )
            .await
        }
    };
    assert!(matches!(check("x".repeat(200)).await, Ok(Verdict::Allow)));
    assert_eq!(vendor.requests().len(), 2);
    assert!(matches!(
        check("x".repeat(201)).await,
        Err(DriverFailure::Error)
    ));
    assert_eq!(vendor.requests().len(), 2);
    for bad in [json!(0), json!(1001)] {
        let mut config = bedrock_config(&vendor);
        config["max_calls_per_request"] = bad;
        let cfg = guardrail(config, &static_keys());
        assert!(BedrockDriver::new().validate(&cfg).await.is_err());
    }
}

fn inline(media_type: &str, base64: &str) -> ImageRef {
    ImageRef {
        path: TextPath::new("/messages/0/content/1"),
        media_type: Some(media_type.to_owned()),
        size_bytes: Some(3),
        content: InlineImage::new(media_type, base64),
    }
}

fn unreadable(media_type: &str) -> ImageRef {
    ImageRef {
        content: None,
        ..inline(media_type, "QUJD")
    }
}

fn with_images_declared(vendor: &FakeGuardrailVendor, declared: bool) -> ResolvedGuardrail {
    let mut config = bedrock_config(vendor);
    if declared {
        config["data_categories"] = json!(["images"]);
    }
    guardrail(config, &static_keys())
}

async fn bedrock_images(
    cfg: &ResolvedGuardrail,
    vendor: &FakeGuardrailVendor,
    images: Vec<ImageRef>,
    units: &UnitMeter,
) -> Result<Verdict, DriverFailure> {
    let input = GuardrailInput {
        direction: Direction::Request,
        texts: Vec::new(),
        images,
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let egress = loopback(vendor);
    let cx = GuardrailCx {
        cfg,
        mode: Mode::PreCall,
        input: &input,
        egress: egress.as_ref(),
        models: &NoModels,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::now(),
        units,
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    BedrockDriver::new().check(&cx).await
}

#[tokio::test]
async fn an_image_of_an_instance_that_declares_images_is_sent_as_an_image_block() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({
        "action": "NONE",
        "usage": { "contentPolicyImageUnits": 2 }
    })));
    let cfg = with_images_declared(&vendor, true);
    let meter = UnitMeter::default();
    let verdict = bedrock_images(
        &cfg,
        &vendor,
        vec![inline("image/png", "QUJD"), inline("IMAGE/JPEG", "REVG")],
        &meter,
    )
    .await;
    assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
    let sent = vendor.requests();
    assert_eq!(sent.len(), 1, "two images fit one call");
    let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
    assert_eq!(body["source"], "INPUT");
    assert_eq!(
        body["content"],
        json!([
            { "image": { "format": "png", "source": { "bytes": "QUJD" } } },
            { "image": { "format": "jpeg", "source": { "bytes": "REVG" } } },
        ])
    );
    let units = meter.take();
    assert_eq!(
        units
            .iter()
            .find(|(unit, _)| unit.as_str() == "contentPolicyImageUnits")
            .map(|(_, count)| *count),
        Some(2),
        "the image units the vendor billed are reported"
    );
}

#[tokio::test]
async fn more_than_twenty_images_are_sent_in_calls_of_twenty() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let cfg = with_images_declared(&vendor, true);
    let images = (0..25).map(|_| inline("image/png", "QUJD")).collect();
    let verdict = bedrock_images(&cfg, &vendor, images, &UnitMeter::default()).await;
    assert!(matches!(verdict, Ok(Verdict::Allow)), "{verdict:?}");
    let counts: Vec<usize> = vendor
        .requests()
        .iter()
        .map(|call| {
            let body: Value = serde_json::from_slice(&call.body).unwrap();
            body["content"].as_array().unwrap().len()
        })
        .collect();
    assert_eq!(counts, vec![20, 5], "every image is sent once");
}

#[tokio::test]
async fn an_intervention_on_an_image_blocks_even_when_it_only_anonymized() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({
        "action": "GUARDRAIL_INTERVENED",
        "assessments": [{ "sensitiveInformationPolicy": { "piiEntities": [
            { "type": "EMAIL", "action": "ANONYMIZED" }] } }],
        "outputs": [{ "text": "x" }]
    })));
    let cfg = with_images_declared(&vendor, true);
    let verdict = bedrock_images(
        &cfg,
        &vendor,
        vec![inline("image/png", "QUJD")],
        &UnitMeter::default(),
    )
    .await;
    assert!(matches!(verdict, Ok(Verdict::Block(_))), "{verdict:?}");
}

#[tokio::test]
async fn an_image_that_cannot_be_shown_to_the_vendor_fails_closed_without_a_call() {
    let cases = [
        (
            "the instance does not declare the images category",
            false,
            vec![inline("image/png", "QUJD")],
        ),
        (
            "the request does not carry the bytes inline",
            true,
            vec![unreadable("image/png")],
        ),
        (
            "a format the API does not take",
            true,
            vec![inline("image/webp", "QUJD")],
        ),
        (
            "one unreadable image among readable ones",
            true,
            vec![inline("image/png", "QUJD"), unreadable("image/jpeg")],
        ),
    ];
    for (name, declared, images) in cases {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Json(json!({ "action": "NONE" })));
        let cfg = with_images_declared(&vendor, declared);
        let verdict = bedrock_images(&cfg, &vendor, images, &UnitMeter::default()).await;
        assert_eq!(verdict.unwrap_err(), DriverFailure::Error, "{name}");
        assert!(vendor.requests().is_empty(), "{name}: nothing was sent");
    }
}

#[tokio::test]
async fn images_beyond_the_calls_an_instance_may_make_fail_closed_before_the_first_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({ "action": "NONE" })));
    let mut config = bedrock_config(&vendor);
    config["data_categories"] = json!(["images"]);
    config["max_calls_per_request"] = json!(1);
    let cfg = guardrail(config, &static_keys());
    let images = (0..21).map(|_| inline("image/png", "QUJD")).collect();
    let verdict = bedrock_images(&cfg, &vendor, images, &UnitMeter::default()).await;
    assert_eq!(verdict.unwrap_err(), DriverFailure::Error);
    assert!(vendor.requests().is_empty());
}
