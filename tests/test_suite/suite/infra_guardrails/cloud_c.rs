//! The Google and Microsoft cloud drivers (plan Task 51, design §8.20.10) against the local fake
//! vendor: the request each driver builds, how it reads the answer and what it refuses to be
//! configured with. Request shapes follow the public references (Model Armor
//! `sanitizeUserPrompt`, Cloud Natural Language `moderateText`, Microsoft Graph `processContent`
//! and `protectionScopes/compute`, read 2026-11-21 and 2026-11-24). The assertions are about our
//! invariants: which credential goes out, when a request is blocked, that an answer we cannot
//! read never allows, and that every character of a long text is checked.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, RequestFacts};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_cloud::google_text::GoogleTextModerationDriver;
use litellm_infra_guardrails_cloud::model_armor::ModelArmorDriver;
use litellm_infra_guardrails_cloud::purview::MicrosoftPurviewDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail, UnitMeter};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor, Received};
use serde_json::{Value, json};

use super::cloud_a::{guardrail, loopback, run, run_as};

const TOKEN: &str = "test-only-access-token";
const CLIENT: &str = "11111111-2222-3333-4444-555555555555";
const USER: &str = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
const ARMOR_PATH: &str =
    "v1/projects/test-project/locations/test-location/templates/Test_Template-1";

/// The path a request to `rest` has on the fake vendor, whose base carries a path of its own.
fn at(vendor: &FakeGuardrailVendor, rest: &str) -> String {
    format!(
        "{}/{rest}",
        vendor.base().unwrap().path().trim_end_matches('/')
    )
}

fn with_extra(mut config: Value, extra: &Value) -> Value {
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

fn base(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        json!({
            "api_base": vendor.base().unwrap().to_string(),
            "allow_insecure_http": true,
        }),
        extra,
    )
}

fn armor_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(
            json!({
                "project_id": "test-project",
                "location": "test-location",
                "template_id": "Test_Template-1",
            }),
            extra,
        ),
    )
}

fn purview_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(
            json!({ "client_id": CLIENT, "user_object_id": USER }),
            extra,
        ),
    )
}

fn token(config: Value) -> ResolvedGuardrail {
    guardrail(config, &[("bearer_token", TOKEN)])
}

pub(super) fn drivers(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(ModelArmorDriver::new()),
            token(armor_config(vendor, extra)),
        ),
        (
            Box::new(GoogleTextModerationDriver::new()),
            token(base(vendor, extra)),
        ),
        (
            Box::new(MicrosoftPurviewDriver::new()),
            token(purview_config(vendor, extra)),
        ),
    ]
}

fn body(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

async fn check(
    driver: &dyn GuardrailDriver,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    direction: Direction,
    mode: Mode,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    run(
        driver,
        cfg,
        loopback(vendor).as_ref(),
        direction,
        mode,
        texts,
    )
    .await
}

async fn armored(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    check(
        &ModelArmorDriver::new(),
        vendor,
        cfg,
        Direction::Request,
        Mode::PreCall,
        texts,
    )
    .await
}

fn armor_answer(filters: &Value, overall: &str) -> Value {
    json!({ "sanitizationResult": {
        "filterMatchState": overall,
        "invocationResult": "SUCCESS",
        "filterResults": filters,
    } })
}

fn rai(state: &str) -> Value {
    json!({ "rai": { "raiFilterResult": {
        "executionState": "EXECUTION_SUCCESS", "matchState": state } } })
}

fn armor_clean() -> Value {
    armor_answer(&rai("NO_MATCH_FOUND"), "NO_MATCH_FOUND")
}

fn deidentified(text: Option<&str>) -> Value {
    let mut result = json!({ "executionState": "EXECUTION_SUCCESS", "matchState": "MATCH_FOUND" });
    if let Some(text) = text {
        result["data"] = json!({ "text": text });
    }
    json!({ "sdp": { "sdpFilterResult": { "deidentifyResult": result } } })
}

#[tokio::test]
async fn model_armor_sends_the_prompt_or_the_response_to_the_operation_of_its_direction() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(armor_clean()));
    let cfg = token(armor_config(&vendor, &json!({})));
    let driver = ModelArmorDriver::new();
    for (direction, mode) in [
        (Direction::Request, Mode::PreCall),
        (Direction::Response, Mode::PostCall),
    ] {
        check(&driver, &vendor, &cfg, direction, mode, &["hello"])
            .await
            .unwrap();
    }
    let seen = vendor.requests();
    assert_eq!(
        seen[0].path,
        at(&vendor, &format!("{ARMOR_PATH}:sanitizeUserPrompt"))
    );
    assert_eq!(
        body(&seen[0]),
        json!({ "userPromptData": { "text": "hello" } })
    );
    assert_eq!(
        seen[1].path,
        at(&vendor, &format!("{ARMOR_PATH}:sanitizeModelResponse"))
    );
    assert_eq!(
        body(&seen[1]),
        json!({ "modelResponseData": { "text": "hello" } })
    );
    for request in &seen {
        assert_eq!(
            request.headers["authorization"],
            format!("Bearer {TOKEN}").as_str()
        );
    }
}

#[tokio::test]
async fn model_armor_sanitized_text_replaces_inside_inspected_positions() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(armor_clean()));
    vendor.then(Behavior::Json(armor_answer(
        &deidentified(Some("my number is [PHONE]")),
        "MATCH_FOUND",
    )));
    let cfg = token(armor_config(&vendor, &json!({})));
    let Ok(Verdict::Modify(edits)) =
        armored(&vendor, &cfg, &["untouched", "my number is 555-0100"]).await
    else {
        panic!("a de-identified text is a rewrite");
    };
    assert_eq!(edits.texts.len(), 1, "only the text that changed is edited");
    assert_eq!(edits.texts[0].path.as_str(), "/messages/1/content");
    assert_eq!(edits.texts[0].replacement, "my number is [PHONE]");

    vendor.then(Behavior::Json(armor_answer(
        &deidentified(Some("[PHONE]")),
        "MATCH_FOUND",
    )));
    let during = check(
        &ModelArmorDriver::new(),
        &vendor,
        &cfg,
        Direction::Request,
        Mode::DuringCall,
        &["555-0100"],
    )
    .await;
    assert!(
        matches!(during, Ok(Verdict::Flag(_))),
        "a call that cannot be rewritten reports the rewrite instead of dropping it"
    );
}

#[tokio::test]
async fn a_matching_filter_blocks_unless_it_only_carries_redacted_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(armor_config(&vendor, &json!({})));
    let mut both = deidentified(Some("[X]"));
    both["rai"] = rai("MATCH_FOUND")["rai"].clone();
    let inspect = json!({ "sdp": { "sdpFilterResult": { "inspectResult": {
        "executionState": "EXECUTION_SUCCESS", "matchState": "MATCH_FOUND" } } } });
    for (answer, name) in [
        (armor_answer(&rai("MATCH_FOUND"), "MATCH_FOUND"), "rai"),
        (armor_answer(&inspect, "MATCH_FOUND"), "inspect"),
        (
            armor_answer(&deidentified(None), "MATCH_FOUND"),
            "redaction without text",
        ),
        (armor_answer(&both, "MATCH_FOUND"), "redaction and a match"),
        (
            armor_answer(&json!({}), "MATCH_FOUND"),
            "a match no filter explains",
        ),
        (
            armor_answer(&rai("MATCH_FOUND"), "NO_MATCH_FOUND"),
            "a match the summary denies",
        ),
    ] {
        vendor.always(Behavior::Json(answer));
        assert!(
            matches!(
                armored(&vendor, &cfg, &["hello"]).await,
                Ok(Verdict::Block(_))
            ),
            "{name}"
        );
    }
}

#[tokio::test]
async fn a_model_armor_answer_that_cannot_be_trusted_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(armor_config(&vendor, &json!({})));
    let skipped = json!({ "rai": { "raiFilterResult": {
        "executionState": "EXECUTION_SKIPPED", "matchState": "NO_MATCH_FOUND" } } });
    let mut partial = armor_clean();
    partial["sanitizationResult"]["invocationResult"] = json!("PARTIAL");
    let mut failed = armor_clean();
    failed["sanitizationResult"]["invocationResult"] = json!("FAILURE");
    let mut unknown_state = armor_clean();
    unknown_state["sanitizationResult"]["filterMatchState"] =
        json!("FILTER_MATCH_STATE_UNSPECIFIED");
    let mut no_summary = armor_clean();
    no_summary["sanitizationResult"]
        .as_object_mut()
        .unwrap()
        .remove("filterMatchState");
    let mut no_invocation = armor_clean();
    no_invocation["sanitizationResult"]
        .as_object_mut()
        .unwrap()
        .remove("invocationResult");
    for (answer, name) in [
        (json!({}), "empty"),
        (partial, "partial invocation"),
        (failed, "failed invocation"),
        (no_invocation, "no invocation result"),
        (unknown_state, "unspecified summary"),
        (no_summary, "no summary"),
        (armor_answer(&skipped, "NO_MATCH_FOUND"), "skipped filter"),
        (
            armor_answer(&rai("SOMETHING_ELSE"), "NO_MATCH_FOUND"),
            "odd state",
        ),
    ] {
        vendor.always(Behavior::Json(answer));
        assert_eq!(
            armored(&vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{name}"
        );
    }
}

#[tokio::test]
async fn fail_on_error_semantics_map_to_on_error() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let legacy = token(armor_config(&vendor, &json!({ "fail_on_error": false })));
    assert!(
        ModelArmorDriver::new().validate(&legacy).await.is_err(),
        "the switch is the framework's on_error, not a key of the driver"
    );
    let cfg = token(armor_config(&vendor, &json!({})));
    for (behavior, failure) in [
        (Behavior::Status(500), DriverFailure::Error),
        (Behavior::Status(429), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
        (Behavior::Raw(b"not json".to_vec()), DriverFailure::Error),
    ] {
        vendor.always(behavior);
        assert_eq!(armored(&vendor, &cfg, &["hello"]).await, Err(failure));
    }
}

#[tokio::test]
async fn model_armor_checks_a_long_text_in_full_and_a_match_stops_the_rest() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(armor_clean()));
    let cfg = token(armor_config(&vendor, &json!({ "max_chunk_chars": 100 })));
    let long = "é".repeat(250);
    armored(&vendor, &cfg, &[long.as_str(), "short"])
        .await
        .unwrap();
    let sent: Vec<String> = vendor
        .requests()
        .iter()
        .map(|r| {
            body(r)["userPromptData"]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert!(sent.iter().all(|t| t.chars().count() <= 100), "{sent:?}");
    assert_eq!(sent.concat(), format!("{long}short"));

    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.then(Behavior::Json(armor_answer(
        &rai("MATCH_FOUND"),
        "MATCH_FOUND",
    )));
    vendor.always(Behavior::Json(armor_clean()));
    let cfg = token(armor_config(&vendor, &json!({ "max_chunk_chars": 100 })));
    assert!(matches!(
        armored(&vendor, &cfg, &[long.as_str()]).await,
        Ok(Verdict::Block(_))
    ));
    assert_eq!(vendor.requests().len(), 1);
}

#[tokio::test]
async fn an_unusable_model_armor_config_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for extra in [
        json!({ "project_id": "Upper" }),
        json!({ "project_id": "a/b" }),
        json!({ "project_id": "" }),
        json!({ "template_id": "t/../x" }),
        json!({ "template_id": "t?x=1" }),
        json!({ "location": "us central" }),
        json!({ "location": "a:b" }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "max_chunk_chars": 250_001 }),
        json!({ "surprise": true }),
    ] {
        let cfg = token(armor_config(&vendor, &extra));
        assert!(
            ModelArmorDriver::new().validate(&cfg).await.is_err(),
            "{extra}"
        );
    }
    let mut missing = armor_config(&vendor, &json!({}));
    missing.as_object_mut().unwrap().remove("template_id");
    assert!(
        ModelArmorDriver::new()
            .validate(&token(missing))
            .await
            .is_err()
    );
    for key in ["api_base", "location"] {
        let mut missing = armor_config(&vendor, &json!({}));
        missing.as_object_mut().unwrap().remove(key);
        assert!(
            ModelArmorDriver::new()
                .validate(&token(missing))
                .await
                .is_err(),
            "{key} has no default: the egress is pinned to the configured origin"
        );
    }
}

fn service_account_json() -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    let key = rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048).unwrap();
    let pem = key.to_pkcs8_pem(LineEnding::LF).unwrap().to_string();
    json!({
        "type": "service_account",
        "client_email": "sa@project.iam.gserviceaccount.com",
        "private_key": pem,
        "token_uri": "https://oauth2.googleapis.com/token",
    })
    .to_string()
}

#[tokio::test]
async fn a_google_driver_takes_exactly_one_credential_and_checks_a_service_account_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let account = service_account_json();
    let configs = [armor_config(&vendor, &json!({})), base(&vendor, &json!({}))];
    let drivers: [Box<dyn GuardrailDriver>; 2] = [
        Box::new(ModelArmorDriver::new()),
        Box::new(GoogleTextModerationDriver::new()),
    ];
    for (driver, config) in drivers.iter().zip(configs) {
        let ok = |secrets: &[(&str, &str)]| guardrail(config.clone(), secrets);
        assert!(
            driver
                .validate(&ok(&[("service_account_json", account.as_str())]))
                .await
                .is_ok(),
            "{}",
            driver.name()
        );
        for secrets in [
            vec![],
            vec![("bearer_token", "")],
            vec![
                ("bearer_token", TOKEN),
                ("service_account_json", account.as_str()),
            ],
            vec![("service_account_json", "not json")],
            vec![(
                "service_account_json",
                r#"{"client_email":"sa@p.iam.gserviceaccount.com","private_key":"k","token_uri":"https://evil.example/token"}"#,
            )],
        ] {
            assert!(
                driver.validate(&ok(&secrets)).await.is_err(),
                "{} accepted {secrets:?}",
                driver.name()
            );
        }
    }
    assert!(vendor.requests().is_empty());
}

fn confidences(pairs: &[(&str, f64)]) -> Value {
    json!({
        "moderationCategories": pairs
            .iter()
            .map(|(name, confidence)| json!({ "name": name, "confidence": confidence }))
            .collect::<Vec<_>>(),
        "languageCode": "en",
        "languageSupported": true,
    })
}

async fn moderated(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    check(
        &GoogleTextModerationDriver::new(),
        vendor,
        cfg,
        Direction::Request,
        Mode::DuringCall,
        texts,
    )
    .await
}

#[tokio::test]
async fn google_text_threshold_default_and_per_category_override() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let plain = token(base(&vendor, &json!({})));
    let tuned = token(base(
        &vendor,
        &json!({ "confidence_threshold": 0.5, "category_thresholds": { "Toxic": 0.95 } }),
    ));
    let default =
        |above: bool| confidences(&[("Toxic", 0.1), ("Insult", if above { 0.81 } else { 0.79 })]);
    vendor.always(Behavior::Json(default(false)));
    assert!(matches!(
        moderated(&vendor, &plain, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
    vendor.always(Behavior::Json(default(true)));
    assert!(matches!(
        moderated(&vendor, &plain, &["hello"]).await,
        Ok(Verdict::Block(_))
    ));
    vendor.always(Behavior::Json(confidences(&[
        ("Toxic", 0.9),
        ("Insult", 0.4),
    ])));
    assert!(
        matches!(
            moderated(&vendor, &tuned, &["hello"]).await,
            Ok(Verdict::Allow)
        ),
        "the category threshold replaces the default for that category only"
    );
    vendor.always(Behavior::Json(confidences(&[
        ("Toxic", 0.96),
        ("Insult", 0.4),
    ])));
    assert!(matches!(
        moderated(&vendor, &tuned, &["hello"]).await,
        Ok(Verdict::Block(_))
    ));
    vendor.always(Behavior::Json(confidences(&[
        ("Toxic", 0.1),
        ("Insult", 0.6),
    ])));
    assert!(
        matches!(
            moderated(&vendor, &tuned, &["hello"]).await,
            Ok(Verdict::Block(_))
        ),
        "a category without its own threshold uses the instance's"
    );
    vendor.always(Behavior::Json(confidences(&[("Insult", 0.5)])));
    assert!(
        matches!(
            moderated(&vendor, &tuned, &["hello"]).await,
            Ok(Verdict::Allow)
        ),
        "a confidence equal to the threshold does not exceed it"
    );
}

#[tokio::test]
async fn google_text_sends_the_text_as_a_plain_text_document() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(confidences(&[])));
    let cfg = token(base(&vendor, &json!({})));
    moderated(&vendor, &cfg, &["hello"]).await.unwrap();
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/documents:moderateText"));
    assert_eq!(
        body(&seen),
        json!({ "document": { "type": "PLAIN_TEXT", "content": "hello" } })
    );
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {TOKEN}").as_str()
    );
}

#[tokio::test]
async fn google_text_skips_non_conversational_calls() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(confidences(&[("Toxic", 1.0)])));
    let cfg = token(base(&vendor, &json!({})));
    assert!(matches!(
        moderated(&vendor, &cfg, &[]).await,
        Ok(Verdict::Allow)
    ));
    assert!(matches!(
        moderated(&vendor, &cfg, &[""]).await,
        Ok(Verdict::Allow)
    ));
    assert!(
        vendor.requests().is_empty(),
        "a call with no conversation text, as an embeddings call under the default scan scope, \
         makes no vendor call"
    );
    let driver = GoogleTextModerationDriver::new();
    assert!(driver.supported_modes().contains(Mode::DuringCall));
    for other in [Mode::PreCall, Mode::PostCall, Mode::PreMcpCall] {
        assert!(!driver.supported_modes().contains(other));
    }
}

#[tokio::test]
async fn a_google_text_answer_that_cannot_be_read_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(base(&vendor, &json!({})));
    for answer in [
        json!({}),
        json!({ "moderationCategories": "none" }),
        json!({ "moderationCategories": [{ "confidence": 0.1 }] }),
        json!({ "moderationCategories": [{ "name": "Toxic" }] }),
        json!({ "moderationCategories": [{ "name": "Toxic", "confidence": "0.1" }] }),
        json!({ "moderationCategories": [{ "name": "Toxic", "confidence": 1.5 }] }),
        json!({ "moderationCategories": [{ "name": "Toxic", "confidence": -0.1 }] }),
        json!({ "moderationCategories": [5] }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            moderated(&vendor, &cfg, &["hello"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
    for (behavior, failure) in [
        (Behavior::Status(403), DriverFailure::Error),
        (Behavior::Status(502), DriverFailure::Unreachable),
    ] {
        vendor.always(behavior);
        assert_eq!(moderated(&vendor, &cfg, &["hello"]).await, Err(failure));
    }
}

#[tokio::test]
async fn an_unusable_google_text_config_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for extra in [
        json!({ "confidence_threshold": 1.1 }),
        json!({ "confidence_threshold": -0.1 }),
        json!({ "category_thresholds": { "Toxic": 2.0 } }),
        json!({ "category_thresholds": { "": 0.5 } }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "max_chunk_chars": 250_001 }),
        json!({ "surprise": true }),
    ] {
        let cfg = token(base(&vendor, &extra));
        assert!(
            GoogleTextModerationDriver::new()
                .validate(&cfg)
                .await
                .is_err(),
            "{extra}"
        );
    }
}

fn scopes(entries: &[(&str, &str)]) -> Value {
    json!({ "value": entries
        .iter()
        .map(|(activities, mode)| json!({ "activities": activities, "executionMode": mode }))
        .collect::<Vec<_>>() })
}

fn actions(entries: &[(&str, &str)]) -> Value {
    json!({
        "protectionScopeState": "notModified",
        "policyActions": entries
            .iter()
            .map(|(action, restriction)| {
                json!({ "action": action, "restrictionAction": restriction })
            })
            .collect::<Vec<_>>(),
    })
}

async fn purview(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    direction: Direction,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    check(
        &MicrosoftPurviewDriver::new(),
        vendor,
        cfg,
        direction,
        Mode::PreCall,
        texts,
    )
    .await
}

fn scripted(vendor: &FakeGuardrailVendor, compute: Value, process: &[Value]) {
    vendor.then(Behavior::Json(compute));
    for answer in process {
        vendor.then(Behavior::Json(answer.clone()));
    }
}

#[tokio::test]
async fn purview_computes_the_scopes_before_it_evaluates_the_content() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    scripted(
        &vendor,
        scopes(&[("uploadText,downloadText", "evaluateInline")]),
        &[actions(&[])],
    );
    assert!(matches!(
        purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
        Ok(Verdict::Allow)
    ));
    scripted(
        &vendor,
        scopes(&[("uploadText,downloadText", "evaluateInline")]),
        &[actions(&[])],
    );
    purview(&vendor, &cfg, Direction::Response, &["reply"])
        .await
        .unwrap();
    let seen = vendor.requests();
    assert_eq!(seen.len(), 4);
    let user = format!("v1.0/users/{USER}/dataSecurityAndGovernance");
    assert_eq!(
        seen[0].path,
        at(&vendor, &format!("{user}/protectionScopes/compute"))
    );
    assert_eq!(seen[1].path, at(&vendor, &format!("{user}/processContent")));
    assert_eq!(body(&seen[0])["activities"], "uploadText");
    assert_eq!(
        body(&seen[1])["contentToProcess"]["activityMetadata"]["activity"],
        "uploadText"
    );
    assert_eq!(body(&seen[2])["activities"], "downloadText");
    assert_eq!(
        body(&seen[3])["contentToProcess"]["activityMetadata"]["activity"],
        "downloadText"
    );
    let entry = &body(&seen[1])["contentToProcess"]["contentEntries"][0];
    assert_eq!(entry["content"]["data"], "hello");
    assert_eq!(
        body(&seen[1])["contentToProcess"]["protectedAppMetadata"]["applicationLocation"]["value"],
        CLIENT
    );
    for request in &seen {
        assert_eq!(
            request.headers["authorization"],
            format!("Bearer {TOKEN}").as_str()
        );
    }
}

#[tokio::test]
async fn purview_evaluates_nothing_when_no_scope_applies() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    for compute in [
        json!({ "value": [] }),
        scopes(&[("downloadText", "evaluateInline")]),
    ] {
        vendor.then(Behavior::Json(compute));
        assert!(matches!(
            purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
            Ok(Verdict::Allow)
        ));
    }
    assert_eq!(
        vendor.requests().len(),
        2,
        "only the scopes are computed, the content is not sent"
    );
}

#[tokio::test]
async fn purview_audit_only_mode_never_blocks() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let block = actions(&[("restrictAccess", "block")]);
    for (extra, blocks) in [
        (json!({}), true),
        (json!({ "enforcement": "block" }), true),
        (json!({ "enforcement": "audit_only" }), false),
    ] {
        let cfg = token(purview_config(&vendor, &extra));
        scripted(
            &vendor,
            scopes(&[("uploadText", "evaluateInline")]),
            std::slice::from_ref(&block),
        );
        let verdict = purview(&vendor, &cfg, Direction::Request, &["hello"])
            .await
            .unwrap();
        assert_eq!(matches!(verdict, Verdict::Block(_)), blocks, "{extra}");
        assert!(
            blocks || matches!(verdict, Verdict::Flag(_)),
            "an audit-only block is still reported: {extra}"
        );
    }
}

#[tokio::test]
async fn a_scope_that_is_not_evaluated_inline_never_blocks() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    scripted(
        &vendor,
        scopes(&[("uploadText", "evaluateOffline")]),
        &[actions(&[("restrictAccess", "block")])],
    );
    assert!(matches!(
        purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
        Ok(Verdict::Flag(_))
    ));
    scripted(
        &vendor,
        scopes(&[
            ("uploadText", "evaluateOffline"),
            ("uploadText", "evaluateInline"),
        ]),
        &[actions(&[("restrictAccess", "block")])],
    );
    assert!(
        matches!(
            purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
            Ok(Verdict::Block(_))
        ),
        "one inline scope is enough to enforce"
    );
    scripted(
        &vendor,
        json!({ "value": [{ "activities": "uploadText", "executionMode": "somethingNew" }] }),
        &[actions(&[("restrictAccess", "block")])],
    );
    assert!(
        matches!(
            purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
            Ok(Verdict::Block(_))
        ),
        "an execution mode we do not know enforces"
    );
}

#[tokio::test]
async fn a_purview_scope_that_does_not_say_its_activities_still_applies() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    scripted(
        &vendor,
        json!({ "value": [{ "executionMode": "evaluateInline" }] }),
        &[actions(&[("restrictAccess", "block")])],
    );
    assert!(matches!(
        purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
        Ok(Verdict::Block(_))
    ));
    assert_eq!(vendor.requests().len(), 2);
}

#[tokio::test]
async fn purview_warn_flags_and_audit_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    for (entries, flagged) in [
        (vec![("restrictAccess", "warn")], true),
        (vec![("restrictAccess", "audit")], false),
        (vec![("notifyUser", "audit")], false),
        (vec![], false),
    ] {
        scripted(
            &vendor,
            scopes(&[("uploadText", "evaluateInline")]),
            &[actions(&entries)],
        );
        let verdict = purview(&vendor, &cfg, Direction::Request, &["hello"])
            .await
            .unwrap();
        assert_eq!(matches!(verdict, Verdict::Flag(_)), flagged, "{entries:?}");
        assert!(!matches!(verdict, Verdict::Block(_)), "{entries:?}");
    }
}

#[tokio::test]
async fn a_purview_answer_that_cannot_be_read_never_allows() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    let inline = scopes(&[("uploadText", "evaluateInline")]);
    let mut errors = actions(&[]);
    errors["processingErrors"] = json!([{ "code": "x", "errorType": "transient" }]);
    for process in [
        Behavior::Json(errors),
        Behavior::Json(json!({ "policyActions": "block" })),
        Behavior::Json(json!({ "policyActions": ["block"] })),
        Behavior::Status(202),
        Behavior::Status(204),
        Behavior::Raw(b"not json".to_vec()),
    ] {
        vendor.then(Behavior::Json(inline.clone()));
        vendor.then(process.clone());
        assert_eq!(
            purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
            Err(DriverFailure::Error),
            "{process:?}"
        );
    }
    for compute in [
        Behavior::Json(json!({})),
        Behavior::Json(json!({ "value": "none" })),
        Behavior::Status(204),
        Behavior::Status(403),
    ] {
        vendor.then(compute.clone());
        assert_eq!(
            purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
            Err(DriverFailure::Error),
            "{compute:?}"
        );
    }
    vendor.then(Behavior::Status(503));
    assert_eq!(
        purview(&vendor, &cfg, Direction::Request, &["hello"]).await,
        Err(DriverFailure::Unreachable)
    );
}

#[tokio::test]
async fn purview_counts_the_compute_call_against_the_call_bound() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(
        &vendor,
        &json!({ "max_chunk_chars": 100, "max_calls_per_request": 3 }),
    ));
    scripted(
        &vendor,
        scopes(&[("uploadText", "evaluateInline")]),
        &[actions(&[]), actions(&[])],
    );
    assert!(matches!(
        purview(
            &vendor,
            &cfg,
            Direction::Request,
            &["x".repeat(200).as_str()]
        )
        .await,
        Ok(Verdict::Allow)
    ));
    assert_eq!(vendor.requests().len(), 3);
    assert_eq!(
        purview(
            &vendor,
            &cfg,
            Direction::Request,
            &["x".repeat(201).as_str()]
        )
        .await,
        Err(DriverFailure::Error)
    );
    assert_eq!(
        vendor.requests().len(),
        3,
        "a request over the bound makes no vendor call at all"
    );
}

#[tokio::test]
async fn an_unusable_purview_config_is_refused() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    for extra in [
        json!({ "client_id": "not-a-guid" }),
        json!({ "user_object_id": "user@example.test" }),
        json!({ "user_object_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeeg" }),
        json!({ "tenant_id": "contoso.example" }),
        json!({ "enforcement": "warn_only" }),
        json!({ "max_chunk_chars": 99 }),
        json!({ "surprise": true }),
    ] {
        let cfg = token(purview_config(&vendor, &extra));
        assert!(
            MicrosoftPurviewDriver::new().validate(&cfg).await.is_err(),
            "{extra}"
        );
    }
    let secret = |extra: Value, secrets: &[(&str, &str)]| {
        guardrail(purview_config(&vendor, &extra), secrets)
    };
    for (extra, secrets) in [
        (json!({}), vec![("client_secret", "s")]),
        (json!({ "tenant_id": "a b" }), vec![("client_secret", "s")]),
        (json!({ "tenant_id": "contoso.example" }), vec![]),
        (
            json!({ "tenant_id": "contoso.example" }),
            vec![("client_secret", "s"), ("bearer_token", TOKEN)],
        ),
    ] {
        assert!(
            MicrosoftPurviewDriver::new()
                .validate(&secret(extra.clone(), &secrets))
                .await
                .is_err(),
            "{extra} {secrets:?}"
        );
    }
    assert!(
        MicrosoftPurviewDriver::new()
            .validate(&secret(
                json!({ "tenant_id": "contoso.example" }),
                &[("client_secret", "s")]
            ))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn a_vendor_with_one_fixed_host_needs_no_api_base_and_the_others_require_it() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let drivers: Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> = vec![
        (
            Box::new(GoogleTextModerationDriver::new()),
            token(base(&vendor, &json!({}))),
        ),
        (
            Box::new(MicrosoftPurviewDriver::new()),
            token(purview_config(&vendor, &json!({}))),
        ),
        (
            Box::new(ModelArmorDriver::new()),
            token(armor_config(&vendor, &json!({}))),
        ),
    ];
    for (driver, mut cfg) in drivers {
        let kind =
            litellm_domain::guardrails::driver_kind::DriverKind::from_name(driver.name()).unwrap();
        for key in ["api_base", "allow_insecure_http"] {
            cfg.config.as_object_mut().unwrap().remove(key);
        }
        assert_eq!(
            driver.validate(&cfg).await.is_ok(),
            kind.default_api_base().is_some(),
            "{}",
            driver.name()
        );
    }
}

#[tokio::test]
async fn the_google_and_microsoft_drivers_stop_at_the_call_bound() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(armor_clean()));
    let cfg = token(armor_config(
        &vendor,
        &json!({ "max_chunk_chars": 100, "max_calls_per_request": 3 }),
    ));
    assert!(matches!(
        armored(&vendor, &cfg, &["x".repeat(300).as_str()]).await,
        Ok(Verdict::Allow)
    ));
    assert_eq!(vendor.requests().len(), 3);
    assert_eq!(
        armored(&vendor, &cfg, &["x".repeat(301).as_str()]).await,
        Err(DriverFailure::Error)
    );
    assert_eq!(vendor.requests().len(), 3);

    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(confidences(&[])));
    let cfg = token(base(
        &vendor,
        &json!({ "max_chunk_chars": 100, "max_calls_per_request": 3 }),
    ));
    assert!(matches!(
        moderated(&vendor, &cfg, &["x".repeat(300).as_str()]).await,
        Ok(Verdict::Allow)
    ));
    assert_eq!(
        moderated(&vendor, &cfg, &["x".repeat(301).as_str()]).await,
        Err(DriverFailure::Error)
    );
    assert_eq!(vendor.requests().len(), 3);
}

mod google_text_license {
    use litellm_app::guardrails::resolver::{
        GuardrailBindError, ResolveRequest, ResolveStage, ResolvedGuardrails,
    };
    use litellm_domain::guardrails::mounts::{
        RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
    };
    use litellm_domain::license::feature::FeatureId;
    use litellm_ports::guardrail::ResolveCtx;
    use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};

    use crate::support::bounded;
    use crate::support::guardrail_world::GuardrailWorld;

    async fn resolve(
        w: &GuardrailWorld,
        ctx: &ResolveCtx,
    ) -> Result<ResolvedGuardrails, GuardrailBindError> {
        w.resolver()
            .resolve(&ResolveRequest {
                ctx,
                stage: ResolveStage::PreCall,
                team: TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                opts: ResolveOptions::default(),
                fields: RequestGuardrailFields::default(),
                requested: &[],
            })
            .await
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn unlicensed_google_text_moderation_blocks_in_scope_requests_with_403() {
        bounded(async {
            let mut w = GuardrailWorld::new("gr_google_text_license").await;
            let mut spec = InstanceSpec::new("platform-google", "google_text_moderation", None);
            spec.default_on = true;
            let instance = GuardrailFixture::instance(&w.pool, &spec).await.unwrap();
            GuardrailFixture::consent(&w.pool, w.a.org, instance, &["content"])
                .await
                .unwrap();
            w.publish().await;

            let refused = resolve(&w, &w.a.ctx()).await.unwrap_err();
            assert_eq!(
                refused,
                GuardrailBindError::LicenseRequired {
                    feature: FeatureId::EntGuardrailGoogleTextModeration
                }
            );
            assert_eq!(
                (refused.status(), refused.code()),
                (403, "license_required")
            );

            w.kit.grant(&["ent_guardrail.google_text_moderation"]).await;
            let resolved = resolve(&w, &w.a.ctx()).await.unwrap();
            assert_eq!(resolved.set.members().len(), 1);
            w.close().await;
        })
        .await;
    }
}

fn principal_config(vendor: &FakeGuardrailVendor) -> ResolvedGuardrail {
    let mut config = purview_config(vendor, &json!({}));
    config.as_object_mut().unwrap().remove("user_object_id");
    config["user_from_principal"] = json!(true);
    token(config)
}

async fn purview_as(
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    email: Option<&str>,
) -> Result<Verdict, DriverFailure> {
    let request = RequestFacts {
        email: email.map(str::to_owned),
        ..RequestFacts::default()
    };
    run_as(
        &MicrosoftPurviewDriver::new(),
        cfg,
        loopback(vendor).as_ref(),
        (Direction::Request, Mode::PreCall),
        &["hello"],
        (&request, &UnitMeter::default()),
    )
    .await
}

#[tokio::test]
async fn purview_evaluates_as_the_authenticated_principal_when_the_instance_says_so() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = principal_config(&vendor);
    scripted(
        &vendor,
        scopes(&[("uploadText", "evaluateInline")]),
        &[actions(&[])],
    );
    assert!(matches!(
        purview_as(&vendor, &cfg, Some("alice.b+x@corp.example")).await,
        Ok(Verdict::Allow)
    ));
    let seen = vendor.requests();
    let user = "v1.0/users/alice.b+x@corp.example/dataSecurityAndGovernance";
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0].path,
        at(&vendor, &format!("{user}/protectionScopes/compute"))
    );
    assert_eq!(seen[1].path, at(&vendor, &format!("{user}/processContent")));
}

#[tokio::test]
async fn purview_per_principal_mode_fails_closed_without_a_usable_identity() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = principal_config(&vendor);
    for email in [
        None,
        Some(""),
        Some("no-at-sign"),
        Some("a/../b@corp.example"),
        Some("a@corp.example/../../x"),
        Some("a@corp.example/x"),
        Some("a@b@corp.example"),
        Some("a b@corp.example"),
        Some("a?x=1@corp.example"),
        Some("@corp.example"),
        Some("a@"),
    ] {
        assert_eq!(
            purview_as(&vendor, &cfg, email).await,
            Err(DriverFailure::Error),
            "{email:?}"
        );
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn purview_fixed_user_ignores_the_email_of_the_request() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = token(purview_config(&vendor, &json!({})));
    scripted(
        &vendor,
        scopes(&[("uploadText", "evaluateInline")]),
        &[actions(&[])],
    );
    purview_as(&vendor, &cfg, Some("mallory@corp.example"))
        .await
        .unwrap();
    let seen = vendor.requests();
    assert!(seen[0].path.contains(USER));
    assert!(!seen[0].path.contains("mallory"));
}

#[tokio::test]
async fn purview_needs_exactly_one_way_to_name_the_user() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let mut neither = purview_config(&vendor, &json!({}));
    neither.as_object_mut().unwrap().remove("user_object_id");
    let both = purview_config(&vendor, &json!({ "user_from_principal": true }));
    for config in [neither, both] {
        assert!(
            MicrosoftPurviewDriver::new()
                .validate(&token(config))
                .await
                .is_err()
        );
    }
    assert!(
        MicrosoftPurviewDriver::new()
            .validate(&principal_config(&vendor))
            .await
            .is_ok()
    );
}
