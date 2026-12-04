//! The rewrite drivers of plan Task 57 that have public vendor documentation (headroom,
//! compresr, typesafe; design §8.20.10) against the local fake vendor. Request shapes follow the
//! public references cited in each driver (read 2026-11-21). The assertions are about our
//! invariants: a rewrite never makes a text longer, an answer we cannot read never lets a text
//! through as if it had been processed, and nothing leaves without the instance's own key.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, Role};
use litellm_domain::guardrails::retrieve::RetrieveTool;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_saas::compresr::CompresrDriver;
use litellm_infra_guardrails_saas::headroom::HeadroomDriver;
use litellm_infra_guardrails_saas::typesafe::TypesafeDriver;
use litellm_ports::guardrail::{GuardrailDriver, ResolvedGuardrail};
use litellm_test_suite::fake_guardrail_vendor::{Behavior, FakeGuardrailVendor};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::saas_s1::{at, base, body, instance, keyed, message, run_with, with_extra};

const KEY: &str = "test-only-vendor-key";

fn compresr_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn typesafe_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(base(vendor, &json!({})), extra)
}

fn headroom_config(vendor: &FakeGuardrailVendor, extra: &Value) -> Value {
    with_extra(
        base(vendor, &json!({})),
        &with_extra(json!({ "model": "gpt-test" }), extra),
    )
}

fn all(
    vendor: &FakeGuardrailVendor,
    extra: &Value,
) -> Vec<(Box<dyn GuardrailDriver>, ResolvedGuardrail)> {
    vec![
        (
            Box::new(CompresrDriver::new()),
            keyed(with_extra(compresr_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(TypesafeDriver::new()),
            keyed(with_extra(typesafe_config(vendor, &json!({})), extra)),
        ),
        (
            Box::new(HeadroomDriver::new()),
            instance(with_extra(headroom_config(vendor, &json!({})), extra), None),
        ),
    ]
}

/// A request whose tool outputs are the texts and whose last user message is the question.
async fn rewrite(
    driver: &dyn GuardrailDriver,
    vendor: &FakeGuardrailVendor,
    cfg: &ResolvedGuardrail,
    tool_outputs: &[&str],
) -> Result<Verdict, DriverFailure> {
    let mut conversation = vec![message(Role::User, "what is the weather in Oslo")];
    conversation.extend(tool_outputs.iter().map(|t| message(Role::Tool, t)));
    run_with(
        driver,
        vendor,
        cfg,
        Direction::Request,
        Mode::PreCall,
        tool_outputs,
        Some(conversation),
    )
    .await
}

fn compressed(text: &str) -> Value {
    json!({ "success": true, "data": { "compressed_context": text, "original_tokens": 9,
        "compressed_tokens": 3, "tokens_saved": 6, "actual_compression_ratio": 3.0,
        "duration_ms": 4 } })
}

#[tokio::test]
async fn compresr_compresses_each_text_against_the_last_user_message() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(compressed("short")));
    let cfg = keyed(compresr_config(
        &vendor,
        &json!({ "target_compression_ratio": 4.0 }),
    ));
    let long = "a long tool output with many words in it";
    let Ok(Verdict::Modify(edits)) =
        rewrite(&CompresrDriver::new(), &vendor, &cfg, &[long, "tiny"]).await
    else {
        panic!("a shorter text is a rewrite");
    };
    assert_eq!(
        edits.texts.len(),
        1,
        "a replacement that is not shorter is dropped"
    );
    assert_eq!(edits.texts[0].path.as_str(), "/messages/0/content");
    assert_eq!(edits.texts[0].replacement, "short");
    let seen = vendor.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].path, at(&vendor, "api/compress/question-specific/"));
    assert_eq!(seen[0].headers["x-api-key"], KEY);
    assert!(seen[0].headers.get("authorization").is_none());
    assert_eq!(
        body(&seen[0]),
        json!({ "context": long, "query": "what is the weather in Oslo",
            "compression_model_name": "latte_v2", "target_compression_ratio": 4.0 })
    );
}

#[tokio::test]
async fn compresr_never_lets_a_longer_or_unreadable_answer_replace_a_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(compresr_config(&vendor, &json!({})));
    let driver = CompresrDriver::new();
    vendor.always(Behavior::Json(compressed(
        "this is longer than the original",
    )));
    assert!(matches!(
        rewrite(&driver, &vendor, &cfg, &["tiny"]).await,
        Ok(Verdict::Allow)
    ));
    vendor.always(Behavior::Json(compressed("tiny")));
    assert!(
        matches!(
            rewrite(&driver, &vendor, &cfg, &["tiny"]).await,
            Ok(Verdict::Allow)
        ),
        "an equally long text is not a rewrite either"
    );
    for answer in [
        json!({}),
        json!({ "success": false, "error": "x", "data": { "compressed_context": "s" } }),
        json!({ "success": true }),
        json!({ "success": true, "data": {} }),
        json!({ "success": true, "data": { "compressed_context": 3 } }),
        json!({ "data": { "compressed_context": "s" } }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            rewrite(&driver, &vendor, &cfg, &["a long tool output"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn compresr_without_a_question_sends_nothing() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(compressed("s")));
    let cfg = keyed(compresr_config(&vendor, &json!({})));
    for conversation in [None, Some(vec![message(Role::Tool, "only a tool output")])] {
        let verdict = run_with(
            &CompresrDriver::new(),
            &vendor,
            &cfg,
            Direction::Request,
            Mode::PreCall,
            &["only a tool output"],
            conversation,
        )
        .await;
        assert!(matches!(verdict, Ok(Verdict::Allow)));
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn compresr_refuses_what_the_vendor_would_answer_422_to() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = CompresrDriver::new();
    for extra in [
        json!({ "compression_model_name": "latte_v1", "dynamic": true }),
        json!({ "compression_model_name": "latte_v9" }),
        json!({ "target_compression_ratio": 0.0 }),
        json!({ "target_compression_ratio": 201.0 }),
        json!({ "target_compression_ratio": -1.0 }),
        json!({ "source": "integration:litellm" }),
    ] {
        assert!(
            driver
                .validate(&keyed(compresr_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
    for extra in [
        json!({ "compression_model_name": "latte_v2.1", "dynamic": true }),
        json!({ "compression_model_name": "latte_v1", "target_compression_ratio": 200.0 }),
    ] {
        assert!(
            driver
                .validate(&keyed(compresr_config(&vendor, &extra)))
                .await
                .is_ok(),
            "{extra}"
        );
    }
}

fn relevance(score: Value) -> Value {
    json!({ "model": "jev-1", "answers": { "relevance": { "type": "noul", "noul": score } },
        "usage": { "input_tokens": 10, "output_tokens": 1 } })
}

#[tokio::test]
async fn typesafe_empties_only_the_tool_outputs_below_the_relevance_threshold() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = TypesafeDriver::new();
    let cfg = keyed(typesafe_config(
        &vendor,
        &json!({ "relevance_threshold": 0.3 }),
    ));
    for (score, empties) in [(0.0, true), (0.29, true), (0.3, false), (1.0, false)] {
        vendor.always(Behavior::Json(relevance(json!(score))));
        let verdict = rewrite(&driver, &vendor, &cfg, &["the output"])
            .await
            .unwrap();
        match (&verdict, empties) {
            (Verdict::Modify(edits), true) => assert_eq!(edits.texts[0].replacement, ""),
            (Verdict::Allow, false) => {}
            other => panic!("{score}: {other:?}"),
        }
    }
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/systemone"));
    assert_eq!(
        seen.headers["authorization"],
        format!("Bearer {KEY}").as_str()
    );
    let sent = body(&seen);
    assert_eq!(sent["model"], "jev-latest");
    assert_eq!(sent["state"]["request"], "what is the weather in Oslo");
    assert_eq!(sent["state"]["tool_output"], "the output");
    assert_eq!(sent["questions"]["relevance"]["type"], "noul");
    assert!(
        sent["questions"]["relevance"]["instructions"]
            .as_str()
            .is_some_and(|text| !text.is_empty()),
        "a noul question needs instructions"
    );
}

#[tokio::test]
async fn typesafe_never_reads_a_refusal_or_an_out_of_range_score_as_relevance() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(typesafe_config(&vendor, &json!({})));
    let driver = TypesafeDriver::new();
    for answer in [
        json!({}),
        json!({ "answers": {} }),
        json!({ "answers": { "relevance": { "type": "refusal" } } }),
        json!({ "answers": { "relevance": { "type": "choice", "noul": 0.9 } } }),
        json!({ "answers": { "relevance": { "type": "noul" } } }),
        relevance(json!(1.5)),
        relevance(json!(-0.1)),
        relevance(json!("0.9")),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            rewrite(&driver, &vendor, &cfg, &["the output"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn typesafe_needs_a_threshold_in_range_and_a_model() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let driver = TypesafeDriver::new();
    for extra in [
        json!({ "relevance_threshold": 1.1 }),
        json!({ "relevance_threshold": -0.1 }),
        json!({ "model": "" }),
        json!({ "surprise": 1 }),
    ] {
        assert!(
            driver
                .validate(&keyed(typesafe_config(&vendor, &extra)))
                .await
                .is_err(),
            "{extra}"
        );
    }
}

fn headroom_answer(contents: &[&str]) -> Value {
    json!({ "messages": contents.iter().map(|c| json!({ "role": "user", "content": c })).collect::<Vec<_>>(),
        "tokens_before": 9, "tokens_after": 3, "tokens_saved": 6, "compression_ratio": 0.33 })
}

#[tokio::test]
async fn headroom_sends_the_model_and_every_text_and_keeps_only_what_got_shorter() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(headroom_answer(&[
        "short",
        "this is a longer text than before",
    ])));
    let cfg = instance(headroom_config(&vendor, &json!({})), None);
    let Ok(Verdict::Modify(edits)) = rewrite(
        &HeadroomDriver::new(),
        &vendor,
        &cfg,
        &["a long tool output with many words", "tiny"],
    )
    .await
    else {
        panic!("a shorter text is a rewrite");
    };
    assert_eq!(edits.texts.len(), 1);
    assert_eq!(edits.texts[0].replacement, "short");
    let seen = vendor.requests().remove(0);
    assert_eq!(seen.path, at(&vendor, "v1/compress"));
    assert_eq!(body(&seen)["model"], "gpt-test");
    assert_eq!(
        body(&seen)["messages"],
        json!([
            { "role": "user", "content": "a long tool output with many words" },
            { "role": "user", "content": "tiny" },
        ])
    );
    assert_eq!(body(&seen)["config"]["compress_user_messages"], true);
    assert!(
        seen.headers.get("authorization").is_none(),
        "a loopback deployment needs no token"
    );
}

#[tokio::test]
async fn headroom_changes_nothing_when_the_service_skipped_and_fails_on_a_misshapen_answer() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = instance(headroom_config(&vendor, &json!({})), None);
    let driver = HeadroomDriver::new();
    vendor.always(Behavior::Json(
        json!({ "compression_skipped": true, "skip_reason": "compression_timeout" }),
    ));
    assert!(matches!(
        rewrite(&driver, &vendor, &cfg, &["a long tool output"]).await,
        Ok(Verdict::Allow)
    ));
    for answer in [
        json!({}),
        json!({ "messages": [] }),
        json!({ "messages": [{ "role": "user", "content": "x" }, { "role": "user", "content": "y" }] }),
        json!({ "messages": [{ "role": "user", "content": 7 }] }),
        json!({ "messages": "none" }),
        json!({ "compression_skipped": false }),
    ] {
        vendor.always(Behavior::Json(answer.clone()));
        assert_eq!(
            rewrite(&driver, &vendor, &cfg, &["a long tool output"]).await,
            Err(DriverFailure::Error),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn headroom_sends_its_optional_bearer_token_and_refuses_other_secrets_and_no_model() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(headroom_answer(&["s"])));
    let driver = HeadroomDriver::new();
    let mut cfg = instance(headroom_config(&vendor, &json!({})), None);
    cfg.secrets
        .insert("bearer_token".to_owned(), SecretValue::new("tok"));
    rewrite(&driver, &vendor, &cfg, &["a long tool output"])
        .await
        .unwrap();
    assert_eq!(vendor.requests()[0].headers["authorization"], "Bearer tok");
    for (name, value) in [("api_key", "x"), ("bearer_token", "")] {
        let mut other = instance(headroom_config(&vendor, &json!({})), None);
        other
            .secrets
            .insert(name.to_owned(), SecretValue::new(value));
        assert!(driver.validate(&other).await.is_err(), "{name}");
    }
    let mut no_model = headroom_config(&vendor, &json!({}));
    no_model.as_object_mut().unwrap().remove("model");
    assert!(driver.validate(&instance(no_model, None)).await.is_err());
    assert!(
        driver
            .validate(&instance(
                headroom_config(&vendor, &json!({ "model": "" })),
                None
            ))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn no_rewrite_driver_declares_more_than_the_pre_call_text_edit() {
    for (driver, _) in all(&FakeGuardrailVendor::start().await.unwrap(), &json!({})) {
        let caps = driver.capabilities();
        assert!(caps.modify, "{}", driver.name());
        assert_eq!(
            caps.adds_tools,
            matches!(driver.name(), "compresr" | "headroom"),
            "only the drivers that keep originals may add a tool: {}",
            driver.name()
        );
        assert!(
            !(caps.block
                || caps.mask
                || caps.route
                || caps.reversible_mask
                || caps.stream_incremental),
            "{}",
            driver.name()
        );
        assert!(driver.supported_modes().contains(Mode::PreCall));
        assert!(!driver.supported_modes().contains(Mode::PostCall));
    }
}

#[tokio::test]
async fn a_vendor_failure_never_passes_a_text_on_any_driver_of_the_batch() {
    for (behavior, failure) in [
        (Behavior::Status(401), DriverFailure::Error),
        (Behavior::Status(402), DriverFailure::Error),
        (Behavior::Status(422), DriverFailure::Error),
        (Behavior::Status(429), DriverFailure::Error),
        (Behavior::Status(529), DriverFailure::Error),
        (Behavior::Status(503), DriverFailure::Unreachable),
        (Behavior::Raw(b"not json".to_vec()), DriverFailure::Error),
    ] {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(behavior.clone());
        for (driver, cfg) in all(&vendor, &json!({})) {
            assert_eq!(
                rewrite(driver.as_ref(), &vendor, &cfg, &["a long tool output"]).await,
                Err(failure),
                "{} {behavior:?}",
                driver.name()
            );
        }
    }
}

#[tokio::test]
async fn an_endpoint_that_could_carry_a_credential_elsewhere_is_refused_by_every_driver() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let plain = vendor.base().unwrap().to_string();
    for (api_base, insecure) in [
        (plain.as_str(), false),
        ("ftp://vendor.example/api", true),
        ("https://user:pw@vendor.example/api", true),
        ("https://vendor.example/api?token=1", true),
        ("https://vendor.example/api#frag", true),
        ("not a url", true),
    ] {
        for (driver, cfg) in all(
            &vendor,
            &json!({ "api_base": api_base, "allow_insecure_http": insecure }),
        ) {
            assert!(
                driver.validate(&cfg).await.is_err(),
                "{} accepted {api_base} (insecure {insecure})",
                driver.name()
            );
        }
    }
}

#[tokio::test]
async fn the_keyed_drivers_send_nothing_without_their_own_key() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(compressed("s")));
    for (driver, mut cfg) in all(&vendor, &json!({})).into_iter().take(2) {
        for secrets in [vec![], vec![("api_key", "")], vec![("bearer_token", "x")]] {
            cfg.secrets = secrets
                .into_iter()
                .map(|(k, v)| (k.to_owned(), SecretValue::new(v)))
                .collect();
            assert!(driver.validate(&cfg).await.is_err(), "{}", driver.name());
            assert_eq!(
                rewrite(driver.as_ref(), &vendor, &cfg, &["a long tool output"]).await,
                Err(DriverFailure::Error),
                "{}",
                driver.name()
            );
        }
    }
    assert!(vendor.requests().is_empty());
}

#[tokio::test]
async fn a_redirect_never_carries_the_key_of_a_driver_to_another_address() {
    let count = all(&FakeGuardrailVendor::start().await.unwrap(), &json!({})).len();
    for index in 0..count {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        let landing = FakeGuardrailVendor::start().await.unwrap();
        vendor.always(Behavior::Redirect(landing.base().unwrap().to_string()));
        let (driver, cfg) = all(&vendor, &json!({})).into_iter().nth(index).unwrap();
        assert_eq!(
            rewrite(driver.as_ref(), &vendor, &cfg, &["a long tool output"]).await,
            Err(DriverFailure::Error),
            "{}",
            driver.name()
        );
        assert_eq!(vendor.requests().len(), 1, "{}", driver.name());
        assert!(
            landing.requests().is_empty(),
            "{} followed the redirect",
            driver.name()
        );
    }
}

#[tokio::test]
async fn a_call_without_text_makes_no_vendor_call_and_the_call_bound_holds() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(compressed("s")));
    for (driver, cfg) in all(&vendor, &json!({})) {
        for texts in [vec![], vec![""]] {
            assert!(
                matches!(
                    rewrite(driver.as_ref(), &vendor, &cfg, &texts).await,
                    Ok(Verdict::Allow)
                ),
                "{}",
                driver.name()
            );
        }
    }
    assert!(vendor.requests().is_empty());
    for (driver, cfg) in all(&vendor, &json!({ "max_calls_per_request": 1 }))
        .into_iter()
        .take(2)
    {
        assert_eq!(
            rewrite(driver.as_ref(), &vendor, &cfg, &["one", "two"]).await,
            Err(DriverFailure::Error),
            "{}",
            driver.name()
        );
    }
    assert!(
        vendor.requests().is_empty(),
        "over the bound nothing is sent"
    );
}

#[tokio::test]
async fn compresr_and_headroom_ask_for_a_retrieve_tool_only_when_the_instance_enables_it() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let compresr_cfg = |extra: Value| keyed(compresr_config(&vendor, &extra));
    let headroom_cfg = |extra: Value| instance(headroom_config(&vendor, &extra), None);
    // Longer than the compressed text plus the retrieval marker, which counts toward "shorter".
    let long = "a long tool output with many words in it ".repeat(20);

    vendor.always(Behavior::Json(compressed("short")));
    for (enabled, expected) in [(true, Some(RetrieveTool::Compresr)), (false, None)] {
        let cfg = compresr_cfg(json!({ "enable_retrieval": enabled }));
        assert_eq!(CompresrDriver::new().retrieve_tool(&cfg), expected);
        let Ok(Verdict::Modify(edits)) =
            rewrite(&CompresrDriver::new(), &vendor, &cfg, &[long.as_str()]).await
        else {
            panic!("a shorter text is a rewrite");
        };
        assert_eq!(edits.retrieval, expected);
    }

    vendor.always(Behavior::Json(headroom_answer(&["short"])));
    for (enabled, expected) in [(true, Some(RetrieveTool::Headroom)), (false, None)] {
        let cfg = headroom_cfg(json!({ "enable_retrieval": enabled }));
        assert_eq!(HeadroomDriver::new().retrieve_tool(&cfg), expected);
        let Ok(Verdict::Modify(edits)) =
            rewrite(&HeadroomDriver::new(), &vendor, &cfg, &[long.as_str()]).await
        else {
            panic!("a shorter text is a rewrite");
        };
        assert_eq!(edits.retrieval, expected);
    }
}

#[tokio::test]
async fn typesafe_never_asks_for_a_retrieve_tool() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let cfg = keyed(typesafe_config(&vendor, &json!({})));
    assert_eq!(TypesafeDriver::new().retrieve_tool(&cfg), None);
}
