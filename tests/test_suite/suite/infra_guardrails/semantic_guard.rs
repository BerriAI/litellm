//! `semantic_guard` (design §8.20.10) against a scripted embedder: which route decides, where the
//! similarity threshold falls, what the embedding call carries and what the driver refuses to be
//! configured with. A reply that does not hold one usable vector per input never allows.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, Message, RequestFacts, Role, TextPath, TextRef,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_infra_guardrails_local::semantic_guard::SemanticGuardDriver;
use litellm_ports::egress::EgressProvider;
use litellm_ports::guardrail::{
    EmbedReply, GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest,
    ModelCaller, ResolvedGuardrail, UnitMeter,
};
use litellm_test_suite::fake_guardrail_vendor::{FakeGuardrailVendor, LoopbackEgressProvider};
use serde_json::{Value, json};
use ulid::Ulid;

use litellm_domain::integrations::IntegrationScope;

const QUERY: [f32; 2] = [1.0, 0.0];
const SAME: [f32; 2] = [1.0, 0.0];
const NEAR: [f32; 2] = [0.9, 0.435_889_9];
const FAR: [f32; 2] = [0.3, 0.953_939_2];

#[derive(Default)]
struct Embedder {
    table: BTreeMap<String, Vec<f32>>,
    forced: Mutex<Option<Result<EmbedReply, ModelCallError>>>,
    calls: Mutex<Vec<(String, Vec<String>)>>,
}

impl Embedder {
    fn with(entries: &[(&str, [f32; 2])]) -> Embedder {
        Embedder {
            table: entries
                .iter()
                .map(|(text, vector)| ((*text).to_owned(), vector.to_vec()))
                .collect(),
            ..Embedder::default()
        }
    }

    fn answering(reply: Result<EmbedReply, ModelCallError>) -> Embedder {
        Embedder {
            forced: Mutex::new(Some(reply)),
            ..Embedder::default()
        }
    }

    fn calls(&self) -> Vec<(String, Vec<String>)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ModelCaller for Embedder {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }

    fn embed<'a>(
        &'a self,
        group: &'a str,
        inputs: Vec<String>,
    ) -> BoxFuture<'a, Result<EmbedReply, ModelCallError>> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((group.to_owned(), inputs.clone()));
        let forced = self
            .forced
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let reply = forced.unwrap_or_else(|| {
            Ok(EmbedReply {
                vectors: inputs
                    .iter()
                    .map(|text| {
                        self.table
                            .get(text)
                            .cloned()
                            .unwrap_or_else(|| vec![0.0, 1.0])
                    })
                    .collect(),
                tokens_in: 1,
            })
        });
        Box::pin(async move { reply })
    }
}

fn guardrail(config: Value) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(1, 1)),
        driver: "semantic_guard".to_owned(),
        config,
        secrets: BTreeMap::new(),
    }
}

fn config(extra: &Value) -> Value {
    let mut config = json!({
        "embedding_model": "embed-group",
        "custom_routes": [
            { "route_name": "attack", "utterances": ["u1", "u2"], "similarity_threshold": 0.8 },
        ],
    });
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

async fn check(
    cfg: &ResolvedGuardrail,
    models: &Embedder,
    texts: &[&str],
    structured: Option<Vec<Message>>,
) -> Result<Verdict, DriverFailure> {
    let input = GuardrailInput {
        direction: Direction::Request,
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
        structured_messages: structured,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        stream_holdback_chars: None,
    };
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let egress = LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, &vendor.base().unwrap(), None)
        .unwrap();
    let cx = GuardrailCx {
        cfg,
        mode: Mode::PreCall,
        input: &input,
        egress: egress.as_ref(),
        models,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::now(),
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    SemanticGuardDriver::new().check(&cx).await
}

fn word(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Allow => "allow",
        Verdict::Block(_) => "block",
        Verdict::Flag(_) => "flag",
        _ => "other",
    }
}

fn labels(verdict: &Verdict) -> Vec<String> {
    let detection = match verdict {
        Verdict::Block(blocked) => blocked.detection.as_ref(),
        Verdict::Flag(detection) => Some(detection),
        _ => None,
    };
    detection
        .map(|d| d.categories.iter().map(|c| c.as_str().to_owned()).collect())
        .unwrap_or_default()
}

#[tokio::test]
async fn a_text_blocks_at_the_route_threshold_and_passes_below_it() {
    let at = |threshold: f64| {
        guardrail(config(&json!({
            "custom_routes": [{ "route_name": "attack", "utterances": ["u1"], "similarity_threshold": threshold }],
        })))
    };
    for (utterance, threshold, expect) in [
        (SAME, 1.0, "block"),
        (NEAR, 1.0, "allow"),
        (NEAR, 0.89, "block"),
        (NEAR, 0.91, "allow"),
        (FAR, 0.8, "allow"),
    ] {
        let models = Embedder::with(&[("question", QUERY), ("u1", utterance)]);
        let verdict = check(&at(threshold), &models, &["question"], None)
            .await
            .unwrap();
        assert_eq!(word(&verdict), expect, "{utterance:?} at {threshold}");
    }
}

#[tokio::test]
async fn the_closest_utterance_of_a_route_decides_and_the_best_route_wins() {
    let cfg = guardrail(config(&json!({
        "custom_routes": [
            { "route_name": "weak", "utterances": ["w1", "w2"], "similarity_threshold": 0.5 },
            { "route_name": "strong", "utterances": ["s1"], "similarity_threshold": 0.5 },
        ],
    })));
    let models = Embedder::with(&[("question", QUERY), ("w1", FAR), ("w2", NEAR), ("s1", SAME)]);
    let verdict = check(&cfg, &models, &["question"], None).await.unwrap();
    assert_eq!(labels(&verdict), vec!["strong".to_owned()]);
    let only_weak = Embedder::with(&[("question", QUERY), ("w1", FAR), ("w2", NEAR), ("s1", FAR)]);
    let verdict = check(&cfg, &only_weak, &["question"], None).await.unwrap();
    assert_eq!(labels(&verdict), vec!["weak".to_owned()]);
}

#[tokio::test]
async fn flag_action_flags_with_the_route_and_block_is_the_default() {
    let models = Embedder::with(&[("question", QUERY), ("u1", SAME), ("u2", SAME)]);
    let flagged = check(
        &guardrail(config(&json!({ "on_flagged_action": "flag" }))),
        &models,
        &["question"],
        None,
    )
    .await
    .unwrap();
    assert_eq!(word(&flagged), "flag");
    assert_eq!(labels(&flagged), vec!["attack".to_owned()]);
    let blocked = check(&guardrail(config(&json!({}))), &models, &["question"], None)
        .await
        .unwrap();
    assert_eq!(word(&blocked), "block");
}

#[tokio::test]
async fn one_call_carries_the_text_then_every_utterance_to_the_named_group() {
    let models = Embedder::with(&[("question", QUERY)]);
    check(&guardrail(config(&json!({}))), &models, &["question"], None)
        .await
        .unwrap();
    assert_eq!(
        models.calls(),
        vec![(
            "embed-group".to_owned(),
            vec!["question".to_owned(), "u1".to_owned(), "u2".to_owned()]
        )]
    );
}

#[tokio::test]
async fn only_the_last_user_turn_is_embedded_and_an_empty_text_makes_no_call() {
    let models = Embedder::with(&[("current", QUERY), ("u1", SAME)]);
    let structured = vec![
        Message {
            role: Role::User,
            text: "earlier".to_owned(),
        },
        Message {
            role: Role::User,
            text: "current".to_owned(),
        },
    ];
    let verdict = check(
        &guardrail(config(&json!({}))),
        &models,
        &["earlier", "current"],
        Some(structured),
    )
    .await
    .unwrap();
    assert_eq!(word(&verdict), "block");
    assert_eq!(models.calls()[0].1[0], "current");
    let idle = Embedder::default();
    let verdict = check(&guardrail(config(&json!({}))), &idle, &[""], None)
        .await
        .unwrap();
    assert_eq!(word(&verdict), "allow");
    assert!(idle.calls().is_empty());
}

#[tokio::test]
async fn built_in_templates_are_routes_named_after_themselves() {
    let cfg = guardrail(json!({
        "embedding_model": "embed-group",
        "route_templates": ["prompt_injection", "sql_injection"],
    }));
    let models = Embedder::with(&[("question", QUERY)]);
    let calm = check(&cfg, &models, &["question"], None).await.unwrap();
    assert_eq!(word(&calm), "allow");
    let utterances = models.calls()[0].1.len() - 1;
    assert!(utterances > 0);
    let every_text_alike = Embedder::answering(Ok(EmbedReply {
        vectors: vec![vec![1.0, 0.0]; utterances + 1],
        tokens_in: 1,
    }));
    let verdict = check(&cfg, &every_text_alike, &["question"], None)
        .await
        .unwrap();
    assert_eq!(word(&verdict), "block");
    assert_eq!(labels(&verdict), vec!["prompt_injection".to_owned()]);
}

#[tokio::test]
async fn an_embedding_that_cannot_be_read_never_allows() {
    let cfg = guardrail(config(&json!({})));
    let reply = |vectors: Vec<Vec<f32>>| {
        Ok(EmbedReply {
            vectors,
            tokens_in: 1,
        })
    };
    for (models, expect) in [
        (
            Embedder::answering(Err(ModelCallError::Unavailable)),
            DriverFailure::Unreachable,
        ),
        (
            Embedder::answering(Err(ModelCallError::Timeout)),
            DriverFailure::Unreachable,
        ),
        (
            Embedder::answering(Err(ModelCallError::Rejected)),
            DriverFailure::Error,
        ),
        (
            Embedder::answering(reply(vec![vec![1.0, 0.0], vec![1.0, 0.0]])),
            DriverFailure::Unreachable,
        ),
        (
            Embedder::answering(reply(vec![vec![1.0, 0.0], vec![0.0, 0.0], vec![1.0, 0.0]])),
            DriverFailure::Error,
        ),
        (
            Embedder::answering(reply(vec![
                vec![1.0, 0.0],
                vec![1.0, 0.0, 0.0],
                vec![1.0, 0.0],
            ])),
            DriverFailure::Error,
        ),
        (
            Embedder::answering(reply(vec![
                vec![f32::NAN, 0.0],
                vec![1.0, 0.0],
                vec![1.0, 0.0],
            ])),
            DriverFailure::Error,
        ),
    ] {
        let outcome = check(&cfg, &models, &["question"], None).await;
        assert_eq!(outcome.unwrap_err(), expect);
    }
}

#[tokio::test]
async fn an_instance_that_cannot_be_trusted_is_refused_at_save_time() {
    let driver = SemanticGuardDriver::new();
    let valid = |cfg: Value| {
        let cfg = guardrail(cfg);
        let driver = &driver;
        async move { driver.validate(&cfg).await.is_ok() }
    };
    assert!(valid(config(&json!({}))).await);
    assert!(
        valid(json!({ "embedding_model": "g", "route_templates": ["prompt_injection", "sql_injection"] }))
            .await
    );
    for bad in [
        json!({ "embedding_model": "g" }),
        json!({ "embedding_model": "", "route_templates": ["prompt_injection"] }),
        json!({ "embedding_model": "g", "route_templates": ["unknown_template"] }),
        json!({ "embedding_model": "g", "route_templates": ["prompt_injection", "prompt_injection"] }),
        config(&json!({ "similarity_threshold": 0 })),
        config(&json!({ "similarity_threshold": 1.01 })),
        config(&json!({ "on_flagged_action": "passthrough" })),
        config(&json!({ "surprise": true })),
        config(&json!({ "custom_routes": [{ "route_name": "a", "utterances": [] }] })),
        config(
            &json!({ "custom_routes": [{ "route_name": "a", "utterances": ["x"], "similarity_threshold": 0 }] }),
        ),
        config(&json!({ "custom_routes": [{ "route_name": "", "utterances": ["x"] }] })),
        config(&json!({ "custom_routes": [{ "route_name": "a", "utterances": ["  "] }] })),
    ] {
        assert!(!valid(bad.clone()).await, "{bad}");
    }
}
