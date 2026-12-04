//! The embedding and decisions calls of LLM-backed guardrails (design §8.20.5, §8.20.10) through
//! the request's own pipeline: each is a system-origin child of the request that made it, billed
//! under the caller and never guardrailed again, and a reply that does not answer the question
//! asked is a failure. The upstream is the typed stub of the embeddings and media ports.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::guardrails::billing::GuardrailAttached;
use litellm_app::guardrails::model_caller::PipelineModels;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::bound::GUARDRAIL_OUTPUT_CHARS_PER_TOKEN;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::InlineImage;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::guardrail::{
    Capabilities, DecideReply, EmbedReply, GuardrailCx, GuardrailDriver, ImageCallRequest,
    Metering, ModeSet, ModelCallError, ModelCallReply, PredicateQuestion, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::tenant::{GroupPolicy, GuardrailFixture, InstanceSpec};

use super::binder::{body, publish_all, reached_upstream, serving, wire};
use crate::app::admission::e2e::Setup;
use crate::app::inference::attached::call;
use crate::app::inference::images::{locked, media_group};
use crate::app::inference::rig::{Rig, STUB, STUB_EMBED, TOKENS_PER_INPUT, closed_base};
use crate::support::bounded;
use litellm_infra_postgres::ids::to_uuid;

const EMBED_MODEL: &str = "text-embedding-3-small";
const DECISIONS_MODEL: &str = "perplexity/pplx-decider-v1.2";

#[derive(Debug)]
enum Reply {
    Embed(Result<EmbedReply, ModelCallError>),
    Decide(Result<DecideReply, ModelCallError>),
    Image(Result<ModelCallReply, ModelCallError>),
}

enum Ask {
    Embed(Vec<&'static str>),
    Decide(&'static str, Vec<&'static str>),
    /// One image (its base64 payload) put to the `vision` group.
    Image(&'static str),
}

struct ModelProbe {
    ask: Ask,
    replies: Arc<Mutex<Vec<Reply>>>,
}

impl GuardrailDriver for ModelProbe {
    fn name(&self) -> &'static str {
        "model_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        Some(Metering {
            provider: "gateway".to_owned(),
            model: "model_call".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let reply = match &self.ask {
                Ask::Embed(inputs) => Reply::Embed(
                    cx.models
                        .embed(
                            "emb-group",
                            inputs.iter().map(|text| (*text).to_owned()).collect(),
                        )
                        .await,
                ),
                Ask::Decide(text, names) => Reply::Decide(
                    cx.models
                        .decide(
                            "dec",
                            (*text).to_owned(),
                            names
                                .iter()
                                .map(|name| PredicateQuestion {
                                    name: (*name).to_owned(),
                                    instructions: format!("is it {name}?"),
                                })
                                .collect(),
                        )
                        .await,
                ),
                Ask::Image(base64) => Reply::Image(
                    cx.models
                        .call_with_images(
                            "vision",
                            ImageCallRequest {
                                system: Some("Describe the image in detail.".to_owned()),
                                images: InlineImage::new("image/png", base64).into_iter().collect(),
                                max_output_tokens: None,
                            },
                        )
                        .await,
                ),
            };
            self.replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(reply);
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Run {
    rig: Rig,
    replies: Arc<Mutex<Vec<Reply>>>,
    request: litellm_domain::ids::RequestId,
    /// The one request log record of the client's call.
    record: litellm_domain::request_log::RequestLogRecord,
}

#[derive(Default)]
struct LogRecords(Mutex<Vec<litellm_domain::request_log::RequestLogRecord>>);

impl litellm_ports::request_log::RequestLogSink for LogRecords {
    fn try_record(
        &self,
        record: litellm_domain::request_log::RequestLogRecord,
        _: Option<litellm_ports::request_log::BodyPayload>,
    ) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(record);
    }
}

struct Fixed0;

impl litellm_ports::clock::RandomDraw for Fixed0 {
    fn draw(&self) -> u64 {
        0
    }
}

async fn through_the_pipeline(case: &str, ask: Ask, tweak: impl FnOnce(&Rig)) -> Run {
    let mut rig = Rig::open(case, Setup::default()).await;
    let (_home, _proxy) = serving(&rig, "home-asked", true).await;
    let emb = rig
        .group("emb-group", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    rig.deployment(emb, STUB_EMBED, closed_base(), EMBED_MODEL)
        .await;
    media_group(&mut rig, "dec", DECISIONS_MODEL, 1).await;
    let vision = rig
        .group("vision", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    rig.deployment(vision, STUB, closed_base(), "gpt-4o").await;
    tweak(&rig);
    let replies = Arc::new(Mutex::new(Vec::new()));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &["model_probe"],
            Arc::new(ModelProbe {
                ask,
                replies: Arc::clone(&replies),
            }),
        )
        .unwrap();
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec::new("model_probe", "model_probe", Some(rig.stack.fx.org)),
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "org", rig.stack.fx.org.ulid(), id)
        .await
        .unwrap();
    publish_all(&mut rig).await;
    let models = Arc::new(PipelineModels::default());
    models.connect(&rig.svc);
    wire(&rig, registry, models);
    rig.attached.delegate(Arc::new(GuardrailAttached::new(
        GUARDRAIL_OUTPUT_CHARS_PER_TOKEN,
    )));
    // The call runs under the request log context the HTTP edge would have made, so the model
    // caller's own calls are admitted inside it, as they are in production.
    let sink = Arc::new(LogRecords::default());
    let hook = litellm_app::request_log::RequestLogHook::new(
        sink.clone(),
        Arc::new(litellm_app::request_log::PolicyCache::new()),
        litellm_util::redaction::SecretRedactor::new(16).unwrap(),
        litellm_domain::request_log::AuthFailureDetailLimiter::new(50, 20),
        Arc::new(Fixed0),
        Arc::new(litellm_app::SystemClock),
        uuid::Uuid::nil(),
    );
    let ctx = hook.begin(
        std::net::IpAddr::from([10, 1, 1, 1]),
        Some("suite"),
        litellm_domain::request_log::Surface::Inference,
        litellm_domain::request_log::RouteFamily::new("chat").unwrap(),
    );
    ctx.set_principal(rig.stack.principal().await.as_ref());
    let (request, outcome) = ctx.scope(call(&rig, body("home-asked", "hi", None))).await;
    assert!(reached_upstream(&outcome), "{outcome:?}");
    ctx.finish(litellm_app::request_log::ResponseEnd {
        request_id: Some(request),
        http_status: 502,
        ended_at: jiff::Timestamp::now(),
        cancelled_by_client: false,
        ttft_ms: None,
    });
    let record = sink
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pop()
        .expect("the client's call is recorded once");
    Run {
        rig,
        replies,
        request,
        record,
    }
}

#[tokio::test]
async fn a_judge_call_made_for_the_request_never_replaces_the_requested_model_of_its_record() {
    bounded(async {
        let run = through_the_pipeline("mc_log_model", Ask::Embed(vec!["1"]), |_| {}).await;
        {
            let replies = run.replies.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(
                matches!(replies.as_slice(), [Reply::Embed(Ok(_))]),
                "{replies:?}"
            );
        }
        assert_eq!(
            run.record.requested_model.as_deref(),
            Some("home-asked"),
            "the embedding group the guardrail asked for is not the model the client asked for"
        );
        assert_eq!(system_children(&run).await, 1, "the judge call did run");
        run.rig.close().await;
    })
    .await;
}

async fn system_children(run: &Run) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM billing_operations c
               JOIN billing_operations p ON p.id = c.parent_operation_id
               WHERE p.request_id = $1 AND p.slot = 0 AND c.request_id <> $1 AND c.origin = 'system'"#,
        to_uuid(run.request.ulid())
    )
    .fetch_one(run.rig.pg())
    .await
    .unwrap()
}

#[tokio::test]
async fn an_embedding_call_is_a_billed_child_and_returns_one_vector_per_input() {
    bounded(async {
        let run = through_the_pipeline("mc_embed", Ask::Embed(vec!["1", "2", "3"]), |_| {}).await;
        {
            let replies = run.replies.lock().unwrap_or_else(PoisonError::into_inner);
            let [Reply::Embed(Ok(reply))] = replies.as_slice() else {
                panic!("one embedding was expected: {replies:?}");
            };
            assert_eq!(reply.vectors, vec![vec![1.0], vec![2.0], vec![3.0]]);
            assert_eq!(reply.tokens_in, TOKENS_PER_INPUT * 3);
        }
        assert_eq!(
            run.rig.stub_embed.seen.lock().unwrap().clone(),
            vec![vec!["1".to_owned(), "2".to_owned(), "3".to_owned()]],
            "the inputs reached the embeddings deployment in one call, in order"
        );
        assert_eq!(system_children(&run).await, 1);
        run.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_embedding_reply_with_a_missing_vector_is_a_failure_not_a_short_answer() {
    bounded(async {
        let run = through_the_pipeline("mc_embed_short", Ask::Embed(vec!["1", "2"]), |rig| {
            rig.stub_embed.short.store(true, Ordering::SeqCst);
        })
        .await;
        {
            let replies = run.replies.lock().unwrap_or_else(PoisonError::into_inner);
            assert!(
                matches!(
                    replies.as_slice(),
                    [Reply::Embed(Err(ModelCallError::Unavailable))]
                ),
                "{replies:?}"
            );
        }
        run.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_decisions_call_is_a_billed_child_and_answers_each_question_by_name() {
    bounded(async {
        let run = through_the_pipeline(
            "mc_decide",
            Ask::Decide("the ticket text", vec!["urgent", "angry"]),
            |_| {},
        )
        .await;
        {
            let replies = run.replies.lock().unwrap_or_else(PoisonError::into_inner);
            let [Reply::Decide(Ok(reply))] = replies.as_slice() else {
                panic!("one decisions answer was expected: {replies:?}");
            };
            assert_eq!(
                reply.probabilities,
                vec![Some(0.75), Some(0.75)],
                "the stub answers every predicate with 0.75"
            );
        }
        {
            let seen = locked(&run.rig.stub_media.seen);
            assert_eq!(seen.decisions.len(), 1, "one decisions call upstream");
            let rendered = format!("{:?}", seen.decisions[0]);
            assert!(rendered.contains("the ticket text"), "{rendered}");
            for name in ["urgent", "angry"] {
                assert!(rendered.contains(name), "{name} is asked: {rendered}");
            }
        }
        assert_eq!(system_children(&run).await, 1);
        run.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_image_call_is_a_billed_child_and_the_image_reaches_the_model_as_a_data_url() {
    bounded(async {
        let run = through_the_pipeline("mc_image", Ask::Image("QUJD"), |_| {}).await;
        {
            let replies = run.replies.lock().unwrap_or_else(PoisonError::into_inner);
            let [Reply::Image(Ok(_))] = replies.as_slice() else {
                panic!("one description was expected: {replies:?}");
            };
        }
        {
            let seen = run.rig.stub.seen.lock().unwrap();
            let described: Vec<String> = seen
                .iter()
                .map(|request| format!("{request:?}"))
                .filter(|rendered| rendered.contains("data:image/png;base64,QUJD"))
                .collect();
            assert_eq!(described.len(), 1, "one call carried the image: {seen:?}");
            assert!(
                described[0].contains("Describe the image in detail."),
                "{}",
                described[0]
            );
        }
        assert_eq!(system_children(&run).await, 1);
        run.rig.close().await;
    })
    .await;
}
