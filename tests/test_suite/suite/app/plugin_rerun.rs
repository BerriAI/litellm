//! Which calls run the gateway plugins (design §8.6, §8.23): only a call that is not internal and
//! the rounds of a tool loop that serve a client (`InternalCall::run_gateway_plugins`). A guardrail
//! judge call, a sub call and the rerun a plugin asked for do not: a plugin must not rewrite the
//! model call of a guardrail, and a rerun would meet the plugin that asked for it. The guardrails
//! are bound apart from the plugins (`svc.guardrails` in the pipeline's `freeze`, appended to the
//! chain as `bound.bindings`), so they do not depend on that choice; a guarded round runs them as
//! tested by `app::mcp::round::a_block_guardrail_on_a_later_round_refuses_that_round_and_keeps_earlier_rounds`.
//!
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::auth::Principal;
use litellm_app::guardrails::binder::RequestModelsFactory;
use litellm_app::guardrails::model_caller::PipelineModels;
use litellm_app::inference::CallScope;
use litellm_app::mcp::bridge::RoundModel;
use litellm_app::mcp::round::PipelineRoundModel;
use litellm_app::plugins::rerun::{RerunFailure, RerunModel};
use litellm_app::plugins::runtime::PipelineRerun;
use litellm_app::plugins::{DuringScope, FailureMode, PluginBinding, PluginMode};
use litellm_app::subcall::{SubCallOpts, SubCallShape};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{ApiKeyId, RequestId};
use litellm_ports::guardrail::ModelCallRequest;
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginResult, PrincipalSummary, ResponseView,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Rig, chat as chat_body};
use crate::app::mcp::round::{guard_key, parts_in};
use crate::app::subcall::{drained, parent_of, request, runner, stocked_with};
use crate::support::bounded;

#[derive(Default)]
struct Counting {
    pre: AtomicUsize,
    post: AtomicUsize,
}

struct Counter(Arc<Counting>);

impl Plugin for Counter {
    fn id(&self) -> &str {
        "counting"
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: true,
            post_call: true,
            ..HookSet::default()
        }
    }

    fn pre_call<'a>(&'a self, _ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        self.0.pre.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok(
            litellm_ports::plugin::PluginOutcome::CONTINUE,
        )))
    }

    fn post_call<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        _out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        self.0.post.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok(
            litellm_ports::plugin::PluginOutcome::CONTINUE,
        )))
    }
}

fn counting() -> (Arc<Counting>, PluginBinding) {
    let counts = Arc::new(Counting::default());
    let binding = PluginBinding {
        plugin: Arc::new(Counter(Arc::clone(&counts))),
        failure_mode: FailureMode::FailClosed,
        timeout: Duration::from_secs(5),
        mode: PluginMode::Blocking,
        requires_full_response: false,
        full_buffer_limit: None,
        during: DuringScope::PerAttempt,
    };
    (counts, binding)
}

async fn principal_of(rig: &Rig) -> Arc<Principal> {
    let inbound = rig.inbound(json!({}), &[]);
    litellm_app::identity::api_auth::ApiAuthentication::authenticate_inference(
        &rig.services().auth,
        inbound.creds.as_ref(),
        &inbound.ctx,
    )
    .await
    .unwrap()
}

fn view_of(principal: &Principal, request: Value) -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: principal.key.unwrap_or_else(|| ApiKeyId::new(Ulid::nil())),
            team_id: Some(principal.team),
            org_id: Some(principal.org),
        },
        group: "chat".to_owned(),
        model: "chat".to_owned(),
        tags: Vec::new(),
        request,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plugin_rerun_does_not_re_enter_the_plugin_that_asked_for_it() {
    bounded(async {
        let (counts, binding) = counting();
        let rig = stocked_with("plugin_rerun_recursion", Setup::default(), vec![binding]).await;
        let principal = principal_of(&rig).await;
        let mut body = chat_body("chat");
        body["messages"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({ "role": "system", "content": "rules" }));
        let ctx = view_of(&principal, body.clone());
        let scope = CallScope::new(
            Arc::clone(&principal),
            RequestId::from_ulid(Ulid::new()),
            CancellationToken::new(),
        );
        let rerun = PipelineRerun::new(rig.services());
        let answer = scope
            .run(async { rerun.rerun(&ctx, body, 0).await })
            .await
            .unwrap();
        assert!(
            answer.get("choices").is_some(),
            "the model answered: {answer}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(counts.pre.load(Ordering::SeqCst), 0, "pre_call re-entered");
        assert_eq!(
            counts.post.load(Ordering::SeqCst),
            0,
            "post_call re-entered"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_tool_loop_round_is_seen_by_the_gateway_plugins() {
    bounded(async {
        let (counts, binding) = counting();
        let rig = stocked_with("plugin_rerun_round", Setup::default(), vec![binding]).await;
        let model = PipelineRoundModel::new(
            rig.services(),
            principal_of(&rig).await,
            &request("chat"),
            RequestId::from_ulid(Ulid::new()),
            CancellationToken::new(),
        )
        .unwrap();
        let messages = vec![json!({ "role": "user", "content": "hello" })];
        model.round(0, &messages, &[]).await.unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            counts.pre.load(Ordering::SeqCst),
            1,
            "a round keeps the plugins"
        );
        assert_eq!(counts.post.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_guardrail_judge_call_is_not_seen_by_a_gateway_plugin() {
    bounded(async {
        let (counts, binding) = counting();
        let rig = stocked_with("plugin_rerun_judge", Setup::default(), vec![binding]).await;
        let parent = parent_of(&rig, UsageOrigin::System).await;
        counts.pre.store(0, Ordering::SeqCst);
        counts.post.store(0, Ordering::SeqCst);
        let models = PipelineModels::default();
        models.connect(&rig.services());
        let caller = models.for_request(&parent.principal, parent.request_id.unwrap());
        caller
            .0
            .call(
                "chat",
                ModelCallRequest {
                    system: None,
                    user: "judge this".to_owned(),
                    max_output_tokens: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            counts.pre.load(Ordering::SeqCst),
            0,
            "a plugin saw the judge call"
        );
        assert_eq!(counts.post.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_sub_call_is_not_seen_by_a_gateway_plugin() {
    bounded(async {
        let (counts, binding) = counting();
        let rig = stocked_with("plugin_rerun_subcall", Setup::default(), vec![binding]).await;
        let parent = parent_of(&rig, UsageOrigin::User).await;
        counts.pre.store(0, Ordering::SeqCst);
        counts.post.store(0, Ordering::SeqCst);
        runner(&rig)
            .chat(
                &parent,
                request("chat"),
                SubCallOpts {
                    timeout: Duration::from_secs(30),
                    shape: SubCallShape::Independent,
                },
            )
            .await
            .unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            counts.pre.load(Ordering::SeqCst),
            0,
            "a plugin saw the sub call"
        );
        assert_eq!(counts.post.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

/// The request body of a rerun whose conversation holds `text` (a guardrail driver blocks the
/// marker `BLOCKME`).
/// A system message makes the body provably a chat request: user messages alone fit the Messages
/// wire as well, and `proven_shape` then leaves the wire to Messages, which needs `max_tokens`.
fn rerun_body(text: &str) -> Value {
    let mut body = chat_body("chat");
    body["messages"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({ "role": "system", "content": "be brief" }));
    body["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "role": "user", "content": text }));
    body
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plugin_rerun_at_a_later_part_runs_the_requests_guardrails() {
    bounded(async {
        let mut rig = stocked_with("plugin_rerun_guardrails", Setup::default(), Vec::new()).await;
        guard_key(&mut rig).await;
        let principal = principal_of(&rig).await;
        let request_id = RequestId::from_ulid(Ulid::new());
        let scope = CallScope::new(Arc::clone(&principal), request_id, CancellationToken::new());
        let rerun = PipelineRerun::new(rig.services());
        let clean = rerun_body("tell me more");
        let ctx = view_of(&principal, clean.clone());

        // Part 1 with nothing for the guardrail to refuse is answered.
        let answer = scope
            .run(async { rerun.rerun(&ctx, clean, 1).await })
            .await
            .unwrap();
        assert!(answer.get("choices").is_some(), "{answer}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);

        // Parts 1 and 2 whose conversation the guardrail refuses never reach the model: no part
        // skips the guardrails.
        for part in [1, 2] {
            let blocked = rerun_body("BLOCKME");
            let ctx = view_of(&principal, blocked.clone());
            let outcome = scope
                .run(async { rerun.rerun(&ctx, blocked, part).await })
                .await;
            assert_eq!(outcome, Err(RerunFailure::Failed), "part {part}");
            assert_eq!(
                rig.stub.calls.load(Ordering::SeqCst),
                1,
                "part {part} reached the model past the guardrail"
            );
        }
        drained(&rig).await;
        assert_eq!(
            parts_in(rig.pg(), request_id).await,
            [1],
            "only the answered rerun is booked"
        );
        rig.close().await;
    })
    .await;
}
