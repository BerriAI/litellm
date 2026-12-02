//! Which calls run the gateway plugins (design §8.6, §8.23): the rerun a plugin asked for does
//! not run them again, because the plugin would meet itself; a guarded round of a tool loop is a
//! client-facing call and keeps them. The guardrails are bound apart from the plugins
//! (`svc.guardrails` in the pipeline's `freeze`, appended to the plugins as `bound.bindings`), so
//! a rerun keeps the guardrails its call carries; those are run and refused per round by
//! `app::mcp::round::a_block_guardrail_on_a_later_round_refuses_that_round_and_keeps_earlier_rounds`.
//!
//! D2 exception: the upstream is the rig's typed `StubChat`; the plugin is a counter.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::auth::Principal;
use litellm_app::inference::CallScope;
use litellm_app::mcp::bridge::RoundModel;
use litellm_app::mcp::round::PipelineRoundModel;
use litellm_app::plugins::rerun::RerunModel;
use litellm_app::plugins::runtime::PipelineRerun;
use litellm_app::plugins::{DuringScope, FailureMode, PluginBinding, PluginMode};
use litellm_domain::ids::{ApiKeyId, RequestId};
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginResult, PrincipalSummary, ResponseView,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Rig, chat as chat_body};
use crate::app::subcall::{request, stocked_with};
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
async fn a_guarded_round_of_a_tool_loop_still_runs_the_gateway_plugins() {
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
