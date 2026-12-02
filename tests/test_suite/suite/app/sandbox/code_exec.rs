//! The code execution loop and the code interpreter interception (design §8.23.4, §8.23.6).
//!
//! D2 exception: the runner, the meter, the rerun path and the sandbox cache are typed stand-ins
//! that record what they are asked (the ledger side is covered over the real ledger in
//! `app::sandbox::billing`, the Redis side in `infra_redis::sandbox_cache`); the loop and the
//! plugin are the real ones.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::plugins::rerun::{RerunFailure, RerunModel};
use litellm_app::sandbox::ExecutionCharge;
use litellm_app::sandbox::code_exec::{
    CodeExecConfig, CodeExecLoop, ExecutionMeter, LoopFailure, MeterFailure, Reservation,
    SANDBOX_CACHE, sandbox_for,
};
use litellm_app::sandbox::interception::CodeInterpreterInterceptionPlugin;
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId};
use litellm_domain::sandbox::harness_wire::{CodeExecBody, CodeExecFile, CodeExecReply};
use litellm_ports::plugin::{
    CallContextView, Plugin, PluginAction, PrincipalSummary, ResponseView,
};
use litellm_ports::sandbox::{
    CodeExecRunner, RunnerError, SandboxCache, SandboxCacheError, SandboxCachePolicy,
};
use serde_json::{Value, json};
use ulid::Ulid;

#[derive(Default)]
struct Runner {
    calls: Mutex<Vec<CodeExecBody>>,
    reply: Mutex<Option<CodeExecReply>>,
}

fn reply(stdout: &str) -> CodeExecReply {
    CodeExecReply {
        stdout: stdout.to_owned(),
        stderr: String::new(),
        error: None,
        truncated: false,
        files: Vec::new(),
        files_refused: Vec::new(),
        elapsed_ms: 1_200,
    }
}

pub(crate) struct Handle(Arc<Runner>);

impl CodeExecRunner for Handle {
    fn execute(
        &self,
        request: &CodeExecBody,
    ) -> impl Future<Output = Result<CodeExecReply, RunnerError>> + Send {
        let runner = &self.0;
        runner
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        let answer = runner
            .reply
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| reply("ok"));
        std::future::ready(Ok(answer))
    }
}

#[derive(Default)]
struct Meter {
    reserved: Mutex<Vec<(u32, u32)>>,
    settled: Mutex<Vec<ExecutionCharge>>,
    deny_from: Mutex<Option<u32>>,
}

impl ExecutionMeter for Meter {
    fn reserve<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        part: u32,
        max_seconds: u32,
    ) -> BoxFuture<'a, Result<Reservation, MeterFailure>> {
        Box::pin(async move {
            let deny = *self
                .deny_from
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if deny.is_some_and(|from| part >= from) {
                return Err(MeterFailure::BudgetDenied);
            }
            self.reserved
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((part, max_seconds));
            Ok(Reservation::new(max_seconds, part))
        })
    }

    fn settle<'a>(
        &'a self,
        _reservation: Reservation,
        charge: ExecutionCharge,
    ) -> BoxFuture<'a, Result<(), MeterFailure>> {
        Box::pin(async move {
            self.settled
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(charge);
            Ok(())
        })
    }
}

/// Answers every rerun from a script; once it is empty the model asks for code again, which is
/// how a model that never stops looks.
#[derive(Default)]
struct Rerun {
    script: Mutex<VecDeque<Value>>,
    parts: Mutex<Vec<u32>>,
    requests: Mutex<Vec<Value>>,
}

fn code_call(code: &str) -> Value {
    json!({ "content": [{ "type": "tool_use", "id": "u1",
        "name": "litellm_code_execution", "input": { "code": code } }] })
}

fn answer(text: &str) -> Value {
    json!({ "content": [{ "type": "text", "text": text }] })
}

impl RerunModel for Rerun {
    fn rerun<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        request: Value,
        part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>> {
        Box::pin(async move {
            self.parts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(part_index);
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request);
            Ok(self
                .script
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or_else(|| code_call("again")))
        })
    }
}

struct Rig {
    code: CodeExecLoop<Handle>,
    runner: Arc<Runner>,
    meter: Arc<Meter>,
    rerun: Arc<Rerun>,
}

fn rig_with(config: CodeExecConfig) -> Rig {
    let runner = Arc::new(Runner::default());
    let meter = Arc::new(Meter::default());
    let rerun = Arc::new(Rerun::default());
    Rig {
        code: CodeExecLoop::new(
            Handle(runner.clone()),
            meter.clone(),
            rerun.clone(),
            Arc::new(UlidGen),
            config,
        ),
        runner,
        meter,
        rerun,
    }
}

fn config() -> CodeExecConfig {
    CodeExecConfig::new("local".to_owned(), 10, Duration::from_secs(120), false).unwrap()
}

fn view(request: Value) -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: ApiKeyId::new(Ulid::new()),
            team_id: Some(TeamId::new(Ulid::new())),
            org_id: Some(OrgId::new(Ulid::new())),
        },
        group: "claude".to_owned(),
        model: "claude".to_owned(),
        tags: Vec::new(),
        request,
    }
}

fn conversation() -> Value {
    json!({ "model": "claude", "max_tokens": 64, "system": "rules",
        "messages": [{ "role": "user", "content": "plot it" }] })
}

#[tokio::test]
async fn loop_stops_at_10_rounds_and_120s_per_round() {
    let rig = rig_with(config());
    let ctx = view(conversation());
    let result = rig.code.run(&ctx, code_call("start"), &[], None).await;
    assert_eq!(result.unwrap_err(), LoopFailure::MaxRounds);
    let calls = rig.runner.calls.lock().unwrap();
    assert_eq!(calls.len(), 10, "ten executions and no eleventh");
    assert!(calls.iter().all(|call| call.timeout_secs == 120));
}

#[tokio::test]
async fn code_exec_session_mounts_skill_files_read_only_and_has_no_network_by_default() {
    let rig = rig_with(config());
    rig.rerun.script.lock().unwrap().push_back(answer("done"));
    let files = vec![CodeExecFile {
        path: "skills/litellm_skill_x/tool.py".to_owned(),
        content_b64: STANDARD.encode("print(1)"),
    }];
    let ctx = view(conversation());
    let done = rig
        .code
        .run(&ctx, code_call("import tool"), &files, None)
        .await
        .unwrap();
    let calls = rig.runner.calls.lock().unwrap();
    assert_eq!(calls[0].files, files);
    assert!(
        !calls[0].allow_network,
        "the network is off unless the operator turned it on"
    );
    assert_eq!(calls[0].backend, "local");
    assert_eq!(calls[0].org, ctx.principal.org_id.unwrap());
    assert_eq!(done.body["content"][0]["text"], "done");
    assert_eq!(done.executions, 1);
}

#[tokio::test]
async fn generated_files_over_the_output_cap_are_refused_not_truncated_silently() {
    let rig = rig_with(config().with_output_caps(1, 8));
    rig.rerun.script.lock().unwrap().push_back(answer("done"));
    let mut produced = reply("made files");
    produced.files = vec![
        CodeExecFile {
            path: "small.txt".to_owned(),
            content_b64: STANDARD.encode("tiny"),
        },
        CodeExecFile {
            path: "large.bin".to_owned(),
            content_b64: STANDARD.encode("far more than eight bytes"),
        },
        CodeExecFile {
            path: "second.txt".to_owned(),
            content_b64: STANDARD.encode("ok"),
        },
    ];
    produced.files_refused = vec!["runner_refused.bin".to_owned()];
    *rig.runner.reply.lock().unwrap() = Some(produced);
    let ctx = view(conversation());
    let done = rig
        .code
        .run(&ctx, code_call("write"), &[], None)
        .await
        .unwrap();
    assert_eq!(done.files.len(), 1);
    assert_eq!(done.files[0].name, "small.txt");
    assert_eq!(
        done.files[0].content_base64,
        STANDARD.encode("tiny"),
        "a kept file is whole"
    );
    assert_eq!(
        done.refused,
        ["large.bin", "second.txt", "runner_refused.bin"]
    );
    assert_eq!(done.body["litellm_files_refused"][0], "large.bin");
    let requests = rig.rerun.requests.lock().unwrap();
    let result = requests[0]["messages"][2]["content"][0]["content"]
        .as_str()
        .unwrap();
    assert!(result.contains("refused") && result.contains("large.bin"));
}

#[tokio::test]
async fn each_execution_bills_sandbox_seconds_and_each_model_round_is_a_new_part() {
    let rig = rig_with(config());
    {
        let mut script = rig.rerun.script.lock().unwrap();
        script.push_back(code_call("second"));
        script.push_back(answer("done"));
    }
    let ctx = view(conversation());
    rig.code
        .run(&ctx, code_call("first"), &[], None)
        .await
        .unwrap();
    // Executions are parts 0 and 1, the model calls that follow them parts 1 and 2.
    assert_eq!(*rig.meter.reserved.lock().unwrap(), [(0, 120), (1, 120)]);
    assert_eq!(*rig.rerun.parts.lock().unwrap(), [1, 2]);
    // 1200 ms rounds up to 2 seconds.
    assert_eq!(
        *rig.meter.settled.lock().unwrap(),
        [ExecutionCharge::Seconds(2), ExecutionCharge::Seconds(2)]
    );
}

#[tokio::test]
async fn hard_budget_denial_mid_loop_ends_the_loop_with_a_clear_error_and_keeps_executed_rounds_billed()
 {
    let rig = rig_with(config());
    *rig.meter.deny_from.lock().unwrap() = Some(1);
    rig.rerun
        .script
        .lock()
        .unwrap()
        .push_back(code_call("second"));
    let ctx = view(conversation());
    let failure = rig
        .code
        .run(&ctx, code_call("first"), &[], None)
        .await
        .unwrap_err();
    assert_eq!(failure, LoopFailure::BudgetDenied);
    let outcome = failure.reject();
    let PluginAction::Reject { status, code, .. } = outcome.action else {
        panic!("a denied budget must refuse");
    };
    assert_eq!((status, code.as_str()), (402, "budget_exceeded"));
    assert_eq!(rig.runner.calls.lock().unwrap().len(), 1);
    assert_eq!(
        *rig.meter.settled.lock().unwrap(),
        [ExecutionCharge::Seconds(2)]
    );
}

#[tokio::test]
async fn tool_arguments_that_are_not_code_are_answered_as_an_error_without_running_anything() {
    let rig = rig_with(config());
    rig.rerun.script.lock().unwrap().push_back(answer("done"));
    let ctx = view(conversation());
    let body = json!({ "content": [{ "type": "tool_use", "id": "u1",
        "name": "litellm_code_execution", "input": { "cmd": "rm -rf /" } }] });
    rig.code.run(&ctx, body, &[], None).await.unwrap();
    assert!(rig.runner.calls.lock().unwrap().is_empty());
    assert!(rig.meter.reserved.lock().unwrap().is_empty());
    let requests = rig.rerun.requests.lock().unwrap();
    assert_eq!(requests[0]["messages"][2]["content"][0]["is_error"], true);
}

#[test]
fn code_exec_tool_arguments_are_data_and_never_reach_the_gateway_shell() {
    for (name, source) in [
        (
            "code_exec",
            include_str!("../../../../../crates/app/src/sandbox/code_exec.rs"),
        ),
        (
            "interception",
            include_str!("../../../../../crates/app/src/sandbox/interception.rs"),
        ),
        (
            "injection",
            include_str!("../../../../../crates/app/src/platform/skills/injection.rs"),
        ),
    ] {
        for forbidden in ["Command::new", "std::process", "tokio::process", ".spawn("] {
            assert!(
                !source.contains(forbidden),
                "{name} must not start processes in the gateway: found {forbidden}"
            );
        }
    }
}

struct Cache {
    fail: bool,
}

impl SandboxCache for Cache {
    fn acquire<'a>(
        &'a self,
        _identity: &'a str,
        _session: &'a str,
        _fresh: Ulid,
        _policy: SandboxCachePolicy,
    ) -> BoxFuture<'a, Result<Ulid, SandboxCacheError>> {
        Box::pin(async move {
            if self.fail {
                Err(SandboxCacheError::Unavailable)
            } else {
                Ok(Ulid::from_parts(1, 1))
            }
        })
    }
}

#[tokio::test]
async fn redis_state_failure_degrades_to_a_new_sandbox_not_a_request_failure() {
    let fresh = Ulid::new();
    assert_eq!(
        sandbox_for(&Cache { fail: true }, "k", "s", fresh).await,
        fresh
    );
    assert_eq!(
        sandbox_for(&Cache { fail: false }, "k", "s", fresh).await,
        Ulid::from_parts(1, 1)
    );
    assert_eq!(SANDBOX_CACHE.cap, 10);
    assert_eq!(SANDBOX_CACHE.ttl, Duration::from_secs(15 * 60));
}

fn responses_request() -> Value {
    json!({ "model": "gpt", "input": "plot it",
        "tools": [{ "type": "code_interpreter", "container": { "type": "auto" } },
                  { "type": "function", "name": "weather", "parameters": {} }],
        "tool_choice": { "type": "code_interpreter" } })
}

fn interception(rig: &Rig) -> CodeInterpreterInterceptionPlugin<Handle> {
    let loop_over = CodeExecLoop::new(
        Handle(rig.runner.clone()),
        rig.meter.clone(),
        rig.rerun.clone(),
        Arc::new(UlidGen),
        config(),
    );
    CodeInterpreterInterceptionPlugin::new(
        loop_over,
        Arc::new(Cache { fail: true }),
        Arc::new(UlidGen),
    )
}

#[tokio::test]
async fn the_code_interpreter_tool_becomes_the_code_execution_function_tool() {
    let rig = rig_with(config());
    let plugin = interception(&rig);
    let mut ctx = view(responses_request());
    let outcome = plugin.pre_call(&mut ctx).await.unwrap();
    assert_eq!(outcome.action, PluginAction::Modify);
    let tools = ctx.request["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["name"], "litellm_code_execution");
    assert_eq!(tools[1]["name"], "weather");
    assert_eq!(ctx.request["tool_choice"]["name"], "litellm_code_execution");
}

#[tokio::test]
async fn an_interception_answers_function_calls_and_adds_code_interpreter_items() {
    let rig = rig_with(config());
    let plugin = interception(&rig);
    let mut ctx = view(responses_request());
    plugin.pre_call(&mut ctx).await.unwrap();
    rig.rerun.script.lock().unwrap().push_back(json!({
        "output": [{ "type": "message", "content": [{ "type": "output_text", "text": "done" }] }]
    }));
    let mut out = ResponseView {
        status: 200,
        body: json!({ "output": [{ "type": "function_call", "call_id": "c1",
            "name": "litellm_code_execution", "arguments": "{\"code\":\"print(1)\"}" }] }),
    };
    let outcome = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert_eq!(outcome.action, PluginAction::Modify);
    assert_eq!(out.body["output"][0]["type"], "code_interpreter_call");
    assert_eq!(out.body["output"][0]["outputs"][0]["logs"], "ok");
    let requests = rig.rerun.requests.lock().unwrap();
    let input = requests[0]["input"].as_array().unwrap();
    assert_eq!(input.last().unwrap()["type"], "function_call_output");
}

#[tokio::test]
async fn a_client_function_with_the_same_name_is_not_executed() {
    let rig = rig_with(config());
    let plugin = interception(&rig);
    let ctx = view(json!({ "model": "gpt", "input": "hi", "tools": [{
        "type": "function", "name": "litellm_code_execution", "parameters": {} }] }));
    let mut out = ResponseView {
        status: 200,
        body: json!({ "output": [{ "type": "function_call", "call_id": "c1",
            "name": "litellm_code_execution", "arguments": "{\"code\":\"x\"}" }] }),
    };
    let before = out.body.clone();
    let outcome = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert_eq!(outcome.action, PluginAction::Continue);
    assert_eq!(out.body, before);
    assert!(rig.runner.calls.lock().unwrap().is_empty());
}

/// A loop over stand-in collaborators, for the chain assembly.
pub(crate) fn assembly_loop() -> CodeExecLoop<Handle> {
    rig_with(config()).code
}

pub(crate) fn assembly_cache() -> Arc<dyn SandboxCache> {
    Arc::new(Cache { fail: true })
}
