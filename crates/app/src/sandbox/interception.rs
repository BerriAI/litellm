//! The `code_interpreter_interception` plugin (design §8.23.6): the Responses `code_interpreter`
//! tool becomes the `litellm_code_execution` function tool, so the model hands its code to the
//! gateway, which runs it in the sandbox runner and answers the call itself.
//!
//! A session keeps its sandbox for 15 minutes, at most 10 per identity (state on Redis); a cache
//! that cannot be reached gives the call a new sandbox and never fails it.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::clock::IdGen;
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginOutcome, PluginResult, ResponseView,
};
use litellm_ports::sandbox::{CodeExecRunner, SandboxCache};
use serde_json::{Value, json};

use super::code_exec::{CodeExecLoop, TOOL_NAME, Wire, sandbox_for};

pub const PLUGIN_ID: &str = "code_interpreter_interception";

pub struct CodeInterpreterInterceptionPlugin<R> {
    code: CodeExecLoop<R>,
    cache: Arc<dyn SandboxCache>,
    ids: Arc<dyn IdGen>,
}

fn session_of(request: &Value) -> Option<&str> {
    ["metadata", "litellm_metadata"]
        .into_iter()
        .find_map(|key| request.pointer(&format!("/{key}/session_id"))?.as_str())
        .filter(|id| !id.is_empty())
}

fn is_native(tool: &Value) -> bool {
    tool.get("type").and_then(Value::as_str) == Some("code_interpreter")
}

impl<R: CodeExecRunner> CodeInterpreterInterceptionPlugin<R> {
    pub fn new(
        code: CodeExecLoop<R>,
        cache: Arc<dyn SandboxCache>,
        ids: Arc<dyn IdGen>,
    ) -> CodeInterpreterInterceptionPlugin<R> {
        CodeInterpreterInterceptionPlugin { code, cache, ids }
    }

    fn swap_tool(ctx: &mut CallContextView) -> PluginOutcome {
        if Wire::of_request(&ctx.request) != Wire::Responses {
            return PluginOutcome::CONTINUE;
        }
        let Some(map) = ctx.request.as_object_mut() else {
            return PluginOutcome::CONTINUE;
        };
        let streamed = map.get("stream").and_then(Value::as_bool) == Some(true);
        let Some(tools) = map.get_mut("tools").and_then(Value::as_array_mut) else {
            return PluginOutcome::CONTINUE;
        };
        if !tools.iter().any(is_native) {
            return PluginOutcome::CONTINUE;
        }
        if streamed {
            return PluginOutcome::reject(
                400,
                "code_interpreter_stream_unsupported".to_owned(),
                "code interpreter calls are answered on the whole response, so the request cannot be streamed".to_owned(),
                None,
            );
        }
        let replacement = Wire::Responses.tool();
        let mut placed = false;
        let swapped: Vec<Value> = tools
            .drain(..)
            .filter_map(|tool| {
                if !is_native(&tool) {
                    return Some(tool);
                }
                let first = !placed;
                placed = true;
                first.then(|| replacement.clone())
            })
            .collect();
        *tools = swapped;
        let forced = map.get("tool_choice").is_some_and(|choice| {
            choice.get("type").and_then(Value::as_str) == Some("code_interpreter")
        });
        if forced {
            map.insert(
                "tool_choice".to_owned(),
                json!({ "type": "function", "name": TOOL_NAME }),
            );
        }
        PluginOutcome::MODIFY
    }

    async fn answer(&self, ctx: &CallContextView, out: &mut ResponseView) -> PluginOutcome {
        let ours = Wire::Responses.tool();
        let offered = ctx
            .request
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| tools.contains(&ours));
        if !offered || Wire::of_request(&ctx.request) != Wire::Responses {
            return PluginOutcome::CONTINUE;
        }
        let fresh = self.ids.ulid();
        let sandbox = match session_of(&ctx.request) {
            Some(session) => {
                sandbox_for(
                    self.cache.as_ref(),
                    &ctx.principal.key_id.to_string(),
                    session,
                    fresh,
                )
                .await
            }
            None => fresh,
        };
        match self
            .code
            .run(ctx, out.body.clone(), &[], Some(sandbox))
            .await
        {
            Ok(done) => {
                let changed = done.executions > 0;
                out.body = done.body;
                if changed {
                    PluginOutcome::MODIFY
                } else {
                    PluginOutcome::CONTINUE
                }
            }
            Err(failure) => failure.reject(),
        }
    }
}

impl<R: CodeExecRunner> Plugin for CodeInterpreterInterceptionPlugin<R> {
    fn id(&self) -> &str {
        PLUGIN_ID
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: true,
            post_call: true,
            ..HookSet::default()
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move { Ok(Self::swap_tool(ctx)) })
    }

    fn post_call<'a>(
        &'a self,
        ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move { Ok(self.answer(ctx, out).await) })
    }
}
