//! `AssistantsProvider` on the OpenAI wire (`OpenAI-Beta: assistants=v2`): assistants, threads,
//! messages and non-streaming runs. A run is polled below its thread, so its job reference
//! carries both ids.

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::events::Parsed;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_ports::provider::{
    AssistantsProvider, Call, CallResult, CancelAck, Created, DeleteOutcome, DeploymentView,
    JobPoll, JobTerminal, Outcome, ProviderFuture, ProviderJobRef, ProviderResourceRef,
    ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::assistants::{self, RunStage};
use serde_json::Value;

use crate::families::{Ctx, OpenAiFamilies, Spec, created, nested_ref, split_ref};
use crate::usage::{requested, run};

const ASSISTANTS: &str = "assistants";
const THREADS: &str = "threads";
const MESSAGES: &str = "messages";
const RUNS: &str = "runs";

/// One event of a streamed run. The event that ends the run (finished, failed, cancelled,
/// expired or stopped for tool outputs) carries its usage, `requested` when the provider reports
/// none; an `error` event is an in-band upstream failure.
fn run_event(
    event: Option<&str>,
    data: &str,
) -> Result<Parsed<assistants::RunEvent>, UpstreamError> {
    let name = event.ok_or_else(malformed)?;
    let data: Value = serde_json::from_str(data).map_err(|_| malformed())?;
    if name == "error" {
        let code = data
            .pointer("/error/code")
            .or_else(|| data.get("code"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        return Err(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: None,
            provider_code: code,
            retry_after: None,
            sent: true,
        });
    }
    let chunk = assistants::RunEvent {
        event: name.to_owned(),
        data,
    };
    let terminal = chunk.run().and_then(|ended| match ended.stage() {
        RunStage::Active | RunStage::Unknown => None,
        RunStage::RequiresAction
        | RunStage::Completed
        | RunStage::Failed
        | RunStage::Cancelled
        | RunStage::Expired => Some(ended.usage.value().map_or_else(requested, run)),
    });
    Ok(Parsed::Event { chunk, terminal })
}

fn phase(run: assistants::Run) -> JobPoll<assistants::Run> {
    match run.stage() {
        RunStage::Active | RunStage::Unknown => JobPoll::Running(run),
        RunStage::RequiresAction | RunStage::Completed => {
            JobPoll::Terminal(run, JobTerminal::Completed)
        }
        RunStage::Failed => JobPoll::Terminal(run, JobTerminal::Failed),
        RunStage::Cancelled => JobPoll::Terminal(run, JobTerminal::Cancelled),
        RunStage::Expired => JobPoll::Terminal(run, JobTerminal::Expired),
    }
}

impl AssistantsProvider for OpenAiFamilies {
    fn create_assistant_on<'a>(
        &'a self,
        call: Call<'a, assistants::CreateAssistantRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Assistant>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.model = upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned();
            let assistant: assistants::Assistant = self
                .json(&ctx, Spec::post(&[ASSISTANTS]).json(&request)?)
                .await?;
            Ok(created(&assistant.id.clone(), assistant))
        })
    }

    fn get_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        Box::pin(async move {
            self.json(
                &Ctx::bare(d, c),
                Spec::get(&[ASSISTANTS, assistant.expose()]),
            )
            .await
        })
    }

    fn update_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
        request: &'a assistants::UpdateAssistantRequest,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        Box::pin(async move {
            let spec = Spec::post(&[ASSISTANTS, assistant.expose()]).json(request)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_assistant_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        assistant: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(&Ctx::bare(d, c), &[ASSISTANTS, assistant.expose()])
                .await
        })
    }

    fn create_thread_on<'a>(
        &'a self,
        call: Call<'a, assistants::CreateThreadRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Thread>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let thread: assistants::Thread = self
                .json(&ctx, Spec::post(&[THREADS]).json(&call.request)?)
                .await?;
            Ok(created(&thread.id.clone(), thread))
        })
    }

    fn get_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Thread> {
        Box::pin(async move {
            self.json(&Ctx::bare(d, c), Spec::get(&[THREADS, thread.expose()]))
                .await
        })
    }

    fn update_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        request: &'a assistants::UpdateThreadRequest,
    ) -> ProviderFuture<'a, assistants::Thread> {
        Box::pin(async move {
            let spec = Spec::post(&[THREADS, thread.expose()]).json(request)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_thread_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.remove(&Ctx::bare(d, c), &[THREADS, thread.expose()])
                .await
        })
    }

    fn create_message_on<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateMessageRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Message>> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let spec = Spec::post(&[THREADS, thread.expose(), MESSAGES]).json(&call.request)?;
            let message: assistants::Message = self.json(&ctx, spec).await?;
            Ok(created(&message.id.clone(), message))
        })
    }

    fn get_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Message> {
        Box::pin(async move {
            let spec = Spec::get(&[THREADS, thread.expose(), MESSAGES, message.expose()]);
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn update_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
        request: &'a assistants::UpdateMessageRequest,
    ) -> ProviderFuture<'a, assistants::Message> {
        Box::pin(async move {
            let spec = Spec::post(&[THREADS, thread.expose(), MESSAGES, message.expose()])
                .json(request)?;
            self.json(&Ctx::bare(d, c), spec).await
        })
    }

    fn delete_message_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        thread: &'a ProviderResourceRef,
        message: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            let path = [THREADS, thread.expose(), MESSAGES, message.expose()];
            self.remove(&Ctx::bare(d, c), &path).await
        })
    }

    fn submit_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            if request.stream == Some(true) {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            if request.model.is_some() {
                request.model =
                    Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
            }
            let spec = Spec::post(&[THREADS, thread.expose(), RUNS]).json(&request)?;
            let started: assistants::Run = self.json(&ctx, spec).await?;
            Ok(nested_ref(thread.expose(), &started.id))
        })
    }

    fn stream_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> CallResult<'a, assistants::Run, assistants::RunEvent> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.stream = Some(true);
            if request.model.is_some() {
                request.model =
                    Some(upstream_model_of(ctx.d.row, ctx.d.captured_model).into_owned());
            }
            let spec = Spec::post(&[THREADS, thread.expose(), RUNS]).json(&request)?;
            Ok(Outcome::Stream(
                self.sse_named(&ctx, spec, run_event).await?,
            ))
        })
    }

    fn stream_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        job: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> CallResult<'a, assistants::Run, assistants::RunEvent> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            let mut request = call.request;
            request.stream = Some(true);
            let (_, run_id) = split_ref(job)?;
            let spec = Spec::post(&[
                THREADS,
                thread.expose(),
                RUNS,
                run_id,
                "submit_tool_outputs",
            ])
            .json(&request)?;
            Ok(Outcome::Stream(
                self.sse_named(&ctx, spec, run_event).await?,
            ))
        })
    }

    fn submit_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        job: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            let ctx = Ctx::of(&call);
            if call.request.stream == Some(true) {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            let (_, run_id) = split_ref(job)?;
            let spec = Spec::post(&[
                THREADS,
                thread.expose(),
                RUNS,
                run_id,
                "submit_tool_outputs",
            ])
            .json(&call.request)?;
            let continued: assistants::Run = self.json(&ctx, spec).await?;
            Ok(nested_ref(thread.expose(), &continued.id))
        })
    }

    fn poll_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<assistants::Run>> {
        Box::pin(async move {
            let (thread, run_id) = split_ref(job)?;
            self.poll(&Ctx::bare(d, c), &[THREADS, thread, RUNS, run_id], phase)
                .await
        })
    }

    fn cancel_run<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(async move {
            let (thread, run_id) = split_ref(job)?;
            self.abort(&Ctx::bare(d, c), &[THREADS, thread, RUNS, run_id, "cancel"])
                .await
        })
    }

    fn finalize_run<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _job: &'a ProviderJobRef,
        status: &'a assistants::Run,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move { Ok(status.usage.value().map_or_else(requested, run)) })
    }
}
