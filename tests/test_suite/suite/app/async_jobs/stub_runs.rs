//! The typed provider stub of the run families (plan P4 Task 20): eval runs, assistants runs and
//! interactions.
//!
//! D2 exception (plan Global Constraints, OD-8): the stub answers what the case scripts, with
//! usage numbers the tests choose, to check this repository's arithmetic and control flow. It
//! imitates no provider's bytes. Every provider-side id it hands out contains `PROV`, so a test
//! can prove none of them reaches a client.

use std::collections::{BTreeMap, VecDeque};
use std::future::ready;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures_util::{StreamExt, stream};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{
    AssistantsProvider, Call, CallResult, CancelAck, Capabilities, CostBoundProvider, Created,
    DeleteOutcome, DeploymentView, EvalsProvider, FamilyPorts, FrozenRequest, InteractionsProvider,
    JobPoll, Outcome, ParamMatrix, Protocol, Provider, ProviderFuture, ProviderId, ProviderJobRef,
    ProviderPorts, ProviderResourceRef, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{assistants, evals, interactions};
use litellm_test_suite::stubs::refusal;
use serde_json::{Value, json};

pub(crate) const STUB_RUNS: &str = "stubruns";
pub(crate) const INTERACTION_REF: &str = "interactions/PROV_INTERACTION";
pub(crate) const RUN_REF: &str = "thread_PROV/run_PROV";
pub(crate) const EVAL_RUN_REF: &str = "evalrun_PROV";

macro_rules! refuse {
    () => {
        Box::pin(async move { Err(refusal()) })
    };
}

/// The events a streamed run answers with, in order.
pub(crate) type RunScript = Vec<Result<StreamItem<assistants::RunEvent>, UpstreamError>>;

pub(crate) type Script = Vec<Result<StreamItem<interactions::StreamEvent>, UpstreamError>>;

pub(crate) fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) struct StubRuns {
    pub(crate) usage: Mutex<Usage>,
    pub(crate) eval_polls: Mutex<VecDeque<evals::EvalRun>>,
    pub(crate) run_polls: Mutex<VecDeque<assistants::Run>>,
    pub(crate) interaction_polls: Mutex<VecDeque<interactions::Interaction>>,
    pub(crate) eval_submits: Mutex<Vec<(String, evals::CreateRunRequest)>>,
    pub(crate) run_submits: Mutex<Vec<(String, assistants::CreateRunRequest)>>,
    pub(crate) output_submits: Mutex<Vec<(String, String, assistants::SubmitToolOutputsRequest)>>,
    pub(crate) output_refuse: Mutex<Option<UpstreamError>>,
    /// The failure the next request to cancel a run answers with (taken once).
    pub(crate) cancel_refuse: Mutex<Option<UpstreamError>>,
    /// The scripts of the next streamed runs, and of the next streamed continuations.
    pub(crate) run_streams: Mutex<VecDeque<RunScript>>,
    pub(crate) tool_streams: Mutex<VecDeque<RunScript>>,
    /// The streamed runs and continuations the provider was asked for.
    pub(crate) stream_runs: Mutex<Vec<(String, assistants::CreateRunRequest)>>,
    pub(crate) stream_outputs: Mutex<Vec<(String, String, assistants::SubmitToolOutputsRequest)>>,
    /// How long opening a streamed run takes.
    pub(crate) stream_delay: Mutex<std::time::Duration>,
    /// Whether a streamed run goes on silently after its script, as a run the client leaves does.
    pub(crate) stream_hangs: std::sync::atomic::AtomicBool,
    pub(crate) submits: Mutex<Vec<interactions::CreateRequest>>,
    pub(crate) creates: Mutex<Vec<interactions::CreateRequest>>,
    pub(crate) deletes: Mutex<Vec<String>>,
    pub(crate) cancels: AtomicUsize,
    pub(crate) finalizes: AtomicUsize,
}

impl Default for StubRuns {
    fn default() -> StubRuns {
        StubRuns {
            usage: Mutex::new(Usage {
                input_uncached: 10,
                output_text: 20,
                requests: 1,
                ..Usage::default()
            }),
            eval_polls: Mutex::default(),
            run_polls: Mutex::default(),
            interaction_polls: Mutex::default(),
            eval_submits: Mutex::default(),
            run_submits: Mutex::default(),
            output_submits: Mutex::default(),
            output_refuse: Mutex::default(),
            cancel_refuse: Mutex::default(),
            run_streams: Mutex::default(),
            tool_streams: Mutex::default(),
            stream_runs: Mutex::default(),
            stream_outputs: Mutex::default(),
            stream_delay: Mutex::default(),
            stream_hangs: std::sync::atomic::AtomicBool::new(false),
            submits: Mutex::default(),
            creates: Mutex::default(),
            deletes: Mutex::default(),
            cancels: AtomicUsize::new(0),
            finalizes: AtomicUsize::new(0),
        }
    }
}

impl StubRuns {
    pub(crate) fn ports(self: &Arc<StubRuns>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                evals: Some(Arc::clone(self) as Arc<dyn EvalsProvider>),
                assistants: Some(Arc::clone(self) as Arc<dyn AssistantsProvider>),
                interactions: Some(Arc::clone(self) as Arc<dyn InteractionsProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::clone(self) as Arc<dyn CostBoundProvider>,
        }
    }
}

impl Provider for StubRuns {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_RUNS.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: [Protocol::Interactions, Protocol::AssistantsRuns]
                .into_iter()
                .collect(),
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl CostBoundProvider for StubRuns {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Ok(UpperBound {
            amount: Money::new(rust_decimal::Decimal::new(1, 2)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

fn tokens(usage: Option<(u64, u64)>) -> Value {
    usage.map_or(Value::Null, |(input, output)| {
        json!({
            "prompt_tokens": input, "completion_tokens": output, "total_tokens": input + output
        })
    })
}

pub(crate) fn run(status: &str, usage: Option<(u64, u64)>) -> assistants::Run {
    let required = (status == "requires_action").then(|| {
        json!({
            "type": "submit_tool_outputs",
            "submit_tool_outputs": { "tool_calls": [{ "id": "call_1", "type": "function" }] },
        })
    });
    serde_json::from_value(json!({
        "id": "run_PROV", "status": status, "object": "thread.run",
        "thread_id": "thread_PROV", "assistant_id": "asst_PROV",
        "usage": tokens(usage), "required_action": required,
        "tool_resources": { "file_ids": ["file_PROV"] },
        "last_error": { "code": "server_error", "message": "internal-db-host-10.0.0.7" },
    }))
    .expect("a run built from literals")
}

pub(crate) fn eval_run(status: &str, usage: Option<(u64, u64)>) -> evals::EvalRun {
    let per_model = usage.map(|(input, output)| {
        json!([{ "model_name": "m", "prompt_tokens": input, "completion_tokens": output,
                 "total_tokens": input + output }])
    });
    serde_json::from_value(json!({
        "id": "evalrun_PROV", "status": status, "object": "eval.run", "eval_id": "eval_PROV",
        "per_model_usage": per_model, "report_url": "https://provider.example/PROV",
    }))
    .expect("an eval run built from literals")
}

pub(crate) fn interaction(status: &str, usage: Option<&Usage>) -> interactions::Interaction {
    let counted = usage.map(|u| {
        json!({
            "total_input_tokens": u.input_uncached, "total_output_tokens": u.output_text,
            "total_tokens": u.input_uncached + u.output_text,
        })
    });
    serde_json::from_value(json!({
        "id": INTERACTION_REF, "status": status, "object": "interaction", "model": "m",
        "outputs": [{ "type": "text", "text": "hello" }], "usage": counted,
    }))
    .expect("an interaction built from literals")
}

fn event(value: Value) -> interactions::StreamEvent {
    serde_json::from_value(value).expect("an event built from literals")
}

pub(crate) fn default_script(usage: &Usage) -> Script {
    vec![
        Ok(StreamItem::Event(event(json!({
            "event_type": "step.delta", "interaction_id": "PROV",
            "delta": { "type": "text", "text": "hello" },
        })))),
        Ok(StreamItem::Event(event(json!({
            "event_type": "interaction.completed", "interaction_id": "PROV", "status": "completed",
            "usage": { "total_input_tokens": usage.input_uncached,
                       "total_output_tokens": usage.output_text },
        })))),
        Ok(StreamItem::Usage(usage.clone())),
    ]
}

impl InteractionsProvider for StubRuns {
    fn create<'a>(
        &'a self,
        call: Call<'a, interactions::CreateRequest>,
    ) -> CallResult<'a, interactions::Interaction, interactions::StreamEvent> {
        let streaming = call.request.stream == Some(true);
        locked(&self.creates).push(call.request);
        let usage = locked(&self.usage).clone();
        if !streaming {
            return Box::pin(ready(Ok(Outcome::Complete(
                interaction("completed", Some(&usage)),
                usage,
            ))));
        }
        Box::pin(ready(Ok(Outcome::Stream(
            stream::iter(default_script(&usage)).boxed(),
        ))))
    }

    fn submit<'a>(
        &'a self,
        call: Call<'a, interactions::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        locked(&self.submits).push(call.request);
        Box::pin(ready(Ok(ProviderJobRef::new(INTERACTION_REF))))
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<interactions::Interaction>> {
        let next = locked(&self.interaction_polls).pop_front();
        Box::pin(ready(Ok(JobPoll::Running(
            next.unwrap_or_else(|| interaction("in_progress", None)),
        ))))
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        self.cancels.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(CancelAck::Accepted)))
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a interactions::Interaction,
    ) -> ProviderFuture<'a, Usage> {
        self.finalizes.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(locked(&self.usage).clone())))
    }

    fn delete<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        locked(&self.deletes).push(job.expose().to_owned());
        Box::pin(ready(Ok(DeleteOutcome::Deleted)))
    }
}

impl AssistantsProvider for StubRuns {
    fn create_assistant_on<'a>(
        &'a self,
        _: Call<'a, assistants::CreateAssistantRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Assistant>> {
        refuse!()
    }

    fn get_assistant_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        refuse!()
    }

    fn update_assistant_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a assistants::UpdateAssistantRequest,
    ) -> ProviderFuture<'a, assistants::Assistant> {
        refuse!()
    }

    fn delete_assistant_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }

    fn create_thread_on<'a>(
        &'a self,
        _: Call<'a, assistants::CreateThreadRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Thread>> {
        refuse!()
    }

    fn get_thread_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Thread> {
        refuse!()
    }

    fn update_thread_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a assistants::UpdateThreadRequest,
    ) -> ProviderFuture<'a, assistants::Thread> {
        refuse!()
    }

    fn delete_thread_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }

    fn create_message_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, assistants::CreateMessageRequest>,
    ) -> ProviderFuture<'a, Created<assistants::Message>> {
        refuse!()
    }

    fn get_message_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, assistants::Message> {
        refuse!()
    }

    fn update_message_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
        _: &'a assistants::UpdateMessageRequest,
    ) -> ProviderFuture<'a, assistants::Message> {
        refuse!()
    }

    fn delete_message_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }

    fn submit_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        run: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        locked(&self.output_submits).push((
            thread.expose().to_owned(),
            run.expose().to_owned(),
            call.request,
        ));
        let refused = locked(&self.output_refuse).clone();
        Box::pin(ready(match refused {
            Some(error) => Err(error),
            None => Ok(ProviderJobRef::new(RUN_REF)),
        }))
    }

    fn stream_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        locked(&self.stream_runs).push((thread.expose().to_owned(), call.request));
        let script = locked(&self.run_streams).pop_front();
        let delay = *locked(&self.stream_delay);
        let hangs = self.stream_hangs.load(Ordering::SeqCst);
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            match script {
                Some(items) if hangs => Ok(Outcome::Stream(
                    stream::iter(items).chain(stream::pending()).boxed(),
                )),
                Some(items) => Ok(Outcome::Stream(stream::iter(items).boxed())),
                None => Err(refusal()),
            }
        })
    }

    fn stream_tool_outputs<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        run: &'a ProviderJobRef,
        call: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        locked(&self.stream_outputs).push((
            thread.expose().to_owned(),
            run.expose().to_owned(),
            call.request,
        ));
        let script = locked(&self.tool_streams).pop_front();
        Box::pin(ready(match script {
            Some(items) => Ok(Outcome::Stream(stream::iter(items).boxed())),
            None => Err(refusal()),
        }))
    }

    fn submit_run<'a>(
        &'a self,
        thread: &'a ProviderResourceRef,
        call: Call<'a, assistants::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        locked(&self.run_submits).push((thread.expose().to_owned(), call.request));
        Box::pin(ready(Ok(ProviderJobRef::new(RUN_REF))))
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<assistants::Run>> {
        let next = locked(&self.run_polls).pop_front();
        Box::pin(ready(Ok(JobPoll::Running(
            next.unwrap_or_else(|| run("in_progress", None)),
        ))))
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        if let Some(error) = locked(&self.cancel_refuse).take() {
            return Box::pin(ready(Err(error)));
        }
        self.cancels.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(CancelAck::Accepted)))
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a assistants::Run,
    ) -> ProviderFuture<'a, Usage> {
        self.finalizes.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(locked(&self.usage).clone())))
    }
}

impl EvalsProvider for StubRuns {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, evals::CreateRequest>,
    ) -> ProviderFuture<'a, Created<evals::Eval>> {
        refuse!()
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        refuse!()
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a evals::UpdateRequest,
    ) -> ProviderFuture<'a, evals::Eval> {
        refuse!()
    }

    fn cancel_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::Eval> {
        refuse!()
    }

    fn delete_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }

    fn submit_run<'a>(
        &'a self,
        eval: &'a ProviderResourceRef,
        call: Call<'a, evals::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        locked(&self.eval_submits).push((eval.expose().to_owned(), call.request));
        Box::pin(ready(Ok(ProviderJobRef::new(EVAL_RUN_REF))))
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<evals::EvalRun>> {
        let next = locked(&self.eval_polls).pop_front();
        Box::pin(ready(Ok(JobPoll::Running(
            next.unwrap_or_else(|| eval_run("in_progress", None)),
        ))))
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        self.cancels.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(CancelAck::Accepted)))
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a evals::EvalRun,
    ) -> ProviderFuture<'a, Usage> {
        self.finalizes.fetch_add(1, Ordering::SeqCst);
        Box::pin(ready(Ok(locked(&self.usage).clone())))
    }

    fn get_run_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, evals::EvalRun> {
        refuse!()
    }

    fn delete_run_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }
}
