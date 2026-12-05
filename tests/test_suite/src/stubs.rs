//! Typed stubs of the P4 provider ports (plan P3 D2 narrow exception, P4 Task 4).
//!
//! A test supplies the values a stub answers with, typed through the protocol and domain types,
//! to check settlement arithmetic and control flow. A stub never speaks a provider wire format.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{
    AssistantsProvider, AudioProvider, BatchesProvider, Call, CallResult, CancelAck, Capabilities,
    CompactProvider, ContainersProvider, CostBoundProvider, Created, DeleteOutcome, DeploymentView,
    EvalsProvider, FilesProvider, FineTuningProvider, FrozenRequest, GeminiGenerateProvider,
    ImageStreamEvent, ImagesProvider, InteractionsProvider, JobPoll, ModerationsProvider,
    OcrProvider, Outcome, ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId,
    ProviderJobRef, ProviderResourceRef, RerankProvider, ResolvedCredentials, ResponsesProvider,
    SkillsProvider, TrainingReport, UnaryResult, Upload, UpstreamError, VectorStoresProvider,
    VideoProvider, VideoRequest,
};
use litellm_ports::search::SearchProvider;
use litellm_ports::session::{
    ClientFrameBytes, RealtimeProvider, SessionOpen, UpstreamEvent, UpstreamSession,
};
use litellm_protocol::{
    assistants, audio, batches, containers, evals, files, fine_tuning, generate_content, images,
    interactions, moderations, ocr, realtime, rerank, responses, search, skills, vector_stores,
    video,
};

/// The answer of a stub nobody scripted for the call.
pub fn refusal() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Connection,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

pub fn no_capabilities() -> Capabilities {
    Capabilities {
        native: ProtocolSet::EMPTY,
        params: ParamMatrix::default(),
        usage_source: Default::default(),
        max_batch: None,
        tokenizer: None,
        count_tokens_native: false,
        assistant_prefill: false,
    }
}

macro_rules! stub_identity {
    ($($stub:ty),+ $(,)?) => {$(
        impl Provider for $stub {
            fn id(&self) -> ProviderId {
                ProviderId(self.id.to_owned())
            }

            fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
                no_capabilities()
            }
        }
    )+};
}

/// The mandatory cost-bound port of an adapter entry: it bounds nothing.
pub struct StubBound {
    pub id: &'static str,
}

impl CostBoundProvider for StubBound {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

/// Answers a Responses or compact call with the response and usage the test gives.
pub struct StubResponses {
    pub id: &'static str,
    pub response: responses::Response,
    pub compact: responses::CompactResponse,
    pub usage: Usage,
}

impl ResponsesProvider for StubResponses {
    fn responses<'a>(
        &'a self,
        _: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(async move { Ok(Outcome::Complete(self.response.clone(), self.usage.clone())) })
    }
}

impl CompactProvider for StubResponses {
    fn compact<'a>(
        &'a self,
        _: Call<'a, responses::CompactRequest>,
    ) -> UnaryResult<'a, responses::CompactResponse> {
        Box::pin(async move { Ok((self.compact.clone(), self.usage.clone())) })
    }
}

/// Opens a session that plays `events` and records the frames the gateway sends.
pub struct StubRealtime {
    pub id: &'static str,
    pub events: Vec<realtime::ServerEvent>,
    pub sent: Arc<Mutex<Vec<Bytes>>>,
    pub closed: Arc<AtomicBool>,
}

impl StubRealtime {
    pub fn new(id: &'static str, events: Vec<realtime::ServerEvent>) -> StubRealtime {
        StubRealtime {
            id,
            events,
            sent: Arc::default(),
            closed: Arc::default(),
        }
    }
}

impl RealtimeProvider for StubRealtime {
    fn connect<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        let sent = Arc::clone(&self.sent);
        let closed = Arc::clone(&self.closed);
        let events = self.events.clone();
        Box::pin(async move {
            let sink = futures_util::sink::unfold((), move |(), frame: ClientFrameBytes| {
                let sent = Arc::clone(&sent);
                async move {
                    sent.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(frame.0);
                    Ok::<(), UpstreamError>(())
                }
            });
            let events = stream::iter(
                events
                    .into_iter()
                    .map(|e| Ok(UpstreamEvent::Event(Box::new(e)))),
            );
            Ok(UpstreamSession::new(
                Box::pin(sink),
                events.boxed(),
                move || Box::pin(async move { closed.store(true, Ordering::SeqCst) }),
            ))
        })
    }
}

/// Serves one file: creation answers the reference and view the test gives.
pub struct StubFiles {
    pub id: &'static str,
    pub reference: &'static str,
    pub file: files::File,
    pub content: Vec<Bytes>,
    pub delete: DeleteOutcome,
}

impl FilesProvider for StubFiles {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            Ok(Created {
                reference: ProviderResourceRef::new(self.reference),
                view: self.file.clone(),
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move { Ok(self.file.clone()) })
    }

    fn delete_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move { Ok(self.delete) })
    }

    fn content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, futures_util::stream::BoxStream<'static, Result<Bytes, UpstreamError>>>
    {
        let chunks = self.content.clone();
        Box::pin(async move { Ok(stream::iter(chunks.into_iter().map(Ok)).boxed()) })
    }
}

/// A batch job whose polls answer in the order the test queues them, then `NotFound`.
pub struct StubJobs {
    pub id: &'static str,
    pub job: &'static str,
    pub polls: Mutex<VecDeque<JobPoll<batches::Batch>>>,
    pub usage: Usage,
}

impl BatchesProvider for StubJobs {
    fn submit<'a>(
        &'a self,
        _: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move { Ok(ProviderJobRef::new(self.job)) })
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(async move {
            Ok(self
                .polls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or(JobPoll::NotFound))
        })
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(async move { Ok(CancelAck::Accepted) })
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move { Ok(self.usage.clone()) })
    }
}

/// Implements every new port and refuses every call: the adapter entry a test needs only for the
/// ports it holds, not for what they answer.
pub struct StubRefusing {
    pub id: &'static str,
}

stub_identity!(
    StubBound,
    StubResponses,
    StubRealtime,
    StubFiles,
    StubJobs,
    StubSearch,
    StubCountingSearch,
    StubRefusing
);

macro_rules! refuse {
    () => {
        Box::pin(async move { Err(refusal()) })
    };
}

impl ImagesProvider for StubRefusing {
    fn generate<'a>(
        &'a self,
        _: Call<'a, images::GenerateRequest>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        refuse!()
    }

    fn edit<'a>(
        &'a self,
        _: Call<'a, Upload<images::EditRequest>>,
    ) -> CallResult<'a, images::Response, ImageStreamEvent> {
        refuse!()
    }

    fn variation<'a>(
        &'a self,
        _: Call<'a, Upload<images::VariationRequest>>,
    ) -> UnaryResult<'a, images::Response> {
        refuse!()
    }
}

impl AudioProvider for StubRefusing {
    fn transcribe<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        refuse!()
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        refuse!()
    }

    fn speech<'a>(&'a self, _: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        refuse!()
    }
}

impl ModerationsProvider for StubRefusing {
    fn moderate<'a>(
        &'a self,
        _: Call<'a, moderations::Request>,
    ) -> UnaryResult<'a, moderations::Response> {
        refuse!()
    }
}

impl RerankProvider for StubRefusing {
    fn rerank<'a>(&'a self, _: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        refuse!()
    }
}

impl OcrProvider for StubRefusing {
    fn ocr<'a>(&'a self, _: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        refuse!()
    }
}

impl GeminiGenerateProvider for StubRefusing {
    fn generate<'a>(
        &'a self,
        _: Call<'a, generate_content::Invocation>,
    ) -> CallResult<'a, generate_content::Response, generate_content::Chunk> {
        refuse!()
    }
}

impl CompactProvider for StubRefusing {
    fn compact<'a>(
        &'a self,
        _: Call<'a, responses::CompactRequest>,
    ) -> UnaryResult<'a, responses::CompactResponse> {
        refuse!()
    }
}

impl RealtimeProvider for StubRefusing {
    fn connect<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        refuse!()
    }
}

impl InteractionsProvider for StubRefusing {
    fn create<'a>(
        &'a self,
        _: Call<'a, interactions::CreateRequest>,
    ) -> CallResult<'a, interactions::Interaction, interactions::StreamEvent> {
        refuse!()
    }

    fn submit<'a>(
        &'a self,
        _: Call<'a, interactions::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<interactions::Interaction>> {
        refuse!()
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a interactions::Interaction,
    ) -> ProviderFuture<'a, Usage> {
        refuse!()
    }

    fn delete<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }
}

impl FilesProvider for StubRefusing {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        refuse!()
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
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

    fn content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, futures_util::stream::BoxStream<'static, Result<Bytes, UpstreamError>>>
    {
        refuse!()
    }
}

impl BatchesProvider for StubRefusing {
    fn submit<'a>(
        &'a self,
        _: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        refuse!()
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        refuse!()
    }
}

impl FineTuningProvider for StubRefusing {
    fn submit<'a>(
        &'a self,
        _: Call<'a, fine_tuning::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<fine_tuning::FineTuningJob>> {
        refuse!()
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a fine_tuning::FineTuningJob,
    ) -> ProviderFuture<'a, TrainingReport> {
        refuse!()
    }
}

impl VideoProvider for StubRefusing {
    fn submit<'a>(&'a self, _: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>> {
        refuse!()
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a video::Video,
    ) -> ProviderFuture<'a, Usage> {
        refuse!()
    }

    fn content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, futures_util::stream::BoxStream<'static, Result<Bytes, UpstreamError>>>
    {
        refuse!()
    }
}

impl AssistantsProvider for StubRefusing {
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
        _: &'a ProviderResourceRef,
        _: &'a ProviderJobRef,
        _: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn stream_run<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, assistants::CreateRunRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        refuse!()
    }

    fn stream_tool_outputs<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: &'a ProviderJobRef,
        _: Call<'a, assistants::SubmitToolOutputsRequest>,
    ) -> litellm_ports::provider::CallResult<'a, assistants::Run, assistants::RunEvent> {
        refuse!()
    }

    fn submit_run<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, assistants::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<assistants::Run>> {
        refuse!()
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a assistants::Run,
    ) -> ProviderFuture<'a, Usage> {
        refuse!()
    }
}

impl ContainersProvider for StubRefusing {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, containers::CreateRequest>,
    ) -> ProviderFuture<'a, Created<containers::Container>> {
        refuse!()
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::Container> {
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

    fn create_file_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, Upload<containers::CreateFileRequest>>,
    ) -> ProviderFuture<'a, Created<containers::ContainerFile>> {
        refuse!()
    }

    fn get_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, containers::ContainerFile> {
        refuse!()
    }

    fn delete_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }
}

impl EvalsProvider for StubRefusing {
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
        _: &'a ProviderResourceRef,
        _: Call<'a, evals::CreateRunRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        refuse!()
    }

    fn poll_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<evals::EvalRun>> {
        refuse!()
    }

    fn cancel_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        refuse!()
    }

    fn finalize_run<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a evals::EvalRun,
    ) -> ProviderFuture<'a, Usage> {
        refuse!()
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

impl VectorStoresProvider for StubRefusing {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, vector_stores::CreateRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStore>> {
        refuse!()
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStore> {
        refuse!()
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a vector_stores::UpdateRequest,
    ) -> ProviderFuture<'a, vector_stores::VectorStore> {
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

    fn create_file_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, vector_stores::CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<vector_stores::VectorStoreFile>> {
        refuse!()
    }

    fn get_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, vector_stores::VectorStoreFile> {
        refuse!()
    }

    fn delete_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        refuse!()
    }

    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, vector_stores::SearchRequest>,
    ) -> UnaryResult<'a, vector_stores::SearchResponse> {
        refuse!()
    }
}

impl SkillsProvider for StubRefusing {
    fn create_on<'a>(
        &'a self,
        _: Call<'a, Upload<skills::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<skills::Skill>> {
        refuse!()
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, skills::Skill> {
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
}

impl SearchProvider for StubRefusing {
    fn search<'a>(&'a self, _: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        refuse!()
    }
}

/// Answers every search with the given response and usage.
pub struct StubSearch {
    pub id: &'static str,
    pub response: search::Response,
    pub usage: Usage,
}

impl SearchProvider for StubSearch {
    fn search<'a>(&'a self, _: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        Box::pin(async move { Ok((self.response.clone(), self.usage.clone())) })
    }
}

/// Fails its first searches with the errors the test gives, in order, then answers with the
/// response and usage the test gives; `proven_zero` is the set of statuses its contract declares
/// as not billed.
pub struct StubFlakySearch {
    pub id: &'static str,
    pub response: search::Response,
    pub usage: Usage,
    pub failures: Mutex<VecDeque<UpstreamError>>,
    pub proven_zero: BTreeSet<u16>,
    pub calls: AtomicUsize,
}

impl Provider for StubFlakySearch {
    fn id(&self) -> ProviderId {
        ProviderId(self.id.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        no_capabilities()
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        self.proven_zero.clone()
    }
}

impl SearchProvider for StubFlakySearch {
    fn search<'a>(&'a self, _: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let failure = self
            .failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front();
        Box::pin(async move {
            match failure {
                Some(error) => Err(error),
                None => Ok((self.response.clone(), self.usage.clone())),
            }
        })
    }
}

/// Counts the searches it is asked to serve and refuses them.
pub struct StubCountingSearch {
    pub id: &'static str,
    pub default_base: Option<&'static str>,
    pub calls: std::sync::atomic::AtomicUsize,
}

impl SearchProvider for StubCountingSearch {
    fn default_base_url(&self) -> Option<url::Url> {
        self.default_base
            .and_then(|base| url::Url::parse(base).ok())
    }

    fn search<'a>(&'a self, _: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        refuse!()
    }
}
