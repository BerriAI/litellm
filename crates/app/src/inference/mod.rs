//! The inference call pipeline (design §4.2, §8.4, §8.18.1): [`CallPipeline`] drives one
//! non-streaming call from authentication to the settled response, over the services of
//! [`PipelineServices`]. The endpoint families differ only in their [`CallEndpoint`].

mod assistants_runs;
mod attached;
mod attempt;
pub mod audio;
mod bridged;
mod call_scope;
mod chat;
mod compact;
mod completions;
mod continuation;
mod continuity;
pub mod controls;
pub mod count_tokens;
mod embeddings;
pub mod extra_gate;
mod fanout;
mod gemini_native;
mod hedge;
pub mod images;
mod interactions;
pub mod media;
mod media_gate;
mod messages;
mod mock_stream;
pub mod models;
pub mod moderations;
pub mod ocr;
mod pipeline;
pub mod prompt;
mod prompt_cache;
pub mod rag;
pub mod rerank;
mod responses;
pub mod search;
mod services;
mod settle;
mod stream;
pub mod utils;

use std::num::NonZeroU32;
use std::ops::Range;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::billing::PartialEvidence;
use litellm_domain::cache::{BreakpointDialect, CachePolicy};
use litellm_domain::controls::MockControls;
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::EventKind;
use litellm_domain::router::continuation::DeltaFacts;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::Usage;
use litellm_domain::usage::event::TraceRef;
use litellm_ports::billing::{AdmitEffect, SettleEffect};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ClientHeaders, FrozenBody, FrozenRequest, Protocol,
    ProviderPorts,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio_util::sync::CancellationToken;

use crate::auth::{Credentials, Principal, RequestContext};
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport};
use crate::config::Snapshot;
use crate::error::AppError;
use crate::guardrails::resolver::AppliedPolicy;
use crate::identity::api_auth::ApiAuthentication;
use crate::resources::ResourceRefSet;

pub use assistants_runs::{AssistantsRunCreate, DONE_FRAME, RunMeta, RunShown, RunStart};
pub use attached::{
    AttachedCall, AttachedCarry, AttachedDraft, AttachedError, AttachedFailure, AttachedItem,
    AttachedPlan, AttachedReject, AttachedRun, AttachedRuntime, NoAttached, Phase, PricedAs,
    RequestEdge, expand,
};
pub use audio::{SpeechAudio, SpeechEndpoint, TranscriptionEndpoint, TranslationEndpoint};
pub use call_scope::CallScope;
pub use chat::ChatEndpoint;
pub use compact::CompactEndpoint;
pub use completions::CompletionsEndpoint;
pub use continuation::{Carried, Identity, Join, Seam, SeamOutput};
pub use embeddings::{
    EmbeddingsEndpoint, Never, convert_encoding, effective_batch, merge as merge_embeddings,
    split as split_embeddings,
};
pub use fanout::{BatchLinePort, FrozenLine, LineEnd, LineFacts, LineOp, LineResult};
pub use gemini_native::GenerateContentEndpoint;
pub use images::{ImageEditEndpoint, ImageGenerationEndpoint, ImageVariationEndpoint};
pub use interactions::InteractionsEndpoint;
pub use litellm_ports::media::FetchScope;
pub use media::MediaUploads;
pub use messages::MessagesEndpoint;
pub use moderations::ModerationsEndpoint;
pub use ocr::{OcrDocuments, OcrEndpoint};
pub use pipeline::{CallPipeline, InternalCall};
pub use prompt::{ExpandedPrompt, NoPrompts, PromptExpander};
pub use prompt_cache::PromptCacheObservations;
pub use rerank::RerankEndpoint;
pub use responses::{
    ConversationUse, Echo, LoopAnswer, ParentLink, Prepared, PreparedMeta, ResponsesEndpoint,
    StoreTarget, Terminal,
};
pub use services::{
    BoundedCache, CallAdmission, CallCache, CapabilitySource, CredentialResolver, PipelineServices,
    RbacCapabilities, Tokenizers, within_lookup_timeout,
};
pub use stream::{
    ClientStream, Committer, InputStop, ParkedRun, Parking, Release, StreamOutcome,
    inject_include_usage, post_commit_error_frames, strip_usage_chunk,
};

pub(crate) use interactions::reject_foreign_pointers as reject_interaction_pointers;
pub(crate) use gemini_native::reject_live_pointers;
pub(crate) use media_gate::{is_data_url, unique_keys};
pub(crate) use pipeline::{
    charge_of, check_wildcard, deployment_url, group_output_capacity, price_version, zero_bound,
};
pub(crate) use settle::{OwnedPricing, completed, failed, settle_with_retries};

/// Settings of the call pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceConfig {
    /// Platform switch of the `fault_injection` control (A.3.13.6); off by default.
    pub allow_fault_injection: bool,
    /// Name of the tokenizer that estimates the input of a request before a deployment is chosen.
    pub estimate_tokenizer: &'static str,
    /// Version of the plugin policy; part of every cache key (§8.5).
    pub plugin_policy_version: u64,
    /// How long a write to a client stream may stay blocked before the client counts as gone.
    pub stream_write_timeout: std::time::Duration,
    /// Most inputs one embeddings request may carry; each input beyond a deployment's batch is
    /// one more operation in the admission transaction.
    pub embeddings_max_inputs: u32,
    /// How many parts of one fanned-out call run at once.
    pub part_concurrency: std::num::NonZeroUsize,
    /// How many chunks of a streamed part that runs ahead of the one the client is reading are held
    /// before the stream ends with an error.
    pub part_buffer: std::num::NonZeroUsize,
    /// How many times a ledger write that PostgreSQL did not confirm is retried (§4.2 step 8).
    pub settle_retries: u32,
}

/// A lease must outlast the time from a request's arrival to its dispatch by this factor
/// (D11): until dispatch nothing renews it.
pub const LEASE_TTL_BOUND_MULTIPLE: u32 = 10;

/// The longest a request spends before its dispatch (D11): one cache lookup and the two admission
/// transactions (admit and dispatch), each bounded by the PostgreSQL statement timeout. Guardrail
/// time (P5) joins this sum.
pub fn pre_dispatch_bound(
    cache_lookup_timeout: std::time::Duration,
    admission_statement_timeout: std::time::Duration,
) -> std::time::Duration {
    cache_lookup_timeout.saturating_add(admission_statement_timeout.saturating_mul(2))
}

/// A merge that cannot go on (a part ran too far ahead, a part is unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartMergeFailed;

/// Merges the chunks of the streams of a call's parts, in part order.
pub trait PartMerge<C>: Send {
    /// A chunk of `part` arrived: the chunks to send now. `Err` when the merge cannot go on.
    fn push(&mut self, part: u32, chunk: C) -> Result<Vec<C>, PartMergeFailed>;
    /// The stream of `part` ended: the chunks that are now due.
    fn end(&mut self, part: u32) -> Result<Vec<C>, PartMergeFailed>;
    /// Every part has ended: the closing chunk, when there is one.
    fn finish(&mut self) -> Option<C>;
}

/// The wire shapes and accessors of one endpoint family (chat, completions, messages).
pub trait CallEndpoint: Send + Sync + 'static {
    type Req: DeserializeOwned + Serialize + Clone + Send + Sync + 'static;
    type Resp: DeserializeOwned + Serialize + Clone + Send + Sync + 'static;
    type Chunk: Serialize + Send + 'static;
    const PROTOCOL: Protocol;
    /// The marker that ends a successful stream, where the protocol has one.
    const DONE: Option<&'static [u8]>;
    /// Whether the request divides into parts that a deployment takes one call each (embeddings
    /// batches, §7.2). Such a call is admitted with one operation per part.
    const BATCHED: bool = false;
    /// Whether a call generates output tokens, so that an output cap bounds it and is sent with it.
    const GENERATES: bool = true;
    /// Whether a body that repeats an object key is refused (the media gate must see the one
    /// document the upstream acts on).
    const STRICT_BODY: bool = false;
    /// Whether a cut stream is measured in the endpoint's own units instead of tokens of
    /// generated text.
    const UNIT_BILLED: bool = false;
    /// Whether the call is tried once only: no retry, fallback, hedge or continuation, because what
    /// the upstream starts is paid for and a second try would start it again (an assistants run).
    const SINGLE_ATTEMPT: bool = false;

    /// Whether a completed call's usage is settled at the admission upper bound instead of what
    /// the adapter returned.
    fn settles_at_bound(_: &Usage) -> bool {
        false
    }

    /// `usage` settled at `bound`, the upper bound recomputed for the attempt.
    fn at_bound(usage: Usage, _: &UpperBound) -> Usage {
        usage
    }

    /// The request as an attempt on `deployment` sends it: the gateway ids of the managed resources
    /// it names replaced by the ids that deployment holds them under. A request that names none
    /// goes as it is.
    fn bind_resources(
        req: &Self::Req,
        _resources: &ResourceRefSet,
        _deployment: DeploymentId,
    ) -> Result<Self::Req, AppError> {
        Ok(req.clone())
    }

    /// The group's prompt-cache breakpoints placed on the request of an attempt whose provider
    /// takes them; how many were added. An endpoint with no messages leaves the request as it is.
    fn inject_cache_control(
        _req: &mut Self::Req,
        _policy: &CachePolicy,
        _dialect: BreakpointDialect,
    ) -> Result<usize, AppError> {
        Ok(0)
    }

    /// The request as the upstream receives it, as JSON, for an endpoint whose upstream keeps a
    /// prompt cache whose use is observed (§8.23); `None` for every other endpoint.
    fn prompt_cache_body(_req: &Self::Req) -> Option<serde_json::Value> {
        None
    }

    /// The upper bound of one call to `row` for an endpoint whose bound is not an adapter's: the
    /// frozen request is read by the endpoint itself. `None` leaves the bound to the adapter.
    fn own_bound(
        _snapshot: &Snapshot,
        _frozen: &FrozenRequest,
        _row: &DeploymentRow,
        _price: PriceVersion,
        _now: jiff::Timestamp,
    ) -> Option<Result<UpperBound, Unboundable>> {
        None
    }

    /// Whether a chunk says the upstream stopped to wait for the client's input, so that the stream
    /// ending after it hands its operation over instead of settling (§8.18.6.8 item 6).
    fn input_stop(_chunk: &Self::Chunk) -> Option<InputStop> {
        None
    }

    /// The job row and the deadline a stream that stopped for input hands its operation over with;
    /// `None` for an endpoint whose streams do not stop.
    fn parked<'a, A: ApiAuthentication + 'static>(
        _svc: &'a PipelineServices<A>,
        _meta: &'a PreparedMeta,
        _parking: &'a Parking<'a>,
    ) -> BoxFuture<'a, Result<Option<ParkedRun>, AppError>> {
        Box::pin(std::future::ready(Ok(None)))
    }

    fn model(req: &Self::Req) -> &str;
    fn max_tokens(req: &Self::Req) -> Option<u64>;
    fn n(req: &Self::Req) -> u32;
    fn stream(req: &Self::Req) -> bool;
    /// The name of the output cap parameter the client used.
    fn output_cap_param(req: &Self::Req) -> &'static str;
    fn set_output_cap(req: &mut Self::Req, cap: u64, param: &str);
    fn frozen_body(req: &Self::Req) -> FrozenBody;
    /// The end-user identities the request carries in its body.
    fn identities(req: &Self::Req) -> RequestIdentities;
    /// The bytes of the first messages, for prompt-prefix affinity.
    fn prefix_messages(req: &Self::Req) -> Vec<Vec<u8>>;
    /// The text the input estimate counts.
    fn estimate_text(req: &Self::Req) -> String;
    /// The call on the adapter's port for this endpoint; `None` when it has no such port.
    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Self::Req>,
    ) -> Option<CallResult<'a, Self::Resp, Self::Chunk>>;
    /// Where a chunk stands for the commit point (§8.3).
    fn kind(chunk: &Self::Chunk) -> EventKind;
    /// The SSE event name of a chunk, for the protocols that name events.
    fn event_name(chunk: &Self::Chunk) -> Option<String>;
    /// Appends the output a chunk carries to `out` (what the client has been sent).
    fn generated_text(chunk: &Self::Chunk, out: &mut String);
    /// The input tokens a chunk reports, when the protocol reports them before the end.
    fn observed_input(chunk: &Self::Chunk) -> Option<u64>;
    /// Whether the client asked for usage in the stream (§8.4); a protocol that always sends it
    /// counts as asked.
    fn requested_usage(req: &Self::Req) -> bool;
    /// Asks the upstream for usage in the stream (§8.4).
    fn inject_usage(req: &mut Self::Req);
    /// The chunk without the usage the client did not ask for; `None` when nothing is left of it.
    fn strip_usage(chunk: Self::Chunk) -> Option<Self::Chunk>;
    /// Whether a chunk carries the usage figure of the stream.
    fn carries_usage(_chunk: &Self::Chunk) -> bool {
        false
    }
    /// The closing chunk that reports `usage` to a client that asked for it, for an upstream that
    /// reported it out of band; `None` for a protocol without such a chunk.
    fn usage_chunk(_identity: Option<&Identity>, _usage: &Usage) -> Option<Self::Chunk> {
        None
    }

    /// Whether the router's choice of `bridge` is one this endpoint serves: its request goes to a
    /// deployment as a request of the bridge's target protocol (`to_chat`, `to_messages` or
    /// `to_responses`) and the answer comes back as its own.
    fn serves_bridge(_bridge: Bridge) -> bool {
        false
    }
    /// The request as a chat request; `None` for an endpoint that has no such bridge.
    fn to_chat(
        _req: &Self::Req,
        _cx: &BridgeCx<'_>,
    ) -> Option<Result<(litellm_protocol::chat::Request, LossyReport), BridgeError>> {
        None
    }
    /// Whether the client asked for the model's reasoning back, which only generateContent makes
    /// optional.
    fn asks_for_thoughts(_req: &Self::Req) -> bool {
        true
    }
    /// Whether `sent`, the request as converted for a messages deployment, carries the client's
    /// JSON-schema answer on the forced tool, which only a chat request can ask for (B1).
    fn json_answer(
        _req: &Self::Req,
        _sent: &litellm_protocol::messages::Request,
    ) -> crate::bridge::b1::JsonAnswer {
        crate::bridge::b1::JsonAnswer::default()
    }
    /// A chat response as this endpoint's response.
    fn from_chat_response(
        _resp: litellm_protocol::chat::Response,
        _cx: &ReplyCx<'_>,
    ) -> Option<Result<(Self::Resp, LossyReport), ResponseError>> {
        None
    }
    /// A chat stream as this endpoint's events.
    fn from_chat_stream(
        _stream: BoxStream<'static, Result<litellm_protocol::chat::Chunk, StreamFault>>,
        _cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Self::Chunk>, StreamFault>>> {
        None
    }

    /// The request as a messages request; `None` for an endpoint that has no such bridge.
    fn to_messages(
        _req: &Self::Req,
        _cx: &BridgeCx<'_>,
    ) -> Option<Result<(litellm_protocol::messages::Request, LossyReport), BridgeError>> {
        None
    }
    /// A messages response as this endpoint's response.
    fn from_messages_response(
        _resp: litellm_protocol::messages::Response,
        _cx: &ReplyCx<'_>,
    ) -> Option<Result<(Self::Resp, LossyReport), ResponseError>> {
        None
    }
    /// A messages stream as this endpoint's events.
    fn from_messages_stream(
        _stream: BoxStream<'static, Result<litellm_protocol::messages::StreamEvent, StreamFault>>,
        _cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Self::Chunk>, StreamFault>>> {
        None
    }

    /// The request as a responses request; `None` for an endpoint that has no such bridge.
    fn to_responses(
        _req: &Self::Req,
        _cx: &BridgeCx<'_>,
    ) -> Option<Result<(litellm_protocol::responses::Request, LossyReport), BridgeError>> {
        None
    }
    /// A responses response as this endpoint's response.
    fn from_responses_response(
        _resp: litellm_protocol::responses::Response,
        _cx: &ReplyCx<'_>,
    ) -> Option<Result<(Self::Resp, LossyReport), ResponseError>> {
        None
    }
    /// A responses stream as this endpoint's events.
    fn from_responses_stream(
        _stream: BoxStream<'static, Result<litellm_protocol::responses::StreamEvent, StreamFault>>,
        _cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Self::Chunk>, StreamFault>>> {
        None
    }

    /// Step 2 for an endpoint that keeps state (§8.15): the request as it goes upstream, and what
    /// the admission and the settlement need of that state. Reads, takes no lock and opens no
    /// transaction. The default leaves the request as it is.
    fn prepare<'a, A: ApiAuthentication + 'static>(
        _svc: &'a PipelineServices<A>,
        _p: &'a Principal,
        _group: ModelGroupId,
        req: Self::Req,
    ) -> BoxFuture<'a, Result<Prepared<Self::Req>, AppError>> {
        Box::pin(std::future::ready(Ok(Prepared::unchanged(req))))
    }

    /// The writes the admission transaction makes with the reservations of attempt `attempt` (the
    /// lock of the parent a call continues, the binding of the response it generates).
    fn admit_effects(_meta: &PreparedMeta, _attempt: u16) -> Vec<AdmitEffect> {
        Vec::new()
    }

    /// The response a request that runs in the background is answered with once it is admitted.
    fn queued(_req: &Self::Req, _meta: &PreparedMeta) -> Option<Self::Resp> {
        None
    }

    /// The writes the settlement transaction makes with the ledger items (saving the resource),
    /// built from the response that goes to the client.
    fn settle_effects<'a, A: ApiAuthentication + 'static>(
        _svc: &'a PipelineServices<A>,
        _meta: &'a PreparedMeta,
        _terminal: Terminal<'a, Self::Resp>,
    ) -> BoxFuture<'a, Result<Vec<SettleEffect>, AppError>> {
        Box::pin(std::future::ready(Ok(Vec::new())))
    }

    /// Gives a response this call's own id, creation time and echoed request fields, whatever the
    /// upstream or the cache said.
    fn restamp(_resp: &mut Self::Resp, _meta: &PreparedMeta) {}

    /// The same for a stream event that carries the response.
    fn restamp_chunk(_chunk: &mut Self::Chunk, _meta: &PreparedMeta) {}

    /// The final response a closing stream event carries, when the event is one that does.
    fn terminal_response(_chunk: &Self::Chunk) -> Option<Self::Resp> {
        None
    }

    /// A chunk of this endpoint read back from the data of its event, for a stream whose Response
    /// is stored from what a guardrail let through.
    fn chunk_from_data(_data: &str) -> Option<Self::Chunk> {
        None
    }

    /// The complete output item a stream event announces, kept in case the stream is cut.
    fn output_item(_chunk: &Self::Chunk) -> Option<serde_json::Value> {
        None
    }

    /// The incomplete response a cut stream leaves: the items it finished, and why it stopped.
    fn partial_response(
        _req: &Self::Req,
        _meta: &PreparedMeta,
        _items: Vec<serde_json::Value>,
        _reason: &str,
    ) -> Option<Self::Resp> {
        None
    }

    /// Whether a response body may be reused from the cache (§8.5).
    fn cacheable(_body: &serde_json::Value) -> bool {
        true
    }

    /// Why the request may not be served, judged before anything is spent on it.
    fn check(_req: &Self::Req, _cfg: &InferenceConfig) -> Result<(), String> {
        Ok(())
    }

    /// Every client key of the request its protocol type does not name, top level and nested, as
    /// a dotted path without indices (user ruling 122, [`extra_gate`]). An attempt on a deployment
    /// that serves the protocol natively refuses each one its adapter does not take. An endpoint
    /// whose `check` already refuses every such key names none.
    fn unknown_keys(req: &Self::Req) -> Vec<String>;

    /// The top-level map of the keys the request type does not name, from which the `drop`
    /// policy leaves a key out; `None` for a request without one, whose key is then refused.
    fn top_extra(_req: &mut Self::Req) -> Option<&mut litellm_protocol::Extra> {
        None
    }

    /// The most inputs of a request one call to a deployment takes.
    fn capacity(_caps: &Capabilities, _params: &DeploymentParams) -> Option<NonZeroU32> {
        None
    }

    /// The merge of the streams of the parts of one call into the one stream the client reads;
    /// `None` for an endpoint whose parts cannot be streamed.
    fn part_merge(_parts: u32, _n: u32, _bound: usize) -> Option<Box<dyn PartMerge<Self::Chunk>>> {
        None
    }

    /// The most inputs one call takes on a deployment that serves the endpoint only through a
    /// bridge; `None` for an endpoint that does not divide over a bridge.
    fn bridged_capacity() -> Option<NonZeroU32> {
        None
    }

    /// The ranges of the request's inputs that its parts take when no deployment takes more than
    /// `capacity` at once; empty when one call serves the request.
    fn parts(_req: &Self::Req, _capacity: Option<NonZeroU32>) -> Vec<Range<usize>> {
        Vec::new()
    }

    /// The request of one part: the inputs `range` selects, or the whole request for an endpoint
    /// that does not divide.
    fn part(req: &Self::Req, _range: Range<usize>) -> Self::Req {
        req.clone()
    }

    /// The response of the whole request from the responses of its parts, in order; `None` when
    /// they do not line up with their ranges.
    fn merge(_parts: Vec<(Range<usize>, Self::Resp)>) -> Option<Self::Resp> {
        None
    }

    /// The class of the failure an in-band error event stands for; chunks that are not errors do
    /// not matter.
    fn in_band_error_class(_chunk: &Self::Chunk) -> UpstreamErrorClass {
        UpstreamErrorClass::Server
    }

    /// What a chunk carries besides answer text (D46).
    fn delta_facts(_chunk: &Self::Chunk) -> DeltaFacts {
        DeltaFacts::default()
    }

    /// The answer text a chunk carries.
    fn answer_text(_chunk: &Self::Chunk) -> Option<&str> {
        None
    }

    /// The id and creation time a chunk stamps the stream with.
    fn identity(_chunk: &Self::Chunk) -> Option<Identity> {
        None
    }

    /// Whether the request shapes its output so that a continuation could not match it (several
    /// choices, structured output, a forced tool call).
    fn constrains_output(_req: &Self::Req) -> bool {
        false
    }

    /// The request extended with the answer written so far as an assistant prefill, and the text
    /// that prefill amounts to; `None` when the endpoint has no prefill or the request's last turn
    /// forbids one (D46).
    fn with_prefill(_req: &Self::Req, _written: &str) -> Option<(Self::Req, String)> {
        None
    }

    /// A chunk of a continuation as the client's stream continues: stamped with the stream's
    /// identity, without what the client has seen (opening, echoed prefill), its usage added to
    /// the earlier attempts'. `None` when nothing is left of it.
    fn join(chunk: Self::Chunk, _join: &mut Join) -> Option<Self::Chunk> {
        Some(chunk)
    }

    /// Whether a chunk closes the answer text (a finish reason, the end of a content block), so
    /// that text a seam still holds goes out before it.
    fn ends_text(_chunk: &Self::Chunk) -> bool {
        false
    }

    /// A chunk carrying `text` into the stream, for text a finished continuation still held.
    fn text_chunk(_identity: Option<&Identity>, _text: &str) -> Option<Self::Chunk> {
        None
    }

    /// How much of its own unit (delivered images) a chunk takes out of the stream, for an
    /// endpoint that does not bill by tokens of generated text; the sum is the evidence of a cut
    /// stream.
    fn forwarded_units(_chunk: &Self::Chunk) -> u64 {
        0
    }

    /// What a cut stream settles on, for an endpoint whose units are not tokens. The evidence
    /// carries the sum of [`CallEndpoint::forwarded_units`] when the endpoint is `UNIT_BILLED`,
    /// the tokens of the forwarded text otherwise. `None` leaves the token rule of §8.7.1.
    fn partial_usage(
        _req: &Self::Req,
        _evidence: &PartialEvidence,
        _admitted_prompt: u64,
    ) -> Option<Usage> {
        None
    }

    /// The response as raw bytes with their media type, for an endpoint whose answer is not a
    /// JSON document (speech).
    fn raw_body(_resp: &Self::Resp) -> Option<(String, Bytes)> {
        None
    }

    /// The response of a `mock` control (A.3.13.6) to `req`.
    fn mock_response(
        req: &Self::Req,
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Self::Resp, serde_json::Error>;

    /// The chunks of a `mock` control served as a stream (A.3.13.6): the answer in fixed-size
    /// content chunks, the finish and the usage a stream reports; the commit point strips the
    /// usage the client did not ask for.
    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Vec<Self::Chunk>, serde_json::Error>;
}

/// What the HTTP edge hands the pipeline.
pub struct Inbound {
    pub creds: Option<Credentials>,
    pub ctx: RequestContext,
    pub headers: Vec<(String, String)>,
    /// The `api-version` query parameter of an Azure style route.
    pub api_version: Option<String>,
    pub body: Bytes,
    pub request_id: RequestId,
    /// The W3C trace context the client sent, validated by the edge (`traceparent` itself is
    /// withheld from `headers`).
    pub trace: Option<TraceRef>,
    pub cancel: CancellationToken,
}

impl Inbound {
    /// The client-chosen values an adapter may let through; each is still checked against the
    /// deployment's own allowlist.
    pub(crate) fn client_headers(&self) -> ClientHeaders {
        let betas: Vec<&str> = self
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("anthropic-beta"))
            .map(|(_, value)| value.as_str())
            .collect();
        ClientHeaders {
            api_version: self.api_version.clone(),
            anthropic_beta: (!betas.is_empty()).then(|| betas.join(",")),
        }
    }
}

/// The gateway headers of a response (§4.3).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseHeaders {
    pub request_id: RequestId,
    /// The name of the group that served the call.
    pub model_group: String,
    pub deployment: Option<DeploymentId>,
    pub fallback: bool,
    pub dropped_params: Vec<String>,
    /// The call waited in the group's priority queue (`x-litellm-request-prioritization-used`).
    pub prioritized: bool,
    /// The policies that applied to the request, in application order.
    pub policies: Vec<AppliedPolicy>,
    /// The spend of the call; absent for a stream, whose cost is only known at its end.
    pub response_cost: Option<Money>,
    pub ratelimit: RateLimitHeaders,
    /// Headers the attached operations of the call added.
    pub extra: Vec<(String, String)>,
}

pub enum ResponseBody<E: CallEndpoint> {
    Complete(E::Resp),
    /// The SSE frames of a stream whose commit point has passed (§8.3). The settlement of the
    /// call runs behind it; dropping the stream is a client disconnect.
    Stream(ClientStream),
}

pub struct CallResponse<E: CallEndpoint> {
    pub status: u16,
    pub headers: ResponseHeaders,
    pub body: ResponseBody<E>,
}

/// The text of a `mock` control that names none.
const MOCK_TEXT: &str = "This is a mock response";

// Manual: the body is the model's answer, which must not reach a log.
impl<E: CallEndpoint> std::fmt::Debug for ResponseBody<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResponseBody::Complete(_) => f.write_str("ResponseBody::Complete(..)"),
            ResponseBody::Stream(_) => f.write_str("ResponseBody::Stream(..)"),
        }
    }
}

impl<E: CallEndpoint> std::fmt::Debug for CallResponse<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallResponse")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .finish_non_exhaustive()
    }
}

/// The JSON values of `items`, for code that places provider markers on the wire shape.
fn encode_values<T: Serialize>(items: &[T]) -> Result<Vec<serde_json::Value>, AppError> {
    items
        .iter()
        .map(serde_json::to_value)
        .collect::<Result<_, _>>()
        .map_err(|_| AppError::Internal("request encoding"))
}

/// Typed items from JSON values; through text, because a raw-value field is read from text only.
fn decode_values<T: DeserializeOwned>(values: &[serde_json::Value]) -> Result<Vec<T>, AppError> {
    serde_json::to_string(values)
        .and_then(|text| serde_json::from_str(&text))
        .map_err(|_| AppError::Internal("request encoding"))
}
