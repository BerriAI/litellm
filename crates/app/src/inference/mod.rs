//! The inference call pipeline (design §4.2, §8.4, §8.18.1): [`CallPipeline`] drives one
//! non-streaming call from authentication to the settled response, over the services of
//! [`PipelineServices`]. The endpoint families differ only in their [`CallEndpoint`].

mod attempt;
mod chat;
mod completions;
mod continuity;
pub mod controls;
mod messages;
mod pipeline;
mod services;
mod settle;

use bytes::Bytes;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_domain::money::Money;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio_util::sync::CancellationToken;

use crate::auth::{Credentials, RequestContext};

pub use chat::ChatEndpoint;
pub use completions::CompletionsEndpoint;
pub use messages::MessagesEndpoint;
pub use pipeline::CallPipeline;
pub use services::{
    CallAdmission, CallCache, CapabilitySource, CredentialResolver, PipelineServices, Tokenizers,
};

/// Settings of the call pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceConfig {
    /// Platform switch of the `fault_injection` control (A.3.13.6); off by default.
    pub allow_fault_injection: bool,
    /// Name of the tokenizer that estimates the input of a request before a deployment is chosen.
    pub estimate_tokenizer: &'static str,
    /// Version of the plugin policy; part of every cache key (§8.5).
    pub plugin_policy_version: u64,
}

/// The wire shapes and accessors of one endpoint family (chat, completions, messages).
pub trait CallEndpoint: Send + Sync + 'static {
    type Req: DeserializeOwned + Serialize + Clone + Send + Sync + 'static;
    type Resp: DeserializeOwned + Serialize + Clone + Send + Sync + 'static;
    type Chunk: Send + 'static;
    const PROTOCOL: Protocol;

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
    /// The response of a `mock` control (A.3.13.6).
    fn mock_response(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Self::Resp, serde_json::Error>;
}

/// What the HTTP edge hands the pipeline.
pub struct Inbound {
    pub creds: Option<Credentials>,
    pub ctx: RequestContext,
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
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
    pub response_cost: Money,
    pub ratelimit: RateLimitHeaders,
}

pub enum ResponseBody<E: CallEndpoint> {
    Complete(E::Resp),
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
        f.write_str("ResponseBody::Complete(..)")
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
