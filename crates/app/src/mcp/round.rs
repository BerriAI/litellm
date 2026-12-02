//! The model side of the tool loop on the real call pipeline (design §8.10.17, §8.18.8). Every
//! round is a call under the one request: it shares the request id and is booked under
//! `part_index = round`, so the request settles as one and each round has its own operation.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::RequestId;
use litellm_protocol::chat;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::bridge::{ModelReply, RoundFailure, RoundModel, RoundUsage};
use crate::admission::AdmissionFailure;
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallPipeline, CallResponse, ChatEndpoint, InternalCall, PipelineServices, ResponseBody,
};
use crate::subcall::internal_inbound;

const ROUTE: &str = "/internal/mcp-tool-loop";
const OWNED_KEYS: [&str; 5] = ["messages", "tools", "stream", "stream_options", "n"];

pub struct PipelineRoundModel<A: ApiAuthentication + 'static> {
    pipeline: CallPipeline<ChatEndpoint, A>,
    principal: Arc<Principal>,
    template: Map<String, Value>,
    request_id: RequestId,
    cancel: CancellationToken,
}

impl<A: ApiAuthentication + 'static> PipelineRoundModel<A> {
    /// The rounds of `request`, which supplies the model and every parameter but the messages and
    /// tools of a round. The loop is not streamed and asks for one choice.
    pub fn new(
        services: Arc<PipelineServices<A>>,
        principal: Arc<Principal>,
        request: &chat::Request,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> Result<PipelineRoundModel<A>, RoundFailure> {
        let Value::Object(mut template) =
            serde_json::to_value(request).map_err(|_| RoundFailure::Failed)?
        else {
            return Err(RoundFailure::Failed);
        };
        OWNED_KEYS.iter().for_each(|key| {
            template.remove(*key);
        });
        Ok(PipelineRoundModel {
            pipeline: CallPipeline::new(services),
            principal,
            template,
            request_id,
            cancel,
        })
    }

    async fn run(
        &self,
        round: u32,
        messages: &[Value],
        tools: &[Value],
    ) -> Result<ModelReply, RoundFailure> {
        let mut body = self.template.clone();
        body.insert("messages".to_owned(), Value::Array(messages.to_vec()));
        if !tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(tools.to_vec()));
        }
        let body = Value::Object(body);
        let request: chat::Request =
            serde_json::from_value(body.clone()).map_err(|_| RoundFailure::Failed)?;
        let mut inbound = internal_inbound(ROUTE, self.cancel.clone());
        inbound.request_id = self.request_id;
        inbound.body = Bytes::from(serde_json::to_vec(&body).map_err(|_| RoundFailure::Failed)?);
        let call = InternalCall {
            parent: None,
            origin: UsageOrigin::User,
            single_attempt: false,
            part_index: round,
            run_gateway_plugins: true,
        };
        let CallResponse { body, .. } = self
            .pipeline
            .run_internal(Arc::clone(&self.principal), inbound, request, call)
            .await
            .map_err(failure_of)?;
        let ResponseBody::Complete(response) = body else {
            return Err(RoundFailure::Failed);
        };
        reply_of(&response)
    }
}

fn failure_of(error: AppError) -> RoundFailure {
    match error {
        AppError::Admission(AdmissionFailure::BudgetExceeded { .. }) => RoundFailure::BudgetDenied,
        AppError::Cancelled => RoundFailure::Cancelled,
        other => {
            tracing::warn!(error = %other, "a tool loop round failed");
            RoundFailure::Failed
        }
    }
}

fn reply_of(response: &chat::Response) -> Result<ModelReply, RoundFailure> {
    let value = serde_json::to_value(response).map_err(|_| RoundFailure::Failed)?;
    let message = value
        .pointer("/choices/0/message")
        .cloned()
        .ok_or(RoundFailure::Failed)?;
    let count = |name: &str| {
        value
            .pointer(&format!("/usage/{name}"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Ok(ModelReply {
        message,
        usage: RoundUsage {
            prompt_tokens: count("prompt_tokens"),
            completion_tokens: count("completion_tokens"),
        },
    })
}

impl<A: ApiAuthentication + 'static> RoundModel for PipelineRoundModel<A> {
    fn round<'a>(
        &'a self,
        round: u32,
        messages: &'a [Value],
        tools: &'a [Value],
    ) -> BoxFuture<'a, Result<ModelReply, RoundFailure>> {
        Box::pin(self.run(round, messages, tools))
    }
}
