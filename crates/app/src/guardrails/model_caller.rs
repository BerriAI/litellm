//! The model calls of LLM-backed guardrails (§8.20.5): each call is an internal chat request made
//! as the caller of the request it belongs to, through the same pipeline, so it is admitted,
//! limited, routed and billed under the caller's scopes and hard budgets, and is never
//! guardrailed again.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::billing::Slot;
use litellm_domain::ids::RequestId;
use litellm_ports::billing::OperationKey;
use litellm_ports::guardrail::{ModelCallError, ModelCallReply, ModelCallRequest, ModelCaller};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::binder::RequestModelsFactory;
use super::runner::RequestModels;
use crate::auth::{Principal, RequestContext};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallPipeline, CallResponse, ChatEndpoint, Inbound, PipelineServices, ResponseBody,
};

const CALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Makes a [`ModelCaller`] per request over the pipeline services. The services hold the binder
/// that holds this factory, so the link is made once the services exist.
pub struct PipelineModels<A: ApiAuthentication> {
    services: OnceLock<Weak<PipelineServices<A>>>,
}

impl<A: ApiAuthentication> Default for PipelineModels<A> {
    fn default() -> PipelineModels<A> {
        PipelineModels {
            services: OnceLock::new(),
        }
    }
}

impl<A: ApiAuthentication> PipelineModels<A> {
    pub fn connect(&self, services: &Arc<PipelineServices<A>>) {
        if self.services.set(Arc::downgrade(services)).is_err() {
            tracing::error!("the guardrail model caller was connected twice");
        }
    }
}

impl<A: ApiAuthentication + 'static> RequestModelsFactory for PipelineModels<A> {
    fn for_request(&self, principal: &Principal, parent: RequestId) -> RequestModels {
        RequestModels(Arc::new(RequestCaller {
            services: self.services.get().cloned().unwrap_or_default(),
            principal: Arc::new(principal.clone()),
            parent: OperationKey {
                request_id: parent,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
        }))
    }
}

struct RequestCaller<A: ApiAuthentication> {
    services: Weak<PipelineServices<A>>,
    principal: Arc<Principal>,
    parent: OperationKey,
}

fn internal_inbound(parent: &OperationKey) -> Inbound {
    tracing::debug!(parent = %parent.request_id, "a guardrail makes a model call");
    Inbound {
        creds: None,
        ctx: RequestContext {
            peer: [127, 0, 0, 1].into(),
            client_ip: [127, 0, 0, 1].into(),
            method: "POST".to_owned(),
            route: "/internal/guardrail-model-call".to_owned(),
            trusted_peer: false,
            identity_headers: BTreeMap::new(),
            webhook_headers: BTreeMap::new(),
        },
        headers: Vec::new(),
        api_version: None,
        body: Bytes::from_static(b"{}"),
        request_id: RequestId::from_ulid(Ulid::new()),
        trace: None,
        cancel: CancellationToken::new(),
    }
}

fn chat_request(group: &str, req: &ModelCallRequest) -> Value {
    let system = req
        .system
        .iter()
        .map(|text| json!({ "role": "system", "content": text }));
    let messages: Vec<Value> = system
        .chain(std::iter::once(
            json!({ "role": "user", "content": req.user }),
        ))
        .collect();
    let body = json!({ "model": group, "messages": messages, "stream": false });
    match (req.max_output_tokens, body) {
        (Some(max), Value::Object(mut object)) => {
            object.insert("max_tokens".to_owned(), json!(max));
            Value::Object(object)
        }
        (_, body) => body,
    }
}

fn failure(error: &AppError) -> ModelCallError {
    match error {
        AppError::Admission(_) | AppError::Auth(_) | AppError::Control(_) => {
            ModelCallError::Rejected
        }
        AppError::ModelNotFound | AppError::ModelUnavailable { .. } | AppError::Routing(_) => {
            ModelCallError::Unavailable
        }
        _ => ModelCallError::Unavailable,
    }
}

fn reply_of(response: &Value) -> Option<ModelCallReply> {
    let text = response
        .pointer("/choices/0/message/content")?
        .as_str()?
        .to_owned();
    let count = |pointer: &str| {
        response
            .pointer(pointer)
            .and_then(Value::as_u64)
            .unwrap_or_default()
    };
    Some(ModelCallReply {
        text,
        tokens_in: count("/usage/prompt_tokens"),
        tokens_out: count("/usage/completion_tokens"),
    })
}

impl<A: ApiAuthentication + 'static> ModelCaller for RequestCaller<A> {
    fn call<'a>(
        &'a self,
        group: &'a str,
        req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async move {
            let services = self.services.upgrade().ok_or(ModelCallError::Unavailable)?;
            let request = serde_json::from_value(chat_request(group, &req))
                .map_err(|_| ModelCallError::Rejected)?;
            let pipeline = CallPipeline::<ChatEndpoint, A>::new(services);
            let run = pipeline.run_internal(
                Arc::clone(&self.principal),
                internal_inbound(&self.parent),
                request,
                self.parent,
            );
            let CallResponse { body, .. } = tokio::time::timeout(CALL_TIMEOUT, run)
                .await
                .map_err(|_| ModelCallError::Timeout)?
                .map_err(|error| failure(&error))?;
            let ResponseBody::Complete(response) = body else {
                return Err(ModelCallError::Unavailable);
            };
            let value = serde_json::to_value(response).map_err(|_| ModelCallError::Unavailable)?;
            reply_of(&value).ok_or(ModelCallError::Unavailable)
        })
    }
}
