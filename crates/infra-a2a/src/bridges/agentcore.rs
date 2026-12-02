//! Bedrock AgentCore runtimes that speak A2A (reference
//! `litellm/a2a_protocol/providers/bedrock_agentcore/`): the JSON-RPC `message/send` envelope goes
//! to `https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{arn}/invocations`, signed with
//! SigV4 or carrying a bearer token. The host is derived from the runtime ARN and is always the
//! official AgentCore host of the ARN's partition and region; an operator cannot point the
//! signature at another host.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::a2a::{
    A2aError, AgentBridge, BridgeConfigError, BridgeCredential, BridgeReply, BridgeRequest,
};
use litellm_protocol::a2a::{FAILED_STATES, result_text, state_of};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use super::{credential_headers, json_bytes, json_object, origin_text, require_param, text_param};
use crate::client::{AwsSigning, BridgeHttp, HttpA2aClient};

pub const KIND: &str = "agentcore";
const SERVICE: &str = "bedrock-agentcore";
const SESSION_HEADER: &str = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id";
const USER_HEADER: &str = "X-Amzn-Bedrock-AgentCore-Runtime-User-Id";
const SESSION_MIN: usize = 33;
const SESSION_MAX: usize = 256;

/// The parts of a runtime ARN the gateway acts on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RuntimeArn<'a> {
    whole: &'a str,
    partition: &'a str,
    region: &'a str,
}

fn is_dns_label(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// `arn:{aws|aws-cn|aws-us-gov}:bedrock-agentcore:{region}:{12 digits}:runtime/{name}`.
fn parse_arn(text: &str) -> Option<RuntimeArn<'_>> {
    let mut parts = text.splitn(6, ':');
    let (arn, partition, service, region, account, resource) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
    );
    let name = resource.strip_prefix("runtime/")?;
    let valid = arn == "arn"
        && matches!(partition, "aws" | "aws-cn" | "aws-us-gov")
        && service == SERVICE
        && is_dns_label(region)
        && account.len() == 12
        && account.bytes().all(|byte| byte.is_ascii_digit())
        && !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    valid.then_some(RuntimeArn {
        whole: text,
        partition,
        region,
    })
}

impl RuntimeArn<'_> {
    fn host(&self) -> String {
        let suffix = if self.partition == "aws-cn" {
            "amazonaws.com.cn"
        } else {
            "amazonaws.com"
        };
        format!("{SERVICE}.{}.{suffix}", self.region)
    }

    /// The invocation address: the ARN is one path segment with every reserved character
    /// percent-encoded, as AWS signs it.
    fn url(&self, qualifier: Option<&str>) -> Option<Url> {
        let encoded: String = self
            .whole
            .bytes()
            .map(|byte| {
                if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
                    char::from(byte).to_string()
                } else {
                    format!("%{byte:02X}")
                }
            })
            .collect();
        let mut url = Url::parse(&format!(
            "https://{}/runtimes/{encoded}/invocations",
            self.host()
        ))
        .ok()?;
        if let Some(qualifier) = qualifier {
            url.query_pairs_mut().append_pair("qualifier", qualifier);
        }
        Some(url)
    }
}

fn arn_param(params: &Map<String, Value>) -> Result<RuntimeArn<'_>, BridgeConfigError> {
    let text = require_param(params, "runtime_arn", "the agent names no runtime_arn")?;
    parse_arn(text).ok_or(BridgeConfigError("the agent's runtime_arn is not valid"))
}

pub struct AgentCoreBridge {
    /// Replaces the scheme, host and port of the invocation address; set for a test against a
    /// local server and by nothing else.
    base: Option<Url>,
    client: Arc<HttpA2aClient>,
}

impl AgentCoreBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> AgentCoreBridge {
        AgentCoreBridge { client, base: None }
    }

    /// The same bridge sending to `base` in place of the official AgentCore host, for a test
    /// against a local server.
    pub fn with_base(mut self, base: Url) -> AgentCoreBridge {
        self.base = Some(base);
        self
    }

    fn locate(&self, mut url: Url) -> Option<Url> {
        if let Some(base) = &self.base {
            url.set_scheme(base.scheme()).ok()?;
            url.set_host(base.host_str()).ok()?;
            url.set_port(base.port()).ok()?;
        }
        Some(url)
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let arn = arn_param(request.params).map_err(|_| A2aError::Refused)?;
        let url = arn
            .url(text_param(request.params, "qualifier"))
            .and_then(|url| self.locate(url))
            .ok_or(A2aError::Refused)?;
        let generated;
        let session = match request
            .session
            .or(text_param(request.params, "runtime_session_id"))
        {
            Some(session) => session,
            None => {
                generated = format!("litellm-session-{}", request.request_id);
                &generated
            }
        };
        if !(SESSION_MIN..=SESSION_MAX).contains(&session.chars().count()) {
            tracing::warn!(
                event = "agentcore_session_id_length",
                length = session.chars().count()
            );
            return Err(A2aError::Refused);
        }
        let mut headers = vec![(SESSION_HEADER.to_owned(), SecretValue::new(session))];
        if let Some(user) = text_param(request.params, "runtime_user_id") {
            headers.push((USER_HEADER.to_owned(), SecretValue::new(user)));
        }
        let mut message = json!({
            "kind": "message",
            "role": "user",
            "parts": [{"kind": "text", "text": request.text}],
            "messageId": request.request_id,
        });
        if let (Some(context), Some(fields)) = (request.session, message.as_object_mut()) {
            fields.insert("contextId".to_owned(), json!(context));
        }
        let body = json!({
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": request.request_id,
            "params": {"message": message},
        });
        let sign = match &request.backend.credential {
            BridgeCredential::AwsSigV4(signer) => Some(AwsSigning {
                signer: signer.as_ref(),
                service: SERVICE,
                region: arn.region,
            }),
            BridgeCredential::Header { .. } => {
                headers.extend(credential_headers(request.backend)?);
                None
            }
            BridgeCredential::None => return Err(A2aError::Refused),
        };
        let answer = self
            .client
            .exchange(
                request.backend,
                BridgeHttp {
                    method: http::Method::POST,
                    url: &url,
                    headers: &headers,
                    content_type: Some("application/json"),
                    accept: "application/json",
                    body: Some(json_bytes(&body)?),
                    sign,
                    agent_headers: true,
                },
            )
            .await?;
        reply_of(&json_object(&answer)?)
    }
}

/// The text of the JSON-RPC result. An error answer, and a task that failed without saying
/// anything, are the agent's failure.
fn reply_of(answer: &Map<String, Value>) -> Result<BridgeReply, A2aError> {
    if answer.get("error").is_some_and(|error| !error.is_null()) {
        return Err(A2aError::Status { status: 502 });
    }
    let result = answer
        .get("result")
        .and_then(Value::as_object)
        .ok_or(A2aError::Malformed)?;
    let text = result_text(result);
    if text.is_empty() && state_of(result).is_some_and(|state| FAILED_STATES.contains(&state)) {
        return Err(A2aError::Status { status: 502 });
    }
    Ok(BridgeReply { text, usage: None })
}

impl AgentBridge for AgentCoreBridge {
    fn kind(&self) -> &'static str {
        KIND
    }

    fn validate(
        &self,
        params: &Map<String, Value>,
        _url: Option<&Url>,
    ) -> Result<(), BridgeConfigError> {
        arn_param(params).map(|_| ())
    }

    fn credential_origin(&self, params: &Map<String, Value>, _url: Option<&Url>) -> Option<String> {
        match &self.base {
            Some(base) => Some(origin_text(base)),
            None => arn_param(params)
                .ok()
                .map(|arn| format!("https://{}:443", arn.host())),
        }
    }

    /// The signature, the host and the runtime identity are the gateway's: a header an operator or
    /// a client lists under one of those names must not overwrite them.
    fn reserves(&self, name: &str) -> bool {
        let name = name.to_ascii_lowercase();
        name == "authorization"
            || name == "host"
            || name.starts_with("x-amz-")
            || name.starts_with("x-amzn-bedrock-agentcore-runtime-")
    }

    fn call<'a>(
        &'a self,
        request: BridgeRequest<'a>,
    ) -> BoxFuture<'a, Result<BridgeReply, A2aError>> {
        Box::pin(self.run(request))
    }
}
