//! `RealtimeProvider` on the OpenAI wire: the session is a WebSocket to `{base}/realtime`, the
//! helpers are the HTTP calls below `{base}/realtime`. The model of the upstream session is the
//! deployment's, never the client's.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::HeaderValue;
use litellm_domain::passthrough::headers::UpstreamHeaders;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::refused;
use litellm_infra_providers_core::socket::{fault_error, session_of};
use litellm_ports::passthrough::UpstreamScope;
use litellm_ports::provider::{
    DeploymentView, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_ports::session::{
    ClientFrameBytes, DialRequest, HelperReply, HelperRequest, RealtimeHelper, RealtimeProvider,
    SessionOpen, UpstreamSession,
};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::families::{Ctx, OpenAiFamilies, Spec};

const REALTIME: &str = "realtime";
const AUTHORIZATION: &str = "authorization";
const SESSION_QUERY: [&str; 1] = ["intent"];
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const OCTET_STREAM: &str = "application/octet-stream";

fn socket_scheme(base: &Url) -> Option<&'static str> {
    match base.scheme() {
        "https" => Some("wss"),
        "http" => Some("ws"),
        _ => None,
    }
}

impl OpenAiFamilies {
    fn session_url(
        &self,
        d: &DeploymentView<'_>,
        open: &SessionOpen,
    ) -> Result<Url, UpstreamError> {
        let scheme =
            socket_scheme(d.base_url).ok_or_else(|| refused(UpstreamErrorClass::Server))?;
        let mut url = self.root(d)?;
        url.path_segments_mut()
            .map_err(|()| refused(UpstreamErrorClass::Server))?
            .push(REALTIME);
        url.set_scheme(scheme)
            .map_err(|()| refused(UpstreamErrorClass::Server))?;
        let model = upstream_model_of(d.row, d.captured_model);
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("model", &model);
            for (name, value) in &open.query {
                if SESSION_QUERY.contains(&name.as_str()) {
                    query.append_pair(name, value);
                }
            }
        }
        Ok(url)
    }
}

/// The frame with the `session.model` it names set to `model`, the deployment's model on the
/// upgrade URL (user ruling 2026-12-06, ruling 123): a client cannot move the session to another
/// model. Any other frame goes as it is.
fn pin_session_model(frame: ClientFrameBytes, model: &str) -> ClientFrameBytes {
    let ClientFrameBytes(bytes) = &frame;
    let Ok(mut value) = serde_json::from_slice::<Value>(bytes) else {
        return frame;
    };
    let Some(slot) = value.pointer_mut("/session/model") else {
        return frame;
    };
    *slot = Value::String(model.to_owned());
    match serde_json::to_vec(&value) {
        Ok(rewritten) => ClientFrameBytes(Bytes::from(rewritten)),
        Err(_) => frame,
    }
}

pub(crate) fn dial_headers(
    credentials: &ResolvedCredentials,
) -> Result<(UpstreamHeaders, Option<(String, SecretValue)>), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => Ok((
            UpstreamHeaders {
                forwarded: Vec::new(),
                injected: vec![(name.as_str().to_owned(), value.clone())],
            },
            None,
        )),
        ResolvedCredentials::AzureAd(token) => Ok((
            UpstreamHeaders {
                forwarded: Vec::new(),
                injected: vec![(
                    AUTHORIZATION.to_owned(),
                    SecretValue::new(format!("Bearer {}", token.expose())),
                )],
            },
            None,
        )),
        ResolvedCredentials::Query { name, value } => Ok((
            UpstreamHeaders::default(),
            Some((name.clone(), value.clone())),
        )),
        ResolvedCredentials::AwsSigV4(_)
        | ResolvedCredentials::OciSignature(_)
        | ResolvedCredentials::GcpToken(_)
        | ResolvedCredentials::None => Err(refused(UpstreamErrorClass::Auth)),
    }
}

pub(crate) fn scope_of(d: &DeploymentView<'_>) -> UpstreamScope {
    match d.row.owner_org {
        Some(_) => UpstreamScope::Org,
        None => UpstreamScope::Global,
    }
}

impl RealtimeProvider for OpenAiFamilies {
    fn connect<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        Box::pin(async move {
            let url = self.session_url(d, &open)?;
            if matches!(c, ResolvedCredentials::AzureAd(_))
                && !crate::azure::ad_host_allowed(d.base_url)
            {
                tracing::error!(deployment = %d.row.id, "azure_ad_token_host_refused");
                return Err(refused(UpstreamErrorClass::Server));
            }
            let (headers, credential_query) = dial_headers(c)?;
            let request = DialRequest {
                url,
                headers,
                credential_query,
                scope: scope_of(d),
                max_message_bytes: MAX_MESSAGE_BYTES,
            };
            let socket = tokio::select! {
                () = open.cancel.cancelled() => return Err(refused(UpstreamErrorClass::Connection)),
                dialed = self.deps.sockets.dial(request) => dialed.map_err(fault_error)?,
            };
            let model = upstream_model_of(d.row, d.captured_model).into_owned();
            Ok(session_of(socket, false, move |frame| {
                pin_session_model(frame, &model)
            }))
        })
    }

    fn helper<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        request: HelperRequest,
    ) -> BoxFuture<'a, Result<HelperReply, UpstreamError>> {
        Box::pin(async move {
            let ctx = Ctx::bare(d, c);
            let path: &[&str] = match request.helper {
                RealtimeHelper::ClientSecret => &[REALTIME, "client_secrets"],
                RealtimeHelper::TranscriptionSession => &[REALTIME, "transcription_sessions"],
                RealtimeHelper::Call => &[REALTIME, "calls"],
            };
            let content_type = HeaderValue::from_str(&request.content_type)
                .map_err(|_| refused(UpstreamErrorClass::BadRequest))?;
            let mut spec = Spec::post(path)
                .form(content_type, request.body)
                .any_content();
            if request.helper == RealtimeHelper::Call {
                spec = spec.query(
                    "model",
                    upstream_model_of(d.row, d.captured_model).into_owned(),
                );
            }
            let (headers, body) = self.bytes(&ctx, spec).await?;
            let content_type = headers
                .get(http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or(OCTET_STREAM)
                .to_owned();
            Ok(HelperReply {
                status: 200,
                content_type,
                body,
            })
        })
    }
}
