//! Manus agent tasks over the responses protocol (design §7.3.5, plan P5 Task 33,
//! [用户裁定 2026-12-04：ruling 28]). The reference is the gateway's
//! `litellm/llms/manus/responses/transformation.py` (git a713ed6bab) and
//! https://open.manus.im/docs/openai-compatibility: `POST {base}/v1/responses` (a base that already
//! ends in `/v1` takes `/responses`) with the key in the `API_KEY` header, the OpenAI responses body
//! plus `task_mode: "agent"` and `agent_profile` (the model without a `manus/` prefix). The answer
//! is a responses object whose creation time may be `createdAt`; it is read into `created_at`.
//!
//! Billing is one agent task per call at the catalog's `input_cost_per_task`. The reference
//! defaults a missing usage to zero tokens; this adapter never does: the task count is the usage,
//! and a deployment whose model has no per-task price cannot be bounded with
//! [`PRICE_REQUIRED`], so admission refuses the call under every scope before anything is sent.
//! Upstream token counts are not billed. Manus does not stream: a stream call is answered whole
//! and relayed as `response.created`, the output text deltas and the terminal event.
//!
//! Files follow the reference `litellm/llms/manus/files/transformation.py` (git a713ed6bab, read
//! 2026-12-05, not recorded): an upload is two steps, `POST {base}/v1/files` with
//! `{"filename": ...}` under the key, then a `PUT` of the raw bytes to the `upload_url` Manus
//! answered, which carries no credential of the call (`rest::Rest::send_vendor`: http or https, no
//! downgrade, no userinfo, the deployment's URL policy). Retrieve, delete and content are `GET` /
//! `DELETE {base}/v1/files/{id}` and `GET {base}/v1/files/{id}/content`; every request carries
//! `Content-Type: application/json` as Manus requires. Listing is the gateway's own (visible
//! scope), never the account's list. An upload field the reference does not send (an expiry or
//! anything beyond `purpose`) is refused; `purpose` stays the gateway's and is not sent.

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_core::error::ErrorRule;
use litellm_infra_providers_core::form::{MAX_UPLOAD_BYTES, read_parts};
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::IdGen;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, CostBoundProvider, Created, DeleteOutcome, DeploymentView,
    FamilyPorts, FilesProvider, FrozenRequest, Outcome, ParamMatrix, PriceLookup, Protocol,
    ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderPorts, ProviderResourceRef,
    ResolvedCredentials, ResponsesProvider, StreamItem, Upload, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, files, responses};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::rest::{
    Attempt, MAX_RESPONSE_BYTES, Request, Rest, RestDeps, malformed, model_url, refused,
};

pub const PROVIDER_ID: &str = "manus";
/// The reference's default base (`MANUS_API_BASE`).
pub const MANUS_API_BASE: &str = "https://api.manus.im";
/// The header the key travels in (the reference's `API_KEY`; header names are case-insensitive).
pub const KEY_HEADER: &str = "api_key";
/// The meter label of a task bound: one task, priced `input_cost_per_task`.
pub const TASK_UNIT: &str = "input_tasks";
/// The reason `price_upper_bound` gives for a meter without a price.
const PRICE_MISSING: &str = "price_missing";
const TASK_MODE: &str = "agent";
const MODEL_PREFIX: &str = "manus/";
/// The one multipart field of an upload.
const UPLOAD_FIELD: &str = "file";
/// The purpose the reference reads when Manus names none.
const DEFAULT_PURPOSE: &str = "assistants";
/// The status the reference gives a file once its bytes are uploaded.
const UPLOADED: &str = "uploaded";
const MAX_FILE_ID_BYTES: usize = 256;
const JSON: &str = "application/json";
/// Fields of the request that are the protocol, not parameters.
const PROTOCOL_FIELDS: [&str; 4] = ["model", "input", "stream", "stream_options"];
/// The OpenAI responses parameters the reference forwards to Manus.
const SUPPORTED: [&str; 15] = [
    "instructions",
    "previous_response_id",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "max_output_tokens",
    "metadata",
    "store",
    "text",
    "reasoning",
    "include",
    "truncation",
    "user",
];

pub struct ManusAdapter {
    sender: Sender,
    /// The files requests, the presigned upload included.
    rest: Rest,
    prices: Arc<dyn PriceLookup>,
    ids: Arc<dyn IdGen>,
}

fn code_of(_status: u16, _headers: &HeaderMap, _body: &[u8]) -> Option<String> {
    None
}

pub fn adapter(deps: RestDeps) -> ManusAdapter {
    ManusAdapter {
        rest: Rest::new(deps.clone()),
        sender: Sender::new(
            deps.http,
            deps.global_policy,
            deps.clock,
            Vec::<ErrorRule>::new(),
            code_of,
        ),
        prices: deps.prices,
        ids: deps.ids,
    }
}

impl ManusAdapter {
    /// The responses and files ports and the cost bound over this adapter.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: Some(Arc::clone(&adapter) as Arc<dyn ResponsesProvider>),
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                files: Some(Arc::clone(&adapter) as Arc<dyn FilesProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    async fn responses_call(
        &self,
        call: Call<'_, responses::Request>,
    ) -> Result<Outcome<responses::Response, responses::StreamEvent>, UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model);
        let streaming = call.request.stream == Some(true);
        let body = task_body(&call.request, d, &model)?;
        let mut headers = HeaderMap::new();
        authorize(&mut headers, call.credentials)?;
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(
            d,
            PodRoute::of(&call),
            &responses_url(d.base_url),
            headers,
            body.into(),
            false,
        )?;
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        let raw: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        let fallback_id = format!("resp_{}", self.ids.ulid().to_string().to_lowercase());
        let (response, raw) = read_response(raw, &model, &fallback_id)?;
        if streaming {
            return Ok(Outcome::Stream(relay(&raw, response)));
        }
        Ok(Outcome::Complete(response, one_task()))
    }
}

/// `{base}/v1/{leaf}`, or `{base}/{leaf}` for a base that already ends in `/v1`.
fn v1_url(base: &Url, leaf: &str) -> Url {
    let path = base.path().trim_end_matches('/');
    let prefix = if path.ends_with("/v1") { "" } else { "/v1" };
    let mut url = base.clone();
    url.set_path(&format!("{path}{prefix}/{leaf}"));
    url
}

/// `{base}/v1/responses`, or `{base}/responses` for a base that already ends in `/v1`.
pub fn responses_url(base: &Url) -> Url {
    v1_url(base, "responses")
}

/// `{base}/v1/files`, or `{base}/files` for a base that already ends in `/v1`.
pub fn files_url(base: &Url) -> Url {
    v1_url(base, "files")
}

/// The agent profile a model names: the model without its `manus/` prefix.
pub fn agent_profile(model: &str) -> &str {
    model.strip_prefix(MODEL_PREFIX).unwrap_or(model)
}

/// The usage of one call: the one agent task it started, a count the gateway knows exactly.
pub fn one_task() -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::Tasks, Quantity::from_u64(1))]),
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// The Manus body of a responses request: its parameters under the deployment's
/// `unsupported_params` policy, the agent profile as the model and `task_mode`. Manus answers
/// whole, so `stream` and `stream_options` are not sent.
fn task_body(
    req: &responses::Request,
    d: &DeploymentView<'_>,
    model: &str,
) -> Result<Value, UpstreamError> {
    let Value::Object(mut body) =
        serde_json::to_value(req).map_err(|_| refused(UpstreamErrorClass::Server))?
    else {
        return Err(refused(UpstreamErrorClass::Server));
    };
    let present: Vec<String> = body
        .keys()
        .filter(|name| !PROTOCOL_FIELDS.contains(&name.as_str()))
        .cloned()
        .collect();
    let present: Vec<&str> = present.iter().map(String::as_str).collect();
    let dropped = matrix()
        .check(&present, d.row.params.unsupported_params)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "manus_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })?;
    for name in dropped
        .iter()
        .map(String::as_str)
        .chain(["stream", "stream_options"])
    {
        body.remove(name);
    }
    let profile = agent_profile(model).to_owned();
    body.insert("model".to_owned(), Value::String(profile.clone()));
    body.insert("task_mode".to_owned(), Value::String(TASK_MODE.to_owned()));
    body.insert("agent_profile".to_owned(), Value::String(profile));
    Ok(Value::Object(body))
}

/// A creation time as whole seconds: a number, a string of digits or an RFC 3339 instant
/// (the reference's `safe_convert_created_field`); anything else is dropped.
fn created_seconds(value: &Value) -> Option<Value> {
    match value {
        Value::Number(_) => Some(value.clone()),
        Value::String(text) => text
            .parse::<i64>()
            .ok()
            .or_else(|| {
                text.parse::<jiff::Timestamp>()
                    .ok()
                    .map(|at| at.as_second())
            })
            .map(Value::from),
        _ => None,
    }
}

/// The responses object of a Manus answer, and the answer as read. `createdAt` becomes
/// `created_at`; a missing `output` is empty and a missing id is the gateway's own (a failed task
/// may carry none). A missing `usage` stays missing: the call is billed by its task.
fn read_response(
    mut raw: Value,
    model: &str,
    fallback_id: &str,
) -> Result<(responses::Response, Value), UpstreamError> {
    let object: &mut Map<String, Value> = raw.as_object_mut().ok_or_else(malformed)?;
    if !object.contains_key("created_at")
        && let Some(created) = object.remove("createdAt")
    {
        object.insert("created_at".to_owned(), created);
    }
    match object.get("created_at").and_then(created_seconds) {
        Some(created) => object.insert("created_at".to_owned(), created),
        None => object.remove("created_at"),
    };
    if object.get("output").is_none_or(Value::is_null) {
        object.insert("output".to_owned(), Value::Array(Vec::new()));
    }
    if object.get("id").is_none_or(Value::is_null) {
        object.insert("id".to_owned(), Value::String(fallback_id.to_owned()));
    }
    if object.get("model").is_none_or(Value::is_null) {
        object.insert("model".to_owned(), Value::String(model.to_owned()));
    }
    let response = serde_json::from_value(raw.clone()).map_err(|_| malformed())?;
    Ok((response, raw))
}

/// The output texts of an answer: `(item id, output index, content index, text)`.
fn output_texts(raw: &Value) -> Vec<(String, usize, usize, String)> {
    let items = raw.get("output").and_then(Value::as_array);
    items
        .into_iter()
        .flatten()
        .enumerate()
        .flat_map(|(output_index, item)| {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            item.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
                .filter(|(_, part)| part.get("type").and_then(Value::as_str) == Some("output_text"))
                .filter_map(move |(content_index, part)| {
                    let text = part.get("text").and_then(Value::as_str)?;
                    Some((id.clone(), output_index, content_index, text.to_owned()))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn event(kind: &str, data: Value) -> responses::StreamEvent {
    let data = match data {
        Value::Object(map) => map.into_iter().collect(),
        _ => Default::default(),
    };
    responses::StreamEvent {
        kind: kind.to_owned(),
        data,
    }
}

/// The terminal event of a task's state: `response.failed` for a failed task,
/// `response.incomplete` for an incomplete one, `response.completed` otherwise (the reference's
/// fake stream completes whatever the state).
fn terminal_kind(raw: &Value) -> &'static str {
    match raw.get("status").and_then(Value::as_str) {
        Some("failed") => "response.failed",
        Some("incomplete") => "response.incomplete",
        _ => "response.completed",
    }
}

/// The whole answer relayed as a stream: `response.created`, one delta per output text, the
/// terminal event carrying the answer, then the task usage.
fn relay(
    raw: &Value,
    response: responses::Response,
) -> BoxStream<'static, Result<StreamItem<responses::StreamEvent>, UpstreamError>> {
    let whole = serde_json::to_value(&response).unwrap_or_else(|_| raw.clone());
    let mut events = vec![event("response.created", json!({"response": whole}))];
    events.extend(output_texts(raw).into_iter().map(
        |(item_id, output_index, content_index, delta)| {
            event(
                "response.output_text.delta",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": content_index,
                    "delta": delta,
                }),
            )
        },
    ));
    events.push(event(terminal_kind(raw), json!({"response": whole})));
    stream::iter(
        events
            .into_iter()
            .map(|event| Ok(StreamItem::Event(event)))
            .chain([Ok(StreamItem::Usage(one_task()))]),
    )
    .boxed()
}

/// A Manus file id: 1 to 256 ASCII letters, digits, `-` and `_`. An id read from Manus that is not
/// one is an unreadable answer; a stored reference that is not one is refused before sending.
fn plain_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_FILE_ID_BYTES
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn file_ref(reference: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    let id = reference.expose();
    if plain_id(id) {
        Ok(id)
    } else {
        tracing::error!(provider = PROVIDER_ID, "manus_file_reference_refused");
        Err(refused(UpstreamErrorClass::BadRequest))
    }
}

/// The key must be the deployment's header credential; anything else is refused before sending.
fn keyed(credentials: &ResolvedCredentials) -> Result<(), UpstreamError> {
    if matches!(credentials, ResolvedCredentials::Header { .. }) {
        Ok(())
    } else {
        Err(refused(UpstreamErrorClass::Auth))
    }
}

/// A Manus file object as the reference reads it.
#[derive(Deserialize)]
struct FileWire {
    id: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    bytes: Option<u64>,
    #[serde(default)]
    purpose: Option<String>,
    #[serde(default)]
    created_at: Option<Value>,
    #[serde(default)]
    upload_url: Option<String>,
}

impl FileWire {
    fn read(bytes: &[u8]) -> Result<FileWire, UpstreamError> {
        let wire: FileWire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
        if plain_id(&wire.id) {
            Ok(wire)
        } else {
            tracing::warn!(provider = PROVIDER_ID, "manus_file_id_unreadable");
            Err(malformed())
        }
    }

    /// The file as the reference returns it: `uploaded`, Manus's purpose else `assistants`, the
    /// creation time in seconds when Manus gave a readable one.
    fn view(self, purpose: Option<String>) -> files::File {
        let mut extra = Extra::default();
        if let Some(created) = self.created_at.as_ref().and_then(created_seconds) {
            extra.insert("created_at".to_owned(), created);
        }
        files::File {
            id: self.id,
            object: Some("file".to_owned()),
            bytes: self.bytes,
            filename: self.filename,
            purpose: self
                .purpose
                .or(purpose)
                .or_else(|| Some(DEFAULT_PURPOSE.to_owned())),
            status: Some(UPLOADED.to_owned()),
            expires_at: Nullable::Absent,
            extra,
        }
    }
}

#[derive(Deserialize)]
struct Deleted {
    deleted: bool,
}

/// A request to Manus's files API under the call's key, JSON-typed as Manus requires.
fn files_request(method: Method, url: Url, body: Bytes) -> Request {
    Request {
        method,
        url,
        content_type: Some(JSON),
        headers: Vec::new(),
        body,
    }
}

impl ManusAdapter {
    fn file_url(d: &DeploymentView<'_>, id: &str, content: bool) -> Result<Url, UpstreamError> {
        let segments: &[&str] = if content { &[id, "content"] } else { &[id] };
        model_url(&files_url(d.base_url), segments)
    }

    async fn create_file(
        &self,
        call: Call<'_, Upload<files::CreateRequest>>,
    ) -> Result<Created<files::File>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let Upload { fields, files } = call.request;
        if fields.expires_after.is_some() || !fields.extra.is_empty() {
            tracing::debug!(provider = PROVIDER_ID, "manus_file_field_refused");
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        keyed(attempt.credentials)?;
        let parts = read_parts(files, &[UPLOAD_FIELD], MAX_UPLOAD_BYTES).await?;
        let [part] =
            <[_; 1]>::try_from(parts).map_err(|_| refused(UpstreamErrorClass::BadRequest))?;
        let filename = part
            .filename
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("file_{}", self.rest.deps().clock.now().as_second()));
        let record = serde_json::to_vec(&json!({ "filename": filename }))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = files_url(attempt.deployment.base_url);
        let answer = self
            .rest
            .exchange(
                &attempt,
                files_request(Method::POST, url, Bytes::from(record)),
                MAX_RESPONSE_BYTES,
            )
            .await?;
        let mut wire = FileWire::read(&answer)?;
        let upload = wire
            .upload_url
            .take()
            .and_then(|raw| Url::parse(&raw).ok())
            .ok_or_else(|| {
                tracing::warn!(provider = PROVIDER_ID, "manus_upload_url_unreadable");
                malformed()
            })?;
        let put = Request {
            method: Method::PUT,
            url: upload,
            content_type: None,
            headers: Vec::new(),
            body: part.data,
        };
        self.rest
            .exchange_vendor(&attempt, put, MAX_RESPONSE_BYTES)
            .await?;
        Ok(Created {
            reference: ProviderResourceRef::new(&wire.id),
            view: wire.view(Some(fields.purpose)),
        })
    }

    async fn get_file(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<files::File, UpstreamError> {
        let id = file_ref(file)?;
        keyed(c)?;
        let url = Self::file_url(d, id, false)?;
        let answer = self
            .rest
            .exchange(
                &Attempt::bare(d, c),
                files_request(Method::GET, url, Bytes::new()),
                MAX_RESPONSE_BYTES,
            )
            .await?;
        let wire = FileWire::read(&answer)?;
        if wire.id != id {
            tracing::warn!(provider = PROVIDER_ID, "manus_file_answer_names_another_id");
            return Err(malformed());
        }
        Ok(wire.view(None))
    }

    async fn delete_file(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let id = file_ref(file)?;
        keyed(c)?;
        let url = Self::file_url(d, id, false)?;
        let answer = self
            .rest
            .exchange(
                &Attempt::bare(d, c),
                files_request(Method::DELETE, url, Bytes::new()),
                MAX_RESPONSE_BYTES,
            )
            .await;
        match answer {
            Ok(bytes) => match serde_json::from_slice::<Deleted>(&bytes) {
                Ok(Deleted { deleted: true }) => Ok(DeleteOutcome::Deleted),
                _ => {
                    tracing::warn!(provider = PROVIDER_ID, "manus_file_not_deleted");
                    Err(malformed())
                }
            },
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    async fn file_content(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        file: &ProviderResourceRef,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let id = file_ref(file)?;
        keyed(c)?;
        let url = Self::file_url(d, id, true)?;
        let body = self
            .rest
            .exchange(
                &Attempt::bare(d, c),
                files_request(Method::GET, url, Bytes::new()),
                MAX_RESPONSE_BYTES,
            )
            .await?;
        Ok(stream::once(std::future::ready(Ok(body))).boxed())
    }
}

impl FilesProvider for ManusAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(self.create_file(call))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(self.get_file(d, c, file))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.delete_file(d, c, file))
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(self.file_content(d, c, file))
    }
}

impl Provider for ManusAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: HeaderName::from_static(KEY_HEADER),
            value: key.clone(),
        })
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Responses);
        Capabilities {
            native,
            params: matrix(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl ResponsesProvider for ManusAdapter {
    fn responses<'a>(
        &'a self,
        call: Call<'a, responses::Request>,
    ) -> CallResult<'a, responses::Response, responses::StreamEvent> {
        Box::pin(self.responses_call(call))
    }
}

impl CostBoundProvider for ManusAdapter {
    /// One task at the catalog's per-task price. A model the catalog does not price per task is
    /// refused at admission under every scope ([`PRICE_REQUIRED`]): a task is never billed as 0.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let required = Unboundable {
            unit: TASK_UNIT,
            reason: PRICE_REQUIRED,
        };
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(required)?;
        let ctx = PricingContext {
            at: req.priced_at,
            explicit_cache: false,
            price_version: *price,
        };
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &one_task(),
            &ctx,
        )
        .map_err(|refusal| {
            if refusal.reason == PRICE_MISSING {
                required
            } else {
                refusal
            }
        })
    }
}
