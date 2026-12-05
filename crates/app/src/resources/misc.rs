//! Assistants, threads, messages, containers, evals, skills and Gemini managed agents (design
//! §8.18.3 C, §8.18.7): the kinds that live on one deployment. Every entry point judges ownership
//! on the database row first, every id of a client body must be a resource the caller owns and is
//! rewritten to the deployment's provider id before anything is sent, and a body field the gateway
//! does not know is refused, never passed on.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::router::Timeouts;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::Endpoint;
use litellm_domain::state::managed_resource::{BindingState, MinBindings};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::billing::{OperationKey, SettleEffect};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Created, DeleteOutcome, DeploymentView, FamilyPorts, ProviderId, ProviderRegistry,
    ProviderResourceRef, ResolvedCredentials, UploadPart, UpstreamError, upstream_model_of,
};
use litellm_ports::resources::{MetadataPatch, ResourceRow};
use litellm_protocol::{Extra, assistants, containers, evals, gemini_agents, skills};
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::service::{Activation, CreateSpec, Provisioned};
use super::{BindingTarget, Deleters, IdRewriter, ResolvedRef, ResourceEndpoint, ResourceRefSet};
use crate::admission::{AdmissionShape, CallPlan, PlannedOp, SettleError};
use crate::auth::{Principal, resolve_requested_model};
use crate::billing::{Pricing, settle_item_for_end};
use crate::error::{AppError, bounded_count};
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::CredentialResolver;
use crate::inference::PipelineServices;
use crate::inference::count_tokens::counted_in_rate;
use crate::responses::read::Read;

pub const ASSISTANT: &str = "assistant";
pub const THREAD: &str = "thread";
pub const THREAD_MESSAGE: &str = "thread_message";
pub const CONTAINER: &str = "container";
pub const CONTAINER_FILE: &str = "container_file";
pub const EVAL: &str = "eval";
pub const EVAL_RUN: &str = "eval_run";
pub const SKILL: &str = "skill";
pub const GEMINI_AGENT: &str = "gemini_agent";

/// One provider call on the binding of a resource: `ResourceEndpoint::get_on`, or an action such
/// as an eval's cancel, answering a view of the resource.
type BindingCall<E, V> = for<'a> fn(
    &'a E,
    &'a BindingTarget<'a>,
    &'a ProviderResourceRef,
) -> BoxFuture<'a, Result<V, UpstreamError>>;

const PAIR_SEPARATOR: char = '\u{1f}';
const MAX_REASON_NAME: usize = 64;
const MAX_CONTAINER_NAME: usize = 256;
const REF_FIELDS_OF_RESPONSE: [&str; 8] = [
    "file_ids",
    "vector_store_ids",
    "file_id",
    "assistant_id",
    "thread_id",
    "container_id",
    "eval_id",
    "run_id",
];
const CONTAINER_SERVICE: &str = "container";

/// The limits of the code execution environment a container is (default deny: what is not
/// listed here is refused).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerLimits {
    /// The `memory_limit` values a client may ask for; none by default, so the provider's own
    /// default applies and a client cannot enlarge it.
    pub memory_limits: Vec<String>,
    /// The longest `expires_after.minutes` a client may ask for.
    pub max_expires_minutes: u64,
    /// How long the gateway keeps a container at most; the compensation deletes it afterwards.
    pub max_lifetime: Duration,
    /// Files one container may be created with.
    pub max_files: usize,
}

impl Default for ContainerLimits {
    fn default() -> ContainerLimits {
        ContainerLimits {
            memory_limits: Vec::new(),
            max_expires_minutes: 60,
            max_lifetime: Duration::from_secs(24 * 3600),
            max_files: 20,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiscConfig {
    pub containers: ContainerLimits,
    /// Upstream reads one listing makes at the same time.
    pub list_concurrency: usize,
    pub default_page: u32,
    pub max_page: u32,
    pub timeouts: Timeouts,
    /// The time a management call may take at most, retries included.
    pub budget: Duration,
}

impl Default for MiscConfig {
    fn default() -> MiscConfig {
        MiscConfig {
            containers: ContainerLimits::default(),
            list_concurrency: 8,
            default_page: 20,
            max_page: 100,
            timeouts: Timeouts::default(),
            budget: Duration::from_secs(120),
        }
    }
}

/// Why a body could not be walked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalkError {
    Shape(String),
    Rewrite,
}

fn shape<T>(reason: impl Into<String>) -> Result<T, WalkError> {
    Err(WalkError::Shape(reason.into()))
}

impl From<WalkError> for AppError {
    fn from(error: WalkError) -> AppError {
        match error {
            WalkError::Shape(reason) => AppError::InvalidRequest { reason },
            WalkError::Rewrite => AppError::NotFound,
        }
    }
}

fn refusal(_: WalkError) -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

/// Called on every resource id a body carries, to collect it or to rewrite it.
pub type Visit<'a> = &'a mut dyn FnMut(&mut String) -> Result<(), WalkError>;

fn clipped(name: &str) -> String {
    name.chars().take(MAX_REASON_NAME).collect()
}

fn no_extra(extra: &Extra) -> Result<(), WalkError> {
    match extra.keys().next() {
        Some(name) => shape(format!("unknown field `{}`", clipped(name))),
        None => Ok(()),
    }
}

fn object<'v>(
    value: &'v mut Value,
    allowed: &[&str],
    what: &str,
) -> Result<&'v mut Map<String, Value>, WalkError> {
    let Value::Object(map) = value else {
        return shape(format!("{what} must be an object"));
    };
    match map.keys().find(|key| !allowed.contains(&key.as_str())) {
        Some(name) => shape(format!("unknown field `{}` in {what}", clipped(name))),
        None => Ok(map),
    }
}

fn id_string(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    match value {
        Value::String(id) => f(id),
        _ => shape("a resource id must be a string"),
    }
}

fn id_list(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    let Value::Array(items) = value else {
        return shape("a list of resource ids must be an array");
    };
    items
        .iter_mut()
        .try_for_each(|item| id_string(item, &mut *f))
}

fn present<'m>(map: &'m mut Map<String, Value>, key: &str) -> Option<&'m mut Value> {
    map.get_mut(key).filter(|value| !value.is_null())
}

fn tool_resources(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    if value.is_null() {
        return Ok(());
    }
    let map = object(
        value,
        &["code_interpreter", "file_search"],
        "tool_resources",
    )?;
    if let Some(code) = present(map, "code_interpreter") {
        let code = object(code, &["file_ids"], "tool_resources.code_interpreter")?;
        if let Some(ids) = present(code, "file_ids") {
            id_list(ids, &mut *f)?;
        }
    }
    let Some(search) = present(map, "file_search") else {
        return Ok(());
    };
    let search = object(
        search,
        &["vector_store_ids", "vector_stores"],
        "tool_resources.file_search",
    )?;
    if let Some(ids) = present(search, "vector_store_ids") {
        id_list(ids, &mut *f)?;
    }
    let Some(stores) = present(search, "vector_stores") else {
        return Ok(());
    };
    let Value::Array(items) = stores else {
        return shape("tool_resources.file_search.vector_stores must be an array");
    };
    for item in items {
        let store = object(
            item,
            &["file_ids", "chunking_strategy", "metadata"],
            "tool_resources.file_search.vector_stores",
        )?;
        if let Some(ids) = present(store, "file_ids") {
            id_list(ids, &mut *f)?;
        }
    }
    Ok(())
}

fn tools(list: &[Value]) -> Result<(), WalkError> {
    for tool in list {
        let Value::Object(map) = tool else {
            return shape("a tool must be an object");
        };
        let allowed: &[&str] = match map.get("type").and_then(Value::as_str) {
            Some("code_interpreter") => &["type"],
            Some("file_search") => &["type", "file_search"],
            Some("function") => &["type", "function"],
            _ => return shape("the tool type is not supported"),
        };
        if let Some(name) = map.keys().find(|key| !allowed.contains(&key.as_str())) {
            return shape(format!("unknown field `{}` in a tool", clipped(name)));
        }
        if let Some(search) = map.get("file_search").filter(|value| !value.is_null()) {
            let mut owned = search.clone();
            object(
                &mut owned,
                &["max_num_results", "ranking_options"],
                "the file_search tool",
            )?;
        }
    }
    Ok(())
}

fn attachment_tools(value: &Value) -> Result<(), WalkError> {
    let Value::Array(list) = value else {
        return shape("attachment tools must be an array");
    };
    for tool in list {
        let mut owned = tool.clone();
        let map = object(&mut owned, &["type"], "an attachment tool")?;
        match map.get("type").and_then(Value::as_str) {
            Some("code_interpreter" | "file_search") => {}
            _ => return shape("the attachment tool type is not supported"),
        }
    }
    Ok(())
}

fn attachments(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    if value.is_null() {
        return Ok(());
    }
    let Value::Array(items) = value else {
        return shape("attachments must be an array");
    };
    for item in items {
        let map = object(item, &["file_id", "tools"], "an attachment")?;
        match map.get_mut("file_id") {
            Some(id) => id_string(id, &mut *f)?,
            None => return shape("an attachment needs a file_id"),
        }
        if let Some(list) = present(map, "tools") {
            attachment_tools(list)?;
        }
    }
    Ok(())
}

fn content_part(part: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    let kind = part.get("type").and_then(Value::as_str).map(str::to_owned);
    match kind.as_deref() {
        Some("text") => object(part, &["type", "text"], "a text part").map(drop),
        Some("image_file") => {
            let map = object(part, &["type", "image_file"], "an image_file part")?;
            let inner = map.get_mut("image_file").ok_or_else(|| {
                WalkError::Shape("an image_file part needs image_file".to_owned())
            })?;
            let inner = object(inner, &["file_id", "detail"], "image_file")?;
            match inner.get_mut("file_id") {
                Some(id) => id_string(id, f),
                None => shape("image_file needs a file_id"),
            }
        }
        Some("image_url") => {
            let map = object(part, &["type", "image_url"], "an image_url part")?;
            let inner = map
                .get_mut("image_url")
                .ok_or_else(|| WalkError::Shape("an image_url part needs image_url".to_owned()))?;
            let inner = object(inner, &["url", "detail"], "image_url")?;
            match inner.get("url").and_then(Value::as_str) {
                Some(url) if url.starts_with("https://") || url.starts_with("data:image/") => {
                    Ok(())
                }
                _ => shape("an image url must be https or a data image"),
            }
        }
        _ => shape("the content part type is not supported"),
    }
}

fn content(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    match value {
        Value::String(_) => Ok(()),
        Value::Array(parts) => parts
            .iter_mut()
            .try_for_each(|part| content_part(part, &mut *f)),
        _ => shape("message content must be a string or an array of parts"),
    }
}

fn role(role: &str) -> Result<(), WalkError> {
    match role {
        "user" | "assistant" => Ok(()),
        _ => shape("the message role is not supported"),
    }
}

fn message(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    let map = object(
        value,
        &["role", "content", "attachments", "metadata"],
        "a message",
    )?;
    match map.get("role").and_then(Value::as_str) {
        Some(name) => role(name)?,
        None => return shape("a message needs a role"),
    }
    match map.get_mut("content") {
        Some(body) => content(body, &mut *f)?,
        None => return shape("a message needs content"),
    }
    match present(map, "attachments") {
        Some(list) => attachments(list, f),
        None => Ok(()),
    }
}

fn messages(list: &mut [Value], f: Visit<'_>) -> Result<(), WalkError> {
    list.iter_mut().try_for_each(|item| message(item, &mut *f))
}

fn new_thread(value: &mut Value, f: Visit<'_>) -> Result<(), WalkError> {
    let map = object(value, &["messages", "tool_resources", "metadata"], "thread")?;
    if let Some(Value::Array(list)) = present(map, "messages") {
        messages(list, &mut *f)?;
    }
    match present(map, "tool_resources") {
        Some(resources) => tool_resources(resources, f),
        None => Ok(()),
    }
}

fn tool_choice(value: &Value) -> Result<(), WalkError> {
    match value {
        Value::Null => Ok(()),
        Value::String(choice) if matches!(choice.as_str(), "auto" | "none" | "required") => Ok(()),
        Value::Object(map) => match map.get("type").and_then(Value::as_str) {
            Some("function" | "code_interpreter" | "file_search")
                if map.keys().all(|key| key == "type" || key == "function") =>
            {
                Ok(())
            }
            _ => shape("the tool_choice is not supported"),
        },
        _ => shape("the tool_choice is not supported"),
    }
}

/// A request body that carries resource ids. `visit` calls `f` on each id after the body's
/// shape was checked against an allow-list: a field or a tool the gateway does not know is a
/// refusal, never a pass-through, so no id can travel in a place this walk does not read.
pub trait Referencing {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError>;
}

impl Referencing for assistants::CreateAssistantRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        if let Some(list) = &self.tools {
            tools(list)?;
        }
        match self.tool_resources.as_mut() {
            Some(resources) => tool_resources(resources, f),
            None => Ok(()),
        }
    }
}

impl Referencing for assistants::UpdateAssistantRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        if let Some(list) = &self.tools {
            tools(list)?;
        }
        match self.tool_resources.as_mut() {
            Some(resources) => tool_resources(resources, f),
            None => Ok(()),
        }
    }
}

impl Referencing for assistants::CreateThreadRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        if let Some(list) = self.messages.as_mut() {
            messages(list, &mut *f)?;
        }
        match self.tool_resources.as_mut() {
            Some(resources) => tool_resources(resources, f),
            None => Ok(()),
        }
    }
}

impl Referencing for assistants::UpdateThreadRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        match self.tool_resources.as_mut() {
            Some(resources) => tool_resources(resources, f),
            None => Ok(()),
        }
    }
}

impl Referencing for assistants::CreateMessageRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        role(&self.role)?;
        content(&mut self.content, &mut *f)?;
        match self.attachments.as_mut() {
            Some(list) => attachments(list, f),
            None => Ok(()),
        }
    }
}

impl Referencing for assistants::UpdateMessageRequest {
    fn visit(&mut self, _: Visit<'_>) -> Result<(), WalkError> {
        Ok(())
    }
}

impl Referencing for assistants::CreateRunRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        if self.model.is_some() {
            return shape("a run uses the model of its assistant");
        }
        f(&mut self.assistant_id)?;
        if let Some(list) = &self.tools {
            tools(list)?;
        }
        if let Some(list) = self.additional_messages.as_mut() {
            messages(list, &mut *f)?;
        }
        if let Some(thread) = self.thread.as_mut() {
            new_thread(thread, &mut *f)?;
        }
        match &self.tool_choice {
            Some(choice) => tool_choice(choice),
            None => Ok(()),
        }
    }
}

impl Referencing for containers::CreateRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        match self.file_ids.as_mut() {
            Some(ids) => ids.iter_mut().try_for_each(f),
            None => Ok(()),
        }
    }
}

impl Referencing for containers::CreateFileRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        match self.file_id.as_mut() {
            Some(id) => f(id),
            None => Ok(()),
        }
    }
}

impl Referencing for evals::CreateRequest {
    fn visit(&mut self, _: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)
    }
}

impl Referencing for evals::UpdateRequest {
    fn visit(&mut self, _: Visit<'_>) -> Result<(), WalkError> {
        Ok(())
    }
}

impl Referencing for evals::CreateRunRequest {
    fn visit(&mut self, f: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        let source = object(&mut self.data_source, &["type", "source"], "data_source")?;
        if source.get("type").and_then(Value::as_str) != Some("jsonl") {
            return shape("only jsonl data sources are supported");
        }
        let Some(source) = source.get_mut("source") else {
            return shape("a data_source needs a source");
        };
        let source = object(source, &["type", "id", "content"], "data_source.source")?;
        match source.get("type").and_then(Value::as_str) {
            Some("file_id") => match source.get_mut("id") {
                Some(id) => id_string(id, f),
                None => shape("a file_id source needs an id"),
            },
            Some("file_content") => Ok(()),
            _ => shape("the data source type is not supported"),
        }
    }
}

impl Referencing for skills::CreateRequest {
    fn visit(&mut self, _: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)
    }
}

/// A Gemini agent body references no gateway resource and is checked against an allowlist
/// (design §8.18.3 C, Gemini 托管 agents): every tenant of a deployment shares one Gemini project,
/// so nothing a client sends may name a resource there (another agent, a file, a store, an
/// environment, a credential) or an address. The gateway names the agent upstream, so a client
/// `id` or `name` is refused too. Shapes from the Agent schema of the reference's
/// `tests/unit/interactions/interactions.openapi.json`.
impl Referencing for gemini_agents::CreateRequest {
    fn visit(&mut self, _: Visit<'_>) -> Result<(), WalkError> {
        no_extra(&self.extra)?;
        if self.id.is_some() || self.name.is_some() {
            return shape(
                "the gateway names the agent: send no `id` or `name` and address the agent by \
                 the id it returns",
            );
        }
        if let Some(base) = &self.base_agent
            && !GEMINI_BASE_AGENTS.contains(&base.as_str())
        {
            return shape(format!(
                "base_agent must be one of {}",
                GEMINI_BASE_AGENTS.join(", ")
            ));
        }
        if let Some(config) = &self.agent_config {
            agent_config_allowed(config)?;
        }
        if let Some(environment) = &mut self.base_environment {
            environment_allowed(environment)?;
        }
        for tool in self.tools.iter().flatten() {
            tool_allowed(tool)?;
        }
        let body = serde_json::to_value(&*self)
            .map_err(|_| WalkError::Shape("the agent body cannot be read".to_owned()))?;
        if carries_address(&body) {
            return shape("an agent body may not carry an address (`scheme://`)");
        }
        if carries_resource_name(&body) {
            return shape(
                "an agent body may not name a resource (`<collection>/<id>` or a gateway id)",
            );
        }
        Ok(())
    }
}

/// The Google-provided base agents an agent may extend: the values the reference names
/// (`P/google_endpoints/agents_endpoints.py:164`, `litellm/interactions/agents/main.py:12`, the
/// `CreateAgent` examples of `tests/unit/interactions/interactions.openapi.json`). Any other value
/// could be an agent of the shared project, another tenant's included.
const GEMINI_BASE_AGENTS: [&str; 2] =
    ["antigravity-preview-05-2026", "antigravity-preview-09-2026"];

/// The tool kinds an agent may use: the `AgentTool` kinds that carry no resource or address
/// (`mcp_server` carries a URL and headers and is refused).
const GEMINI_AGENT_TOOLS: [&str; 4] =
    ["code_execution", "function", "google_search", "url_context"];

/// The first segment of a Gemini API resource name (`files/abc`, `fileSearchStores/abc`).
const GEMINI_COLLECTIONS: [&str; 12] = [
    "agents",
    "batches",
    "cachedContents",
    "corpora",
    "credentials",
    "environments",
    "fileSearchStores",
    "files",
    "interactions",
    "models",
    "operations",
    "tunedModels",
];

fn only_keys(object: &Map<String, Value>, allowed: &[&str], what: &str) -> Result<(), WalkError> {
    match object.keys().find(|key| !allowed.contains(&key.as_str())) {
        Some(key) => shape(format!("{what} may not carry `{}`", clipped(key))),
        None => Ok(()),
    }
}

fn is_string_const(value: Option<&Value>, wanted: &str) -> bool {
    value.and_then(Value::as_str) == Some(wanted)
}

/// A bare model or version token: lower-case letters, digits, `.` and `-`, never a resource name.
fn is_model_token(text: &str) -> bool {
    (1..=128).contains(&text.len())
        && text
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-'))
}

/// `AntigravityAgentConfig`: `type` `antigravity`, a bare `model`, a decimal `max_total_tokens`.
fn agent_config_allowed(config: &Map<String, Value>) -> Result<(), WalkError> {
    only_keys(
        config,
        &["type", "model", "max_total_tokens"],
        "agent_config",
    )?;
    if !is_string_const(config.get("type"), "antigravity") {
        return shape("agent_config.type must be `antigravity`");
    }
    if config
        .get("model")
        .is_some_and(|model| !model.as_str().is_some_and(is_model_token))
    {
        return shape("agent_config.model must be a model name");
    }
    if config.get("max_total_tokens").is_some_and(|tokens| {
        !tokens.is_u64()
            && !tokens
                .as_str()
                .is_some_and(|text| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
    }) {
        return shape("agent_config.max_total_tokens must be a whole number");
    }
    Ok(())
}

/// `base_environment`: the string `remote`, or an `EnvironmentConfig` of `type` `remote` with
/// network egress `disabled` and inline sources only. An environment id, `env` (which may name a
/// credential), an egress allowlist (which may carry headers) and `gcs` or `repository` sources
/// (addresses) are refused. The upstream default egress may be enabled, so the bare `remote` and
/// an object without `network` are rewritten to carry `network` `disabled` before sending.
fn environment_allowed(environment: &mut Value) -> Result<(), WalkError> {
    const REMOTE: &str = "remote";
    const NETWORK: &str = "network";
    const DISABLED: &str = "disabled";
    if environment.as_str() == Some(REMOTE) {
        *environment = json!({"type": REMOTE, NETWORK: DISABLED});
        return Ok(());
    }
    let Value::Object(object) = environment else {
        return shape("base_environment must be `remote` or an object of type `remote`");
    };
    only_keys(object, &["type", "network", "sources"], "base_environment")?;
    if !is_string_const(object.get("type"), REMOTE) {
        return shape("base_environment.type must be `remote`");
    }
    match object.get(NETWORK) {
        None => {
            object.insert(NETWORK.to_owned(), Value::String(DISABLED.to_owned()));
        }
        Some(network) if is_string_const(Some(network), DISABLED) => {}
        Some(_) => return shape("base_environment.network may only be `disabled`"),
    }
    match object.get("sources") {
        None => Ok(()),
        Some(Value::Array(sources)) => sources.iter().try_for_each(inline_source_allowed),
        Some(_) => shape("base_environment.sources must be a list"),
    }
}

fn inline_source_allowed(source: &Value) -> Result<(), WalkError> {
    let Some(source) = source.as_object() else {
        return shape("a base_environment source must be an object");
    };
    only_keys(
        source,
        &["type", "content", "target", "encoding"],
        "an inline source",
    )?;
    if !is_string_const(source.get("type"), "inline") {
        return shape("a base_environment source must be of type `inline`");
    }
    let text = |name: &str| source.get(name).is_none_or(Value::is_string);
    if !(text("content") && text("target"))
        || source
            .get("encoding")
            .is_some_and(|encoding| !is_string_const(Some(encoding), "base64"))
    {
        return shape("an inline source holds string `content`, `target` and `encoding` `base64`");
    }
    Ok(())
}

/// One tool: a kind of [`GEMINI_AGENT_TOOLS`] with that kind's own fields only.
fn tool_allowed(tool: &Map<String, Value>) -> Result<(), WalkError> {
    let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "code_execution" | "url_context" => only_keys(tool, &["type"], "this tool"),
        "google_search" => {
            only_keys(tool, &["type", "search_types"], "google_search")?;
            match tool.get("search_types") {
                None => Ok(()),
                Some(Value::Array(types))
                    if types.iter().all(|kind| {
                        is_string_const(Some(kind), "web_search")
                            || is_string_const(Some(kind), "image_search")
                    }) =>
                {
                    Ok(())
                }
                Some(_) => shape("google_search.search_types holds web_search or image_search"),
            }
        }
        "function" => {
            only_keys(
                tool,
                &["type", "name", "description", "parameters"],
                "function",
            )?;
            if !tool.get("name").is_some_and(Value::is_string)
                || tool
                    .get("description")
                    .is_some_and(|description| !description.is_string())
                || tool
                    .get("parameters")
                    .is_some_and(|parameters| !parameters.is_object())
            {
                return shape(
                    "a function tool holds a string `name`, `description` and object `parameters`",
                );
            }
            Ok(())
        }
        _ => shape(format!(
            "tool type must be one of {}",
            GEMINI_AGENT_TOOLS.join(", ")
        )),
    }
}

fn carries_address(value: &Value) -> bool {
    match value {
        Value::String(text) => text.contains("://"),
        Value::Array(items) => items.iter().any(carries_address),
        Value::Object(map) => map
            .iter()
            .any(|(name, item)| name.contains("://") || carries_address(item)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// A string (or key) that is, as a whole, a Gemini resource name (`<collection>/<id>`), an id the
/// adapter gives agents (`litellm-…`) or a gateway id. Free text that merely mentions a path is not
/// one: the check matches whole values without whitespace.
fn is_resource_name(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() || text.contains(char::is_whitespace) {
        return false;
    }
    let collection = text.split_once('/').map(|(head, _)| head);
    collection.is_some_and(|head| GEMINI_COLLECTIONS.contains(&head))
        || text.starts_with("litellm-")
        || ManagedId::parse(text).is_ok()
}

fn carries_resource_name(value: &Value) -> bool {
    match value {
        Value::String(text) => is_resource_name(text),
        Value::Array(items) => items.iter().any(carries_resource_name),
        Value::Object(map) => map
            .iter()
            .any(|(name, item)| is_resource_name(name) || carries_resource_name(item)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// The ids of a request body, each once, in order of appearance.
pub fn references<T: Referencing + Clone>(body: &T) -> Result<Vec<String>, WalkError> {
    let mut found: Vec<String> = Vec::new();
    let mut copy = body.clone();
    copy.visit(&mut |id| {
        if !found.contains(id) {
            found.push(id.clone());
        }
        Ok(())
    })?;
    Ok(found)
}

pub(crate) fn rewritten<T: Referencing + Clone>(
    body: &T,
    refs: &ResourceRefSet,
    deployment: DeploymentId,
) -> Result<T, UpstreamError> {
    let rewriter = refs.rewriter_for(deployment);
    let mut copy = body.clone();
    copy.visit(&mut |id| {
        let provider = rewriter.to_provider(id).map_err(|_| WalkError::Rewrite)?;
        *id = provider.expose().to_owned();
        Ok(())
    })
    .map_err(refusal)?;
    Ok(copy)
}

pub(crate) fn pair(
    parent: &ProviderResourceRef,
    child: &ProviderResourceRef,
) -> ProviderResourceRef {
    ProviderResourceRef::new(format!(
        "{}{PAIR_SEPARATOR}{}",
        parent.expose(),
        child.expose()
    ))
}

fn unpair(
    reference: &ProviderResourceRef,
) -> Result<(ProviderResourceRef, ProviderResourceRef), UpstreamError> {
    reference
        .expose()
        .split_once(PAIR_SEPARATOR)
        .map(|(parent, child)| {
            (
                ProviderResourceRef::new(parent),
                ProviderResourceRef::new(child),
            )
        })
        .ok_or_else(|| refusal(WalkError::Rewrite))
}

fn child_part(reference: &ProviderResourceRef) -> ProviderResourceRef {
    unpair(reference).map_or_else(|_| reference.clone(), |(_, child)| child)
}

/// A request body with the resources it references, resolved for its caller, and the parent
/// the new resource belongs to.
pub struct Scoped<T> {
    pub body: T,
    pub refs: ResourceRefSet,
    pub parent: Option<ManagedId>,
    pub captured: Option<String>,
}

/// A multipart request whose file parts are taken by the single upload it makes.
pub struct Uploaded<T> {
    pub fields: T,
    files: Mutex<Vec<UploadPart>>,
}

impl<T> Uploaded<T> {
    pub fn new(fields: T, files: Vec<UploadPart>) -> Uploaded<T> {
        Uploaded {
            fields,
            files: Mutex::new(files),
        }
    }

    fn take_files(&self) -> Vec<UploadPart> {
        std::mem::take(&mut *self.files.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// The provider side of the endpoints: which adapter serves a deployment, with whose
/// credentials. The credentials resolve per deployment and never fall back to the host's.
pub struct UpstreamAccess {
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
    timeouts: Timeouts,
    budget: Duration,
}

struct Upstream<P: ?Sized> {
    port: Arc<P>,
    base: Url,
    credentials: ResolvedCredentials,
    span: tracing::Span,
    timeouts: Timeouts,
    deadline: Instant,
}

impl<P: ?Sized> Upstream<P> {
    fn view<'a>(&'a self, row: &'a DeploymentRow, captured: Option<&'a str>) -> DeploymentView<'a> {
        DeploymentView {
            row,
            captured_model: captured,
            base_url: &self.base,
            provider_params: &row.params.provider,
            flags: None,
        }
    }

    fn call<'a, R>(
        &'a self,
        view: &'a DeploymentView<'a>,
        request: R,
    ) -> litellm_ports::provider::Call<'a, R> {
        litellm_ports::provider::Call {
            request,
            deployment: view,
            credentials: &self.credentials,
            timeouts: self.timeouts,
            request_budget: self.deadline,
            cancel: CancellationToken::new(),
            span: &self.span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        }
    }
}

fn unavailable() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn service_url(row: &DeploymentRow) -> Option<Url> {
    match &row.endpoint {
        Endpoint::Url { base_url } => Some(base_url.clone()),
        Endpoint::K8sService(service) => service.service_url().ok(),
    }
}

impl UpstreamAccess {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
        cfg: &MiscConfig,
    ) -> UpstreamAccess {
        UpstreamAccess {
            providers,
            credentials,
            timeouts: cfg.timeouts,
            budget: cfg.budget,
        }
    }

    fn serves(&self, row: &DeploymentRow, has: fn(&FamilyPorts) -> bool) -> bool {
        self.providers
            .get(&ProviderId(row.provider.clone()))
            .is_some_and(|ports| has(&ports.families))
    }

    async fn open<P: ?Sized>(
        &self,
        target: &BindingTarget<'_>,
        pick: for<'p> fn(&'p FamilyPorts) -> Option<&'p Arc<P>>,
        operation: &'static str,
    ) -> Result<Upstream<P>, UpstreamError> {
        let row = target.deployment;
        let port = self
            .providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| pick(&ports.families))
            .cloned()
            .ok_or_else(|| {
                tracing::error!(event = "resource_family_unserved", provider = %row.provider, operation);
                refusal(WalkError::Rewrite)
            })?;
        let base = service_url(row).ok_or_else(|| {
            tracing::error!(event = "resource_deployment_without_url", deployment = %row.id);
            unavailable()
        })?;
        let credentials = self.credentials.resolve(row, None).await.map_err(|error| {
            tracing::error!(event = "resource_credentials_unavailable", deployment = %row.id, %error);
            unavailable()
        })?;
        Ok(Upstream {
            port,
            base,
            credentials,
            span: tracing::info_span!("provider.resource", operation, provider = %row.provider),
            timeouts: self.timeouts,
            deadline: Instant::now() + self.budget,
        })
    }
}

fn single_target(
    access: &UpstreamAccess,
    targets: Vec<DeploymentRow>,
    refs: &ResourceRefSet,
    has: fn(&FamilyPorts) -> bool,
) -> Vec<DeploymentRow> {
    targets
        .into_iter()
        .find(|row| refs.allows(row.id) && access.serves(row, has))
        .into_iter()
        .collect()
}

pub struct AssistantsEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct ThreadsEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct MessagesEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct ContainersEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct ContainerFilesEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct EvalsEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct EvalRunsEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct SkillsEndpoint {
    access: Arc<UpstreamAccess>,
}

pub struct GeminiAgentsEndpoint {
    access: Arc<UpstreamAccess>,
}

/// The version listing of an agent, read as a view of the agent's own row with the page the
/// caller asked for; it is never a deleter of its own.
struct GeminiAgentVersionsEndpoint {
    access: Arc<UpstreamAccess>,
    page: gemini_agents::VersionsPage,
}

impl ResourceEndpoint for AssistantsEndpoint {
    type Create = Scoped<assistants::CreateAssistantRequest>;
    type Update = Scoped<assistants::UpdateAssistantRequest>;
    type View = assistants::Assistant;
    const KIND: &'static str = ASSISTANT;
    const PREFIX: &'static str = "asst";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.assistants.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let mut body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            body.model = upstream_model_of(target.deployment, req.captured.as_deref()).into_owned();
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "assistants.create")
                .await?;
            let view = up.view(target.deployment, req.captured.as_deref());
            up.port.create_assistant_on(up.call(&view, body)).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "assistants.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .get_assistant_on(&view, &up.credentials, provider)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "assistants.update")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .update_assistant_on(&view, &up.credentials, provider, &body)
                .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "assistants.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .delete_assistant_on(&view, &up.credentials, provider)
                .await
        })
    }
}

impl ResourceEndpoint for ThreadsEndpoint {
    type Create = Scoped<assistants::CreateThreadRequest>;
    type Update = Scoped<assistants::UpdateThreadRequest>;
    type View = assistants::Thread;
    const KIND: &'static str = THREAD;
    const PREFIX: &'static str = "thread";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.assistants.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "threads.create")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.create_thread_on(up.call(&view, body)).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "threads.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .get_thread_on(&view, &up.credentials, provider)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "threads.update")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .update_thread_on(&view, &up.credentials, provider, &body)
                .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "threads.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .delete_thread_on(&view, &up.credentials, provider)
                .await
        })
    }
}

fn parent_ref(
    req_parent: Option<&ManagedId>,
    refs: &ResourceRefSet,
    deployment: DeploymentId,
) -> Result<ProviderResourceRef, UpstreamError> {
    let rewriter = refs.rewriter_for(deployment);
    req_parent
        .and_then(|parent| rewriter.to_provider(parent.as_str()).ok().cloned())
        .ok_or_else(|| refusal(WalkError::Rewrite))
}

impl ResourceEndpoint for MessagesEndpoint {
    type Create = Scoped<assistants::CreateMessageRequest>;
    type Update = Scoped<assistants::UpdateMessageRequest>;
    type View = assistants::Message;
    const KIND: &'static str = THREAD_MESSAGE;
    const PREFIX: &'static str = "msg";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.assistants.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let thread = parent_ref(req.parent.as_ref(), &req.refs, target.deployment.id)?;
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "messages.create")
                .await?;
            let view = up.view(target.deployment, None);
            let created = up
                .port
                .create_message_on(&thread, up.call(&view, body))
                .await?;
            Ok(Created {
                reference: pair(&thread, &created.reference),
                view: created.view,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let (thread, message) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "messages.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .get_message_on(&view, &up.credentials, &thread, &message)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let (thread, message) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "messages.update")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .update_message_on(&view, &up.credentials, &thread, &message, &req.body)
                .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let (thread, message) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.assistants.as_ref(), "messages.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .delete_message_on(&view, &up.credentials, &thread, &message)
                .await
        })
    }
}

impl ResourceEndpoint for ContainersEndpoint {
    type Create = Scoped<containers::CreateRequest>;
    type Update = Infallible;
    type View = containers::Container;
    const KIND: &'static str = CONTAINER;
    const PREFIX: &'static str = "ctr";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.containers.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "containers.create")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.create_on(up.call(&view, body)).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "containers.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.get_on(&view, &up.credentials, provider).await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "containers.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.delete_on(&view, &up.credentials, provider).await
        })
    }
}

impl ResourceEndpoint for ContainerFilesEndpoint {
    type Create = Scoped<Uploaded<containers::CreateFileRequest>>;
    type Update = Infallible;
    type View = containers::ContainerFile;
    const KIND: &'static str = CONTAINER_FILE;
    const PREFIX: &'static str = "cfile";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.containers.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let container = parent_ref(req.parent.as_ref(), &req.refs, target.deployment.id)?;
            let fields = rewritten(&req.body.fields, &req.refs, target.deployment.id)?;
            let upload = litellm_ports::provider::Upload {
                fields,
                files: req.body.take_files(),
            };
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "container_files.create")
                .await?;
            let view = up.view(target.deployment, None);
            let created = up
                .port
                .create_file_on(&container, up.call(&view, upload))
                .await?;
            Ok(Created {
                reference: pair(&container, &created.reference),
                view: created.view,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let (container, file) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "container_files.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .get_file_on(&view, &up.credentials, &container, &file)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let (container, file) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.containers.as_ref(), "container_files.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .delete_file_on(&view, &up.credentials, &container, &file)
                .await
        })
    }
}

impl ResourceEndpoint for EvalsEndpoint {
    type Create = Scoped<evals::CreateRequest>;
    type Update = Scoped<evals::UpdateRequest>;
    type View = evals::Eval;
    const KIND: &'static str = EVAL;
    const PREFIX: &'static str = "eval";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.evals.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let body = rewritten(&req.body, &req.refs, target.deployment.id)?;
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "evals.create")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.create_on(up.call(&view, body)).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "evals.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.get_on(&view, &up.credentials, provider).await
        })
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "evals.update")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .update_on(&view, &up.credentials, provider, &req.body)
                .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "evals.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.delete_on(&view, &up.credentials, provider).await
        })
    }
}

impl EvalsEndpoint {
    /// Asks the provider to stop the eval's running work; it answers with the eval.
    fn cancel_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<evals::Eval, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "evals.cancel")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.cancel_on(&view, &up.credentials, provider).await
        })
    }
}

impl ResourceEndpoint for EvalRunsEndpoint {
    type Create = Infallible;
    type Update = Infallible;
    type View = evals::EvalRun;
    const KIND: &'static str = EVAL_RUN;
    const PREFIX: &'static str = "evalrun";

    fn create_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        match *req {}
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let (eval, run) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "eval_runs.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .get_run_on(&view, &up.credentials, &eval, &run)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let (eval, run) = unpair(provider)?;
            let up = self
                .access
                .open(target, |f| f.evals.as_ref(), "eval_runs.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .delete_run_on(&view, &up.credentials, &eval, &run)
                .await
        })
    }
}

impl ResourceEndpoint for SkillsEndpoint {
    type Create = Scoped<Uploaded<skills::CreateRequest>>;
    type Update = Infallible;
    type View = skills::Skill;
    const KIND: &'static str = SKILL;
    const PREFIX: &'static str = "skill";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| f.skills.is_some())
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let upload = litellm_ports::provider::Upload {
                fields: req.body.fields.clone(),
                files: req.body.take_files(),
            };
            let up = self
                .access
                .open(target, |f| f.skills.as_ref(), "skills.create")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.create_on(up.call(&view, upload)).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.skills.as_ref(), "skills.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.get_on(&view, &up.credentials, provider).await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.skills.as_ref(), "skills.delete")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.delete_on(&view, &up.credentials, provider).await
        })
    }
}

impl ResourceEndpoint for GeminiAgentsEndpoint {
    type Create = Scoped<gemini_agents::CreateRequest>;
    type Update = Infallible;
    type View = gemini_agents::Agent;
    const KIND: &'static str = GEMINI_AGENT;
    const PREFIX: &'static str = "agent";

    fn select_targets(
        &self,
        targets: Vec<DeploymentRow>,
        req: &Self::Create,
    ) -> Vec<DeploymentRow> {
        single_target(&self.access, targets, &req.refs, |f| {
            f.gemini_agents.is_some()
        })
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.gemini_agents.as_ref(), "gemini_agents.create")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.create_on(up.call(&view, req.body.clone())).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(target, |f| f.gemini_agents.as_ref(), "gemini_agents.get")
                .await?;
            let view = up.view(target.deployment, None);
            up.port.get_on(&view, &up.credentials, provider).await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        delete_gemini_agent_on(&self.access, target, provider)
    }
}

fn delete_gemini_agent_on<'a>(
    access: &'a UpstreamAccess,
    target: &'a BindingTarget<'a>,
    provider: &'a ProviderResourceRef,
) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
    Box::pin(async move {
        let up = access
            .open(target, |f| f.gemini_agents.as_ref(), "gemini_agents.delete")
            .await?;
        let view = up.view(target.deployment, None);
        up.port.delete_on(&view, &up.credentials, provider).await
    })
}

impl ResourceEndpoint for GeminiAgentVersionsEndpoint {
    type Create = Infallible;
    type Update = Infallible;
    type View = gemini_agents::AgentVersions;
    const KIND: &'static str = GEMINI_AGENT;
    const PREFIX: &'static str = "agent";

    fn create_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<Created<Self::View>, UpstreamError>> {
        match *req {}
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        Box::pin(async move {
            let up = self
                .access
                .open(
                    target,
                    |f| f.gemini_agents.as_ref(),
                    "gemini_agents.versions",
                )
                .await?;
            let view = up.view(target.deployment, None);
            up.port
                .versions_on(&view, &up.credentials, provider, &self.page)
                .await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        req: &'a Self::Update,
    ) -> BoxFuture<'a, Result<Self::View, UpstreamError>> {
        match *req {}
    }

    /// The row is the agent's, so deleting it deletes the agent.
    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        delete_gemini_agent_on(&self.access, target, provider)
    }
}

/// The deleters of the kinds of this module, for the compensation and the cascade.
pub fn deleters(deleters: Deleters, access: &Arc<UpstreamAccess>) -> Deleters {
    let access = || Arc::clone(access);
    deleters
        .with(Arc::new(AssistantsEndpoint { access: access() }))
        .with(Arc::new(ThreadsEndpoint { access: access() }))
        .with(Arc::new(MessagesEndpoint { access: access() }))
        .with(Arc::new(ContainersEndpoint { access: access() }))
        .with(Arc::new(ContainerFilesEndpoint { access: access() }))
        .with(Arc::new(EvalsEndpoint { access: access() }))
        .with(Arc::new(EvalRunsEndpoint { access: access() }))
        .with(Arc::new(SkillsEndpoint { access: access() }))
        .with(Arc::new(GeminiAgentsEndpoint { access: access() }))
}

/// The model that places a resource without a model of its own: the header, then the query,
/// then the body.
pub fn placement_model<'a>(
    header: Option<&'a str>,
    query: Option<&'a str>,
    body: Option<&'a str>,
) -> Option<&'a str> {
    header.or(query).or(body)
}

/// The paging of a listing: `limit` and the gateway id to start after.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListQuery {
    pub after: Option<String>,
    pub limit: Option<u32>,
}

impl ListQuery {
    pub fn parse(query: Option<&str>) -> Result<ListQuery, AppError> {
        let mut parsed = ListQuery {
            after: None,
            limit: None,
        };
        let pairs = query
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty())
            .map(|pair| pair.split_once('=').unwrap_or((pair, "")));
        for (name, value) in pairs {
            match name {
                "after" => parsed.after = Some(value.to_owned()),
                "limit" => {
                    parsed.limit = Some(value.parse().map_err(|_| AppError::InvalidRequest {
                        reason: "limit must be a positive integer".to_owned(),
                    })?);
                }
                _ => {}
            }
        }
        Ok(parsed)
    }
}

/// The use cases of the misc kinds over the services of the call pipeline.
pub struct MiscResources<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    cfg: MiscConfig,
    assistants: AssistantsEndpoint,
    threads: ThreadsEndpoint,
    messages: MessagesEndpoint,
    containers: ContainersEndpoint,
    container_files: ContainerFilesEndpoint,
    evals: EvalsEndpoint,
    eval_runs: EvalRunsEndpoint,
    skills: SkillsEndpoint,
    gemini_agents: GeminiAgentsEndpoint,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn deleted(object: &str, id: &str) -> Value {
    json!({"id": id, "object": object, "deleted": true})
}

fn plain(row: &ResourceRow, reference: &ProviderResourceRef) -> ProviderResourceRef {
    if row.parent.is_some() {
        child_part(reference)
    } else {
        reference.clone()
    }
}

fn active_binding(resolved: &ResolvedRef) -> Result<(DeploymentId, ProviderResourceRef), AppError> {
    resolved
        .bindings
        .iter()
        .find_map(|binding| {
            binding
                .provider
                .clone()
                .map(|provider| (binding.deployment, provider))
        })
        .ok_or(AppError::ResourceNotReady)
}

impl<A: ApiAuthentication + 'static> MiscResources<A> {
    /// The use cases over the providers and credentials of `svc`, with the default settings.
    pub fn over(svc: Arc<PipelineServices<A>>) -> MiscResources<A> {
        let cfg = MiscConfig::default();
        let access = Arc::new(UpstreamAccess::new(
            Arc::clone(&svc.providers),
            Arc::clone(&svc.credentials),
            &cfg,
        ));
        MiscResources::new(svc, &access, cfg)
    }

    pub fn new(
        svc: Arc<PipelineServices<A>>,
        access: &Arc<UpstreamAccess>,
        cfg: MiscConfig,
    ) -> MiscResources<A> {
        let access = || Arc::clone(access);
        MiscResources {
            svc,
            cfg,
            assistants: AssistantsEndpoint { access: access() },
            threads: ThreadsEndpoint { access: access() },
            messages: MessagesEndpoint { access: access() },
            containers: ContainersEndpoint { access: access() },
            container_files: ContainerFilesEndpoint { access: access() },
            evals: EvalsEndpoint { access: access() },
            eval_runs: EvalRunsEndpoint { access: access() },
            skills: SkillsEndpoint { access: access() },
            gemini_agents: GeminiAgentsEndpoint { access: access() },
        }
    }

    /// The deployment a run of `assistant` on `thread` is sent to: the one both live on. The
    /// run is refused when either is not the caller's or they live on different deployments.
    pub async fn place_run(
        &self,
        p: &Principal,
        assistant: &str,
        thread: &str,
    ) -> Result<(ResourceRefSet, DeploymentId), AppError> {
        self.addressed(p, assistant, ASSISTANT, None).await?;
        self.addressed(p, thread, THREAD, None).await?;
        let refs = self
            .svc
            .resources
            .resolve_refs(&[assistant.to_owned(), thread.to_owned()], p)
            .await?;
        let own = refs
            .refs()
            .iter()
            .find(|resolved| resolved.kind == ASSISTANT)
            .ok_or(AppError::NotFound)?;
        let shared = own
            .bindings
            .iter()
            .filter(|binding| binding.provider.is_some())
            .map(|binding| binding.deployment)
            .find(|deployment| refs.allows(*deployment))
            .ok_or_else(|| {
                invalid("the thread and the assistant are not on the same deployment")
            })?;
        Ok((refs, shared))
    }

    pub async fn create_assistant(
        &self,
        p: &Principal,
        body: assistants::CreateAssistantRequest,
    ) -> Result<Read<Value>, AppError> {
        let (group, captured) = self.group_of(p, &body.model)?;
        let metadata = metadata_of(body.metadata.as_ref());
        let refs = self.resolved(p, &body).await?;
        let scoped = Scoped {
            body,
            refs,
            parent: None,
            captured,
        };
        self.provision(
            &self.assistants,
            p,
            group,
            spec(group, metadata),
            scoped,
            |s| &s.refs,
        )
        .await
    }

    pub async fn get_assistant(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.get(&self.assistants, p, id, None).await
    }

    pub async fn list_assistants(
        &self,
        p: &Principal,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        self.list(&self.assistants, p, None, query).await
    }

    pub async fn update_assistant(
        &self,
        p: &Principal,
        id: &str,
        body: assistants::UpdateAssistantRequest,
    ) -> Result<Read<Value>, AppError> {
        let patch = MetadataPatch {
            metadata: body.metadata.clone(),
            expires_at: None,
        };
        self.update(&self.assistants, p, id, patch, body).await
    }

    pub async fn delete_assistant(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.remove(&self.assistants, p, id, None, "assistant.deleted")
            .await
    }

    pub async fn create_thread(
        &self,
        p: &Principal,
        model: &str,
        body: assistants::CreateThreadRequest,
    ) -> Result<Read<Value>, AppError> {
        let (group, captured) = self.group_of(p, model)?;
        let metadata = metadata_of(body.metadata.as_ref());
        let refs = self.resolved(p, &body).await?;
        let scoped = Scoped {
            body,
            refs,
            parent: None,
            captured,
        };
        self.provision(
            &self.threads,
            p,
            group,
            spec(group, metadata),
            scoped,
            |s| &s.refs,
        )
        .await
    }

    pub async fn get_thread(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.get(&self.threads, p, id, None).await
    }

    pub async fn update_thread(
        &self,
        p: &Principal,
        id: &str,
        body: assistants::UpdateThreadRequest,
    ) -> Result<Read<Value>, AppError> {
        let patch = MetadataPatch {
            metadata: body.metadata.clone(),
            expires_at: None,
        };
        self.update(&self.threads, p, id, patch, body).await
    }

    pub async fn delete_thread(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.remove(&self.threads, p, id, None, "thread.deleted")
            .await
    }

    pub async fn create_message(
        &self,
        p: &Principal,
        thread: &str,
        body: assistants::CreateMessageRequest,
    ) -> Result<Read<Value>, AppError> {
        let parent = self.addressed(p, thread, THREAD, None).await?;
        let metadata = metadata_of(body.metadata.as_ref());
        let mut raw = references(&body)?;
        raw.insert(0, thread.to_owned());
        let refs = self.svc.resources.resolve_refs(&raw, p).await?;
        let group = placement_group(&parent)?;
        let scoped = Scoped {
            body,
            refs,
            parent: Some(parent.id.clone()),
            captured: None,
        };
        let mut create = spec(group, metadata);
        create.parent = Some(parent.id.to_string());
        self.provision(&self.messages, p, group, create, scoped, |s| &s.refs)
            .await
    }

    pub async fn list_messages(
        &self,
        p: &Principal,
        thread: &str,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        let parent = self.addressed(p, thread, THREAD, None).await?;
        self.list(&self.messages, p, Some(&parent), query).await
    }

    pub async fn get_message(
        &self,
        p: &Principal,
        thread: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        self.get(&self.messages, p, id, Some((thread, THREAD)))
            .await
    }

    pub async fn update_message(
        &self,
        p: &Principal,
        thread: &str,
        id: &str,
        body: assistants::UpdateMessageRequest,
    ) -> Result<Read<Value>, AppError> {
        self.addressed(p, thread, THREAD, None).await?;
        self.addressed(p, id, THREAD_MESSAGE, Some(thread)).await?;
        let patch = MetadataPatch {
            metadata: body.metadata.clone(),
            expires_at: None,
        };
        self.update(&self.messages, p, id, patch, body).await
    }

    pub async fn delete_message(
        &self,
        p: &Principal,
        thread: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        self.remove(
            &self.messages,
            p,
            id,
            Some((thread, THREAD)),
            "thread.message.deleted",
        )
        .await
    }

    pub async fn create_container(
        &self,
        p: &Principal,
        model: &str,
        body: containers::CreateRequest,
    ) -> Result<Read<Value>, AppError> {
        self.check_container(&body)?;
        let (group, captured) = self.group_of(p, model)?;
        let refs = self.resolved(p, &body).await?;
        let scoped = Scoped {
            body,
            refs,
            parent: None,
            captured,
        };
        let mut create = spec(group, json!({}));
        create.activation = Activation::OnSettle;
        create.expires_at = self.expiry(self.cfg.containers.max_lifetime)?;
        self.create_priced_container(p, group, create, scoped).await
    }

    pub async fn get_container(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.get(&self.containers, p, id, None).await
    }

    pub async fn list_containers(
        &self,
        p: &Principal,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        self.list(&self.containers, p, None, query).await
    }

    pub async fn delete_container(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.remove(&self.containers, p, id, None, "container.deleted")
            .await
    }

    pub async fn create_container_file(
        &self,
        p: &Principal,
        container: &str,
        fields: containers::CreateFileRequest,
        files: Vec<UploadPart>,
    ) -> Result<Read<Value>, AppError> {
        if fields.file_id.is_some() == !files.is_empty() {
            return Err(invalid("send either a file or a file_id"));
        }
        let parent = self.addressed(p, container, CONTAINER, None).await?;
        let mut raw = references(&fields)?;
        raw.insert(0, container.to_owned());
        let refs = self.svc.resources.resolve_refs(&raw, p).await?;
        let group = placement_group(&parent)?;
        let mut create = spec(group, json!({}));
        create.parent = Some(parent.id.to_string());
        create.expires_at = parent.expires_at;
        let scoped = Scoped {
            body: Uploaded::new(fields, files),
            refs,
            parent: Some(parent.id.clone()),
            captured: None,
        };
        self.provision(&self.container_files, p, group, create, scoped, |s| &s.refs)
            .await
    }

    pub async fn list_container_files(
        &self,
        p: &Principal,
        container: &str,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        let parent = self.addressed(p, container, CONTAINER, None).await?;
        self.list(&self.container_files, p, Some(&parent), query)
            .await
    }

    pub async fn get_container_file(
        &self,
        p: &Principal,
        container: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        self.get(&self.container_files, p, id, Some((container, CONTAINER)))
            .await
    }

    pub async fn delete_container_file(
        &self,
        p: &Principal,
        container: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        self.remove(
            &self.container_files,
            p,
            id,
            Some((container, CONTAINER)),
            "container.file.deleted",
        )
        .await
    }

    pub async fn create_eval(
        &self,
        p: &Principal,
        model: &str,
        body: evals::CreateRequest,
    ) -> Result<Read<Value>, AppError> {
        let (group, captured) = self.group_of(p, model)?;
        let metadata = metadata_of(body.metadata.as_ref());
        let refs = self.resolved(p, &body).await?;
        let scoped = Scoped {
            body,
            refs,
            parent: None,
            captured,
        };
        self.provision(&self.evals, p, group, spec(group, metadata), scoped, |s| {
            &s.refs
        })
        .await
    }

    pub async fn get_eval(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.get(&self.evals, p, id, None).await
    }

    pub async fn list_evals(
        &self,
        p: &Principal,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        self.list(&self.evals, p, None, query).await
    }

    pub async fn update_eval(
        &self,
        p: &Principal,
        id: &str,
        body: evals::UpdateRequest,
    ) -> Result<Read<Value>, AppError> {
        let patch = MetadataPatch {
            metadata: body.metadata.clone(),
            expires_at: None,
        };
        self.update(&self.evals, p, id, patch, body).await
    }

    /// `POST /v1/evals/{id}/cancel`: the caller's eval, cancelled on the deployment that holds
    /// it, answered as the provider's eval with the gateway's ids (Python `cancel_eval`).
    pub async fn cancel_eval(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        let row = self.addressed(p, id, EvalsEndpoint::KIND, None).await?;
        let group = placement_group(&row)?;
        let (body, ratelimit) = counted_in_rate(
            &*self.svc,
            p,
            AdmissionShape::OWNED_READ,
            group,
            self.view_with(&self.evals, p, &row, EvalsEndpoint::cancel_on),
        )
        .await?;
        Ok(Read { body, ratelimit })
    }

    pub async fn delete_eval(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.remove(&self.evals, p, id, None, "eval.deleted").await
    }

    pub async fn list_eval_runs(
        &self,
        p: &Principal,
        eval: &str,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        let parent = self.addressed(p, eval, EVAL, None).await?;
        self.list(&self.eval_runs, p, Some(&parent), query).await
    }

    pub async fn get_eval_run(
        &self,
        p: &Principal,
        eval: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        let read = self.get(&self.eval_runs, p, id, Some((eval, EVAL))).await?;
        note_unrecognised_status(&read.body);
        Ok(read)
    }

    pub async fn delete_eval_run(
        &self,
        p: &Principal,
        eval: &str,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        self.remove(
            &self.eval_runs,
            p,
            id,
            Some((eval, EVAL)),
            "eval.run.deleted",
        )
        .await
    }

    pub async fn create_skill(
        &self,
        p: &Principal,
        model: &str,
        fields: skills::CreateRequest,
        files: Vec<UploadPart>,
    ) -> Result<Read<Value>, AppError> {
        if files.is_empty() {
            return Err(invalid("a skill needs files"));
        }
        let (group, captured) = self.group_of(p, model)?;
        references(&fields)?;
        let scoped = Scoped {
            body: Uploaded::new(fields, files),
            refs: ResourceRefSet::default(),
            parent: None,
            captured,
        };
        self.provision(
            &self.skills,
            p,
            group,
            spec(group, json!({})),
            scoped,
            |s| &s.refs,
        )
        .await
    }

    pub async fn get_skill(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.get(&self.skills, p, id, None).await
    }

    pub async fn list_skills(
        &self,
        p: &Principal,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError> {
        self.list(&self.skills, p, None, query).await
    }

    pub async fn delete_skill(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        self.remove(&self.skills, p, id, None, "skill.deleted")
            .await
    }

    /// `POST /v1beta/agents`: a Gemini agent on the deployment of the model group `model` names.
    /// The reply carries the gateway id as both `id` and `name`, as Gemini does with its own.
    pub async fn create_gemini_agent(
        &self,
        p: &Principal,
        model: &str,
        body: gemini_agents::CreateRequest,
    ) -> Result<Read<Value>, AppError> {
        let (group, captured) = self.group_of(p, model)?;
        let mut body = body;
        // Checked in place: the check also normalizes the body that is sent (the network of
        // `base_environment`). The allowlisted fields name no resource, so nothing is visited.
        body.visit(&mut |_| Ok(()))?;
        let scoped = Scoped {
            body,
            refs: ResourceRefSet::default(),
            parent: None,
            captured,
        };
        let mut made = self
            .provision(
                &self.gemini_agents,
                p,
                group,
                spec(group, json!({})),
                scoped,
                |s| &s.refs,
            )
            .await?;
        named_agent(&mut made.body);
        Ok(made)
    }

    pub async fn get_gemini_agent(&self, p: &Principal, id: &str) -> Result<Read<Value>, AppError> {
        let mut read = self.get(&self.gemini_agents, p, id, None).await?;
        named_agent(&mut read.body);
        Ok(read)
    }

    /// `GET /v1beta/agents`: the caller's own agents only, in the Python reference's shape
    /// (`agents`, `next_page_token`); the page token is the gateway id to continue after.
    pub async fn list_gemini_agents(
        &self,
        p: &Principal,
        page_size: Option<u32>,
        page_token: Option<String>,
    ) -> Result<Read<Value>, AppError> {
        let query = ListQuery {
            after: page_token,
            limit: page_size,
        };
        let listed = self.list(&self.gemini_agents, p, None, &query).await?;
        let mut agents = match listed.body.get("data") {
            Some(Value::Array(items)) => items.clone(),
            _ => return Err(AppError::Internal("a listing has no data")),
        };
        agents.iter_mut().for_each(named_agent);
        let next = match listed.body.get("has_more") {
            Some(Value::Bool(true)) => listed.body.get("last_id").cloned().unwrap_or(Value::Null),
            _ => Value::Null,
        };
        Ok(Read {
            body: json!({"agents": agents, "next_page_token": next}),
            ratelimit: listed.ratelimit,
        })
    }

    /// `DELETE /v1beta/agents/{name}`: `{"name", "deleted"}`, as the Python reference answers.
    pub async fn delete_gemini_agent(
        &self,
        p: &Principal,
        id: &str,
    ) -> Result<Read<Value>, AppError> {
        let removed = self
            .remove(&self.gemini_agents, p, id, None, "agent.deleted")
            .await?;
        Ok(Read {
            body: json!({"name": id, "deleted": true}),
            ratelimit: removed.ratelimit,
        })
    }

    /// `GET /v1beta/agents/{name}/versions`: each version's `agent` and `name` carry the gateway
    /// id, never the upstream one.
    pub async fn gemini_agent_versions(
        &self,
        p: &Principal,
        id: &str,
        page: gemini_agents::VersionsPage,
    ) -> Result<Read<Value>, AppError> {
        let endpoint = GeminiAgentVersionsEndpoint {
            access: Arc::clone(&self.gemini_agents.access),
            page,
        };
        let mut read = self.get(&endpoint, p, id, None).await?;
        let Some(map) = read.body.as_object_mut() else {
            return Err(AppError::Internal("a version listing is not an object"));
        };
        let gateway = map
            .remove("id")
            .and_then(|id| id.as_str().map(str::to_owned))
            .ok_or(AppError::Internal("a version listing has no id"))?;
        if let Some(Value::Array(versions)) = map.get_mut("agent_versions") {
            for entry in versions.iter_mut().filter_map(Value::as_object_mut) {
                let version = entry
                    .remove("version")
                    .and_then(|version| version.as_str().map(str::to_owned))
                    .ok_or(AppError::Internal("an agent version has no version"))?;
                entry.insert("agent".to_owned(), Value::String(gateway.clone()));
                entry.insert(
                    "name".to_owned(),
                    Value::String(format!("agents/{gateway}/versions/{version}")),
                );
            }
        }
        Ok(read)
    }

    /// The model group a request that names a model is placed on, and the model a wildcard
    /// group captured.
    fn group_of(
        &self,
        p: &Principal,
        model: &str,
    ) -> Result<(ModelGroupId, Option<String>), AppError> {
        let snapshot = self.svc.snapshot.load();
        match resolve_requested_model(&snapshot, p, model) {
            Resolution::Resolved(resolved) => Ok((resolved.group, resolved.captured)),
            Resolution::Unavailable(group) => Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => Err(AppError::ModelNotFound),
        }
    }

    /// The resources `body` references, each judged for `p`.
    async fn resolved<T: Referencing + Clone>(
        &self,
        p: &Principal,
        body: &T,
    ) -> Result<ResourceRefSet, AppError> {
        let raw = references(body)?;
        self.svc.resources.resolve_refs(&raw, p).await
    }

    /// The resource `raw` names as `kind` when `p` may address it, and when `parent` is given
    /// the resource of that parent. Every refusal is one `NotFound`.
    async fn addressed(
        &self,
        p: &Principal,
        raw: &str,
        kind: &'static str,
        parent: Option<&str>,
    ) -> Result<ResourceRow, AppError> {
        let resources = &self.svc.resources;
        let row = resources.get(raw, p).await?;
        if row.kind != kind {
            return Err(AppError::NotFound);
        }
        let Some(parent) = parent else {
            return Ok(row);
        };
        let parent = resources.get(parent, p).await?;
        match &row.parent {
            Some(of) if *of == parent.id => Ok(row),
            _ => Err(AppError::NotFound),
        }
    }

    async fn provision<E, S>(
        &self,
        endpoint: &E,
        p: &Principal,
        group: ModelGroupId,
        create: CreateSpec,
        scoped: S,
        refs_of: fn(&S) -> &ResourceRefSet,
    ) -> Result<Read<Value>, AppError>
    where
        E: ResourceEndpoint<Create = S>,
        E::View: Serialize,
    {
        let work = async {
            let made = self
                .svc
                .resources
                .create(endpoint, p, create, &scoped)
                .await?;
            self.created_view(refs_of(&scoped), &made).await
        };
        let (body, ratelimit) =
            counted_in_rate(&*self.svc, p, AdmissionShape::OWNED_READ, group, work).await?;
        Ok(Read { body, ratelimit })
    }

    async fn created_view<V: Serialize>(
        &self,
        refs: &ResourceRefSet,
        made: &Provisioned<V>,
    ) -> Result<Value, AppError> {
        let bindings = self
            .svc
            .resources
            .repo
            .bindings(&made.record.id)
            .await
            .map_err(super::store_error)?;
        let deployment = bindings
            .iter()
            .find(|binding| binding.state == BindingState::Active)
            .map(|binding| binding.deployment)
            .ok_or(AppError::Internal("a created resource has no binding"))?;
        render(&made.view, &made.record.id, &refs.rewriter_for(deployment))
    }

    async fn get<E>(
        &self,
        endpoint: &E,
        p: &Principal,
        id: &str,
        parent: Option<(&str, &'static str)>,
    ) -> Result<Read<Value>, AppError>
    where
        E: ResourceEndpoint,
        E::View: Serialize,
    {
        let row = match parent {
            Some((parent, kind)) => {
                self.addressed(p, parent, kind, None).await?;
                self.addressed(p, id, E::KIND, Some(parent)).await?
            }
            None => self.addressed(p, id, E::KIND, None).await?,
        };
        let group = placement_group(&row)?;
        let (body, ratelimit) = counted_in_rate(
            &*self.svc,
            p,
            AdmissionShape::OWNED_READ,
            group,
            self.view_of(endpoint, p, &row),
        )
        .await?;
        Ok(Read { body, ratelimit })
    }

    async fn view_of<E>(
        &self,
        endpoint: &E,
        p: &Principal,
        row: &ResourceRow,
    ) -> Result<Value, AppError>
    where
        E: ResourceEndpoint,
        E::View: Serialize,
    {
        self.view_with(endpoint, p, row, E::get_on).await
    }

    /// What `call` answers on the active binding of `row`, rendered with the gateway's ids: the
    /// provider's view of the resource (`get_on`) or the answer of an action on it.
    async fn view_with<E, V>(
        &self,
        endpoint: &E,
        p: &Principal,
        row: &ResourceRow,
        call: BindingCall<E, V>,
    ) -> Result<Value, AppError>
    where
        V: Serialize,
    {
        let mut raw = vec![row.id.to_string()];
        raw.extend(row.parent.iter().map(ToString::to_string));
        let set = self.svc.resources.resolve_refs(&raw, p).await?;
        let own = set
            .refs()
            .iter()
            .find(|resolved| resolved.id == row.id)
            .ok_or(AppError::NotFound)?;
        let (deployment, provider) = active_binding(own)?;
        let snapshot = self.svc.snapshot.load();
        let found = crate::router::deployment_row(&snapshot, row.owner.org, deployment)
            .ok_or(AppError::Internal("a bound deployment is not configured"))?;
        let target = BindingTarget {
            deployment: found,
            org: row.owner.org,
        };
        let view = call(endpoint, &target, &provider).await?;
        let rewriter = IdRewriter::new(set.refs().iter().filter_map(|resolved| {
            let binding = resolved
                .bindings
                .iter()
                .find(|binding| binding.deployment == deployment)?;
            let reference = binding.provider.as_ref()?;
            let own = resolved.id == row.id;
            Some((
                resolved.id.clone(),
                if own {
                    plain(row, reference)
                } else {
                    reference.clone()
                },
            ))
        }));
        render(&view, &row.id, &rewriter)
    }

    async fn list<E>(
        &self,
        endpoint: &E,
        p: &Principal,
        parent: Option<&ResourceRow>,
        query: &ListQuery,
    ) -> Result<Read<Value>, AppError>
    where
        E: ResourceEndpoint,
        E::View: Serialize,
    {
        let limit = bounded_count(
            query.limit,
            self.cfg.default_page,
            self.cfg.max_page,
            "limit",
        )?;
        let after = query.after.as_deref();
        let resources = &self.svc.resources;
        let mut rows = match parent {
            Some(parent) => {
                resources
                    .list_children(p, &parent.id, after, limit.saturating_add(1))
                    .await?
            }
            None => {
                resources
                    .list(p, E::KIND, after, limit.saturating_add(1))
                    .await?
            }
        };
        let limit_len = usize::try_from(limit).unwrap_or(usize::MAX);
        let has_more = rows.len() > limit_len;
        rows.truncate(limit_len);
        let group = rows.first().map(placement_group).transpose()?;
        let first_id = rows.first().map(|row| row.id.to_string());
        let last_id = rows.last().map(|row| row.id.to_string());
        let work = async {
            let mut views: Vec<Result<Value, AppError>> = Vec::with_capacity(rows.len());
            for chunk in rows.chunks(self.cfg.list_concurrency.max(1)) {
                views
                    .extend(join_all(chunk.iter().map(|row| self.view_of(endpoint, p, row))).await);
            }
            let mut data = Vec::with_capacity(views.len());
            for view in views {
                match view {
                    Ok(value) => data.push(value),
                    Err(AppError::NotFound | AppError::ResourceNotReady) => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(json!({
                "object": "list",
                "data": data,
                "first_id": first_id,
                "last_id": last_id,
                "has_more": has_more,
            }))
        };
        match group {
            Some(group) => {
                let (body, ratelimit) =
                    counted_in_rate(&*self.svc, p, AdmissionShape::OWNED_READ, group, work).await?;
                Ok(Read { body, ratelimit })
            }
            None => Ok(Read {
                body: work.await?,
                ratelimit: litellm_domain::admission::headers::RateLimitHeaders::default(),
            }),
        }
    }

    async fn update<E, B>(
        &self,
        endpoint: &E,
        p: &Principal,
        id: &str,
        patch: MetadataPatch,
        body: B,
    ) -> Result<Read<Value>, AppError>
    where
        E: ResourceEndpoint<Update = Scoped<B>>,
        E::View: Serialize,
        B: Referencing + Clone,
    {
        let row = self.addressed(p, id, E::KIND, None).await?;
        let group = placement_group(&row)?;
        let work = async {
            let refs = self.resolved(p, &body).await?;
            let own = self.svc.resources.resolve_refs(&[id.to_owned()], p).await?;
            let bound = own.refs().first().ok_or(AppError::NotFound)?;
            if bound
                .bindings
                .iter()
                .any(|binding| binding.provider.is_some() && !refs.allows(binding.deployment))
            {
                return Err(invalid(
                    "a referenced resource is not on the deployment of this resource",
                ));
            }
            let scoped = Scoped {
                body,
                refs,
                parent: None,
                captured: None,
            };
            self.svc
                .resources
                .update(endpoint, id, p, patch, Some(&scoped))
                .await?;
            let current = self.svc.resources.get(id, p).await?;
            self.view_of(endpoint, p, &current).await
        };
        let (body, ratelimit) =
            counted_in_rate(&*self.svc, p, AdmissionShape::OWNED_READ, group, work).await?;
        Ok(Read { body, ratelimit })
    }

    async fn remove<E: ResourceEndpoint>(
        &self,
        _: &E,
        p: &Principal,
        id: &str,
        parent: Option<(&str, &'static str)>,
        object: &str,
    ) -> Result<Read<Value>, AppError> {
        let row = match parent {
            Some((parent, kind)) => {
                self.addressed(p, parent, kind, None).await?;
                self.addressed(p, id, E::KIND, Some(parent)).await?
            }
            None => self.addressed(p, id, E::KIND, None).await?,
        };
        let group = placement_group(&row)?;
        let work = async {
            self.svc.resources.delete(id, p).await?;
            self.svc.resources.cascade(&row).await?;
            Ok(deleted(object, id))
        };
        let (body, ratelimit) =
            counted_in_rate(&*self.svc, p, AdmissionShape::OWNED_READ, group, work).await?;
        Ok(Read { body, ratelimit })
    }

    fn check_container(&self, body: &containers::CreateRequest) -> Result<(), AppError> {
        let limits = &self.cfg.containers;
        if body.name.chars().count() > MAX_CONTAINER_NAME {
            return Err(invalid("the container name is too long"));
        }
        if body
            .file_ids
            .as_ref()
            .is_some_and(|ids| ids.len() > limits.max_files)
        {
            return Err(invalid("the container is created with too many files"));
        }
        if let Some(limit) = &body.memory_limit
            && !limits.memory_limits.contains(limit)
        {
            return Err(invalid("memory_limit is not allowed"));
        }
        let Some(expires) = &body.expires_after else {
            return Ok(());
        };
        let mut owned = expires.clone();
        let map = object(&mut owned, &["anchor", "minutes"], "expires_after")?;
        let anchor = map.get("anchor").and_then(Value::as_str);
        let minutes = map.get("minutes").and_then(Value::as_u64);
        match (anchor, minutes) {
            (Some("last_active_at"), Some(minutes))
                if (1..=limits.max_expires_minutes).contains(&minutes) =>
            {
                Ok(())
            }
            _ => Err(invalid("expires_after is not allowed")),
        }
    }

    fn expiry(&self, lifetime: Duration) -> Result<Option<Timestamp>, AppError> {
        let span = jiff::SignedDuration::try_from(lifetime)
            .map_err(|_| AppError::Internal("the container lifetime is out of range"))?;
        self.svc
            .clock
            .now()
            .checked_add(span)
            .map(Some)
            .map_err(|_| AppError::Internal("the container lifetime is out of range"))
    }

    /// Creates a container as a priced call: the session is admitted before the provider is
    /// asked, settles with the creation, and activates the resource in the same transaction.
    async fn create_priced_container(
        &self,
        p: &Principal,
        group: ModelGroupId,
        create: CreateSpec,
        scoped: Scoped<containers::CreateRequest>,
    ) -> Result<Read<Value>, AppError> {
        let svc = &*self.svc;
        let snapshot = svc.snapshot.load();
        let rows = svc.resources.candidates(p, &[group])?;
        let row = self
            .containers
            .select_targets(rows, &scoped)
            .into_iter()
            .next()
            .ok_or(AppError::ModelNotFound)?;
        let catalog = snapshot
            .global
            .active_catalog
            .as_ref()
            .ok_or(AppError::Admission(
                crate::admission::AdmissionFailure::NotReady,
            ))?;
        let version = PriceVersion {
            catalog: catalog.id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        };
        // One instant prices the call: the entry the bound and the settlement share is resolved at it.
        let now = svc.clock.now();
        let entry = snapshot.priced_entry(&row, CONTAINER_SERVICE, now);
        let prices = entry
            .as_ref()
            .map(|e| e.lowered.prices.clone())
            .unwrap_or_default();
        let adjustments = entry
            .as_ref()
            .map(|e| e.lowered.adjustments.clone())
            .unwrap_or_default();
        let session = session_usage();
        let ctx = PricingContext {
            at: now,
            explicit_cache: false,
            price_version: version,
        };
        let (bound, unboundable) = match price_upper_bound(&prices, &adjustments, &session, &ctx) {
            Ok(bound) => (bound, None),
            Err(reason) => (zero_bound(version), Some(reason)),
        };
        let key = OperationKey {
            request_id: RequestId::from_ulid(svc.ids.ulid()),
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let plan = container_plan(group, &row, key, (bound, now), unboundable);
        let mut ticket = svc.admission.admit(p, AdmissionShape::CALL, plan).await?;
        let ratelimit = ticket.headers().clone();
        let admitted = ticket
            .operations()
            .iter()
            .find(|op| op.key == key)
            .cloned()
            .ok_or(AppError::Internal(
                "the container operation was not admitted",
            ))?;
        if let Err(error) = svc.admission.dispatch(&mut ticket, &[key]).await {
            svc.admission.abandon(ticket).await;
            return Err(error.into());
        }
        let outcome = svc
            .resources
            .create(&self.containers, p, create, &scoped)
            .await;
        let pricing = Pricing {
            prices: &prices,
            adjustments: &adjustments,
            ctx: PricingContext {
                at: admitted.event_at,
                explicit_cache: false,
                price_version: version,
            },
        };
        let detail = UsageDetail::Service {
            family: EndpointFamily::Containers,
            target: TargetRef::ModelGroup(group),
            deployment: Some(row.id),
            provider: row.provider.clone(),
            usage: session,
        };
        let declared = self.proven_zero(&row);
        let end = match &outcome {
            Ok(made) => {
                ticket.attach(SettleEffect::ActivateResource {
                    op: admitted.id,
                    resource: made.record.id.clone(),
                });
                CallEnd::CompletedWithUsage
            }
            Err(AppError::Upstream(error)) => failed_end(error, &declared),
            Err(_) => CallEnd::NoEvidence,
        };
        let item = settle_item_for_end(admitted.id, end, detail, &pricing)
            .map_err(|_| AppError::Internal("the container cannot be settled"))?;
        self.settle(ticket, item).await?;
        let made = outcome?;
        let body = self.created_view(&scoped.refs, &made).await?;
        Ok(Read { body, ratelimit })
    }

    fn proven_zero(&self, row: &DeploymentRow) -> std::collections::BTreeSet<u16> {
        let (Some(ports), Some(base)) = (
            self.containers
                .access
                .providers
                .get(&ProviderId(row.provider.clone())),
            service_url(row),
        ) else {
            return std::collections::BTreeSet::new();
        };
        ports.provider().proven_zero_statuses(&DeploymentView {
            row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        })
    }

    async fn settle(
        &self,
        ticket: crate::admission::Ticket,
        item: litellm_ports::billing::SettleItem,
    ) -> Result<(), AppError> {
        let retries = self.svc.cfg.settle_retries;
        let mut ticket = ticket;
        let mut items = vec![item];
        for retry in 0..=retries {
            match self.svc.admission.settle(ticket, items, 0).await {
                Ok(_) => return Ok(()),
                Err(SettleError::Uncertain { .. }) => return Err(AppError::SettlementUncertain),
                Err(SettleError::Failed(error)) => {
                    return Err(AppError::Admission(error.into()));
                }
                Err(SettleError::Retry(again)) => {
                    tracing::warn!(event = "container_settlement_retry", retry, error = %again.error);
                    ticket = again.ticket;
                    items = again.items;
                    tokio::time::sleep(Duration::from_millis(100) * (retry + 1)).await;
                }
            }
        }
        Err(AppError::SettlementUnavailable)
    }
}

/// An eval run status the gateway does not know is passed on as the provider spelled it and
/// reported, never read as a finished run.
fn note_unrecognised_status(body: &Value) {
    let status = body
        .get("status")
        .cloned()
        .and_then(|value| serde_json::from_value::<evals::RunStatus>(value).ok());
    if let Some(status) = status.filter(|status| status.phase() == evals::RunPhase::Unknown) {
        tracing::warn!(
            event = "eval_run_status_unrecognised",
            status = status.as_str()
        );
    }
}

fn failed_end(error: &UpstreamError, declared: &std::collections::BTreeSet<u16>) -> CallEnd {
    match (error.sent, error.status) {
        (false, _) => CallEnd::NotInvoked,
        (true, status) => CallEnd::ErrorBeforeCommit {
            no_charge_declared: status.is_some_and(|code| declared.contains(&code)),
        },
    }
}

fn session_usage() -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::CodeInterpreterSessions, Quantity::from_u64(1))]),
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    }
}

fn zero_bound(version: PriceVersion) -> UpperBound {
    UpperBound {
        amount: Money::ZERO,
        units: BTreeMap::new(),
        price_version: version,
    }
}

fn container_plan(
    group: ModelGroupId,
    row: &DeploymentRow,
    key: OperationKey,
    (bound, priced_at): (UpperBound, jiff::Timestamp),
    unboundable: Option<Unboundable>,
) -> CallPlan {
    CallPlan {
        captured_model: None,
        admit_effects: Vec::new(),
        served_group: group,
        deployment: Some(row.id),
        provider: Some(row.provider.clone()),
        tags: Vec::new(),
        requested_class: None,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
        input: InputTokens {
            uncached: 0,
            cache_read: 0,
        },
        max_output: 0,
        unboundable,
        n: 1,
        ops: vec![PlannedOp {
            key,
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(group),
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound,
            priced_at,
        }],
    }
}

fn spec(group: ModelGroupId, metadata: Value) -> CreateSpec {
    CreateSpec {
        groups: vec![group],
        min: MinBindings::All,
        purpose: None,
        metadata,
        bytes: None,
        expires_at: None,
        parent: None,
        activation: Activation::Now,
    }
}

fn metadata_of(metadata: Option<&Value>) -> Value {
    metadata
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}))
}

/// A rendered agent with `name` set to its gateway `id`.
fn named_agent(agent: &mut Value) {
    if let Some(map) = agent.as_object_mut()
        && let Some(id) = map.get("id").cloned()
    {
        map.insert("name".to_owned(), id);
    }
}

fn placement_group(row: &ResourceRow) -> Result<ModelGroupId, AppError> {
    row.placement
        .first()
        .copied()
        .ok_or(AppError::Internal("a resource has no placement"))
}

/// The view as the client sees it: provider ids of the request's own resources become gateway
/// ids, any other provider id in an id field is withheld, and the top level `id` is always the
/// gateway's.
fn render<V: Serialize>(
    view: &V,
    id: &ManagedId,
    rewriter: &IdRewriter,
) -> Result<Value, AppError> {
    let mut value = serde_json::to_value(view)
        .map_err(|_| AppError::Internal("a resource view cannot be encoded"))?;
    rewriter.rewrite_response(&mut value, &REF_FIELDS_OF_RESPONSE);
    match value.as_object_mut() {
        Some(map) => {
            map.insert("id".to_owned(), Value::String(id.to_string()));
            Ok(value)
        }
        None => Err(AppError::Internal("a resource view is not an object")),
    }
}
