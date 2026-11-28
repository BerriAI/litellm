//! The expansion of a request that names a prompt (design §8.23.1): the reference is parsed
//! strictly, the principal's allowlist and the license are checked before anything is read, the
//! version is chosen from what the caller may see, the template is rendered with the variables and
//! merged with what the client sent.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::ids::PromptId;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::prompt::dotprompt::{split_roles, variables_forge_roles};
use litellm_domain::platform::prompt::merge::{
    ClientParts, MergeFlags, Merged, Params, TemplateParts, merge,
};
use litellm_domain::platform::prompt::reference::parse;
use litellm_ports::platform::{
    AgentScope, PromptRepo, PromptRepoError, PromptVersion, TemplateEngine, TemplateError,
};
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value, json};

use crate::auth::{AuthError, Principal};
use crate::error::AppError;
use crate::inference::prompt::{ExpandedPrompt, PromptExpander};
use crate::license::{RuntimeDecision, RuntimeGate};
use crate::platform::error::{PlatformError, RenderReason};
use crate::prompts::sources::PromptSourceError;

const ID: &str = "prompt_id";
const VERSION: &str = "prompt_version";
const ENVIRONMENT: &str = "prompt_environment";
const VARIABLES: &str = "prompt_variables";
const LABEL: &str = "prompt_label";
const IGNORE_MODEL: &str = "ignore_prompt_manager_model";
const IGNORE_PARAMS: &str = "ignore_prompt_manager_optional_params";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Surface {
    Chat,
    Completions,
    Responses,
}

impl Surface {
    fn of(protocol: Protocol) -> Option<Surface> {
        match protocol {
            Protocol::Chat => Some(Surface::Chat),
            Protocol::TextCompletion => Some(Surface::Completions),
            Protocol::Responses => Some(Surface::Responses),
            _ => None,
        }
    }

    /// The field that holds the conversation, and the one a template model replaces.
    fn conversation(self) -> &'static str {
        match self {
            Surface::Chat => "messages",
            Surface::Completions => "prompt",
            Surface::Responses => "input",
        }
    }
}

/// The versions of prompts whose text lives in an external source.
pub trait ExternalVersions: Send + Sync {
    fn version_at<'a>(
        &'a self,
        prompt: PromptId,
        reference: Option<&'a str>,
    ) -> BoxFuture<'a, Result<PromptVersion, PromptSourceError>>;
}

pub struct RepoPromptExpander<R, E> {
    repo: R,
    engine: E,
    gate: Arc<dyn RuntimeGate>,
    external: Arc<dyn ExternalVersions>,
}

impl<R: PromptRepo, E: TemplateEngine> RepoPromptExpander<R, E> {
    pub fn new(
        repo: R,
        engine: E,
        gate: Arc<dyn RuntimeGate>,
        external: Arc<dyn ExternalVersions>,
    ) -> RepoPromptExpander<R, E> {
        RepoPromptExpander {
            repo,
            engine,
            gate,
            external,
        }
    }

    async fn run(
        &self,
        principal: &Principal,
        protocol: Protocol,
        body: &mut Value,
    ) -> Result<Option<ExpandedPrompt>, AppError> {
        let Some(surface) = Surface::of(protocol) else {
            return Ok(None);
        };
        let Some(object) = body.as_object_mut() else {
            return Ok(None);
        };
        let Some(id) = object.remove(ID) else {
            return Ok(None);
        };
        let request = Request::take(id, object)?;
        let reference = parse(&request.id, request.version)
            .map_err(|_| invalid("`prompt_id` or `prompt_version` is not valid"))?;
        if !principal.prompts.permits(&reference.name) {
            return Err(AppError::NotFound);
        }
        self.licensed(principal)?;
        let scope = AgentScope {
            org: principal.org,
            team: Some(principal.team),
            project: principal.project,
        };
        let prompt = self
            .repo
            .visible_prompt(scope, &reference.name)
            .await
            .map_err(registry_failed)?
            .ok_or(AppError::NotFound)?;
        let version = if prompt.source_kind.is_authored() || reference.version.is_some() {
            self.repo
                .resolve_visible(
                    scope,
                    &reference.name,
                    request.environment.as_deref(),
                    reference.version,
                )
                .await
                .map_err(registry_failed)?
                .ok_or(AppError::NotFound)?
                .1
        } else {
            self.external
                .version_at(prompt.id, request.label.as_deref())
                .await
                .map_err(source_failed)?
        };
        let template = &version.template;
        if variables_forge_roles(&request.variables) {
            return Err(render(RenderReason::RoleMarkerInjection));
        }
        if !template.accepts(&request.variables) {
            return Err(render(RenderReason::Invalid));
        }
        let compiled = self
            .engine
            .compile(template.content())
            .map_err(|error| render(reason_of(error)))?;
        let rendered = self
            .engine
            .render(&compiled, &request.variables)
            .map_err(|error| render(reason_of(error)))?;
        let messages: Vec<Value> = split_roles(&rendered)
            .into_iter()
            .map(|message| json!({"role": message.role.as_str(), "content": message.content}))
            .collect();
        if messages.is_empty() {
            return Err(render(RenderReason::Invalid));
        }
        let merged = merge(
            TemplateParts {
                messages,
                model: template.model().map(str::to_owned),
                params: template.params(),
            },
            client_parts(surface, object)?,
            request.flags,
        );
        *body = Value::Object(rebuilt(surface, merged));
        Ok(Some(ExpandedPrompt {
            version_id: version.id,
            content_hash: version.content_hash,
        }))
    }

    fn licensed(&self, principal: &Principal) -> Result<(), AppError> {
        match self
            .gate
            .runtime(FeatureId::ScopedPrompts, &principal.org.to_string())
        {
            RuntimeDecision::Allowed => Ok(()),
            RuntimeDecision::Block | RuntimeDecision::Skip => {
                Err(AppError::Auth(AuthError::LicenseRequired {
                    feature: FeatureId::ScopedPrompts,
                }))
            }
        }
    }
}

impl<R: PromptRepo, E: TemplateEngine> PromptExpander for RepoPromptExpander<R, E> {
    fn expand<'a>(
        &'a self,
        principal: &'a Principal,
        protocol: Protocol,
        body: &'a mut Value,
    ) -> BoxFuture<'a, Result<Option<ExpandedPrompt>, AppError>> {
        Box::pin(self.run(principal, protocol, body))
    }
}

struct Request {
    id: String,
    version: Option<u32>,
    environment: Option<String>,
    label: Option<String>,
    variables: Value,
    flags: MergeFlags,
}

impl Request {
    fn take(id: Value, object: &mut Map<String, Value>) -> Result<Request, AppError> {
        let id = match id {
            Value::String(text) => text,
            _ => return Err(invalid("`prompt_id` must be a string")),
        };
        let version = match object.remove(VERSION) {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|number| u32::try_from(number).ok())
                    .ok_or_else(|| invalid("`prompt_version` must be a positive number"))?,
            ),
        };
        let environment = match object.remove(ENVIRONMENT) {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text),
            Some(_) => return Err(invalid("`prompt_environment` must be a string")),
        };
        let variables = match object.remove(VARIABLES) {
            None | Some(Value::Null) => json!({}),
            Some(value @ Value::Object(_)) => value,
            Some(_) => return Err(invalid("`prompt_variables` must be an object")),
        };
        let label = match object.remove(LABEL) {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text),
            Some(_) => return Err(invalid("`prompt_label` must be a string")),
        };
        Ok(Request {
            id,
            version,
            environment,
            label,
            variables,
            flags: MergeFlags {
                ignore_prompt_manager_model: flag(object, IGNORE_MODEL)?,
                ignore_prompt_manager_optional_params: flag(object, IGNORE_PARAMS)?,
            },
        })
    }
}

fn flag(object: &mut Map<String, Value>, name: &str) -> Result<bool, AppError> {
    match object.remove(name) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(set)) => Ok(set),
        Some(_) => Err(invalid(&format!("`{name}` must be a boolean"))),
    }
}

/// What the client sent: its model, its conversation as messages and every other field.
fn client_parts(surface: Surface, object: &Map<String, Value>) -> Result<ClientParts, AppError> {
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let field = surface.conversation();
    let messages = match object.get(field) {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) if surface != Surface::Completions => items.clone(),
        Some(Value::String(text)) => vec![json!({"role": "user", "content": text})],
        Some(_) => return Err(invalid(&format!("`{field}` is not valid with a prompt"))),
    };
    let params: Params = object
        .iter()
        .filter(|(name, _)| name.as_str() != "model" && name.as_str() != field)
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    Ok(ClientParts {
        model,
        messages,
        params,
    })
}

fn rebuilt(surface: Surface, merged: Merged) -> Map<String, Value> {
    let mut out: Map<String, Value> = merged.params.into_iter().collect();
    if !merged.model.is_empty() {
        out.insert("model".to_owned(), Value::String(merged.model));
    }
    let conversation = match surface {
        Surface::Chat | Surface::Responses => Value::Array(merged.messages),
        Surface::Completions => Value::String(
            merged
                .messages
                .iter()
                .filter_map(|message| message.get("content").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n\n"),
        ),
    };
    out.insert(surface.conversation().to_owned(), conversation);
    out
}

fn registry_failed(error: PromptRepoError) -> AppError {
    tracing::error!(event = "prompt_resolve_failed", %error);
    AppError::Internal("prompt registry")
}

fn source_failed(error: PromptSourceError) -> AppError {
    match error {
        PromptSourceError::InvalidRef => invalid("`prompt_label` is not a valid ref"),
        PromptSourceError::Store => AppError::Internal("prompt registry"),
        PromptSourceError::NoSource
        | PromptSourceError::Unavailable
        | PromptSourceError::InvalidContent => {
            AppError::Platform(PlatformError::PromptSourceUnavailable)
        }
    }
}

fn reason_of(error: TemplateError) -> RenderReason {
    match error {
        TemplateError::MissingVariable => RenderReason::MissingVariable,
        TemplateError::TooManyInstructions | TemplateError::OutputTooLong => {
            RenderReason::LimitExceeded
        }
        TemplateError::Syntax { .. } | TemplateError::Failed => RenderReason::Invalid,
    }
}

fn render(reason: RenderReason) -> AppError {
    AppError::Platform(PlatformError::PromptRender { reason })
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}
