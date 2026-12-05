use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::dotprompt::role_marker_in_value;
use super::template::{PromptTemplate, SourceKind, valid_environment};

pub const REF_MAX_CHARS: usize = 255;
pub const TRACKED_REFS_MAX: usize = 100;
const GITLAB_DEFAULT_BASE: &str = "https://gitlab.com/api/v4";
const BITBUCKET_DEFAULT_BASE: &str = "https://api.bitbucket.org/2.0";
const LANGFUSE_DEFAULT_BASE: &str = "https://cloud.langfuse.com";
const HUMANLOOP_DEFAULT_BASE: &str = "https://api.humanloop.com";
const DEFAULT_ENVIRONMENT: &str = "production";
/// The Phoenix ref that reads the newest version instead of a tag, and the one ref of a generic API
/// or Humanloop source: neither names a version when it is read.
pub const PHOENIX_LATEST: &str = "latest";
/// The request parameters a prompt service template may set; any other key it holds is dropped.
const SERVICE_PARAMS: [&str; 5] = [
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SourceInvalid {
    #[error("this kind of prompt has no external source")]
    NotExternal,
    #[error("the source configuration is not valid for this kind")]
    Config,
    #[error("the base address is not a valid http or https address")]
    BaseUrl,
    #[error("the file path is not valid")]
    Path,
    #[error("the ref is not valid")]
    Ref,
    #[error("the source answered with something that is not a usable prompt")]
    Content,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Repository {
    Gitlab {
        project: String,
        path: String,
    },
    Bitbucket {
        workspace: String,
        repository: String,
        path: String,
    },
    Langfuse {
        name: String,
    },
    Phoenix {
        prompt: String,
    },
    /// A server implementing `GET /beta/litellm_prompt_management`; `query` are the extra query
    /// values the configuration sends with every read.
    GenericApi {
        prompt_id: String,
        query: BTreeMap<String, String>,
    },
    Humanloop {
        prompt_id: String,
    },
}

/// Extra query values of a generic API source: at most this many, each key a plain name.
const GENERIC_QUERY_MAX: usize = 20;
const GENERIC_PROMPT_ID_PARAM: &str = "prompt_id";

/// Where the text of an externally sourced prompt lives: one file of a repository, or one prompt
/// of a prompt service, at a ref (a branch, tag, label).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceConfig {
    pub kind: SourceKind,
    pub base: Url,
    pub repository: Repository,
    pub branch: String,
    pub manager_ref: Option<String>,
    pub environment: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    workspace: Option<String>,
    #[serde(default)]
    repository: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    branch: Option<String>,
    #[serde(default, rename = "ref")]
    manager_ref: Option<String>,
    #[serde(default)]
    environment: Option<String>,
    #[serde(default)]
    query: Option<BTreeMap<String, String>>,
}

fn present(value: Option<String>) -> Option<String> {
    value.filter(|text| !text.trim().is_empty())
}

fn valid_path(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.chars().any(char::is_control)
        && !path.contains('\\')
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '/')
}

fn valid_label(name: &str) -> bool {
    !name.is_empty() && name.chars().count() <= 255 && !name.chars().any(char::is_control)
}

pub fn valid_ref(text: &str) -> bool {
    !text.is_empty()
        && text.chars().count() <= REF_MAX_CHARS
        && !text.chars().any(char::is_control)
        && !text.starts_with('-')
        && !text.contains("..")
}

fn base_of(raw: Option<String>, default: Option<&str>) -> Result<Url, SourceInvalid> {
    let text = present(raw)
        .or_else(|| default.map(str::to_owned))
        .ok_or(SourceInvalid::BaseUrl)?;
    let mut base = Url::parse(&text).map_err(|_| SourceInvalid::BaseUrl)?;
    let plain_host = base.host_str().is_some()
        && base.username().is_empty()
        && base.password().is_none()
        && base.query().is_none()
        && base.fragment().is_none();
    if !matches!(base.scheme(), "http" | "https") || !plain_host {
        return Err(SourceInvalid::BaseUrl);
    }
    let trimmed = base.path().trim_end_matches('/').to_owned();
    base.set_path(&trimmed);
    Ok(base)
}

impl SourceConfig {
    pub fn from_value(kind: SourceKind, value: &Value) -> Result<SourceConfig, SourceInvalid> {
        if !matches!(
            kind,
            SourceKind::Gitlab
                | SourceKind::Bitbucket
                | SourceKind::Langfuse
                | SourceKind::ArizePhoenix
                | SourceKind::GenericApi
                | SourceKind::Humanloop
        ) {
            return Err(SourceInvalid::NotExternal);
        }
        let raw: Raw = serde_json::from_value(value.clone()).map_err(|_| SourceInvalid::Config)?;
        let (default_base, default_ref) = match kind {
            SourceKind::Gitlab => (Some(GITLAB_DEFAULT_BASE), "main"),
            SourceKind::Bitbucket => (Some(BITBUCKET_DEFAULT_BASE), "main"),
            SourceKind::Langfuse => (Some(LANGFUSE_DEFAULT_BASE), "production"),
            SourceKind::Humanloop => (Some(HUMANLOOP_DEFAULT_BASE), PHOENIX_LATEST),
            _ => (None, PHOENIX_LATEST),
        };
        let base = base_of(raw.base_url.clone(), default_base)?;
        let repository = repository_of(kind, &raw)?;
        let config = SourceConfig {
            kind,
            base,
            repository,
            branch: present(raw.branch).unwrap_or_else(|| default_ref.to_owned()),
            manager_ref: present(raw.manager_ref),
            environment: present(raw.environment).unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned()),
        };
        if !config.accepts_ref(&config.branch)
            || !config
                .manager_ref
                .as_deref()
                .is_none_or(|reference| config.accepts_ref(reference))
        {
            return Err(SourceInvalid::Ref);
        }
        if !valid_environment(&config.environment) {
            return Err(SourceInvalid::Config);
        }
        Ok(config)
    }

    /// Whether this source can be read at `reference`. A generic API or Humanloop source names no
    /// version when it is read, so its one ref is [`PHOENIX_LATEST`]: another ref would store the
    /// same text under a name that promises something else.
    pub fn accepts_ref(&self, reference: &str) -> bool {
        valid_ref(reference)
            && match self.repository {
                Repository::GenericApi { .. } | Repository::Humanloop { .. } => {
                    reference == PHOENIX_LATEST
                }
                Repository::Gitlab { .. }
                | Repository::Bitbucket { .. }
                | Repository::Langfuse { .. }
                | Repository::Phoenix { .. } => true,
            }
    }

    /// The ref a fetch uses: the one the request names, else the manager's, else the default.
    pub fn effective_ref<'a>(&'a self, requested: Option<&'a str>) -> &'a str {
        requested
            .or(self.manager_ref.as_deref())
            .unwrap_or(&self.branch)
    }

    /// The address to read at `reference`. Every part is one encoded path segment or query value,
    /// so a project, name, path or ref cannot reach another route.
    pub fn file_url(&self, reference: &str) -> Result<Url, SourceInvalid> {
        if !self.accepts_ref(reference) {
            return Err(SourceInvalid::Ref);
        }
        let mut url = self.base.clone();
        {
            let mut segments = url
                .path_segments_mut()
                .map_err(|()| SourceInvalid::BaseUrl)?;
            match &self.repository {
                Repository::Gitlab { project, path } => {
                    segments.extend([
                        "projects",
                        project.as_str(),
                        "repository",
                        "files",
                        path.as_str(),
                        "raw",
                    ]);
                }
                Repository::Bitbucket {
                    workspace,
                    repository,
                    path,
                } => {
                    segments.extend([
                        "repositories",
                        workspace.as_str(),
                        repository.as_str(),
                        "src",
                        reference,
                    ]);
                    segments.extend(path.split('/'));
                }
                Repository::Langfuse { name } => {
                    segments.extend(["api", "public", "v2", "prompts", name.as_str()]);
                }
                Repository::Phoenix { prompt } => {
                    segments.extend(["v1", "prompts", prompt.as_str()]);
                    if reference == PHOENIX_LATEST {
                        segments.push("latest");
                    } else {
                        segments.extend(["tags", reference]);
                    }
                }
                Repository::GenericApi { .. } => {
                    segments.extend(["beta", "litellm_prompt_management"]);
                }
                Repository::Humanloop { prompt_id } => {
                    segments.extend(["v5", "prompts", prompt_id.as_str()]);
                }
            }
        }
        match &self.repository {
            Repository::Gitlab { .. } => {
                url.query_pairs_mut().append_pair("ref", reference);
            }
            Repository::Langfuse { .. } => {
                url.query_pairs_mut().append_pair("label", reference);
            }
            Repository::GenericApi { prompt_id, query } => {
                let mut pairs = url.query_pairs_mut();
                pairs.append_pair(GENERIC_PROMPT_ID_PARAM, prompt_id);
                for (name, value) in query {
                    pairs.append_pair(name, value);
                }
            }
            Repository::Bitbucket { .. }
            | Repository::Phoenix { .. }
            | Repository::Humanloop { .. } => {}
        }
        Ok(url)
    }

    /// Reads what the source answered into a template. A repository holds the `.prompt` text; the
    /// prompt services answer JSON (Langfuse `Prompt`, Phoenix `GetPromptResponseBody`, the generic
    /// API's prompt management response, a Humanloop prompt version).
    pub fn template_from(&self, body: &[u8]) -> Result<PromptTemplate, SourceInvalid> {
        match self.repository {
            Repository::Gitlab { .. } | Repository::Bitbucket { .. } => {
                let text = std::str::from_utf8(body).map_err(|_| SourceInvalid::Content)?;
                PromptTemplate::from_dotprompt(text).map_err(|_| SourceInvalid::Content)
            }
            Repository::Langfuse { .. } => {
                langfuse_template(&json_of(body)?).map_err(|_| SourceInvalid::Content)
            }
            Repository::Phoenix { .. } => {
                phoenix_template(&json_of(body)?).map_err(|_| SourceInvalid::Content)
            }
            Repository::GenericApi { .. } => generic_api_template(&json_of(body)?),
            Repository::Humanloop { .. } => humanloop_template(&json_of(body)?),
        }
    }
}

fn json_of(body: &[u8]) -> Result<Value, SourceInvalid> {
    serde_json::from_slice(body).map_err(|_| SourceInvalid::Content)
}

fn repository_of(kind: SourceKind, raw: &Raw) -> Result<Repository, SourceInvalid> {
    let get = |value: &Option<String>| present(value.clone());
    let service_name = || {
        get(&raw.name)
            .filter(|name| valid_label(name))
            .ok_or(SourceInvalid::Config)
    };
    if raw.query.is_some() && kind != SourceKind::GenericApi {
        return Err(SourceInvalid::Config);
    }
    match kind {
        SourceKind::Gitlab => Ok(Repository::Gitlab {
            project: get(&raw.project)
                .filter(|project| !project.chars().any(char::is_control))
                .ok_or(SourceInvalid::Config)?,
            path: file_path(raw)?,
        }),
        SourceKind::Bitbucket => {
            let workspace = get(&raw.workspace).ok_or(SourceInvalid::Config)?;
            let repository = get(&raw.repository).ok_or(SourceInvalid::Config)?;
            if !valid_name(&workspace) || !valid_name(&repository) {
                return Err(SourceInvalid::Config);
            }
            Ok(Repository::Bitbucket {
                workspace,
                repository,
                path: file_path(raw)?,
            })
        }
        SourceKind::Langfuse => Ok(Repository::Langfuse {
            name: service_name()?,
        }),
        SourceKind::GenericApi => Ok(Repository::GenericApi {
            prompt_id: service_name()?,
            query: generic_query(raw.query.clone().unwrap_or_default())?,
        }),
        SourceKind::Humanloop => Ok(Repository::Humanloop {
            prompt_id: service_name()?,
        }),
        _ => Ok(Repository::Phoenix {
            prompt: service_name()?,
        }),
    }
}

/// The extra query values of a generic API source. A key is a plain name that cannot replace the
/// prompt id the source is read by; a value holds no control character.
fn generic_query(
    query: BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, SourceInvalid> {
    let plain = |name: &str| {
        !name.is_empty()
            && name.len() <= 64
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    };
    let valid = query.len() <= GENERIC_QUERY_MAX
        && query.iter().all(|(name, value)| {
            plain(name)
                && name != GENERIC_PROMPT_ID_PARAM
                && value.chars().count() <= REF_MAX_CHARS
                && !value.chars().any(char::is_control)
        });
    if valid {
        Ok(query)
    } else {
        Err(SourceInvalid::Config)
    }
}

fn file_path(raw: &Raw) -> Result<String, SourceInvalid> {
    let path = raw.path.clone().ok_or(SourceInvalid::Path)?;
    if valid_path(&path) {
        Ok(path)
    } else {
        Err(SourceInvalid::Path)
    }
}

/// A chat message as `System: ...` lines in a template. Text that itself starts a line with a role
/// marker would add messages the source did not write as such, so it is refused.
fn role_line(role: &str, content: &str) -> Result<String, SourceInvalid> {
    let label = match role {
        "system" | "developer" => "System",
        "user" => "User",
        "assistant" | "model" | "ai" => "Assistant",
        _ => return Err(SourceInvalid::Content),
    };
    if role_marker_in_value(content) {
        return Err(SourceInvalid::Content);
    }
    Ok(format!("{label}: {content}"))
}

fn chat_text<'a, I>(messages: I) -> Result<String, SourceInvalid>
where
    I: IntoIterator<Item = (&'a str, String)>,
{
    let lines = messages
        .into_iter()
        .map(|(role, content)| role_line(role, &content))
        .collect::<Result<Vec<_>, _>>()?;
    if lines.is_empty() {
        return Err(SourceInvalid::Content);
    }
    Ok(lines.join("\n"))
}

fn text_of<'a>(value: &'a Value, field: &str) -> Result<&'a str, SourceInvalid> {
    value
        .get(field)
        .and_then(Value::as_str)
        .ok_or(SourceInvalid::Content)
}

/// A Langfuse `Prompt` (`type` `text` or `chat`, `prompt`, `config`). Placeholder messages and any
/// other shape are refused; of `config` only `model` and the common numeric parameters are kept.
pub fn langfuse_template(value: &Value) -> Result<PromptTemplate, SourceInvalid> {
    let content = match text_of(value, "type")? {
        "text" => text_of(value, "prompt")?.to_owned(),
        "chat" => {
            let messages = value
                .get("prompt")
                .and_then(Value::as_array)
                .ok_or(SourceInvalid::Content)?;
            let parsed = messages
                .iter()
                .map(|message| {
                    Ok((
                        text_of(message, "role")?,
                        text_of(message, "content")?.to_owned(),
                    ))
                })
                .collect::<Result<Vec<_>, SourceInvalid>>()?;
            chat_text(parsed)?
        }
        _ => return Err(SourceInvalid::Content),
    };
    let mut metadata = Map::new();
    if let Some(config) = value.get("config").and_then(Value::as_object) {
        if let Some(model) = config.get("model").and_then(Value::as_str) {
            metadata.insert("model".to_owned(), json!(model));
        }
        keep_service_params(&mut metadata, config);
    }
    PromptTemplate::new(content, metadata).map_err(|_| SourceInvalid::Content)
}

/// A Phoenix `GetPromptResponseBody` (`data` is a `PromptVersion`). Only `MUSTACHE` and `NONE`
/// templates are taken (`F_STRING` marks variables differently), tool and tool-call parts are
/// refused, and of the version only `model_name` is kept.
pub fn phoenix_template(value: &Value) -> Result<PromptTemplate, SourceInvalid> {
    let version = value.get("data").ok_or(SourceInvalid::Content)?;
    if !matches!(text_of(version, "template_format")?, "MUSTACHE" | "NONE") {
        return Err(SourceInvalid::Content);
    }
    let template = version.get("template").ok_or(SourceInvalid::Content)?;
    let content = match text_of(template, "type")? {
        "string" => text_of(template, "template")?.to_owned(),
        "chat" => {
            let messages = template
                .get("messages")
                .and_then(Value::as_array)
                .ok_or(SourceInvalid::Content)?;
            chat_messages(messages)?
        }
        _ => return Err(SourceInvalid::Content),
    };
    let mut metadata = Map::new();
    if let Some(model) = version.get("model_name").and_then(Value::as_str) {
        metadata.insert("model".to_owned(), json!(model));
    }
    PromptTemplate::new(content, metadata).map_err(|_| SourceInvalid::Content)
}

/// A message text: a string, or a non-empty list of text parts joined by line breaks; any other part
/// (image, tool call) is refused.
fn message_content(message: &Value) -> Result<String, SourceInvalid> {
    match message.get("content").ok_or(SourceInvalid::Content)? {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) if !parts.is_empty() => parts
            .iter()
            .map(|part| match text_of(part, "type")? {
                "text" => text_of(part, "text").map(str::to_owned),
                _ => Err(SourceInvalid::Content),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|texts| texts.join("\n")),
        _ => Err(SourceInvalid::Content),
    }
}

/// Copies the numeric [`SERVICE_PARAMS`] of `params` into `metadata`; any other key is dropped.
fn keep_service_params(metadata: &mut Map<String, Value>, params: &Map<String, Value>) {
    for name in SERVICE_PARAMS {
        if let Some(number) = params.get(name).filter(|value| value.is_number()) {
            metadata.insert(name.to_owned(), number.clone());
        }
    }
}

fn chat_messages(messages: &[Value]) -> Result<String, SourceInvalid> {
    let parsed = messages
        .iter()
        .map(|message| Ok((text_of(message, "role")?, message_content(message)?)))
        .collect::<Result<Vec<_>, SourceInvalid>>()?;
    chat_text(parsed)
}

/// The answer of `GET /beta/litellm_prompt_management`: `prompt_template` (chat messages), with an
/// optional `prompt_template_model` and `prompt_template_optional_params`, of which only the numeric
/// [`SERVICE_PARAMS`] are kept.
pub fn generic_api_template(value: &Value) -> Result<PromptTemplate, SourceInvalid> {
    let messages = value
        .get("prompt_template")
        .and_then(Value::as_array)
        .ok_or(SourceInvalid::Content)?;
    let content = chat_messages(messages)?;
    let mut metadata = Map::new();
    match value.get("prompt_template_model") {
        None | Some(Value::Null) => {}
        Some(Value::String(model)) => {
            metadata.insert("model".to_owned(), json!(model));
        }
        Some(_) => return Err(SourceInvalid::Content),
    }
    match value.get("prompt_template_optional_params") {
        None | Some(Value::Null) => {}
        Some(Value::Object(params)) => keep_service_params(&mut metadata, params),
        Some(_) => return Err(SourceInvalid::Content),
    }
    PromptTemplate::new(content, metadata).map_err(|_| SourceInvalid::Content)
}

/// A Humanloop prompt (`GET /v5/prompts/{id}`): `template` is one chat message or a list of them,
/// `model` names the model, and of its top-level parameters only the numeric [`SERVICE_PARAMS`] are
/// kept. A completion prompt (a string template) is refused, as the reference refuses it.
pub fn humanloop_template(value: &Value) -> Result<PromptTemplate, SourceInvalid> {
    let template = value.get("template").ok_or(SourceInvalid::Content)?;
    let content = match template {
        Value::Object(_) => chat_messages(std::slice::from_ref(template))?,
        Value::Array(messages) => chat_messages(messages)?,
        _ => return Err(SourceInvalid::Content),
    };
    let mut metadata = Map::new();
    match value.get("model") {
        None | Some(Value::Null) => {}
        Some(Value::String(model)) => {
            metadata.insert("model".to_owned(), json!(model));
        }
        Some(_) => return Err(SourceInvalid::Content),
    }
    if let Some(params) = value.as_object() {
        keep_service_params(&mut metadata, params);
    }
    PromptTemplate::new(content, metadata).map_err(|_| SourceInvalid::Content)
}
