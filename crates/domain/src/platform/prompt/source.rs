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
const DEFAULT_ENVIRONMENT: &str = "production";
/// The Phoenix ref that reads the newest version instead of a tag.
pub const PHOENIX_LATEST: &str = "latest";
const LANGFUSE_PARAMS: [&str; 5] = [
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
}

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
        ) {
            return Err(SourceInvalid::NotExternal);
        }
        let raw: Raw = serde_json::from_value(value.clone()).map_err(|_| SourceInvalid::Config)?;
        let (default_base, default_ref) = match kind {
            SourceKind::Gitlab => (Some(GITLAB_DEFAULT_BASE), "main"),
            SourceKind::Bitbucket => (Some(BITBUCKET_DEFAULT_BASE), "main"),
            SourceKind::Langfuse => (Some(LANGFUSE_DEFAULT_BASE), "production"),
            _ => (None, PHOENIX_LATEST),
        };
        let base = base_of(raw.base_url.clone(), default_base)?;
        let repository = repository_of(kind, &raw)?;
        let branch = present(raw.branch).unwrap_or_else(|| default_ref.to_owned());
        let manager_ref = present(raw.manager_ref);
        let environment =
            present(raw.environment).unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned());
        if !valid_ref(&branch) || !manager_ref.as_deref().is_none_or(valid_ref) {
            return Err(SourceInvalid::Ref);
        }
        if !valid_environment(&environment) {
            return Err(SourceInvalid::Config);
        }
        Ok(SourceConfig {
            kind,
            base,
            repository,
            branch,
            manager_ref,
            environment,
        })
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
        if !valid_ref(reference) {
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
            }
        }
        match self.repository {
            Repository::Gitlab { .. } => {
                url.query_pairs_mut().append_pair("ref", reference);
            }
            Repository::Langfuse { .. } => {
                url.query_pairs_mut().append_pair("label", reference);
            }
            Repository::Bitbucket { .. } | Repository::Phoenix { .. } => {}
        }
        Ok(url)
    }

    /// Reads what the source answered into a template. A repository holds the `.prompt` text; the
    /// prompt services answer JSON (Langfuse `Prompt`, Phoenix `GetPromptResponseBody`).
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
        }
    }
}

fn json_of(body: &[u8]) -> Result<Value, SourceInvalid> {
    serde_json::from_slice(body).map_err(|_| SourceInvalid::Content)
}

fn repository_of(kind: SourceKind, raw: &Raw) -> Result<Repository, SourceInvalid> {
    let get = |value: &Option<String>| present(value.clone());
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
            name: get(&raw.name)
                .filter(|name| valid_label(name))
                .ok_or(SourceInvalid::Config)?,
        }),
        _ => Ok(Repository::Phoenix {
            prompt: get(&raw.name)
                .filter(|name| valid_label(name))
                .ok_or(SourceInvalid::Config)?,
        }),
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
        for name in LANGFUSE_PARAMS {
            if let Some(number) = config.get(name).filter(|value| value.is_number()) {
                metadata.insert(name.to_owned(), number.clone());
            }
        }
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
            let parsed = messages
                .iter()
                .map(|message| Ok((text_of(message, "role")?, phoenix_content(message)?)))
                .collect::<Result<Vec<_>, SourceInvalid>>()?;
            chat_text(parsed)?
        }
        _ => return Err(SourceInvalid::Content),
    };
    let mut metadata = Map::new();
    if let Some(model) = version.get("model_name").and_then(Value::as_str) {
        metadata.insert("model".to_owned(), json!(model));
    }
    PromptTemplate::new(content, metadata).map_err(|_| SourceInvalid::Content)
}

fn phoenix_content(message: &Value) -> Result<String, SourceInvalid> {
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
