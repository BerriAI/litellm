use serde::Deserialize;
use serde_json::Value;
use url::Url;

use super::template::SourceKind;

pub const REF_MAX_CHARS: usize = 255;
const GITLAB_DEFAULT_BASE: &str = "https://gitlab.com/api/v4";
const BITBUCKET_DEFAULT_BASE: &str = "https://api.bitbucket.org/2.0";
const DEFAULT_BRANCH: &str = "main";
const DEFAULT_ENVIRONMENT: &str = "production";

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Repository {
    Gitlab {
        project: String,
    },
    Bitbucket {
        workspace: String,
        repository: String,
    },
}

/// Where the text of an externally sourced prompt lives: one file of a repository at a ref.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceConfig {
    pub kind: SourceKind,
    pub base: Url,
    pub repository: Repository,
    pub path: String,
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
    path: String,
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

pub fn valid_ref(text: &str) -> bool {
    !text.is_empty()
        && text.chars().count() <= REF_MAX_CHARS
        && !text.chars().any(char::is_control)
        && !text.starts_with('-')
        && !text.contains("..")
}

impl SourceConfig {
    pub fn from_value(kind: SourceKind, value: &Value) -> Result<SourceConfig, SourceInvalid> {
        if !matches!(kind, SourceKind::Gitlab | SourceKind::Bitbucket) {
            return Err(SourceInvalid::NotExternal);
        }
        let raw: Raw = serde_json::from_value(value.clone()).map_err(|_| SourceInvalid::Config)?;
        let default_base = match kind {
            SourceKind::Gitlab => GITLAB_DEFAULT_BASE,
            _ => BITBUCKET_DEFAULT_BASE,
        };
        let base_text = present(raw.base_url).unwrap_or_else(|| default_base.to_owned());
        let mut base = Url::parse(&base_text).map_err(|_| SourceInvalid::BaseUrl)?;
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
        let repository = match kind {
            SourceKind::Gitlab => Repository::Gitlab {
                project: present(raw.project)
                    .filter(|project| !project.chars().any(char::is_control))
                    .ok_or(SourceInvalid::Config)?,
            },
            _ => {
                let workspace = present(raw.workspace).ok_or(SourceInvalid::Config)?;
                let repository = present(raw.repository).ok_or(SourceInvalid::Config)?;
                if !valid_name(&workspace) || !valid_name(&repository) {
                    return Err(SourceInvalid::Config);
                }
                Repository::Bitbucket {
                    workspace,
                    repository,
                }
            }
        };
        if !valid_path(&raw.path) {
            return Err(SourceInvalid::Path);
        }
        let branch = present(raw.branch).unwrap_or_else(|| DEFAULT_BRANCH.to_owned());
        let manager_ref = present(raw.manager_ref);
        let environment =
            present(raw.environment).unwrap_or_else(|| DEFAULT_ENVIRONMENT.to_owned());
        let refs_valid = valid_ref(&branch) && manager_ref.as_deref().is_none_or(valid_ref);
        if !refs_valid {
            return Err(SourceInvalid::Ref);
        }
        if !super::template::valid_environment(&environment) {
            return Err(SourceInvalid::Config);
        }
        Ok(SourceConfig {
            kind,
            base,
            repository,
            path: raw.path,
            branch,
            manager_ref,
            environment,
        })
    }

    /// The ref a fetch uses: the one the request names, else the manager's, else the branch.
    pub fn effective_ref<'a>(&'a self, requested: Option<&'a str>) -> &'a str {
        requested
            .or(self.manager_ref.as_deref())
            .unwrap_or(&self.branch)
    }

    /// The address of the file at `reference`. Every part is one encoded path segment or query
    /// value, so a project path, file path or ref cannot reach another route.
    pub fn file_url(&self, reference: &str) -> Result<Url, SourceInvalid> {
        if !valid_ref(reference) {
            return Err(SourceInvalid::Ref);
        }
        let mut url = self.base.clone();
        match &self.repository {
            Repository::Gitlab { project } => {
                let mut segments = url
                    .path_segments_mut()
                    .map_err(|()| SourceInvalid::BaseUrl)?;
                segments.extend([
                    "projects",
                    project.as_str(),
                    "repository",
                    "files",
                    self.path.as_str(),
                    "raw",
                ]);
                drop(segments);
                url.query_pairs_mut().append_pair("ref", reference);
            }
            Repository::Bitbucket {
                workspace,
                repository,
            } => {
                let mut segments = url
                    .path_segments_mut()
                    .map_err(|()| SourceInvalid::BaseUrl)?;
                segments.extend([
                    "repositories",
                    workspace.as_str(),
                    repository.as_str(),
                    "src",
                    reference,
                ]);
                segments.extend(self.path.split('/'));
            }
        }
        Ok(url)
    }
}
