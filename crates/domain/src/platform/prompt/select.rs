const PRODUCTION: &str = "production";
const STAGING: &str = "staging";
const DEVELOPMENT: &str = "development";

/// The environment a prompt version is served from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Environment {
    Production,
    Staging,
    Development,
    Other(String),
}

impl Environment {
    pub fn parse(name: &str) -> Environment {
        match name {
            PRODUCTION => Environment::Production,
            STAGING => Environment::Staging,
            DEVELOPMENT => Environment::Development,
            other => Environment::Other(other.to_owned()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionKey {
    pub environment: String,
    pub version: u32,
}

/// The row a request is served from. Without `env`, the first environment that has rows in the
/// order production, staging, development, then alphabetical. Without `version`, the highest
/// version of that environment; a version missing from the environment is `None`, never a
/// version of another environment.
pub fn pick(rows: &[VersionKey], env: Option<&str>, version: Option<u32>) -> Option<VersionKey> {
    let chosen = match env {
        Some(env) => env,
        None => rows
            .iter()
            .map(|row| row.environment.as_str())
            .min_by_key(|name| Environment::parse(name))?,
    };
    let mut in_env = rows.iter().filter(|row| row.environment == chosen);
    match version {
        Some(version) => in_env.find(|row| row.version == version),
        None => in_env.max_by_key(|row| row.version),
    }
    .cloned()
}
