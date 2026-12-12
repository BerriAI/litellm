use std::{
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use litellm_credential_refresh::{Clock, Holder, Policy};
use litellm_env::Lookup;
use litellm_http::Client;
use serde::Deserialize;

use crate::Error;
use litellm_secret_value::SecretValue;

const HELD_AUDIENCES: u64 = 200;
/// A Google identity token is fetched anew from 60 seconds before its `exp`, and after 59 minutes
/// when it carries no readable `exp`.
const GOOGLE: Policy =
    Policy::before_expiry(Duration::from_secs(60)).refresh_undated_after(Duration::from_secs(3540));
/// Python holds a Google identity token for at most 59 minutes whatever its `exp` says, which is
/// 60 seconds before this.
const GOOGLE_TOKEN_LONGEST_LIFE: Duration = Duration::from_secs(3600);
/// A GitHub token is used for [`GITHUB_TOKEN_TTL`] and then fetched anew.
const GITHUB: Policy = Policy::at_expiry();
const GITHUB_TOKEN_TTL: Duration = Duration::from_secs(295);

type Token = (SecretValue, Option<SystemTime>);

#[derive(Debug, thiserror::Error)]
enum GithubAnswer {
    #[error("the GitHub OIDC response has no token")]
    NoToken,
    #[error(transparent)]
    Failed(Error),
}
const CIRCLE_OIDC_TOKEN: &str = "CIRCLE_OIDC_TOKEN";
const CIRCLE_OIDC_TOKEN_V2: &str = "CIRCLE_OIDC_TOKEN_V2";
const AZURE_FEDERATED_TOKEN_FILE: &str = "AZURE_FEDERATED_TOKEN_FILE";
const ACTIONS_ID_TOKEN_REQUEST_URL: &str = "ACTIONS_ID_TOKEN_REQUEST_URL";
const ACTIONS_ID_TOKEN_REQUEST_TOKEN: &str = "ACTIONS_ID_TOKEN_REQUEST_TOKEN";
const OIDC_ALLOWED_CREDENTIAL_DIRS: &str = "LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS";
const DEFAULT_CREDENTIAL_DIRS: &str = "/var/run/secrets,/run/secrets";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, strum::EnumString, strum::AsRefStr)]
pub enum OidcProvider {
    #[strum(serialize = "google")]
    Google,
    #[strum(serialize = "circleci")]
    CircleCi,
    #[strum(serialize = "circleci_v2")]
    CircleCiV2,
    #[strum(serialize = "github")]
    Github,
    #[strum(serialize = "azure")]
    Azure,
    #[strum(serialize = "file")]
    File,
    #[strum(serialize = "env")]
    Env,
    #[strum(serialize = "env_path")]
    EnvPath,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OidcReference<'a> {
    pub provider: OidcProvider,
    pub audience: &'a str,
}

impl<'a> TryFrom<&'a str> for OidcReference<'a> {
    type Error = Error;

    fn try_from(reference: &'a str) -> Result<Self, Error> {
        let (provider, audience) = reference
            .strip_prefix("oidc/")
            .and_then(|body| body.split_once('/'))
            .ok_or(Error::InvalidOidc)?;
        Ok(Self {
            provider: provider.parse().map_err(|_| Error::UnsupportedOidc)?,
            audience,
        })
    }
}

#[derive(Deserialize)]
struct OidcTokenClaims {
    exp: Option<NumericDate>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum NumericDate {
    Number(f64),
    String(String),
    Boolean(bool),
}

impl NumericDate {
    fn seconds(self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(value),
            Self::String(value) => value.trim().parse().ok(),
            Self::Boolean(value) => Some(f64::from(u8::from(value))),
        }
        .filter(|value| value.is_finite())
    }
}

pub struct OidcResolver {
    client: Client,
    google_identity_endpoint: reqwest::Url,
    google: Holder<String, Token>,
    github: Holder<String, Token>,
    #[cfg(feature = "azure")]
    azure_token_provider: std::sync::Arc<dyn litellm_secrets_azure::AzureTokenProvider>,
}

const GOOGLE_IDENTITY_ENDPOINT: &str =
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity";

const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

impl OidcResolver {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            google_identity_endpoint: reqwest::Url::parse(GOOGLE_IDENTITY_ENDPOINT)
                .expect("static URL"),
            google: Holder::new(GOOGLE, HELD_AUDIENCES),
            github: Holder::new(GITHUB, HELD_AUDIENCES),
            #[cfg(feature = "azure")]
            azure_token_provider: std::sync::Arc::new(
                litellm_secrets_azure::NativeAzureTokenProvider::default(),
            ),
        }
    }

    pub fn with_google_identity_endpoint(self, google_identity_endpoint: reqwest::Url) -> Self {
        Self {
            google_identity_endpoint,
            ..self
        }
    }

    #[cfg(feature = "azure")]
    pub fn with_azure_token_provider(
        self,
        provider: std::sync::Arc<dyn litellm_secrets_azure::AzureTokenProvider>,
    ) -> Self {
        Self {
            azure_token_provider: provider,
            ..self
        }
    }

    pub fn with_clock(self, clock: impl Fn() -> SystemTime + Send + Sync + 'static) -> Self {
        let clock: Clock = Arc::new(clock);
        Self {
            google: self.google.with_clock(clock.clone()),
            github: self.github.with_clock(clock),
            ..self
        }
    }

    pub async fn resolve(
        &self,
        reference: &str,
        environment: &(dyn Lookup + Send + Sync),
    ) -> Result<Option<SecretValue>, Error> {
        self.read(reference.try_into()?, environment).await
    }

    pub(crate) async fn read(
        &self,
        reference: OidcReference<'_>,
        environment: &(dyn Lookup + Send + Sync),
    ) -> Result<Option<SecretValue>, Error> {
        let OidcReference { provider, audience } = reference;
        match provider {
            OidcProvider::CircleCi => required_env(environment, CIRCLE_OIDC_TOKEN)
                .map(SecretValue::new)
                .map(Some),
            OidcProvider::CircleCiV2 => required_env(environment, CIRCLE_OIDC_TOKEN_V2)
                .map(SecretValue::new)
                .map(Some),
            OidcProvider::Env => required_env(environment, audience)
                .map(SecretValue::new)
                .map(Some),
            OidcProvider::EnvPath => read_file(&required_env(environment, audience)?)
                .await
                .map(Some),
            OidcProvider::File => read_allowed_file(audience, environment).await.map(Some),
            OidcProvider::Azure => {
                if let Some(path) = environment.get(AZURE_FEDERATED_TOKEN_FILE) {
                    return read_file(&path).await.map(Some);
                }
                #[cfg(feature = "azure")]
                {
                    self.azure_token_provider
                        .get_token(audience, environment)
                        .await
                        .map(Some)
                        .map_err(Error::Azure)
                }
                #[cfg(not(feature = "azure"))]
                Err(Error::UnsupportedOidc)
            }
            OidcProvider::Github => {
                let url = required_env(environment, ACTIONS_ID_TOKEN_REQUEST_URL)?;
                let authorization = required_env(environment, ACTIONS_ID_TOKEN_REQUEST_TOKEN)?;
                let fetch = || self.github_token(&url, &authorization, audience);
                match self.github.get(&audience.to_owned(), &fetch).await {
                    Ok((token, _)) => Ok(Some(token)),
                    Err(litellm_credential_refresh::Error::Source(GithubAnswer::NoToken)) => {
                        Ok(None)
                    }
                    Err(litellm_credential_refresh::Error::Source(GithubAnswer::Failed(error))) => {
                        Err(error)
                    }
                    Err(litellm_credential_refresh::Error::Expired) => Err(Error::ExpiredOidcToken),
                }
            }
            OidcProvider::Google => {
                if !cfg!(feature = "google") {
                    return Err(Error::UnsupportedOidc);
                }
                let answered = parking_lot::Mutex::new(None);
                let fetch = || async {
                    let token = self.google_token(audience).await?;
                    *answered.lock() = Some(token.0.clone());
                    Ok::<_, Error>(token)
                };
                match self.google.get(&audience.to_owned(), &fetch).await {
                    Ok((token, _)) => Ok(Some(token)),
                    // Python hands on the token the metadata server answered whatever its `exp`
                    // says, so one that reads as expired is passed on and not held.
                    Err(litellm_credential_refresh::Error::Expired) => Ok(answered.into_inner()),
                    Err(litellm_credential_refresh::Error::Source(error)) => Err(error),
                }
            }
        }
    }

    async fn github_token(
        &self,
        url: &str,
        authorization: &str,
        audience: &str,
    ) -> Result<Token, GithubAnswer> {
        #[derive(Deserialize)]
        struct Answer {
            value: Option<SecretValue>,
        }
        let response = self
            .client
            .get(url)
            .timeout(REQUEST_TIMEOUT)
            .query(&[("audience", audience)])
            .bearer_auth(authorization)
            .header("Accept", "application/json; api-version=2.0")
            .send()
            .await
            .map_err(|error| GithubAnswer::Failed(Error::OidcHttp(error.into())))?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(GithubAnswer::Failed(Error::OidcStatus(
                response.status().as_u16(),
            )));
        }
        let answer: Answer = response
            .json()
            .await
            .map_err(|error| GithubAnswer::Failed(Error::OidcResponse(error.into())))?;
        let token = answer.value.ok_or(GithubAnswer::NoToken)?;
        Ok((token, Some(self.github.now() + GITHUB_TOKEN_TTL)))
    }

    async fn google_token(&self, audience: &str) -> Result<Token, Error> {
        let response = self
            .client
            .get(self.google_identity_endpoint.clone())
            .timeout(REQUEST_TIMEOUT)
            .query(&[("audience", audience)])
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|error| Error::OidcHttp(error.into()))?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(Error::OidcStatus(response.status().as_u16()));
        }
        let token = response
            .text()
            .await
            .map_err(|error| Error::OidcResponse(error.into()))?;
        let longest = self.google.now() + GOOGLE_TOKEN_LONGEST_LIFE;
        let expires_at = oidc_token_expiry(&token).map(|expiry| expiry.min(longest));
        Ok((SecretValue::new(token), expires_at))
    }
}

fn required_env(environment: &dyn Lookup, name: &str) -> Result<String, Error> {
    environment.get(name).ok_or(Error::MissingEnvironment)
}

async fn read_file(path: &str) -> Result<SecretValue, Error> {
    tokio::fs::read_to_string(path)
        .await
        .map(|value| SecretValue::new(value.replace("\r\n", "\n").replace('\r', "\n")))
        .map_err(Error::OidcFile)
}

async fn read_allowed_file(
    path: &str,
    environment: &(dyn Lookup + Sync),
) -> Result<SecretValue, Error> {
    if !Path::new(path).is_absolute() {
        return Err(Error::UnsafeOidcPath);
    }
    let resolved = tokio::fs::canonicalize(path)
        .await
        .map_err(Error::OidcFile)?;
    let allowed = environment
        .get(OIDC_ALLOWED_CREDENTIAL_DIRS)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_CREDENTIAL_DIRS.into());
    for directory in allowed.split(',').map(str::trim).filter(|d| !d.is_empty()) {
        if let Ok(directory) = tokio::fs::canonicalize(directory).await
            && resolved.starts_with(directory)
        {
            return tokio::fs::read_to_string(&resolved)
                .await
                .map(|value| SecretValue::new(value.replace("\r\n", "\n").replace('\r', "\n")))
                .map_err(Error::OidcFile);
        }
    }
    Err(Error::UnsafeOidcPath)
}

/// The `exp` claim of a JWT, or `None` when the token is not a JWT or its `exp` cannot be read.
fn oidc_token_expiry(token: &str) -> Option<SystemTime> {
    let segments: Vec<_> = token.split('.').collect();
    let [_, payload, _] = segments.as_slice() else {
        return None;
    };
    let decoded = URL_SAFE_NO_PAD.decode(payload.trim_end_matches('=')).ok()?;
    let claims = serde_json::from_slice::<OidcTokenClaims>(&decoded).ok()?;
    let seconds = claims.exp.and_then(NumericDate::seconds)?.trunc().max(0.0);
    UNIX_EPOCH.checked_add(Duration::try_from_secs_f64(seconds).ok()?)
}
