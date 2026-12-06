//! Workload identity federation: the workload's own identity JWT, read from a file on every
//! exchange, is traded for a short-lived provider access token. The endpoints are the providers'
//! and fixed, so the JWT can only ever be sent to Anthropic or OpenAI.
//!
//! Sources, read 2026-11-14: platform.claude.com/docs/en/manage-claude/workload-identity-federation
//! and developers.openai.com/api/reference/workload-identity-federation.

use std::path::{Path, PathBuf};

use litellm_domain::credential::{WorkloadIdentityPayload, WorkloadProvider};
use litellm_util::secret::SecretValue;
use tokio::io::AsyncReadExt;
use url::Url;

use crate::CloudAuthError;
use crate::cache::TokenCache;
use crate::token_http::{TokenEgress, json_request, token_error};

pub const ANTHROPIC_FEDERATION_ENDPOINT: &str = "https://api.anthropic.com/v1/oauth/token";
pub const OPENAI_FEDERATION_ENDPOINT: &str = "https://auth.openai.com/oauth/token";
const ANTHROPIC_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const OPENAI_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const OPENAI_SUBJECT_TOKEN_TYPE: &str = "urn:ietf:params:oauth:token-type:jwt";
const MAX_IDENTITY_TOKEN_BYTES: u64 = 32 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FederationTarget {
    Anthropic {
        federation_rule_id: String,
        organization_id: String,
        service_account_id: String,
        workspace_id: Option<String>,
    },
    Openai {
        identity_provider_id: String,
        service_account_id: String,
    },
}

/// Why a workload identity credential is not served to a deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FederationRefusal {
    /// The credential or the deployment is an organization's: the identity JWT is the gateway
    /// host's own, which an organization never borrows.
    OrganizationOwned,
    /// The credential lacks an id the provider it federates with requires.
    Incomplete,
    /// The deployment's provider is not the one the credential federates with.
    OtherProvider,
}

impl FederationRefusal {
    pub fn reason(self) -> &'static str {
        match self {
            Self::OrganizationOwned => {
                "an organization's deployment cannot use the gateway host's workload identity"
            }
            Self::Incomplete => "a workload identity credential names an incomplete federation",
            Self::OtherProvider => "the credential kind is not served by this provider",
        }
    }
}

/// The federation and identity token file of a workload identity credential, for a deployment of
/// `deployment_provider`. `organization_owned` is whether the credential or the deployment is an
/// organization's; only a gateway-wide credential of a gateway-wide deployment is served, and
/// only to the provider the credential federates with.
pub fn federation_for(
    payload: WorkloadIdentityPayload,
    organization_owned: bool,
    deployment_provider: &str,
) -> Result<(FederationTarget, PathBuf), FederationRefusal> {
    if organization_owned {
        return Err(FederationRefusal::OrganizationOwned);
    }
    let token_file = PathBuf::from(payload.token_file);
    let target = match payload.provider {
        WorkloadProvider::Anthropic => FederationTarget::Anthropic {
            federation_rule_id: payload
                .federation_rule_id
                .ok_or(FederationRefusal::Incomplete)?,
            organization_id: payload
                .organization_id
                .ok_or(FederationRefusal::Incomplete)?,
            service_account_id: payload
                .service_account_id
                .ok_or(FederationRefusal::Incomplete)?,
            workspace_id: payload.workspace_id,
        },
        WorkloadProvider::Openai => FederationTarget::Openai {
            identity_provider_id: payload
                .identity_provider_id
                .ok_or(FederationRefusal::Incomplete)?,
            service_account_id: payload
                .service_account_id
                .ok_or(FederationRefusal::Incomplete)?,
        },
    };
    if target.provider() != deployment_provider {
        return Err(FederationRefusal::OtherProvider);
    }
    Ok((target, token_file))
}

impl FederationTarget {
    /// The id of the provider the federation's token is for (the Anthropic and OpenAI adapters'
    /// `PROVIDER_ID` and `OPENAI_ID`; this crate depends on neither, a test pins them together).
    pub fn provider(&self) -> &'static str {
        match self {
            Self::Anthropic { .. } => "anthropic",
            Self::Openai { .. } => "openai",
        }
    }

    fn endpoint(&self) -> &'static str {
        match self {
            Self::Anthropic { .. } => ANTHROPIC_FEDERATION_ENDPOINT,
            Self::Openai { .. } => OPENAI_FEDERATION_ENDPOINT,
        }
    }

    fn required_ids(&self) -> Vec<&str> {
        match self {
            Self::Anthropic {
                federation_rule_id,
                organization_id,
                service_account_id,
                ..
            } => vec![federation_rule_id, organization_id, service_account_id],
            Self::Openai {
                identity_provider_id,
                service_account_id,
            } => vec![identity_provider_id, service_account_id],
        }
    }

    fn body(&self, jwt: &str) -> serde_json::Value {
        match self {
            Self::Anthropic {
                federation_rule_id,
                organization_id,
                service_account_id,
                workspace_id,
            } => {
                let fields = [
                    ("grant_type", Some(ANTHROPIC_GRANT_TYPE)),
                    ("assertion", Some(jwt)),
                    ("federation_rule_id", Some(federation_rule_id.as_str())),
                    ("organization_id", Some(organization_id.as_str())),
                    ("service_account_id", Some(service_account_id.as_str())),
                    ("workspace_id", workspace_id.as_deref()),
                ];
                serde_json::Value::Object(
                    fields
                        .into_iter()
                        .filter_map(|(name, value)| Some((name.to_owned(), value?.into())))
                        .collect(),
                )
            }
            Self::Openai {
                identity_provider_id,
                service_account_id,
            } => serde_json::json!({
                "grant_type": OPENAI_GRANT_TYPE,
                "subject_token_type": OPENAI_SUBJECT_TOKEN_TYPE,
                "subject_token": jwt,
                "identity_provider_id": identity_provider_id,
                "service_account_id": service_account_id,
            }),
        }
    }
}

pub struct WorkloadIdentityAuth {
    egress: TokenEgress,
    target: FederationTarget,
    token_file: PathBuf,
    cache: TokenCache<SecretValue>,
}

impl std::fmt::Debug for WorkloadIdentityAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkloadIdentityAuth")
            .finish_non_exhaustive()
    }
}

impl WorkloadIdentityAuth {
    pub fn new(
        egress: TokenEgress,
        target: FederationTarget,
        token_file: PathBuf,
    ) -> Result<WorkloadIdentityAuth, CloudAuthError> {
        if !token_file.is_absolute() {
            return Err(token_error(
                "the identity token file must be an absolute path",
            ));
        }
        if target.required_ids().iter().any(|id| id.trim().is_empty()) {
            return Err(token_error("the federation target is incomplete"));
        }
        egress.check_endpoint(&endpoint_of(&target)?)?;
        Ok(WorkloadIdentityAuth {
            egress,
            target,
            token_file,
            cache: TokenCache::new(),
        })
    }

    pub async fn request(&self) -> Result<http::Request<bytes::Bytes>, CloudAuthError> {
        let jwt = read_identity_token(&self.token_file).await?;
        json_request(&endpoint_of(&self.target)?, &self.target.body(jwt.expose()))
    }

    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        self.cache
            .get_or_refresh(|| async {
                self.egress
                    .fetch("workload_identity", self.request().await?)
                    .await
            })
            .await
    }
}

fn endpoint_of(target: &FederationTarget) -> Result<Url, CloudAuthError> {
    Url::parse(target.endpoint()).map_err(|_| token_error("the token endpoint is not a url"))
}

async fn read_identity_token(path: &Path) -> Result<SecretValue, CloudAuthError> {
    let unreadable = || token_error("the identity token file cannot be read");
    let file = tokio::fs::File::open(path)
        .await
        .map_err(|_| unreadable())?;
    let mut raw = Vec::new();
    file.take(MAX_IDENTITY_TOKEN_BYTES + 1)
        .read_to_end(&mut raw)
        .await
        .map_err(|_| unreadable())?;
    if u64::try_from(raw.len()).map_or(true, |len| len > MAX_IDENTITY_TOKEN_BYTES) {
        return Err(token_error("the identity token file is too large"));
    }
    let text = String::from_utf8(raw).map_err(|_| token_error("the identity token is not text"))?;
    let jwt = text.trim();
    if jwt.is_empty() {
        return Err(token_error("the identity token file is empty"));
    }
    Ok(SecretValue::new(jwt))
}
