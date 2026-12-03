//! An external account whose `credential_source` is AWS, with its GetCallerIdentity subject token
//! signed by LiteLLM in the fips build. Google's Rust SDK (`google_cloud_auth` 1.16) signs that
//! request with RustCrypto, outside the FIPS module, and takes no other signer. Here the AWS
//! credentials come from the AWS default chain, as LiteLLM's Redis IAM login gets them,
//! and the request is signed as LiteLLM's explicit AWS login signs it. The STS exchange and any
//! impersonation run as they do for a file source. Delete it once the SDK signs through a FIPS
//! module.

use std::{sync::Arc, time::SystemTime};

use google_cloud_auth::credentials::{
    impersonated,
    subject_token::{self, SubjectToken, SubjectTokenProvider},
};
use litellm_auth_aws::{AwsAuthService, default_chain_region};
use serde::Deserialize;
use serde_json::Value;

use super::{
    adc::DEFAULT_UNIVERSE_DOMAIN,
    aws_subject_token::{CALLER_IDENTITY_URL, caller_identity_subject_token},
    builders::{build, build_sts_exchange, programmatic},
    credentials::{ExternalAccountInfo, target_principal},
    environment::{GoogleEnvironment, SystemGoogleEnvironment},
    failure::{GoogleLoginFailure, PythonException, REFRESH_FAILED, UNLOADABLE_CREDENTIALS},
    legacy,
};
use crate::{
    GcpTokenSource,
    constants::CLOUD_PLATFORM_SCOPE,
    identity::{SdkCredentials, SdkJson},
};

/// An AWS `credential_source`, typed as the SDK's `CredentialSourceFile::Aws` types it, so it
/// parses exactly when the SDK would build an AWS source from it. LiteLLM's AWS credential chain
/// finds the region and the credentials, so only the verification URL is read.
#[derive(Clone, Deserialize)]
#[expect(
    dead_code,
    reason = "fields parsed only so they are typed as the SDK types them"
)]
pub(crate) struct AwsSource {
    environment_id: String,
    region_url: Option<String>,
    url: Option<String>,
    regional_cred_verification_url: Option<String>,
    imdsv2_session_token_url: Option<String>,
}

/// An external account file, typed as the SDK's `ExternalAccountFile` types it, with an AWS
/// source.
#[derive(Deserialize)]
struct AwsAccount {
    audience: String,
    subject_token_type: String,
    service_account_impersonation_url: Option<String>,
    token_url: String,
    client_id: Option<String>,
    client_secret: Option<String>,
    scopes: Option<Vec<String>>,
    credential_source: AwsSource,
    workforce_pool_user_project: Option<String>,
    universe_domain: Option<String>,
}

/// An impersonated service account file, typed as the SDK's `ImpersonatedConfig` types it.
#[derive(Deserialize)]
#[expect(
    dead_code,
    reason = "fields parsed only so they are typed as the SDK types them"
)]
struct ImpersonatedAccount {
    service_account_impersonation_url: String,
    source_credentials: Value,
    delegates: Option<Vec<String>>,
    quota_project_id: Option<String>,
    scopes: Option<Vec<String>>,
    universe_domain: Option<String>,
}

impl AwsAccount {
    /// The account `json` holds when Google's Rust SDK would build it with an AWS source, in the
    /// fips build only.
    fn parse(json: &Value) -> Option<Self> {
        cfg!(feature = "fips")
            .then(|| Self::deserialize(json).ok())
            .flatten()
    }

    /// The account in `json` when its `type` is `external_account`, which the SDK builds by.
    fn parse_typed(json: &Value) -> Option<Self> {
        (json.get("type")?.as_str()? == "external_account")
            .then(|| Self::parse(json))
            .flatten()
    }

    fn to_info(&self) -> ExternalAccountInfo {
        ExternalAccountInfo {
            audience: Some(self.audience.clone()),
            subject_token_type: Some(self.subject_token_type.clone()),
            token_url: Some(self.token_url.clone()),
            service_account_impersonation_url: self.service_account_impersonation_url.clone(),
            client_id: self.client_id.clone(),
            client_secret: self.client_secret.clone(),
            workforce_pool_user_project: self.workforce_pool_user_project.clone(),
            universe_domain: self.universe_domain.clone(),
            ..ExternalAccountInfo::default()
        }
    }
}

/// The AWS source of the external account `sdk` holds, when the fips build signs its request.
pub(crate) fn parse_signed_source(sdk: &SdkJson) -> Option<AwsSource> {
    AwsAccount::parse(&Value::Object(sdk.0.clone())).map(|account| account.credential_source)
}

/// The external account `info` names, its AWS request signed by LiteLLM, refused as `unusable`
/// when it cannot be built.
pub(crate) fn load(
    info: &ExternalAccountInfo,
    source: AwsSource,
    environment: &Arc<dyn GoogleEnvironment>,
    unusable: PythonException,
) -> Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure> {
    let subject = SignedCallerIdentity {
        source,
        audience: info.audience.clone().unwrap_or_default(),
        aws: AwsAuthService::default(),
    };
    build_sts_exchange(
        info,
        programmatic(info, subject, unusable)?,
        environment,
        unusable,
    )
}

/// The credentials a credentials file (`configured`) names when Google's Rust SDK would sign an
/// AWS request for them, in the fips build only: an external account with an AWS source, or an
/// impersonated service account whose source credentials are one.
pub(crate) fn load_shared(
    configured: &Value,
) -> Option<Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure>> {
    let environment: Arc<dyn GoogleEnvironment> = Arc::new(SystemGoogleEnvironment);
    let login = |account: AwsAccount| {
        load(
            &account.to_info(),
            account.credential_source,
            &environment,
            PythonException::DefaultCredentials,
        )
    };
    if let Some(account) = AwsAccount::parse_typed(configured) {
        return Some(login(account));
    }
    if configured.get("type")?.as_str()? != "impersonated_service_account" {
        return None;
    }
    let impersonated = ImpersonatedAccount::deserialize(configured).ok()?;
    let account = AwsAccount::parse_typed(&impersonated.source_credentials)?;
    let url = impersonated.service_account_impersonation_url.as_str();
    let principal = target_principal(url)
        .filter(|_| legacy::sdk_impersonates_at(url))
        .filter(|_| {
            account
                .universe_domain
                .as_deref()
                .is_none_or(|domain| domain == DEFAULT_UNIVERSE_DOMAIN)
        });
    Some(
        match (principal, &account.service_account_impersonation_url) {
            (Some(principal), None) => {
                impersonated_by_sdk(account, principal, impersonated.delegates)
            }
            _ => login(account).map(|source| {
                legacy::impersonated_at(
                    source,
                    url,
                    impersonated.delegates,
                    None,
                    environment.clone(),
                )
            }),
        },
    )
}

/// `account` impersonating `principal` through `delegates`, by Google's Rust SDK as it
/// impersonates from a credentials file on its own host.
fn impersonated_by_sdk(
    account: AwsAccount,
    principal: &str,
    delegates: Option<Vec<String>>,
) -> Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure> {
    let unusable = PythonException::DefaultCredentials;
    let info = account.to_info();
    let scopes = account
        .scopes
        .filter(|scopes| !scopes.is_empty())
        .unwrap_or_else(|| vec![CLOUD_PLATFORM_SCOPE.to_owned()]);
    let subject = SignedCallerIdentity {
        source: account.credential_source,
        audience: account.audience,
        aws: AwsAuthService::default(),
    };
    let source = programmatic(&info, subject, unusable)?
        .with_scopes(scopes)
        .build()
        .map_err(|_| GoogleLoginFailure::new(unusable, UNLOADABLE_CREDENTIALS))?;
    let builder =
        impersonated::Builder::from_source_credentials(source).with_target_principal(principal);
    let builder = delegates.into_iter().fold(builder, |builder, delegates| {
        builder.with_delegates(delegates)
    });
    build(SdkCredentials::ImpersonatedFrom(builder), unusable)
}

/// The subject token of an AWS source: a GetCallerIdentity request signed with the credentials
/// LiteLLM's AWS credential chain finds in the region it finds.
struct SignedCallerIdentity {
    source: AwsSource,
    audience: String,
    aws: AwsAuthService,
}

impl std::fmt::Debug for SignedCallerIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SignedCallerIdentity")
            .finish_non_exhaustive()
    }
}

/// The failure main reports when Google's SDK cannot build the subject token.
fn refresh_failed() -> GoogleLoginFailure {
    GoogleLoginFailure::new(PythonException::Refresh, REFRESH_FAILED)
}

impl SubjectTokenProvider for SignedCallerIdentity {
    type Error = GoogleLoginFailure;

    async fn subject_token(&self) -> Result<SubjectToken, GoogleLoginFailure> {
        let region = default_chain_region().await.ok_or_else(refresh_failed)?;
        let credentials = self
            .aws
            .default_chain_credentials(&region)
            .await
            .map_err(|_| refresh_failed())?;
        let url = self
            .source
            .regional_cred_verification_url
            .as_deref()
            .unwrap_or(CALLER_IDENTITY_URL)
            .replace("{region}", &region);
        let url = match url.starts_with("http") {
            true => url,
            false => format!("https://{url}"),
        };
        caller_identity_subject_token(
            &credentials,
            &region,
            &url,
            &self.audience,
            SystemTime::now(),
        )
        .map(|token| subject_token::Builder::new(token).build())
        .map_err(|_| refresh_failed())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const AUDIENCE: &str =
        "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/aws";

    fn account(source: Value) -> Value {
        json!({
            "type": "external_account",
            "audience": AUDIENCE,
            "subject_token_type": "urn:ietf:params:aws:token-type:aws4_request",
            "token_url": "https://sts.googleapis.com/v1/token",
            "credential_source": source,
        })
    }

    fn aws() -> Value {
        account(json!({
            "environment_id": "aws1",
            "region_url": "http://169.254.169.254/latest/meta-data/placement/availability-zone",
            "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials",
        }))
    }

    fn impersonating(source: Value, delegates: Value) -> Value {
        json!({
            "type": "impersonated_service_account",
            "service_account_impersonation_url": "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
            "delegates": delegates,
            "source_credentials": source,
        })
    }

    #[rstest]
    #[case::external_account(aws(), true)]
    #[case::impersonated(impersonating(aws(), json!(null)), true)]
    #[case::impersonated_no_delegates(impersonating(aws(), json!([])), true)]
    #[case::mistyped_aws_field(account(json!({"environment_id": "aws1", "region_url": 5, "url": "http://127.0.0.1/subject"})), false)]
    #[case::null_environment_id(account(json!({"environment_id": null, "file": "/t"})), false)]
    #[case::no_token_url({
        let mut account = aws();
        account.as_object_mut().unwrap().remove("token_url");
        account
    }, false)]
    #[case::array(json!([aws()]), false)]
    #[case::authorized_user_with_stray_source({
        let mut account = aws();
        account["type"] = "authorized_user".into();
        account
    }, false)]
    #[case::impersonated_file_source(impersonating(account(json!({"file": "/t"})), json!(null)), false)]
    #[tokio::test]
    async fn only_a_login_google_s_sdk_would_sign_as_aws_is_signed_here(
        #[case] configured: Value,
        #[case] signed: bool,
    ) {
        assert_eq!(
            load_shared(&configured).is_some(),
            signed && cfg!(feature = "fips")
        );
    }
}
