//! Backwards compatibility only, for the fips build: an external account whose
//! `credential_source` is AWS. Google's Rust SDK (`google_cloud_auth` 1.16) signs that source's
//! GetCallerIdentity request with RustCrypto, outside the FIPS module, and takes no other signer.
//! Here Apache reqsign (`reqsign-google` 4) reads the AWS region and credentials, signs the
//! request, exchanges it at Google's STS and impersonates the service account the account names,
//! with AWS-LC computing every digest and HMAC and LiteLLM's HTTP client sending every request.
//! An impersonated service account file whose source credentials are such an account
//! impersonates with this login as its source. Delete it once the SDK signs through a FIPS
//! module.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

use aws_lc_rs::{digest, hmac};
use bytes::Bytes;
use google_cloud_auth::credentials::{Credentials, impersonated};
use http::header::CONTENT_TYPE;
use litellm_secret_value::SecretValue;
use reqsign_core::{
    Context, Env, HttpSend, ProvideCredential, crypto::CryptoProvider, time::Timestamp,
};
use reqsign_google::StaticCredentialProvider;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    impersonation::{CustomImpersonation, sdk_calls},
    token::{Compat, CompatLogin, Granted, HeldToken},
};
use crate::google::{
    builders::build,
    credentials::target_principal,
    environment::GoogleEnvironment,
    failure::{EXCHANGE_REFUSED, GoogleLoginFailure, PythonException, REFRESH_FAILED},
};
use crate::{
    GcpTokenSource,
    constants::CLOUD_PLATFORM_SCOPE,
    identity::{SdkCredentials, SdkJson},
};

/// Google's Rust SDK's default `regional_cred_verification_url`.
const DEFAULT_VERIFICATION_URL: &str =
    "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15";
/// The content type of the STS token exchange, the only form reqsign posts on this path.
const FORM: &str = "application/x-www-form-urlencoded";
/// The AWS settings reqsign lists from the environment instead of reading them one by one.
const AWS_CREDENTIAL_VARIABLES: [&str; 3] = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
];

/// An AWS `credential_source`, typed as the SDK's `CredentialSourceFile::Aws` types it, so it
/// parses exactly when the SDK would build an AWS source from it.
#[derive(Deserialize)]
struct AwsSource {
    environment_id: String,
    region_url: Option<String>,
    url: Option<String>,
    regional_cred_verification_url: Option<String>,
    imdsv2_session_token_url: Option<String>,
}

/// An external account file, typed as the SDK's `ExternalAccountFile` types it, with an AWS
/// source.
#[derive(Deserialize)]
#[expect(
    dead_code,
    reason = "fields parsed only so they are typed as the SDK types them"
)]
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
    /// The account in `json` when its `type` is `external_account`, which the SDK builds by.
    fn parse_typed(json: &Value) -> Option<Self> {
        (json.get("type")?.as_str()? == "external_account")
            .then(|| Self::deserialize(json).ok())
            .flatten()
    }

    /// The account as reqsign reads it: the AWS source, with the verification URL the SDK
    /// defaults to, the STS exchange and the impersonation the SDK makes.
    fn for_reqsign(&self) -> String {
        let source = &self.credential_source;
        json!({
            "type": "external_account",
            "audience": self.audience,
            "subject_token_type": self.subject_token_type,
            "token_url": self.token_url,
            "service_account_impersonation_url": self.service_account_impersonation_url,
            "credential_source": {
                "environment_id": source.environment_id,
                "region_url": source.region_url,
                "url": source.url,
                "regional_cred_verification_url": source
                    .regional_cred_verification_url
                    .as_deref()
                    .unwrap_or(DEFAULT_VERIFICATION_URL),
                "imdsv2_session_token_url": source.imdsv2_session_token_url,
            },
        })
        .to_string()
    }
}

/// The login of the external account `sdk` holds when Google's Rust SDK would build it with an
/// AWS source.
pub(super) fn external_account(
    sdk: &SdkJson,
    environment: &Arc<dyn GoogleEnvironment>,
) -> Option<Arc<dyn GcpTokenSource>> {
    let account = AwsAccount::deserialize(&Value::Object(sdk.0.clone())).ok()?;
    Some(Arc::new(Compat(ReqsignLogin::new(
        &account,
        environment.clone(),
    ))))
}

/// The login a credentials file (`configured`) names when Google's Rust SDK would sign an AWS
/// request for it: an external account with an AWS source, or an impersonated service account
/// whose source credentials are one, impersonated as the SDK impersonates from the file.
pub(super) fn shared(
    configured: &Value,
    environment: Arc<dyn GoogleEnvironment>,
) -> Option<Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure>> {
    if let Some(account) = AwsAccount::parse_typed(configured) {
        return Some(Ok(Arc::new(Compat(ReqsignLogin::new(
            &account,
            environment,
        )))));
    }
    if configured.get("type")?.as_str()? != "impersonated_service_account" {
        return None;
    }
    let impersonated = ImpersonatedAccount::deserialize(configured).ok()?;
    let account = AwsAccount::parse_typed(&impersonated.source_credentials)?;
    let login = ReqsignLogin::new(&account, environment.clone());
    let url = impersonated.service_account_impersonation_url.as_str();
    Some(match target_principal(url).filter(|_| sdk_calls(url)) {
        Some(principal) => {
            let builder =
                impersonated::Builder::from_source_credentials(Credentials::from(Compat(login)))
                    .with_target_principal(principal);
            let builder = impersonated
                .delegates
                .into_iter()
                .fold(builder, |builder, delegates| {
                    builder.with_delegates(delegates)
                });
            build(
                SdkCredentials::ImpersonatedFrom(builder),
                PythonException::DefaultCredentials,
            )
        }
        None => Ok(Arc::new(Compat(Arc::new(
            CustomImpersonation::new(Arc::new(Compat(login)), url, None, environment)
                .with_delegates(impersonated.delegates),
        )))),
    })
}

/// An AWS-sourced external account's login through reqsign: the account as reqsign reads it,
/// the token it granted last, and the machine whose environment and HTTP client it uses.
struct ReqsignLogin {
    account: String,
    held: HeldToken,
    environment: Arc<dyn GoogleEnvironment>,
}

impl ReqsignLogin {
    fn new(account: &AwsAccount, environment: Arc<dyn GoogleEnvironment>) -> Arc<Self> {
        Arc::new(Self {
            account: account.for_reqsign(),
            held: HeldToken::default(),
            environment,
        })
    }

    /// One login by reqsign, failed as the google-auth exception main's failure maps to: a
    /// `TransportError` when an endpoint cannot be reached, an `OAuthError` when STS refuses the
    /// exchange, else a `RefreshError`.
    async fn exchange(&self) -> Result<Granted, GoogleLoginFailure> {
        let sender = Sender {
            environment: self.environment.clone(),
            failure: Arc::default(),
        };
        let context = Context::new()
            .with_crypto(AwsLc)
            .with_env(Environment(self.environment.clone()))
            .with_http_send(sender.clone());
        let provided = StaticCredentialProvider::new(self.account.as_str())
            .with_scope(CLOUD_PLATFORM_SCOPE)
            .provide_credential(&context)
            .await;
        let token = provided
            .ok()
            .flatten()
            .and_then(|credential| credential.token);
        let Some(token) = token else {
            return Err(sender.first_failure().unwrap_or_else(|| {
                GoogleLoginFailure::new(PythonException::Refresh, REFRESH_FAILED)
            }));
        };
        let now = Timestamp::now().as_second();
        Ok(Granted {
            access_token: token.access_token,
            expires_in: token
                .expires_at
                .map(|at| u64::try_from(at.as_second() - now).unwrap_or_default()),
            refresh_token: None,
        })
    }
}

impl CompatLogin for ReqsignLogin {
    async fn fetch_token(&self) -> Result<SecretValue, GoogleLoginFailure> {
        self.held.get_or_fetch(self.exchange()).await
    }
}

/// reqsign's requests, each sent through the client the login's environment configures for its
/// URL, as google-auth's `requests` sends them. It keeps the failure google-auth would raise when
/// an endpoint cannot be reached or STS refuses the exchange, since reqsign's errors drop it.
#[derive(Clone)]
struct Sender {
    environment: Arc<dyn GoogleEnvironment>,
    failure: Arc<Mutex<Option<GoogleLoginFailure>>>,
}

impl std::fmt::Debug for Sender {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sender").finish_non_exhaustive()
    }
}

impl Sender {
    /// The first failure a request of this login met.
    fn first_failure(&self) -> Option<GoogleLoginFailure> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    async fn send(
        &self,
        request: http::Request<Bytes>,
    ) -> Result<http::Response<Bytes>, GoogleLoginFailure> {
        let unreachable =
            |error: reqwest::Error| GoogleLoginFailure::token(&error, &*self.environment);
        let exchange = request
            .headers()
            .get(CONTENT_TYPE)
            .is_some_and(|kind| kind == FORM);
        let client = self
            .environment
            .http_client(&request.uri().to_string(), None)?;
        let request = reqwest::Request::try_from(request).map_err(unreachable)?;
        let response = client.execute(request).await.map_err(unreachable)?;
        let status = response.status();
        if exchange && status != http::StatusCode::OK {
            return Err(GoogleLoginFailure::new(
                PythonException::OAuth,
                EXCHANGE_REFUSED,
            ));
        }
        let headers = response.headers().clone();
        let mut answer = http::Response::new(response.bytes().await.map_err(unreachable)?);
        *answer.status_mut() = status;
        *answer.headers_mut() = headers;
        Ok(answer)
    }
}

impl HttpSend for Sender {
    async fn http_send(
        &self,
        request: http::Request<Bytes>,
    ) -> reqsign_core::Result<http::Response<Bytes>> {
        self.send(request).await.map_err(|failure| {
            let error = reqsign_core::Error::unexpected(failure.message.clone());
            self.failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(failure);
            error
        })
    }
}

/// The login's environment as reqsign reads it: `os.environ`, which google-auth reads.
struct Environment(Arc<dyn GoogleEnvironment>);

impl std::fmt::Debug for Environment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Environment").finish_non_exhaustive()
    }
}

impl Env for Environment {
    fn var(&self, key: &str) -> Option<String> {
        self.0.os_env(key)
    }

    /// reqsign lists the environment only to read AWS's credential variables.
    fn vars(&self) -> HashMap<String, String> {
        AWS_CREDENTIAL_VARIABLES
            .into_iter()
            .filter_map(|name| Some((name.to_owned(), self.0.os_env(name)?)))
            .collect()
    }

    fn home_dir(&self) -> Option<PathBuf> {
        None
    }
}

/// The digests and HMACs reqsign's AWS signer asks for, computed by AWS-LC, which the fips build
/// runs as its FIPS module. Nothing on this path asks for SHA-1, so it is refused.
#[derive(Debug)]
struct AwsLc;

fn refused(primitive: &str) -> reqsign_core::Error {
    reqsign_core::Error::config_invalid(format!("the fips build does not compute {primitive}"))
}

fn fixed<const N: usize>(bytes: &[u8]) -> reqsign_core::Result<[u8; N]> {
    bytes
        .try_into()
        .map_err(|_| reqsign_core::Error::unexpected("AWS-LC answered an unexpected length"))
}

impl CryptoProvider for AwsLc {
    fn sha1(&self, _input: &[u8]) -> reqsign_core::Result<[u8; 20]> {
        Err(refused("SHA-1"))
    }

    fn sha256(&self, input: &[u8]) -> reqsign_core::Result<[u8; 32]> {
        fixed(digest::digest(&digest::SHA256, input).as_ref())
    }

    fn hmac_sha1(&self, _key: &[u8], _input: &[u8]) -> reqsign_core::Result<[u8; 20]> {
        Err(refused("HMAC-SHA-1"))
    }

    fn hmac_sha256(&self, key: &[u8], input: &[u8]) -> reqsign_core::Result<[u8; 32]> {
        fixed(hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, key), input).as_ref())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::google::environment::SystemGoogleEnvironment;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[rstest]
    #[case::sha256_abc(AwsLc.sha256(b"abc").unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")]
    #[case::sha256_empty(AwsLc.sha256(b"").unwrap(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")]
    #[case::hmac_sha256_rfc4231_case_2(
        AwsLc.hmac_sha256(b"Jefe", b"what do ya want for nothing?").unwrap(),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )]
    fn aws_lc_computes_the_known_answers(#[case] computed: [u8; 32], #[case] expected: &str) {
        assert_eq!(hex(&computed), expected);
    }

    #[rstest]
    #[case::sha1(AwsLc.sha1(b"abc").map(|_| ()))]
    #[case::hmac_sha1(AwsLc.hmac_sha1(b"key", b"abc").map(|_| ()))]
    #[case::md5(AwsLc.md5(b"abc").map(|_| ()))]
    fn aws_lc_refuses_what_aws_signing_never_asks_for(#[case] computed: reqsign_core::Result<()>) {
        assert_eq!(
            computed.unwrap_err().kind(),
            reqsign_core::ErrorKind::ConfigInvalid
        );
    }

    #[rstest]
    fn the_fips_build_runs_aws_lc_as_its_fips_module() {
        assert!(aws_lc_rs::try_fips_mode().is_ok());
    }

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
    #[case::impersonated_through_delegates(impersonating(aws(), json!(["d@p.iam.gserviceaccount.com"])), true)]
    #[case::mistyped_aws_field(account(json!({"environment_id": "aws1", "region_url": 5})), false)]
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
    async fn only_a_login_google_s_sdk_would_sign_as_aws_goes_to_reqsign(
        #[case] configured: Value,
        #[case] signed: bool,
    ) {
        let loaded = shared(&configured, Arc::new(SystemGoogleEnvironment));
        assert_eq!(loaded.is_some(), signed);
        assert!(loaded.is_none_or(|loaded| loaded.is_ok()));
    }

    #[rstest]
    #[case::sdk_default_verification_url(aws(), DEFAULT_VERIFICATION_URL, Value::Null)]
    #[case::named_verification_url(
        {
            let mut account = aws();
            account["credential_source"]["regional_cred_verification_url"] = "https://sts.{region}.amazonaws.com".into();
            account["service_account_impersonation_url"] = "https://iam.example/sa:generateAccessToken".into();
            account
        },
        "https://sts.{region}.amazonaws.com",
        json!("https://iam.example/sa:generateAccessToken")
    )]
    fn reqsign_reads_the_source_the_sdk_would_and_no_client_settings(
        #[case] configured: Value,
        #[case] verification_url: &str,
        #[case] impersonation_url: Value,
    ) {
        let mut configured = configured;
        configured["client_id"] = "client".into();
        configured["client_secret"] = "secret".into();
        let account = AwsAccount::parse_typed(&configured).unwrap();

        let read: Value = serde_json::from_str(&account.for_reqsign()).unwrap();

        assert_eq!(
            read,
            json!({
                "type": "external_account",
                "audience": AUDIENCE,
                "subject_token_type": "urn:ietf:params:aws:token-type:aws4_request",
                "token_url": "https://sts.googleapis.com/v1/token",
                "service_account_impersonation_url": impersonation_url,
                "credential_source": {
                    "environment_id": "aws1",
                    "region_url": "http://169.254.169.254/latest/meta-data/placement/availability-zone",
                    "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials",
                    "regional_cred_verification_url": verification_url,
                    "imdsv2_session_token_url": null,
                },
            })
        );
    }
}
