//! Backwards compatibility only, for the fips build: the subject token of an external account
//! whose `credential_source` is AWS. Google's Rust SDK (`google_cloud_auth` 1.16) signs that
//! token's GetCallerIdentity request with RustCrypto, outside the FIPS module, and takes no other
//! signer. Here the AWS region and keys are read as the SDK reads them, Apache reqsign's SigV4
//! signer signs the request with AWS-LC computing every digest and HMAC, and the token is
//! serialized as the SDK serializes it. The SDK still makes the STS exchange and impersonates.
//! Delete it once the SDK signs through a FIPS module.

use std::{collections::BTreeMap, sync::Arc};

use aws_lc_rs::{digest, hmac};
use google_cloud_auth::credentials::subject_token::{self, SubjectToken, SubjectTokenProvider};
use reqsign_aws_v4::{Credential, EMPTY_STRING_SHA256, RequestSigner};
use reqsign_core::{Context, SignRequest, crypto::CryptoProvider};
use reqwest::Method;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{impersonation::CustomImpersonation, token::Compat};
use crate::GcpTokenSource;
use crate::google::{
    builders::{build_sts_exchange, programmatic},
    credentials::{ExternalAccountInfo, ImpersonationOptions},
    environment::GoogleEnvironment,
    failure::{GoogleLoginFailure, PythonException, REFRESH_FAILED},
};
use crate::identity::SdkJson;

/// Google's Rust SDK's default `regional_cred_verification_url`.
const DEFAULT_VERIFICATION_URL: &str =
    "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15";
const IMDSV2_TTL_HEADER: &str = "x-aws-ec2-metadata-token-ttl-seconds";
/// The IMDSv2 session lifetime Google's Rust SDK asks for.
const IMDSV2_TTL_SECONDS: &str = "21600";
const IMDSV2_TOKEN_HEADER: &str = "x-aws-ec2-metadata-token";
const TARGET_RESOURCE_HEADER: &str = "x-goog-cloud-target-resource";
const PAYLOAD_HASH_HEADER: &str = "x-amz-content-sha256";

/// An AWS `credential_source`, typed as the SDK's `CredentialSourceFile::Aws` types it, so it
/// parses exactly when the SDK would build an AWS source from it.
#[derive(Clone, Deserialize)]
struct AwsSource {
    #[expect(dead_code, reason = "parsed only so it is typed as the SDK types it")]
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
    service_account_impersonation: Option<Value>,
    token_url: String,
    client_id: Option<String>,
    client_secret: Option<String>,
    #[expect(dead_code, reason = "parsed only so it is typed as the SDK types it")]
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

    /// The account as a credentials file's login reads it.
    fn info(&self) -> ExternalAccountInfo {
        ExternalAccountInfo {
            audience: Some(self.audience.clone()),
            subject_token_type: Some(self.subject_token_type.clone()),
            token_url: Some(self.token_url.clone()),
            service_account_impersonation_url: self.service_account_impersonation_url.clone(),
            service_account_impersonation: self
                .service_account_impersonation
                .clone()
                .and_then(|options| ImpersonationOptions::deserialize(options).ok()),
            client_id: self.client_id.clone(),
            client_secret: self.client_secret.clone(),
            workforce_pool_user_project: self.workforce_pool_user_project.clone(),
            universe_domain: self.universe_domain.clone(),
            ..ExternalAccountInfo::default()
        }
    }

    fn subject_token(&self, environment: &Arc<dyn GoogleEnvironment>) -> AwsSubjectToken {
        AwsSubjectToken {
            source: self.credential_source.clone(),
            audience: self.audience.clone(),
            environment: environment.clone(),
        }
    }

    /// The STS exchange and any impersonation the account names, as a credentials file's login
    /// makes them.
    fn login(
        &self,
        environment: &Arc<dyn GoogleEnvironment>,
    ) -> Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure> {
        let info = self.info();
        let exception = PythonException::DefaultCredentials;
        let builder = programmatic(&info, self.subject_token(environment), exception)?;
        build_sts_exchange(&info, builder, environment, exception)
    }
}

/// The subject token of the external account `sdk` holds when Google's Rust SDK would build it
/// with an AWS source.
pub(super) fn subject_token(
    sdk: &SdkJson,
    environment: &Arc<dyn GoogleEnvironment>,
) -> Option<AwsSubjectToken> {
    let account = AwsAccount::deserialize(&Value::Object(sdk.0.clone())).ok()?;
    Some(account.subject_token(environment))
}

/// The login a credentials file (`configured`) names when Google's Rust SDK would sign an AWS
/// request for it: an external account with an AWS source, or an impersonated service account
/// whose source credentials are one.
pub(super) fn shared(
    configured: &Value,
    environment: Arc<dyn GoogleEnvironment>,
) -> Option<Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure>> {
    if let Some(account) = AwsAccount::parse_typed(configured) {
        return Some(account.login(&environment));
    }
    if configured.get("type")?.as_str()? != "impersonated_service_account" {
        return None;
    }
    let impersonated = ImpersonatedAccount::deserialize(configured).ok()?;
    let account = AwsAccount::parse_typed(&impersonated.source_credentials)?;
    Some(account.login(&environment).map(|source| {
        Arc::new(Compat(Arc::new(
            CustomImpersonation::new(
                source,
                &impersonated.service_account_impersonation_url,
                None,
                environment,
            )
            .with_delegates(impersonated.delegates),
        ))) as Arc<dyn GcpTokenSource>
    }))
}

/// An AWS source's subject token: the AWS region and keys from the environment or AWS's metadata
/// server, and the audience the signed request names.
pub(crate) struct AwsSubjectToken {
    source: AwsSource,
    audience: String,
    environment: Arc<dyn GoogleEnvironment>,
}

impl std::fmt::Debug for AwsSubjectToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsSubjectToken").finish_non_exhaustive()
    }
}

/// AWS's metadata answer for a role's credentials.
#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct RoleCredentials {
    access_key_id: String,
    secret_access_key: String,
    token: Option<String>,
}

/// The signed GetCallerIdentity request, as the subject token serializes it.
#[derive(Serialize)]
struct SignedRequest<'a> {
    url: &'a str,
    method: &'a str,
    headers: Vec<SignedHeader<'a>>,
    body: &'a str,
}

#[derive(Serialize)]
struct SignedHeader<'a> {
    key: &'a str,
    value: &'a str,
}

fn refresh_failed() -> GoogleLoginFailure {
    GoogleLoginFailure::new(PythonException::Refresh, REFRESH_FAILED)
}

/// The region an availability zone such as `us-east-1a` is in, read as the SDK reads it.
fn region_of_zone(zone: &str) -> Option<&str> {
    let zone = zone.trim();
    let mut chars = zone.chars();
    match (chars.next_back(), chars.next_back()) {
        (None, _) => None,
        (Some(zone_letter), Some(digit))
            if zone_letter.is_ascii_alphabetic() && digit.is_ascii_digit() =>
        {
            Some(&zone[..zone.len() - 1])
        }
        _ => Some(zone),
    }
}

impl AwsSubjectToken {
    /// What AWS's metadata server answers at `url`, sent with `header` when there is one.
    async fn metadata(
        &self,
        method: Method,
        url: &str,
        header: Option<(&str, &str)>,
    ) -> Result<String, GoogleLoginFailure> {
        let unreachable =
            |error: reqwest::Error| GoogleLoginFailure::token(&error, &*self.environment);
        let request = self
            .environment
            .http_client(url, None)?
            .request(method, url);
        let response = header
            .into_iter()
            .fold(request, |request, (name, value)| {
                request.header(name, value)
            })
            .send()
            .await
            .map_err(unreachable)?;
        if !response.status().is_success() {
            return Err(refresh_failed());
        }
        response.text().await.map_err(unreachable)
    }

    async fn region(&self, session: Option<(&str, &str)>) -> Result<String, GoogleLoginFailure> {
        let env = |name| self.environment.os_env(name);
        if let Some(region) = env("AWS_REGION").or_else(|| env("AWS_DEFAULT_REGION")) {
            return Ok(region);
        }
        let url = self
            .source
            .region_url
            .as_deref()
            .ok_or_else(refresh_failed)?;
        let zone = self.metadata(Method::GET, url, session).await?;
        region_of_zone(&zone)
            .map(str::to_owned)
            .ok_or_else(refresh_failed)
    }

    async fn credential(
        &self,
        session: Option<(&str, &str)>,
    ) -> Result<Credential, GoogleLoginFailure> {
        let env = |name| self.environment.os_env(name);
        if let (Some(access_key_id), Some(secret_access_key)) =
            (env("AWS_ACCESS_KEY_ID"), env("AWS_SECRET_ACCESS_KEY"))
        {
            return Ok(Credential {
                access_key_id,
                secret_access_key,
                session_token: env("AWS_SESSION_TOKEN"),
                expires_in: None,
            });
        }
        let url = self.source.url.as_deref().ok_or_else(refresh_failed)?;
        let role = self.metadata(Method::GET, url, session).await?;
        let role_url = format!("{}/{}", url.trim_end_matches('/'), role.trim());
        let answer = self.metadata(Method::GET, &role_url, session).await?;
        let role: RoleCredentials = serde_json::from_str(&answer).map_err(|_| refresh_failed())?;
        Ok(Credential {
            access_key_id: role.access_key_id,
            secret_access_key: role.secret_access_key,
            session_token: role.token,
            expires_in: None,
        })
    }

    /// The GetCallerIdentity request for `region`, signed with `credential` by reqsign with
    /// AWS-LC over the empty body's hash, then serialized and URL-quoted as the SDK does it.
    async fn signed(
        &self,
        region: &str,
        credential: &Credential,
    ) -> Result<String, GoogleLoginFailure> {
        let template = self
            .source
            .regional_cred_verification_url
            .as_deref()
            .unwrap_or(DEFAULT_VERIFICATION_URL)
            .replace("{region}", region);
        let url = match template.starts_with("http") {
            true => template,
            false => format!("https://{template}"),
        };
        let url = url::Url::parse(&url)
            .ok()
            .filter(|url| url.host_str().is_some())
            .ok_or_else(refresh_failed)?;
        let (mut parts, ()) = http::Request::post(url.as_str())
            .header(TARGET_RESOURCE_HEADER, &self.audience)
            .header(PAYLOAD_HASH_HEADER, EMPTY_STRING_SHA256)
            .body(())
            .map_err(|_| refresh_failed())?
            .into_parts();
        RequestSigner::new("sts", region)
            .sign_request(
                &Context::new().with_crypto(AwsLc),
                &mut parts,
                Some(credential),
                None,
            )
            .await
            .map_err(|_| refresh_failed())?;
        let headers = parts
            .headers
            .iter()
            .map(|(name, value)| Some((name.as_str(), value.to_str().ok()?)))
            .collect::<Option<BTreeMap<_, _>>>()
            .ok_or_else(refresh_failed)?;
        let authorization = headers
            .get("authorization")
            .copied()
            .ok_or_else(refresh_failed)?;
        let request = SignedRequest {
            url: url.as_str(),
            method: "POST",
            headers: headers
                .iter()
                .filter(|(name, _)| **name != "authorization")
                .map(|(key, value)| SignedHeader { key, value })
                .chain([SignedHeader {
                    key: "Authorization",
                    value: authorization,
                }])
                .collect(),
            body: "",
        };
        let json = serde_json::to_string(&request).map_err(|_| refresh_failed())?;
        Ok(url::form_urlencoded::byte_serialize(json.as_bytes()).collect())
    }
}

impl SubjectTokenProvider for AwsSubjectToken {
    type Error = GoogleLoginFailure;

    async fn subject_token(&self) -> Result<SubjectToken, GoogleLoginFailure> {
        let session = match &self.source.imdsv2_session_token_url {
            Some(url) => Some(
                self.metadata(
                    Method::PUT,
                    url,
                    Some((IMDSV2_TTL_HEADER, IMDSV2_TTL_SECONDS)),
                )
                .await?,
            ),
            None => None,
        };
        let session = session.as_deref().map(|token| (IMDSV2_TOKEN_HEADER, token));
        let region = self.region(session).await?;
        let credential = self.credential(session).await?;
        let token = self.signed(&region, &credential).await?;
        Ok(subject_token::Builder::new(token).build())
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
    use serde_json::json;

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

    #[rstest]
    #[case::zone("us-east-1a", Some("us-east-1"))]
    #[case::padded_zone(" us-west-2b\n", Some("us-west-2"))]
    #[case::region("us-east-1", Some("us-east-1"))]
    #[case::no_digit_before_the_letter("local", Some("local"))]
    #[case::one_letter("a", Some("a"))]
    #[case::empty(" ", None)]
    fn a_zone_names_its_region_as_the_sdk_reads_it(
        #[case] zone: &str,
        #[case] region: Option<&str>,
    ) {
        assert_eq!(region_of_zone(zone), region);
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
}
