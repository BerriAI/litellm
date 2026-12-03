//! An external account whose `credential_source` is AWS, with its GetCallerIdentity subject token
//! signed by LiteLLM's AWS signer in the fips build. Google's Rust SDK (`google_cloud_auth` 1.16)
//! signs that request with RustCrypto, outside the FIPS module, and takes no other signer. This
//! module resolves the region and the AWS credentials as the SDK's `aws_sourced` does and signs
//! the same request. The STS exchange and any impersonation run as they do for a file source.
//! Delete it once the SDK signs through a FIPS module.

use std::{collections::BTreeMap, sync::Arc, time::SystemTime};

use google_cloud_auth::credentials::{
    impersonated,
    subject_token::{self, SubjectToken, SubjectTokenProvider},
};
use http::{
    HeaderMap, HeaderName, HeaderValue,
    header::{AUTHORIZATION, HOST},
};
use litellm_auth_aws::{Credentials, SigningScope, sign_headers};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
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

const DEFAULT_VERIFICATION_URL: &str =
    "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15";
const TARGET_RESOURCE: &str = "x-goog-cloud-target-resource";
const IMDSV2_TOKEN: &str = "x-aws-ec2-metadata-token";
const IMDSV2_TOKEN_TTL: &str = "x-aws-ec2-metadata-token-ttl-seconds";
const IMDSV2_TOKEN_TTL_SECONDS: &str = "21600";

/// An AWS `credential_source`, typed as the SDK's `CredentialSourceFile::Aws` types it, so it
/// parses exactly when the SDK would build an AWS source from it.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct AwsSource {
    #[expect(
        dead_code,
        reason = "parsed only so it is required as the SDK requires it"
    )]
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
        environment: environment.clone(),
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
    let principal = target_principal(url).filter(|_| legacy::sdk_impersonates_at(url));
    Some(
        match (principal, &account.service_account_impersonation_url) {
            (Some(principal), None) => {
                impersonated_by_sdk(account, principal, impersonated.delegates, &environment)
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
    environment: &Arc<dyn GoogleEnvironment>,
) -> Result<Arc<dyn GcpTokenSource>, GoogleLoginFailure> {
    let unusable = PythonException::DefaultCredentials;
    let info = account.to_info();
    let subject = SignedCallerIdentity {
        source: account.credential_source,
        audience: account.audience,
        environment: environment.clone(),
    };
    let source = programmatic(&info, subject, unusable)?
        .with_scopes([CLOUD_PLATFORM_SCOPE])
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
/// the source resolves.
struct SignedCallerIdentity {
    source: AwsSource,
    audience: String,
    environment: Arc<dyn GoogleEnvironment>,
}

impl std::fmt::Debug for SignedCallerIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SignedCallerIdentity")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

/// The failure main reports when Google's SDK cannot build the subject token.
fn refresh_failed() -> GoogleLoginFailure {
    GoogleLoginFailure::new(PythonException::Refresh, REFRESH_FAILED)
}

/// An AWS security credentials document the metadata server answers.
#[derive(Deserialize)]
struct MetadataCredentials {
    #[serde(rename = "AccessKeyId")]
    access_key_id: String,
    #[serde(rename = "SecretAccessKey")]
    secret_access_key: String,
    #[serde(rename = "Token")]
    token: Option<String>,
}

/// The signed request, as the SDK serializes it into the subject token.
#[derive(Serialize)]
struct SignedRequest<'a> {
    url: &'a str,
    method: &'a str,
    headers: Vec<SignedHeader>,
    body: &'a str,
}

#[derive(Serialize)]
struct SignedHeader {
    key: String,
    value: String,
}

impl SignedCallerIdentity {
    /// A failed request to the metadata server, reported as main reports it from the SDK.
    fn request_failed(&self, error: reqwest::Error) -> GoogleLoginFailure {
        GoogleLoginFailure::token(&error, &*self.environment)
    }

    /// The text of the metadata server's answer at `url`, with the IMDSv2 `token` when there is
    /// one.
    async fn fetch_metadata(
        &self,
        url: &str,
        token: Option<&str>,
    ) -> Result<String, GoogleLoginFailure> {
        let request = self.environment.http_client(url, None)?.get(url);
        let request = match token {
            Some(token) => request.header(IMDSV2_TOKEN, token),
            None => request,
        };
        let response = request
            .send()
            .await
            .map_err(|error| self.request_failed(error))?;
        if !response.status().is_success() {
            return Err(refresh_failed());
        }
        response
            .text()
            .await
            .map_err(|error| self.request_failed(error))
    }

    /// The IMDSv2 session token, when the source names its URL.
    async fn fetch_imdsv2_token(&self) -> Result<Option<String>, GoogleLoginFailure> {
        let Some(url) = &self.source.imdsv2_session_token_url else {
            return Ok(None);
        };
        let response = self
            .environment
            .http_client(url, None)?
            .put(url)
            .header(IMDSV2_TOKEN_TTL, IMDSV2_TOKEN_TTL_SECONDS)
            .send()
            .await
            .map_err(|error| self.request_failed(error))?;
        if !response.status().is_success() {
            return Err(refresh_failed());
        }
        response
            .text()
            .await
            .map(Some)
            .map_err(|error| self.request_failed(error))
    }

    /// `AWS_REGION`, else `AWS_DEFAULT_REGION`, else the region of the zone at `region_url`.
    async fn resolve_region(&self, token: Option<&str>) -> Result<String, GoogleLoginFailure> {
        if let Some(region) = ["AWS_REGION", "AWS_DEFAULT_REGION"]
            .into_iter()
            .find_map(|name| self.environment.os_env(name))
        {
            return Ok(region);
        }
        let Some(url) = &self.source.region_url else {
            return Err(refresh_failed());
        };
        let zone = self.fetch_metadata(url, token).await?;
        parse_region_from_zone(&zone).ok_or_else(refresh_failed)
    }

    /// `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, else the role credentials at `url`.
    async fn resolve_credentials(
        &self,
        token: Option<&str>,
    ) -> Result<Credentials, GoogleLoginFailure> {
        let env = |name| self.environment.os_env(name);
        if let (Some(key), Some(secret)) = (env("AWS_ACCESS_KEY_ID"), env("AWS_SECRET_ACCESS_KEY"))
        {
            return Ok(Credentials::new(
                key,
                secret,
                env("AWS_SESSION_TOKEN"),
                None,
                "environment",
            ));
        }
        let Some(url) = &self.source.url else {
            return Err(refresh_failed());
        };
        let role = self.fetch_metadata(url, token).await?;
        let role_url = format!("{}/{}", url.trim_end_matches('/'), role.trim());
        let role: MetadataCredentials =
            serde_json::from_str(&self.fetch_metadata(&role_url, token).await?)
                .map_err(|_| refresh_failed())?;
        Ok(Credentials::new(
            role.access_key_id,
            role.secret_access_key,
            role.token,
            None,
            "metadata",
        ))
    }
}

/// The region of an availability zone (`us-east-1d` is in `us-east-1`), as the SDK reads it:
/// a name that does not end in a letter after a digit is taken as the region itself.
fn parse_region_from_zone(zone: &str) -> Option<String> {
    let zone = zone.trim();
    let region = zone
        .strip_suffix(|last: char| last.is_ascii_alphabetic())
        .filter(|region| region.ends_with(|last: char| last.is_ascii_digit()))
        .unwrap_or(zone);
    (!region.is_empty()).then(|| region.to_owned())
}

/// The GetCallerIdentity URL the source verifies at, as the SDK resolves it.
fn resolve_verification_url(
    template: Option<&str>,
    region: &str,
) -> Result<url::Url, GoogleLoginFailure> {
    let url = template
        .unwrap_or(DEFAULT_VERIFICATION_URL)
        .replace("{region}", region);
    let url = match url.starts_with("http") {
        true => url,
        false => format!("https://{url}"),
    };
    url::Url::parse(&url)
        .ok()
        .filter(|url| url.host_str().is_some())
        .ok_or_else(refresh_failed)
}

/// The subject token: the POST to `url`, with the host and the target resource signed by
/// LiteLLM's AWS signer, serialized as the SDK serializes it and form-encoded.
fn sign_caller_identity_request(
    url: &url::Url,
    region: &str,
    credentials: &Credentials,
    audience: &str,
    time: SystemTime,
) -> Result<String, GoogleLoginFailure> {
    let header = |value: &str| HeaderValue::from_str(value).map_err(|_| refresh_failed());
    let signed = HeaderMap::from_iter([
        (HOST, header(url.host_str().unwrap_or_default())?),
        (HeaderName::from_static(TARGET_RESOURCE), header(audience)?),
    ]);
    let added = sign_headers(
        "POST",
        url.as_str(),
        &[],
        &signed,
        SigningScope {
            region,
            service: "sts",
            credentials,
            time,
        },
    )
    .map_err(|_| refresh_failed())?;
    let text = |value: &HeaderValue| value.to_str().unwrap_or_default().to_owned();
    let sorted: BTreeMap<String, String> = signed
        .iter()
        .chain(added.iter())
        .filter(|(name, _)| **name != AUTHORIZATION)
        .map(|(name, value)| (name.as_str().to_owned(), text(value)))
        .collect();
    let headers = sorted
        .into_iter()
        .map(|(key, value)| SignedHeader { key, value })
        .chain(added.get(AUTHORIZATION).map(|value| SignedHeader {
            key: "Authorization".into(),
            value: text(value),
        }))
        .collect();
    let request = serde_json::to_string(&SignedRequest {
        url: url.as_str(),
        method: "POST",
        headers,
        body: "",
    })
    .map_err(|_| refresh_failed())?;
    Ok(url::form_urlencoded::byte_serialize(request.as_bytes()).collect())
}

impl SubjectTokenProvider for SignedCallerIdentity {
    type Error = GoogleLoginFailure;

    async fn subject_token(&self) -> Result<SubjectToken, GoogleLoginFailure> {
        let token = self.fetch_imdsv2_token().await?;
        let region = self.resolve_region(token.as_deref()).await?;
        let credentials = self.resolve_credentials(token.as_deref()).await?;
        let url = resolve_verification_url(
            self.source.regional_cred_verification_url.as_deref(),
            &region,
        )?;
        sign_caller_identity_request(
            &url,
            &region,
            &credentials,
            &self.audience,
            SystemTime::now(),
        )
        .map(|token| subject_token::Builder::new(token).build())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use aws_lc_rs::{digest, hmac};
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

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn mac(key: &[u8], data: &str) -> Vec<u8> {
        hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, key), data.as_bytes())
            .as_ref()
            .to_vec()
    }

    /// The Authorization header Google's Rust SDK's `aws_sourced` computes for the request.
    fn sdk_authorization(host: &str, date: &str, token: &str) -> String {
        let signed = "host;x-amz-date;x-amz-security-token;x-goog-cloud-target-resource";
        let canonical = format!(
            "POST\n/\nAction=GetCallerIdentity&Version=2011-06-15\nhost:{host}\nx-amz-date:{date}\nx-amz-security-token:{token}\n{TARGET_RESOURCE}:{AUDIENCE}\n\n{signed}\n{}",
            hex(digest::digest(&digest::SHA256, b"").as_ref())
        );
        let scope = format!("{}/us-east-1/sts/aws4_request", &date[..8]);
        let to_sign = format!(
            "AWS4-HMAC-SHA256\n{date}\n{scope}\n{}",
            hex(digest::digest(&digest::SHA256, canonical.as_bytes()).as_ref())
        );
        let key = [&date[..8], "us-east-1", "sts", "aws4_request"]
            .into_iter()
            .fold(b"AWS4secret".to_vec(), |key, part| mac(&key, part));
        format!(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/{scope}, SignedHeaders={signed}, Signature={}",
            hex(&mac(&key, &to_sign))
        )
    }

    #[rstest]
    fn the_subject_token_is_the_request_google_s_sdk_signs() {
        let credentials = Credentials::new(
            "AKIDEXAMPLE",
            "secret",
            Some("session".into()),
            None,
            "test",
        );
        let url = resolve_verification_url(None, "us-east-1").unwrap();

        let token = sign_caller_identity_request(
            &url,
            "us-east-1",
            &credentials,
            AUDIENCE,
            UNIX_EPOCH + Duration::from_secs(1_700_000_000),
        )
        .unwrap();

        let decoded: String = url::form_urlencoded::parse(format!("t={token}").as_bytes())
            .map(|(_, value)| value.into_owned())
            .collect();
        let request: Value = serde_json::from_str(&decoded).unwrap();
        let host = "sts.us-east-1.amazonaws.com";
        let date = "20231114T221320Z";
        assert_eq!(
            request,
            json!({
                "url": "https://sts.us-east-1.amazonaws.com/?Action=GetCallerIdentity&Version=2011-06-15",
                "method": "POST",
                "headers": [
                    {"key": "host", "value": host},
                    {"key": "x-amz-date", "value": date},
                    {"key": "x-amz-security-token", "value": "session"},
                    {"key": TARGET_RESOURCE, "value": AUDIENCE},
                    {"key": "Authorization", "value": sdk_authorization(host, date, "session")},
                ],
                "body": "",
            })
        );
    }

    #[rstest]
    #[case::zone("us-east-1a", Some("us-east-1"))]
    #[case::region("us-east-1", Some("us-east-1"))]
    #[case::gov_zone("us-gov-west-1a", Some("us-gov-west-1"))]
    #[case::trimmed("  us-east-1a  ", Some("us-east-1"))]
    #[case::empty("", None)]
    #[case::whitespace("   ", None)]
    #[case::short("a", Some("a"))]
    fn a_zone_is_read_as_the_sdk_reads_it(#[case] zone: &str, #[case] region: Option<&str>) {
        assert_eq!(parse_region_from_zone(zone).as_deref(), region);
    }

    #[rstest]
    #[case::sts_url_template(
        Some("sts.{region}.amazonaws.com"),
        "https://sts.eu-west-1.amazonaws.com/"
    )]
    #[case::default_url(
        None,
        "https://sts.eu-west-1.amazonaws.com/?Action=GetCallerIdentity&Version=2011-06-15"
    )]
    fn the_verification_url_is_resolved_as_the_sdk_resolves_it(
        #[case] template: Option<&str>,
        #[case] expected: &str,
    ) {
        assert_eq!(
            resolve_verification_url(template, "eu-west-1")
                .unwrap()
                .as_str(),
            expected
        );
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
