//! AWS credential chain and SigV4 signing.

use std::fmt;
use std::time::{Duration, SystemTime};

use aws_config::BehaviorVersion;
use aws_config::meta::region::RegionProviderChain;
use aws_config::sts::AssumeRoleProvider;
use aws_credential_types::Credentials;
use aws_credential_types::provider::{ProvideCredentials, SharedCredentialsProvider};
use aws_sigv4::http_request::{
    PayloadChecksumKind, PercentEncodingMode, SignableBody, SignableRequest, SignatureLocation,
    SigningParams, SigningSettings, UriPathNormalizationMode, sign,
};
use aws_sigv4::sign::v4;
use litellm_ports::provider::AwsSessionKeys;
use litellm_util::secret::SecretValue;
use tokio::sync::OnceCell;

use crate::CloudAuthError;
use crate::cache::{Fetched, TokenCache};
use crate::error::chain_message;

const SESSION_NAME: &str = "litellm-rust";
const STATIC_KEYS_PROVIDER: &str = "litellm-static-keys";
const S3_SERVICE: &str = "s3";

/// Inputs of `AwsAuth`.
///
/// Ambient host identity (no `static_keys`: environment, profile, IMDS, web identity) is for
/// operator global-scope configuration only. Tenant (Org-scope) credentials cannot reference
/// host identity (`litellm_domain::credential::validate_scope` enforces it), and callers must
/// never combine a tenant-supplied `role_arn` with ambient identity.
#[derive(Clone)]
pub struct AwsAuthConfig {
    /// Region of the STS and default-chain clients.
    pub region: String,
    /// `(access key id, secret access key, session token)`; absent means the default chain.
    pub static_keys: Option<(String, SecretValue, Option<SecretValue>)>,
    /// Role assumed through STS on top of the base credentials.
    pub role_arn: Option<String>,
    /// External id presented when assuming `role_arn`.
    pub external_id: Option<String>,
}

/// AWS credentials (static, default chain or assumed role) and a SigV4 signer.
pub struct AwsAuth {
    region: String,
    static_credentials: Option<Credentials>,
    role_arn: Option<String>,
    external_id: Option<String>,
    // Built on first use: loading the default chain is asynchronous.
    provider: OnceCell<SharedCredentialsProvider>,
    cache: TokenCache<Credentials>,
}

impl fmt::Debug for AwsAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsAuth")
            .field("region", &self.region)
            .field("static_keys", &self.static_credentials.is_some())
            .field("role_arn", &self.role_arn)
            .finish_non_exhaustive()
    }
}

fn credentials_error(message: &str) -> CloudAuthError {
    CloudAuthError::Credentials(message.to_owned())
}

/// `^[a-z0-9-]{1,32}$`: the region becomes part of the STS host name, so nothing else may
/// pass.
pub fn is_valid_region(region: &str) -> bool {
    (1..=32).contains(&region.len())
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Percent-encodes everything but the unreserved characters, so that `:` and `/` of a model id
/// or ARN stay inside one path segment.
pub fn encode_segment(segment: &str) -> String {
    segment
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(byte).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect()
}

/// An S3 object key as the path of a request URI, each `/` separated segment encoded once. The
/// signer for service `s3` signs the path as given, so the caller passes it encoded.
pub fn encode_s3_key(key: &str) -> String {
    key.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

impl AwsAuth {
    /// Validates `cfg`; no credentials are fetched until the first signature.
    pub fn new(cfg: AwsAuthConfig) -> Result<Self, CloudAuthError> {
        if !is_valid_region(&cfg.region) {
            return Err(credentials_error("region must match ^[a-z0-9-]{1,32}$"));
        }
        if cfg.external_id.is_some() && cfg.role_arn.is_none() {
            return Err(credentials_error("external_id requires role_arn"));
        }
        if cfg.role_arn.as_deref().is_some_and(str::is_empty) {
            return Err(credentials_error("role_arn is empty"));
        }
        let static_credentials = cfg
            .static_keys
            .map(|(access_key, secret, session_token)| {
                if access_key.is_empty() || secret.expose().is_empty() {
                    return Err(credentials_error("static access key or secret is empty"));
                }
                Ok(Credentials::new(
                    access_key,
                    secret.expose(),
                    session_token.map(|t| t.expose().to_owned()),
                    None,
                    STATIC_KEYS_PROVIDER,
                ))
            })
            .transpose()?;
        Ok(Self {
            region: cfg.region,
            static_credentials,
            role_arn: cfg.role_arn,
            external_id: cfg.external_id,
            provider: OnceCell::new(),
            cache: TokenCache::new(),
        })
    }

    /// Signs `req` for `service` in `region` with SigV4, adding the signature as headers.
    pub async fn sign(
        &self,
        req: &mut http::Request<bytes::Bytes>,
        service: &str,
        region: &str,
        at: SystemTime,
    ) -> Result<(), CloudAuthError> {
        self.sign_with(req, service, region, at, None).await
    }

    /// Signs `req`; with `presign_expiry` the signature goes into the query string and the
    /// request is valid for that long.
    pub(crate) async fn sign_with(
        &self,
        req: &mut http::Request<bytes::Bytes>,
        service: &str,
        region: &str,
        at: SystemTime,
        presign_expiry: Option<Duration>,
    ) -> Result<(), CloudAuthError> {
        if req.uri().host().is_none() {
            return Err(CloudAuthError::Sign(
                "request uri must be absolute".to_owned(),
            ));
        }
        let identity = self.credentials().await?.into();
        let mut settings = SigningSettings::default();
        if service == S3_SERVICE {
            settings.percent_encoding_mode = PercentEncodingMode::Single;
            settings.uri_path_normalization_mode = UriPathNormalizationMode::Disabled;
            settings.payload_checksum_kind = PayloadChecksumKind::XAmzSha256;
        }
        if let Some(expiry) = presign_expiry {
            settings.signature_location = SignatureLocation::QueryParams;
            settings.expires_in = Some(expiry);
        }
        let params = SigningParams::from(
            v4::SigningParams::builder()
                .identity(&identity)
                .region(region)
                .name(service)
                .time(at)
                .settings(settings)
                .build()
                .map_err(|e| CloudAuthError::Sign(chain_message(&e)))?,
        );
        let instructions = {
            let mut headers = Vec::with_capacity(req.headers().len());
            for (name, value) in req.headers() {
                let value = value
                    .to_str()
                    .map_err(|_| CloudAuthError::Sign("header value is not ascii".to_owned()))?;
                headers.push((name.as_str(), value));
            }
            let uri = req.uri().to_string();
            let signable = SignableRequest::new(
                req.method().as_str(),
                uri.as_str(),
                headers.into_iter(),
                SignableBody::Bytes(req.body()),
            )
            .map_err(|e| CloudAuthError::Sign(chain_message(&e)))?;
            sign(signable, &params)
                .map_err(|e| CloudAuthError::Sign(chain_message(&e)))?
                .into_parts()
                .0
        };
        instructions.apply_to_request_http1x(req);
        Ok(())
    }

    /// The keys `sign` signs with now (static keys, or the role assumed on top of the base
    /// identity), for a transport that signs its own event-stream messages.
    pub async fn session_keys(&self) -> Result<AwsSessionKeys, CloudAuthError> {
        let credentials = self.credentials().await?;
        Ok(AwsSessionKeys {
            access_key_id: credentials.access_key_id().to_owned(),
            secret_access_key: SecretValue::new(credentials.secret_access_key()),
            session_token: credentials.session_token().map(SecretValue::new),
            expires_at: credentials.expiry(),
        })
    }

    async fn credentials(&self) -> Result<Credentials, CloudAuthError> {
        if self.role_arn.is_none()
            && let Some(credentials) = &self.static_credentials
        {
            return Ok(credentials.clone());
        }
        self.cache
            .get_or_refresh(|| async {
                let provider = self.provider().await?;
                let credentials = provider
                    .provide_credentials()
                    .await
                    .map_err(|e| CloudAuthError::Credentials(chain_message(&e)))?;
                let expires_at = credentials
                    .expiry()
                    .map(jiff::Timestamp::try_from)
                    .transpose()
                    .map_err(|_| credentials_error("credential expiry is out of range"))?;
                Ok(Fetched {
                    value: credentials,
                    issued_at: jiff::Timestamp::now(),
                    expires_at,
                })
            })
            .await
    }

    async fn provider(&self) -> Result<&SharedCredentialsProvider, CloudAuthError> {
        self.provider
            .get_or_try_init(|| async {
                let region =
                    RegionProviderChain::first_try(aws_config::Region::new(self.region.clone()));
                let mut loader = aws_config::defaults(BehaviorVersion::latest()).region(region);
                if let Some(credentials) = &self.static_credentials {
                    loader = loader.credentials_provider(credentials.clone());
                }
                let sdk_config = loader.load().await;
                match &self.role_arn {
                    Some(role_arn) => {
                        let mut builder = AssumeRoleProvider::builder(role_arn)
                            .configure(&sdk_config)
                            .session_name(SESSION_NAME);
                        if let Some(external_id) = &self.external_id {
                            builder = builder.external_id(external_id);
                        }
                        Ok(SharedCredentialsProvider::new(builder.build().await))
                    }
                    None => sdk_config
                        .credentials_provider()
                        .ok_or_else(|| credentials_error("no aws credentials provider")),
                }
            })
            .await
    }
}
