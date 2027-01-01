use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

use aws_credential_types::provider::{SharedCredentialsProvider, error::CredentialsError};
use aws_smithy_runtime_api::client::http::SharedHttpClient;
use aws_types::os_shim_internal::{Env, Fs};
use litellm_secret_value::SecretValue;
use moka::{Expiry, future::Cache};
use std::{future::Future, pin::Pin, sync::Arc};

use aws_credential_types::Credentials;
use aws_credential_types::provider::ProvideCredentials;
use aws_sigv4::http_request::{
    PercentEncodingMode, SignableBody, SignableRequest, SignatureLocation, SigningInstructions,
    SigningParams, SigningSettings, UriPathNormalizationMode, sign,
};
use aws_sigv4::sign::v4;
use aws_smithy_runtime_api::client::identity::Identity;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

use litellm_auth_types::{AwsParams, AwsSessionTag, ParamSpec};
use litellm_llms_types::providers::bedrock::is_bedrock_region;

use super::constants::{
    AWS_ACCESS_KEY_ID, AWS_DEFAULT_REGION, AWS_EXTERNAL_ID, AWS_PROFILE_NAME, AWS_REGION,
    AWS_REGION_NAME, AWS_ROLE_ARN, AWS_ROLE_NAME, AWS_SECRET_ACCESS_KEY, AWS_SESSION_NAME,
    AWS_SESSION_TOKEN, AWS_SIGNED_HEADER_NAMES, AWS_STS_ENDPOINT, AWS_WEB_IDENTITY_TOKEN,
    AWS_WEB_IDENTITY_TOKEN_FILE, BEDROCK_SESSION_POLICY, DEFAULT_BEDROCK_REGION,
    DEFAULT_SESSION_NAME_PREFIX, SIGV4_COMPUTED_HEADER_NAMES, WEB_IDENTITY_SESSION_SECONDS,
};
use crate::error::{CredentialFlow, Error, SigningStage};
use crate::region::{session_region, sts_endpoint_region};

const CREDENTIAL_CACHE_TTL: Duration = Duration::from_secs(600);
const EXPIRY_BUFFER: Duration = Duration::from_secs(60);
/// How long credentials inside `EXPIRY_BUFFER` are reused before the provider is asked again.
/// Container providers such as EKS Pod Identity keep serving the same credentials until shortly
/// before they expire, so asking on every request in that window only adds load.
const NEAR_EXPIRY_RECHECK: Duration = Duration::from_secs(5);
const LONG_TERM_ACCESS_KEY_ID_PREFIX: &str = "AKIA";

pub type WebIdentityTokenFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Option<SecretValue>, litellm_error::Source>> + Send + 'a>>;

pub trait WebIdentityTokenSource: Send + Sync + std::fmt::Debug {
    fn web_identity_token<'a>(&'a self, reference: &'a str) -> WebIdentityTokenFuture<'a>;
}

#[derive(Clone)]
pub struct AwsAuthService {
    providers: Cache<AwsAuthConfig, SharedCredentialsProvider>,
    credentials: Cache<AwsAuthConfig, Credentials>,
    loader: Arc<dyn ProviderLoader>,
    env: Env,
    fs: Fs,
}

impl Default for AwsAuthService {
    fn default() -> Self {
        Self::new(Arc::new(NativeProviderLoader::default()))
    }
}

pub type WebIdentityTokenResolver = Arc<dyn Fn(&str) -> Result<String, String> + Send + Sync>;

impl AwsAuthService {
    fn new(loader: Arc<dyn ProviderLoader>) -> Self {
        Self {
            providers: Cache::builder().max_capacity(200).build(),
            credentials: Cache::builder()
                .max_capacity(200)
                .expire_after(CredentialExpiry)
                .build(),
            loader,
            env: Env::real(),
            fs: Fs::real(),
        }
    }

    pub fn with_web_identity_tokens(tokens: Arc<dyn WebIdentityTokenSource>) -> Self {
        Self::new(Arc::new(NativeProviderLoader {
            tokens: Some(tokens),
            ..NativeProviderLoader::default()
        }))
    }

    pub fn for_web_identity(
        resolver: WebIdentityTokenResolver,
        session_policy: Option<String>,
    ) -> Self {
        Self::new(Arc::new(NativeProviderLoader {
            tokens: Some(Arc::new(ResolverWebIdentityTokens(resolver))),
            session_policy,
            ..NativeProviderLoader::default()
        }))
    }
}

struct CredentialExpiry;

impl Expiry<AwsAuthConfig, Credentials> for CredentialExpiry {
    fn expire_after_create(
        &self,
        _: &AwsAuthConfig,
        credentials: &Credentials,
        _: std::time::Instant,
    ) -> Option<Duration> {
        Some(credentials.expiry().map_or(CREDENTIAL_CACHE_TTL, |expiry| {
            let remaining = expiry.duration_since(SystemTime::now()).unwrap_or_default();
            match remaining.checked_sub(EXPIRY_BUFFER) {
                Some(until_buffer) if !until_buffer.is_zero() => {
                    until_buffer.min(CREDENTIAL_CACHE_TTL)
                }
                _ => remaining.min(NEAR_EXPIRY_RECHECK),
            }
        }))
    }
}

type ProviderFuture<'a> =
    Pin<Box<dyn Future<Output = Result<SharedCredentialsProvider, Error>> + Send + 'a>>;

trait ProviderLoader: Send + Sync {
    fn load(&self, config: AwsAuthConfig, flow: AwsAuthFlow) -> ProviderFuture<'_>;
}

#[derive(Clone, Default)]
struct NativeProviderLoader {
    tokens: Option<Arc<dyn WebIdentityTokenSource>>,
    session_policy: Option<String>,
    http_client: Option<SharedHttpClient>,
    ambient: Option<SharedCredentialsProvider>,
}

impl std::fmt::Debug for NativeProviderLoader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeProviderLoader")
            .finish_non_exhaustive()
    }
}

struct ResolverWebIdentityTokens(WebIdentityTokenResolver);

impl std::fmt::Debug for ResolverWebIdentityTokens {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolverWebIdentityTokens")
            .finish_non_exhaustive()
    }
}

impl WebIdentityTokenSource for ResolverWebIdentityTokens {
    fn web_identity_token<'a>(&'a self, reference: &'a str) -> WebIdentityTokenFuture<'a> {
        let resolve = Arc::clone(&self.0);
        let reference = reference.to_owned();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || resolve(&reference))
                .await
                .map_err(litellm_error::Source::new)?
                .map(|token| Some(SecretValue::new(token)))
                .map_err(|message| litellm_error::Source::new(std::io::Error::other(message)))
        })
    }
}

impl ProviderLoader for NativeProviderLoader {
    fn load(&self, config: AwsAuthConfig, flow: AwsAuthFlow) -> ProviderFuture<'_> {
        Box::pin(build_provider(config, flow, self))
    }
}

impl NativeProviderLoader {
    async fn ambient(&self) -> SharedCredentialsProvider {
        match &self.ambient {
            Some(provider) => provider.clone(),
            None => SharedCredentialsProvider::new(
                aws_config::default_provider::credentials::DefaultCredentialsChain::builder()
                    .build()
                    .await,
            ),
        }
    }

    async fn sts_config(
        &self,
        config: &AwsAuthConfig,
        region: Option<String>,
    ) -> aws_types::SdkConfig {
        let loader = aws_config::defaults(aws_config::BehaviorVersion::latest());
        let loader = match region {
            Some(region) => loader.region(aws_types::region::Region::new(region)),
            None => loader,
        };
        let loader = match config.sts_endpoint.clone() {
            Some(endpoint) => loader.endpoint_url(endpoint),
            None => loader,
        };
        let loader = match self.http_client.clone() {
            Some(client) => loader.http_client(client),
            None => loader,
        };
        let loader = match role_source_keys(config) {
            Some(keys) => loader.credentials_provider(keys),
            None => match &self.ambient {
                Some(ambient) => loader.credentials_provider(ambient.clone()),
                None => loader,
            },
        };
        loader.load().await
    }
}

fn role_source_keys(config: &AwsAuthConfig) -> Option<Credentials> {
    let (Some(key), Some(secret)) = (&config.access_key_id, &config.secret_access_key) else {
        return None;
    };
    Some(Credentials::new(
        key.expose(),
        secret.expose(),
        config
            .session_token
            .as_ref()
            .map(|token| token.expose().to_owned()),
        None,
        "litellm-role-source",
    ))
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AwsAuthConfig {
    pub access_key_id: Option<SecretValue>,
    pub secret_access_key: Option<SecretValue>,
    pub session_token: Option<SecretValue>,
    pub region_name: Option<String>,
    pub session_name: Option<String>,
    pub profile_name: Option<String>,
    pub role_name: Option<String>,
    pub web_identity_token: Option<SecretValue>,
    pub sts_endpoint: Option<String>,
    pub external_id: Option<SecretValue>,
    pub session_tags: Option<Vec<AwsSessionTag>>,
    pub session_policy: Option<&'static str>,
    pub require_session_attribution: bool,
}

impl AwsAuthConfig {
    fn with_environment(self, env_lookup: &(dyn Fn(&str) -> Option<String> + Sync)) -> Self {
        let access_key_id = self
            .access_key_id
            .or_else(|| env_lookup(AWS_ACCESS_KEY_ID).map(SecretValue::new));
        let secret_access_key = self
            .secret_access_key
            .or_else(|| env_lookup(AWS_SECRET_ACCESS_KEY).map(SecretValue::new));
        let session_token = self.session_token.or_else(|| {
            env_session_token_for_key_pair(
                access_key_id.as_ref(),
                secret_access_key.as_ref(),
                env_lookup,
            )
        });
        Self {
            access_key_id,
            secret_access_key,
            session_token,
            region_name: self.region_name.or_else(|| env_lookup(AWS_REGION_NAME)),
            session_name: self.session_name.or_else(|| env_lookup(AWS_SESSION_NAME)),
            profile_name: self.profile_name.or_else(|| env_lookup(AWS_PROFILE_NAME)),
            role_name: self.role_name.or_else(|| env_lookup(AWS_ROLE_NAME)),
            web_identity_token: self
                .web_identity_token
                .or_else(|| env_lookup(AWS_WEB_IDENTITY_TOKEN).map(SecretValue::new)),
            sts_endpoint: self.sts_endpoint.or_else(|| env_lookup(AWS_STS_ENDPOINT)),
            external_id: self
                .external_id
                .or_else(|| env_lookup(AWS_EXTERNAL_ID).map(SecretValue::new)),
            session_tags: self.session_tags,
            session_policy: self.session_policy,
            require_session_attribution: self.require_session_attribution,
        }
    }

    fn sts_region(&self, env_lookup: &(dyn Fn(&str) -> Option<String> + Sync)) -> Option<String> {
        let present = |value: Option<String>| value.filter(|value| !value.is_empty());
        self.sts_endpoint
            .as_deref()
            .and_then(sts_endpoint_region)
            .or_else(|| present(env_lookup(AWS_REGION)))
            .or_else(|| present(env_lookup(AWS_DEFAULT_REGION)))
            .or_else(|| present(self.region_name.clone()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AwsAuthFlow {
    WebIdentity {
        token: SecretValue,
        role: String,
        session_name: String,
        sts_region: Option<String>,
    },
    AssumeRole {
        role: String,
        session_name: Option<String>,
        web_identity_role: Option<String>,
        web_identity_token_file: Option<String>,
        sts_region: Option<String>,
        environment_keys: bool,
    },
    Profile {
        name: String,
    },
    SessionToken {
        access_key_id: SecretValue,
        secret_access_key: SecretValue,
        session_token: Option<SecretValue>,
    },
    StaticKeys {
        access_key_id: SecretValue,
        secret_access_key: SecretValue,
        region_name: String,
    },
    DefaultChain,
}

#[derive(Debug, PartialEq, Eq)]
struct RoleIdentity<'a> {
    partition: &'a str,
    account: &'a str,
    role: &'a str,
}

fn role_identity(arn: &str) -> Option<RoleIdentity<'_>> {
    let mut parts = arn.splitn(6, ':');
    let ("arn", partition, _, _, account, resource) = (
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
    ) else {
        return None;
    };
    let role = if let Some(role) = resource.strip_prefix("role/") {
        role.rsplit('/').next()?
    } else {
        resource.strip_prefix("assumed-role/")?.split('/').next()?
    };
    Some(RoleIdentity {
        partition,
        account,
        role,
    })
}

fn same_role_arns(target: &str, caller: &str) -> bool {
    role_identity(target) == role_identity(caller)
}

pub fn classify_auth(
    config: AwsAuthConfig,
    env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
) -> AwsAuthFlow {
    let web_identity = env_lookup(AWS_WEB_IDENTITY_TOKEN_FILE)
        .filter(|token_file| !token_file.is_empty())
        .and_then(|token_file| Some((env_lookup(AWS_ROLE_ARN)?, token_file)));
    let (web_identity_role, web_identity_token_file) = web_identity.unzip();
    let session_token_set =
        config.session_token.is_some() || env_lookup(AWS_SESSION_TOKEN).is_some();
    let config = config.with_environment(env_lookup);
    let sts_region = config.sts_region(env_lookup);
    if let (Some(token), Some(role), Some(session_name)) = (
        config.web_identity_token.clone(),
        config.role_name.clone(),
        config.session_name.clone(),
    ) {
        return AwsAuthFlow::WebIdentity {
            token,
            role,
            session_name,
            sts_region,
        };
    }
    if let Some(role) = config.role_name.clone() {
        return AwsAuthFlow::AssumeRole {
            role,
            session_name: config.session_name.clone().filter(|name| !name.is_empty()),
            web_identity_role,
            web_identity_token_file,
            sts_region,
            environment_keys: keys_are_the_environment_pair(&config, env_lookup),
        };
    }
    if let Some(name) = config.profile_name {
        return AwsAuthFlow::Profile { name };
    }
    if session_token_set
        && let (Some(access_key_id), Some(secret_access_key)) = (
            config.access_key_id.clone(),
            config.secret_access_key.clone(),
        )
    {
        return AwsAuthFlow::SessionToken {
            access_key_id,
            secret_access_key,
            session_token: config.session_token,
        };
    }
    if let (Some(access_key_id), Some(secret_access_key), Some(region_name)) = (
        config.access_key_id,
        config.secret_access_key,
        config.region_name,
    ) {
        return AwsAuthFlow::StaticKeys {
            access_key_id,
            secret_access_key,
            region_name,
        };
    }
    AwsAuthFlow::DefaultChain
}

async fn profile_provider(
    name: &str,
    region: Option<String>,
    config: aws_config::provider_config::ProviderConfig,
    builder: aws_config::profile::credentials::Builder,
) -> Result<SharedCredentialsProvider, Error> {
    let region = match region {
        Some(region) => Some(aws_types::region::Region::new(region)),
        None => {
            aws_config::default_provider::region::DefaultRegionChain::builder()
                .profile_name(name)
                .build()
                .region()
                .await
        }
    };
    Ok(SharedCredentialsProvider::new(
        builder
            .configure(&config.with_region(region))
            .profile_name(name)
            .build(),
    ))
}

impl AwsAuthService {
    pub async fn resolve_credentials(
        &self,
        config: AwsAuthConfig,
        env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
    ) -> Result<Credentials, Error> {
        let resolved = config.clone().with_environment(env_lookup);
        let call_keys = KeyHalves::in_call(&config, env_lookup);
        let flow = classify_auth(config, env_lookup);
        if let AwsAuthFlow::WebIdentity { token, .. } = &flow
            && names_the_environment(token.expose(), env_lookup)
        {
            return Err(Error::WebIdentityTokenReference);
        }
        let selection = match &flow {
            AwsAuthFlow::Profile { name } => Some(ProfileSelection::Named(name.clone())),
            AwsAuthFlow::DefaultChain => Some(ProfileSelection::DefaultChain),
            AwsAuthFlow::AssumeRole { .. }
                if resolved.access_key_id.is_none() || resolved.secret_access_key.is_none() =>
            {
                Some(ProfileSelection::RoleSource)
            }
            AwsAuthFlow::WebIdentity { .. }
            | AwsAuthFlow::AssumeRole { .. }
            | AwsAuthFlow::SessionToken { .. }
            | AwsAuthFlow::StaticKeys { .. } => None,
        };
        let environment_keys = KeyHalves::in_environment(env_lookup);
        match (self.fresh_credentials(&resolved, &flow).await, selection) {
            (Err(error @ Error::Credentials { .. }), Some(selection)) => {
                Err(named_credential_failure(
                    error,
                    selection,
                    call_keys,
                    environment_keys,
                    &self.fs,
                    &self.env,
                )
                .await)
            }
            (credentials, _) => credentials,
        }
    }

    pub async fn invalidate_credentials(
        &self,
        config: AwsAuthConfig,
        env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
    ) {
        self.credentials
            .invalidate(&config.with_environment(env_lookup))
            .await;
    }

    /// The credentials botocore's default chain finds in `region`, without LiteLLM's Bedrock settings
    /// (`AWS_ROLE_NAME`, `AWS_PROFILE_NAME`, `AWS_SESSION_NAME`) that `resolve_credentials` also reads.
    pub async fn default_chain_credentials(&self, region: &str) -> Result<Credentials, Error> {
        let config = AwsAuthConfig {
            region_name: Some(region.to_owned()),
            ..Default::default()
        };
        self.fresh_credentials(&config, &AwsAuthFlow::DefaultChain)
            .await
    }

    async fn fresh_credentials(
        &self,
        resolved: &AwsAuthConfig,
        flow: &AwsAuthFlow,
    ) -> Result<Credentials, Error> {
        let (cached, fetched_now) = self.cached_credentials(resolved, flow).await?;
        if fresh(&cached) {
            return Ok(cached);
        }
        // A cached entry inside the buffer is one the provider handed out no fresher within the
        // last NEAR_EXPIRY_RECHECK, since that is how long CredentialExpiry keeps it, so asking
        // again now would only get the same credentials back.
        if !fetched_now && unexpired(&cached) {
            return Ok(cached);
        }
        self.credentials.invalidate(resolved).await;
        let (refetched, _) = self.cached_credentials(resolved, flow).await?;
        if unexpired(&refetched) {
            return Ok(refetched);
        }
        self.credentials.invalidate(resolved).await;
        Err(Error::ExpiredCredentials)
    }

    async fn cached_credentials(
        &self,
        resolved: &AwsAuthConfig,
        flow: &AwsAuthFlow,
    ) -> Result<(Credentials, bool), Error> {
        let entry = self
            .credentials
            .entry(resolved.clone())
            .or_try_insert_with(self.provided_credentials(resolved, flow))
            .await
            .map_err(|error| (*error).clone())?;
        let fetched_now = entry.is_fresh();
        Ok((entry.into_value(), fetched_now))
    }

    /// aws-config's profile provider hands out its setup error (a profile no file defines) once
    /// and answers every later call with an untyped "initialization error already taken", which
    /// stops the chain before any credential source runs. A kept provider that fails that way gets
    /// one more try through a fresh provider, which then replaces it. Any other failure keeps the
    /// provider, so an outage costs the same requests as it does with no retry at all.
    async fn provided_credentials(
        &self,
        resolved: &AwsAuthConfig,
        flow: &AwsAuthFlow,
    ) -> Result<Credentials, Error> {
        let (provider, built_now) = self.provider(resolved, flow).await?;
        let failure = match provider.provide_credentials().await {
            Ok(credentials) => return Ok(credentials),
            Err(failure) => failure,
        };
        if built_now || !stopped_before_any_credential_source(&failure) {
            return Err(Error::credentials(flow.credential_flow())(failure));
        }
        self.providers.invalidate(resolved).await;
        let (fresh, _) = self.provider(resolved, flow).await?;
        fresh
            .provide_credentials()
            .await
            .map_err(Error::credentials(flow.credential_flow()))
    }

    async fn provider(
        &self,
        resolved: &AwsAuthConfig,
        flow: &AwsAuthFlow,
    ) -> Result<(SharedCredentialsProvider, bool), Error> {
        let entry = self
            .providers
            .entry(resolved.clone())
            .or_try_insert_with(self.loader.load(resolved.clone(), flow.clone()))
            .await
            .map_err(|error| (*error).clone())?;
        let built_now = entry.is_fresh();
        Ok((entry.into_value(), built_now))
    }
}

const SSO_SETTINGS: &[&str] = &[
    "sso_session",
    "sso_start_url",
    "sso_account_id",
    "sso_region",
    "sso_role_name",
];

const SOURCE_PROFILE_HOPS: usize = 8;

/// Which profile a failed credential load read: the one the call names, or the one the default
/// chain selects (`AWS_PROFILE`, else a `default` profile a file defines), directly or as the
/// source credentials of a role the call assumes.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ProfileSelection {
    Named(String),
    DefaultChain,
    RoleSource,
}

impl ProfileSelection {
    fn reads_the_default_chain(&self) -> bool {
        match self {
            Self::DefaultChain | Self::RoleSource => true,
            Self::Named(_) => false,
        }
    }
}

/// Which halves of a static key pair are set, blank counting as unset the way aws-config's
/// environment provider (`err_if_blank`) and botocore's (`if access_key:`) read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KeyHalves {
    access_key_id: bool,
    secret_access_key: bool,
}

impl KeyHalves {
    fn in_environment(env_lookup: &(dyn Fn(&str) -> Option<String> + Sync)) -> Self {
        let set = |name: &str| env_lookup(name).is_some_and(|value| !value.trim().is_empty());
        Self {
            access_key_id: set(AWS_ACCESS_KEY_ID),
            secret_access_key: set(AWS_SECRET_ACCESS_KEY),
        }
    }

    /// The keys the call itself set, leaving out a value that only repeats the environment's.
    fn in_call(
        config: &AwsAuthConfig,
        env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
    ) -> Self {
        let set = |value: Option<&SecretValue>, variable: &str| {
            value.is_some_and(|value| {
                !value.expose().trim().is_empty()
                    && env_lookup(variable).as_deref() != Some(value.expose())
            })
        };
        Self {
            access_key_id: set(config.access_key_id.as_ref(), AWS_ACCESS_KEY_ID),
            secret_access_key: set(config.secret_access_key.as_ref(), AWS_SECRET_ACCESS_KEY),
        }
    }

    fn lack_the_secret(self) -> bool {
        self.access_key_id && !self.secret_access_key
    }

    fn half(self) -> Option<(&'static str, &'static str)> {
        match (self.access_key_id, self.secret_access_key) {
            (true, false) => Some(("an access key ID", "a secret access key")),
            (false, true) => Some(("a secret access key", "an access key ID")),
            (true, true) | (false, false) => None,
        }
    }
}

/// Where aws-config loads a profile's own credentials from, in the order its `base_provider`
/// (`profile/credentials/repr.rs`) tries them: a named `credential_source`, a web identity token
/// file, SSO, a login session, a credential process, and only then the static keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfileSource {
    Other,
    Sso,
    StaticKeys {
        access_key_id: bool,
        secret_access_key: bool,
    },
}

impl ProfileSource {
    fn of(profile: &aws_config::profile::Profile) -> Self {
        let configured = |key: &str| profile.get(key).is_some();
        if configured("credential_source") || configured("web_identity_token_file") {
            return Self::Other;
        }
        if SSO_SETTINGS.iter().any(|key| configured(key)) {
            return Self::Sso;
        }
        if configured("login_session") || configured("credential_process") {
            return Self::Other;
        }
        Self::StaticKeys {
            access_key_id: configured("aws_access_key_id"),
            secret_access_key: configured("aws_secret_access_key"),
        }
    }
}

/// The failure behind a credential load that the caller has to fix, named from what the profile
/// configures and from typed evidence in the failure. When the lookup found no credentials at all
/// (`found_no_credentials`), a setting it skipped is named first, as botocore names it: half a key
/// pair the call set, an `AWS_PROFILE` no file defines, then an `AWS_ACCESS_KEY_ID` without its
/// secret. aws-config skips all three and uses a role when one answers, so an outage or STS answer
/// behind them keeps its error. Otherwise an STS answer or an unreachable or timed out endpoint
/// keeps its error, and the rest is named from the profile (`named_profile_failure`) or as no
/// credentials at all: an empty default chain, an instance metadata service that is not AWS's, or a
/// role source that found nothing, the last two only when the default chain reached them on its
/// own rather than through a source its profile configures. A selected role profile leaves the
/// default chain empty only when its source walk found nothing, which botocore stops on as a
/// configuration loop, so that keeps its error.
async fn named_credential_failure(
    error: Error,
    selection: ProfileSelection,
    call_keys: KeyHalves,
    environment_keys: KeyHalves,
    fs: &Fs,
    env: &Env,
) -> Error {
    let profiles = aws_config::profile::load(
        fs,
        env,
        &aws_runtime::env_config::file::EnvConfigFiles::default(),
        None,
    )
    .await
    .ok();
    let chain_profile = env
        .get("AWS_PROFILE")
        .ok()
        .filter(|name| !name.trim().is_empty());
    if selection.reads_the_default_chain() && found_no_credentials(&error) {
        if let Some((set, missing)) = call_keys.half() {
            return Error::PartialCallKeys {
                set,
                missing,
                source: litellm_error::Source::new(error),
            };
        }
        if let (Some(name), Some(profiles)) = (&chain_profile, &profiles)
            && profiles.get_profile(name).is_none()
        {
            return Error::SelectedProfileNotFound {
                profile: name.clone(),
                source: litellm_error::Source::new(error),
            };
        }
        if environment_keys.lack_the_secret() {
            return Error::PartialEnvironmentKeys {
                source: litellm_error::Source::new(error),
            };
        }
    }
    if reached_a_credential_service(&error) {
        return error;
    }
    let selected = match &selection {
        ProfileSelection::Named(name) => name.clone(),
        ProfileSelection::DefaultChain | ProfileSelection::RoleSource => {
            chain_profile.unwrap_or_else(|| "default".to_owned())
        }
    };
    let selects_a_role = profiles
        .as_ref()
        .and_then(|profiles| profiles.get_profile(&selected))
        .is_some_and(|profile| profile.get("role_arn").is_some());
    if error.is_empty_default_chain() {
        return match selects_a_role {
            true => error,
            false => Error::NoCredentialsFound {
                source: litellm_error::Source::new(error),
            },
        };
    }
    let Some(profiles) = profiles else {
        return error;
    };
    let error = match named_profile_failure(error, &selection, &profiles, &selected) {
        Ok(named) => return named,
        Err(error) => error,
    };
    let chain_found_nothing = match &selection {
        ProfileSelection::Named(_) => false,
        ProfileSelection::DefaultChain => instance_metadata_is_not_aws(&error),
        ProfileSelection::RoleSource => {
            instance_metadata_is_not_aws(&error) || source_chain_found_nothing(&error)
        }
    };
    let profile_configures_a_source = profiles
        .get_profile(&selected)
        .is_some_and(configures_a_credential_source);
    match chain_found_nothing && !profile_configures_a_source {
        true => Error::NoCredentialsFound {
            source: litellm_error::Source::new(error),
        },
        false => error,
    }
}

fn configures_a_credential_source(profile: &aws_config::profile::Profile) -> bool {
    profile.get("role_arn").is_some()
        || ProfileSource::of(profile)
            != ProfileSource::StaticKeys {
                access_key_id: false,
                secret_access_key: false,
            }
}

/// The selected profile's failure the caller has to fix, or the error back when the profile, or
/// the source profile its role reads, loads from a source that failed on its own.
fn named_profile_failure(
    error: Error,
    selection: &ProfileSelection,
    profiles: &aws_config::profile::ProfileSet,
    selected: &str,
) -> Result<Error, Error> {
    let named = match selection {
        ProfileSelection::Named(name) => Some(name.as_str()),
        ProfileSelection::DefaultChain | ProfileSelection::RoleSource => None,
    };
    let Some(base) = credential_profile(profiles, selected) else {
        return match (named, profiles.get_profile(selected)) {
            (Some(name), None) => Ok(Error::ProfileNotFound {
                profile: name.to_owned(),
            }),
            _ => Err(error),
        };
    };
    let profile = base.name().to_owned();
    match ProfileSource::of(base) {
        ProfileSource::Sso if sso_login_failed(&error) => Ok(Error::SsoLoginRequired {
            profile,
            source: litellm_error::Source::new(error),
        }),
        ProfileSource::StaticKeys {
            access_key_id: true,
            secret_access_key: false,
        } => Ok(Error::PartialProfileKeys {
            profile,
            set: "aws_access_key_id",
            missing: "aws_secret_access_key",
            source: litellm_error::Source::new(error),
        }),
        ProfileSource::StaticKeys {
            access_key_id: false,
            secret_access_key: true,
        } => Ok(Error::PartialProfileKeys {
            profile,
            set: "aws_secret_access_key",
            missing: "aws_access_key_id",
            source: litellm_error::Source::new(error),
        }),
        ProfileSource::StaticKeys {
            access_key_id: false,
            secret_access_key: false,
        } if named == Some(profile.as_str()) => Ok(Error::ProfileWithoutCredentials {
            profile,
            source: litellm_error::Source::new(error),
        }),
        ProfileSource::Other | ProfileSource::Sso | ProfileSource::StaticKeys { .. } => Err(error),
    }
}

/// The profile whose own source holds the credentials behind `name`, walked the way aws-config's
/// `build_provider_chain` walks it: a role profile hands over to its `source_profile` (itself for a
/// self reference), a source profile with both static keys ends the walk with keys that cannot
/// fail, and a `credential_source`, a missing source profile, a loop past `SOURCE_PROFILE_HOPS`
/// profiles or a self reference without a static key (botocore's `InfiniteLoopConfigError`) leave
/// nothing to name.
fn credential_profile<'a>(
    profiles: &'a aws_config::profile::ProfileSet,
    name: &str,
) -> Option<&'a aws_config::profile::Profile> {
    let mut current = profiles.get_profile(name)?;
    let mut visited: Vec<&str> = Vec::with_capacity(SOURCE_PROFILE_HOPS);
    loop {
        if !visited.is_empty()
            && current.get("aws_access_key_id").is_some()
            && current.get("aws_secret_access_key").is_some()
        {
            return None;
        }
        if current.get("role_arn").is_none() || current.get("web_identity_token_file").is_some() {
            return Some(current);
        }
        match (
            current.get("source_profile"),
            current.get("credential_source"),
        ) {
            (Some(source), None) if source == current.name() => {
                return has_a_static_key(current).then_some(current);
            }
            (Some(source), None)
                if !visited.contains(&source) && visited.len() < SOURCE_PROFILE_HOPS =>
            {
                visited.push(current.name());
                current = profiles.get_profile(source)?;
            }
            _ => return None,
        }
    }
}

fn has_a_static_key(profile: &aws_config::profile::Profile) -> bool {
    profile.get("aws_access_key_id").is_some() || profile.get("aws_secret_access_key").is_some()
}

fn instance_metadata_is_not_aws(error: &Error) -> bool {
    litellm_error::find::<
        aws_smithy_runtime_api::client::result::SdkError<
            aws_config::imds::client::error::TokenError,
            aws_smithy_runtime_api::client::orchestrator::HttpResponse,
        >,
    >(error)
    .and_then(|failure| failure.raw_response())
    .is_some_and(|reply| matches!(reply.status().as_u16(), 403..=405))
}

/// The lookup ended without any credential source answering: no STS answer, no unreachable or
/// timed out endpoint, and only an empty chain, a source that loaded nothing, or an instance
/// metadata service that is not AWS's.
fn found_no_credentials(error: &Error) -> bool {
    !reached_a_credential_service(error)
        && (source_chain_found_nothing(error) || instance_metadata_is_not_aws(error))
}

fn source_chain_found_nothing(error: &Error) -> bool {
    any_cause::<CredentialsError>(error, |failure| {
        matches!(failure, CredentialsError::CredentialsNotLoaded(_))
    })
}

/// A failure whose innermost credentials error is aws-config's untyped `Unhandled`, with no STS
/// answer, no container or instance metadata request, and no unreachable or timed out endpoint
/// under it.
fn stopped_before_any_credential_source(failure: &CredentialsError) -> bool {
    let innermost = std::iter::successors(
        Some(failure as &(dyn std::error::Error + 'static)),
        |cause| cause.source(),
    )
    .filter_map(|cause| cause.downcast_ref::<CredentialsError>())
    .last();
    matches!(innermost, Some(CredentialsError::Unhandled(_)))
        && !reached_a_credential_service(failure)
        && litellm_error::find::<
            aws_smithy_runtime_api::client::result::SdkError<
                CredentialsError,
                aws_smithy_runtime_api::client::orchestrator::HttpResponse,
            >,
        >(failure)
        .is_none()
        && litellm_error::find::<aws_config::imds::client::error::ImdsError>(failure).is_none()
}

fn reached_a_credential_service(error: &(dyn std::error::Error + 'static)) -> bool {
    litellm_error::find::<aws_sdk_sts::operation::assume_role::AssumeRoleError>(error).is_some()
        || litellm_error::find::<
            aws_sdk_sts::operation::assume_role_with_web_identity::AssumeRoleWithWebIdentityError,
        >(error)
        .is_some()
        || any_cause::<aws_smithy_runtime_api::client::result::ConnectorError>(error, |failure| {
            failure.is_io() || failure.is_timeout()
        })
}

fn sso_login_failed(error: &Error) -> bool {
    match litellm_error::find::<aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError>(
        error,
    ) {
        Some(answer) => answer.is_unauthorized_exception(),
        None => {
            litellm_error::find::<aws_credential_types::provider::error::TokenError>(error)
                .is_some()
                || any_cause::<std::io::Error>(error, |failure| {
                    failure.kind() == std::io::ErrorKind::NotFound
                })
        }
    }
}

fn any_cause<T: std::error::Error + 'static>(
    error: &(dyn std::error::Error + 'static),
    test: impl Fn(&T) -> bool,
) -> bool {
    std::iter::successors(Some(error), |cause| cause.source()).any(|cause| {
        cause
            .downcast_ref::<T>()
            .or_else(|| {
                cause
                    .downcast_ref::<litellm_error::Source>()?
                    .downcast_ref::<T>()
            })
            .is_some_and(&test)
    })
}

fn names_the_environment(
    reference: &str,
    env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
) -> bool {
    reference.starts_with("os.environ/") || env_lookup(reference).is_some()
}

fn fresh(credentials: &Credentials) -> bool {
    credentials
        .expiry()
        .is_none_or(|expiry| expiry > SystemTime::now() + EXPIRY_BUFFER)
}

fn unexpired(credentials: &Credentials) -> bool {
    credentials
        .expiry()
        .is_none_or(|expiry| expiry > SystemTime::now())
}

impl AwsAuthFlow {
    fn credential_flow(&self) -> CredentialFlow {
        match self {
            Self::Profile { .. } => CredentialFlow::Profile,
            Self::AssumeRole { .. } => CredentialFlow::AssumeRole,
            Self::WebIdentity { .. } => CredentialFlow::WebIdentity,
            Self::DefaultChain | Self::StaticKeys { .. } | Self::SessionToken { .. } => {
                CredentialFlow::DefaultChain
            }
        }
    }
}

async fn build_provider(
    resolved: AwsAuthConfig,
    flow: AwsAuthFlow,
    loader: &NativeProviderLoader,
) -> Result<SharedCredentialsProvider, Error> {
    if !matches!(
        flow,
        AwsAuthFlow::AssumeRole { .. } | AwsAuthFlow::WebIdentity { .. }
    ) && let Some(tags) = resolved
        .session_tags
        .as_ref()
        .filter(|tags| !tags.is_empty())
    {
        tracing::warn!(
            "aws_session_tags {:?} are not applied: this deployment sets no aws_role_name, so no STS AssumeRole call \
             carries them.",
            tags.iter().map(|tag| tag.key.as_str()).collect::<Vec<_>>()
        );
    }
    match flow {
        AwsAuthFlow::SessionToken {
            access_key_id,
            secret_access_key,
            session_token,
        } => Ok(SharedCredentialsProvider::new(Credentials::new(
            access_key_id.expose(),
            secret_access_key.expose(),
            session_token.map(|token| token.expose().to_owned()),
            None,
            "litellm-static-session",
        ))),
        AwsAuthFlow::StaticKeys {
            access_key_id,
            secret_access_key,
            ..
        } => Ok(SharedCredentialsProvider::new(Credentials::new(
            access_key_id.expose(),
            secret_access_key.expose(),
            None,
            None,
            "litellm-static",
        ))),
        AwsAuthFlow::Profile { name } => {
            profile_provider(
                &name,
                resolved.region_name,
                aws_config::provider_config::ProviderConfig::without_region(),
                aws_config::profile::ProfileFileCredentialsProvider::builder(),
            )
            .await
        }
        AwsAuthFlow::DefaultChain => {
            let builder =
                aws_config::default_provider::credentials::DefaultCredentialsChain::builder();
            let builder = match resolved.region_name {
                Some(region) => builder.region(aws_types::region::Region::new(region)),
                None => builder,
            };
            Ok(SharedCredentialsProvider::new(builder.build().await))
        }
        AwsAuthFlow::AssumeRole {
            role,
            session_name,
            web_identity_role,
            web_identity_token_file,
            sts_region,
            environment_keys,
        } => {
            let running_as = RunningAs {
                role: role.clone(),
                config: resolved.clone(),
                environment_keys,
                sts_region: sts_region.clone(),
                loader: loader.clone(),
            };
            let attributed = resolved.require_session_attribution
                || resolved
                    .session_tags
                    .as_ref()
                    .is_some_and(|tags| !tags.is_empty());
            if !attributed
                && !environment_keys
                && session_name.is_none()
                && running_as.is_target(web_identity_role.as_deref()).await
            {
                return Ok(loader.ambient().await);
            }
            let sdk_config = loader.sts_config(&resolved, sts_region).await;
            if let (Some(irsa_role), Some(token_file), None, None) = (
                &web_identity_role,
                web_identity_token_file,
                &resolved.access_key_id,
                &resolved.secret_access_key,
            ) {
                let same_role = same_role_arns(&role, irsa_role);
                return Ok(SharedCredentialsProvider::new(AssumedRole {
                    provider: SharedCredentialsProvider::new(IrsaCrossAccount {
                        sdk_config,
                        token_file,
                        irsa_role: irsa_role.clone(),
                        role,
                        session_name,
                        external_id: resolved.external_id,
                        session_tags: resolved.session_tags,
                    }),
                    fallback: (same_role && !attributed).then_some(running_as),
                    web_identity_role: web_identity_role.clone(),
                }));
            }
            let builder = aws_config::sts::AssumeRoleProvider::builder(role)
                .session_name(session_name.unwrap_or_else(default_session_name));
            let builder = match resolved.external_id {
                Some(id) => builder.external_id(id.expose()),
                None => builder,
            };
            let builder = match resolved.session_tags {
                Some(tags) => builder.tags(tags.into_iter().map(|tag| (tag.key, tag.value))),
                None => builder,
            };
            Ok(SharedCredentialsProvider::new(AssumedRole {
                provider: SharedCredentialsProvider::new(
                    builder.configure(&sdk_config).build().await,
                ),
                fallback: (web_identity_role.is_none() && !attributed).then_some(running_as),
                web_identity_role: None,
            }))
        }
        AwsAuthFlow::WebIdentity {
            token,
            role,
            session_name,
            sts_region,
        } => Ok(SharedCredentialsProvider::new(WebIdentityProvider {
            client: aws_sdk_sts::Client::new(&loader.sts_config(&resolved, sts_region).await),
            tokens: loader.tokens.clone(),
            token,
            role,
            session_name,
            policy: loader
                .session_policy
                .clone()
                .or_else(|| resolved.session_policy.map(str::to_owned)),
            unapplied_tag_keys: resolved
                .session_tags
                .into_iter()
                .flatten()
                .map(|tag| tag.key)
                .collect(),
        })),
    }
}

#[derive(Debug)]
struct RunningAs {
    role: String,
    config: AwsAuthConfig,
    environment_keys: bool,
    sts_region: Option<String>,
    loader: NativeProviderLoader,
}

impl RunningAs {
    async fn is_target(&self, web_identity_role: Option<&str>) -> bool {
        let deployment_keys = !self.environment_keys
            && (self.config.access_key_id.is_some() || self.config.secret_access_key.is_some());
        if deployment_keys || role_identity(&self.role).is_none() {
            return false;
        }
        if let Some(current_role) = web_identity_role {
            return same_role_arns(&self.role, current_role);
        }
        let caller = AwsAuthConfig {
            access_key_id: self.config.access_key_id.clone(),
            secret_access_key: self.config.secret_access_key.clone(),
            session_token: self.config.session_token.clone(),
            sts_endpoint: self.config.sts_endpoint.clone(),
            ..Default::default()
        };
        let sdk_config = self
            .loader
            .sts_config(&caller, self.sts_region.clone())
            .await;
        aws_sdk_sts::Client::new(&sdk_config)
            .get_caller_identity()
            .send()
            .await
            .ok()
            .and_then(|response| response.arn)
            .is_some_and(|caller| same_role_arns(&self.role, &caller))
    }

    async fn source_credentials(&self) -> SharedCredentialsProvider {
        match role_source_keys(&self.config) {
            Some(keys) => SharedCredentialsProvider::new(keys),
            None => self.loader.ambient().await,
        }
    }
}

/// Whether STS refused the assume itself: a trust policy denial, or a session name or other input
/// it rejects.
fn assume_was_refused(error: &CredentialsError) -> bool {
    let error = format!("{error:?}");
    error.contains("AccessDenied") || error.contains("ValidationError")
}

/// An AssumeRole provider that, when STS refuses a role the gateway already runs as and nothing
/// requires the session to be attributed, signs with the ambient credentials instead.
#[derive(Debug)]
struct AssumedRole {
    provider: SharedCredentialsProvider,
    fallback: Option<RunningAs>,
    web_identity_role: Option<String>,
}

impl ProvideCredentials for AssumedRole {
    fn provide_credentials<'a>(
        &'a self,
    ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
    where
        Self: 'a,
    {
        aws_credential_types::provider::future::ProvideCredentials::new(async {
            let error = match self.provider.provide_credentials().await {
                Ok(credentials) => return Ok(credentials),
                Err(error) => error,
            };
            match &self.fallback {
                Some(running_as)
                    if assume_was_refused(&error)
                        && running_as
                            .is_target(self.web_identity_role.as_deref())
                            .await =>
                {
                    tracing::warn!(
                        role = %running_as.role,
                        "AssumeRole was refused for the role the gateway already runs as, so the request is signed with the ambient credentials"
                    );
                    running_as
                        .source_credentials()
                        .await
                        .provide_credentials()
                        .await
                }
                _ => Err(error),
            }
        })
    }
}

struct WebIdentityProvider {
    client: aws_sdk_sts::Client,
    tokens: Option<Arc<dyn WebIdentityTokenSource>>,
    token: SecretValue,
    role: String,
    session_name: String,
    policy: Option<String>,
    unapplied_tag_keys: Vec<String>,
}

impl WebIdentityProvider {
    async fn resolve_web_identity_token(&self) -> Result<SecretValue, Error> {
        let Some(tokens) = &self.tokens else {
            return Ok(self.token.clone());
        };
        tokens
            .web_identity_token(self.token.expose())
            .await
            .map_err(Error::WebIdentityToken)?
            .ok_or(Error::MissingWebIdentityToken)
    }
}

impl std::fmt::Debug for WebIdentityProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WebIdentityProvider")
            .field("token", &self.token)
            .field("policy", &self.policy)
            .field("role", &self.role)
            .field("session_name", &self.session_name)
            .finish_non_exhaustive()
    }
}

impl ProvideCredentials for WebIdentityProvider {
    fn provide_credentials<'a>(
        &'a self,
    ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
    where
        Self: 'a,
    {
        aws_credential_types::provider::future::ProvideCredentials::new(async {
            let token = self
                .resolve_web_identity_token()
                .await
                .map_err(CredentialsError::provider_error)?;
            let response = self
                .client
                .assume_role_with_web_identity()
                .role_arn(&self.role)
                .role_session_name(&self.session_name)
                .web_identity_token(token.expose())
                .duration_seconds(WEB_IDENTITY_SESSION_SECONDS)
                .set_policy(self.policy.clone())
                .send()
                .await
                .map_err(CredentialsError::provider_error)?;
            let credentials = response.credentials().ok_or_else(|| {
                CredentialsError::provider_error(Error::MissingWebIdentityCredentials)
            })?;
            if !self.unapplied_tag_keys.is_empty() {
                tracing::warn!(
                    "aws_session_tags {:?} are not applied to role {}: STS AssumeRoleWithWebIdentity takes no Tags \
                     parameter, so these credentials carry none of them. On this login AWS reads session tags only \
                     from the web identity token's https://aws.amazon.com/tags claim, which the token issuer has to \
                     set and the role's trust policy has to allow with sts:TagSession.",
                    self.unapplied_tag_keys,
                    self.role
                );
            }
            let expiration = SystemTime::try_from(*credentials.expiration())
                .map_err(CredentialsError::provider_error)?;
            Ok(Credentials::new(
                credentials.access_key_id(),
                credentials.secret_access_key(),
                Some(credentials.session_token().to_owned()),
                Some(expiration),
                "litellm-web-identity",
            ))
        })
    }
}

#[derive(Debug)]
struct IrsaCrossAccount {
    sdk_config: aws_types::SdkConfig,
    token_file: String,
    irsa_role: String,
    role: String,
    session_name: Option<String>,
    external_id: Option<SecretValue>,
    session_tags: Option<Vec<AwsSessionTag>>,
}

impl IrsaCrossAccount {
    async fn assume_cross_account_role(&self) -> Result<Credentials, CredentialsError> {
        let session_name = self
            .session_name
            .clone()
            .unwrap_or_else(default_session_name);
        let token = std::fs::read_to_string(&self.token_file).map_err(|error| {
            CredentialsError::provider_error(Error::WebIdentityToken(litellm_error::Source::new(
                error,
            )))
        })?;
        let irsa = aws_sdk_sts::Client::new(&self.sdk_config)
            .assume_role_with_web_identity()
            .role_arn(&self.irsa_role)
            .role_session_name(&session_name)
            .web_identity_token(token.trim())
            .send()
            .await
            .map_err(CredentialsError::provider_error)?;
        let irsa = irsa.credentials().ok_or_else(|| {
            CredentialsError::provider_error(Error::MissingWebIdentityCredentials)
        })?;
        let client = aws_sdk_sts::Client::new(
            &self
                .sdk_config
                .to_builder()
                .credentials_provider(SharedCredentialsProvider::new(Credentials::new(
                    irsa.access_key_id(),
                    irsa.secret_access_key(),
                    Some(irsa.session_token().to_owned()),
                    None,
                    "litellm-irsa",
                )))
                .build(),
        );
        let _ = client.get_caller_identity().send().await;
        let tags = self
            .session_tags
            .iter()
            .flatten()
            .map(|tag| {
                aws_sdk_sts::types::Tag::builder()
                    .key(&tag.key)
                    .value(&tag.value)
                    .build()
                    .map_err(CredentialsError::invalid_configuration)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let response = client
            .assume_role()
            .role_arn(&self.role)
            .role_session_name(&session_name)
            .set_external_id(self.external_id.as_ref().map(|id| id.expose().to_owned()))
            .set_tags((!tags.is_empty()).then_some(tags))
            .send()
            .await
            .map_err(CredentialsError::provider_error)?;
        let credentials = response.credentials().ok_or_else(|| {
            CredentialsError::provider_error("AWS AssumeRole response had no credentials")
        })?;
        let expiration = SystemTime::try_from(*credentials.expiration())
            .map_err(CredentialsError::provider_error)?;
        Ok(Credentials::new(
            credentials.access_key_id(),
            credentials.secret_access_key(),
            Some(credentials.session_token().to_owned()),
            Some(expiration),
            "litellm-irsa-assumed-role",
        ))
    }
}

impl ProvideCredentials for IrsaCrossAccount {
    fn provide_credentials<'a>(
        &'a self,
    ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
    where
        Self: 'a,
    {
        aws_credential_types::provider::future::ProvideCredentials::new(
            self.assume_cross_account_role(),
        )
    }
}

fn default_session_name() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    format!("{DEFAULT_SESSION_NAME_PREFIX}-{seconds}")
}

/// The subset of `headers` SigV4 should cover.
///
/// Python signs only these and reattaches the rest afterwards, so a forwarded
/// client header cannot change the canonical request and invalidate the
/// signature. Signing everything instead makes the request 403 on a header the
/// caller supplied, on a deployment that works on the Python path.
pub fn aws_signature_headers(headers: &HeaderMap) -> HeaderMap {
    headers
        .iter()
        .filter(|(name, _)| {
            let name = name.as_str();
            AWS_SIGNED_HEADER_NAMES.contains(&name)
                || name.starts_with("x-amz-")
                || name.starts_with("x-amzn-")
        })
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// Whether the signer produces `name` itself.
///
/// Python's reattach loop skips these, so a caller-supplied copy never reaches
/// the wire next to the computed one.
pub fn is_sigv4_computed_header(name: &str) -> bool {
    SIGV4_COMPUTED_HEADER_NAMES.contains(&name.to_ascii_lowercase().as_str())
}

#[derive(Clone, Copy, Debug)]
pub struct SigningScope<'a> {
    pub region: &'a str,
    pub service: &'a str,
    pub credentials: &'a Credentials,
    pub time: SystemTime,
}

pub fn sign_headers(
    method: &str,
    url: &str,
    body: &[u8],
    headers: &HeaderMap,
    scope: SigningScope<'_>,
) -> Result<HeaderMap, Error> {
    let header_refs = headers
        .iter()
        .map(|(name, value)| {
            value
                .to_str()
                .map(|value| (name.as_str(), value))
                .map_err(|_| Error::NonAsciiHeader {
                    name: name.to_string(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let instructions = sign_request(
        method,
        url,
        header_refs.into_iter(),
        body,
        SigningSettings::default(),
        scope,
    )?;
    instructions
        .headers()
        .map(|(name, value)| {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(Error::signing(SigningStage::Output))?;
            let value =
                HeaderValue::from_str(value).map_err(Error::signing(SigningStage::Output))?;
            Ok((name, value))
        })
        .collect()
}

pub fn sign_s3_headers(
    method: &str,
    url: &str,
    body: &[u8],
    headers: &[(String, String)],
    scope: SigningScope<'_>,
) -> Result<Vec<(String, String)>, Error> {
    let mut settings = SigningSettings::default();
    settings.percent_encoding_mode = PercentEncodingMode::Single;
    settings.uri_path_normalization_mode = UriPathNormalizationMode::Disabled;
    let instructions = sign_request(
        method,
        url,
        headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str())),
        body,
        settings,
        scope,
    )?;
    Ok(instructions
        .headers()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect())
}

pub fn presign_url(
    url: &str,
    expires_in: Duration,
    scope: SigningScope<'_>,
) -> Result<String, Error> {
    let mut signed = url::Url::parse(url).map_err(Error::signing(SigningStage::Request))?;
    let mut settings = SigningSettings::default();
    settings.signature_location = SignatureLocation::QueryParams;
    settings.expires_in = Some(expires_in);
    let instructions = sign_request(
        "GET",
        signed.as_str(),
        std::iter::empty(),
        &[],
        settings,
        scope,
    )?;
    let (signature, auth): (Vec<_>, Vec<_>) = instructions
        .params()
        .iter()
        .map(|(name, value)| (*name, value.as_ref()))
        .partition(|(name, _)| *name == "X-Amz-Signature");
    signed
        .query_pairs_mut()
        .extend_pairs(auth.into_iter().chain(signature));
    Ok(signed.into())
}

fn sign_request<'a>(
    method: &'a str,
    url: &'a str,
    headers: impl Iterator<Item = (&'a str, &'a str)>,
    body: &'a [u8],
    settings: SigningSettings,
    scope: SigningScope<'_>,
) -> Result<SigningInstructions, Error> {
    let identity: Identity = scope.credentials.clone().into();
    let params = v4::SigningParams::builder()
        .identity(&identity)
        .region(scope.region)
        .name(scope.service)
        .time(scope.time)
        .settings(settings)
        .build()
        .map(SigningParams::from)
        .map_err(Error::signing(SigningStage::Parameters))?;
    let request = SignableRequest::new(method, url, headers, SignableBody::Bytes(body))
        .map_err(Error::signing(SigningStage::Request))?;
    let (instructions, _) = sign(request, &params)
        .map_err(Error::signing(SigningStage::Signature))?
        .into_parts();
    Ok(instructions)
}

/// Model-id and region parsing shared by every Bedrock route.
pub fn bedrock_model_id_and_region(model: &str) -> (String, Option<String>) {
    let mut stripped = model;
    for prefix in ["bedrock/converse/", "bedrock/", "converse/"] {
        if let Some(value) = stripped.strip_prefix(prefix) {
            stripped = value;
            break;
        }
    }
    let mut region = None;
    if let Some((candidate, remainder)) = stripped.split_once('/')
        && is_bedrock_region(candidate)
    {
        region = Some(candidate.to_string());
        stripped = remainder;
    }
    for prefix in ["nova-2/", "nova/"] {
        if let Some(value) = stripped.strip_prefix(prefix) {
            stripped = value;
            break;
        }
    }
    if region.is_none() {
        // Python splits the whole ARN and takes field 3, the region. Stripping
        // `arn:` first shifts every field down one, so the region is field 2
        // here; field 3 is the account id.
        region = stripped
            .strip_prefix("arn:")
            .and_then(|value| value.split(':').nth(2))
            .filter(|value| !value.is_empty())
            .map(str::to_string);
    }
    (stripped.to_string(), region)
}

/// The region a caller configured: `aws_region_name`, then the model's own
/// region, then the environment. Each service decides what a missing one means.
pub fn resolve_aws_region(
    model_region: Option<&str>,
    params: &AwsParams,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    params
        .resolve(&AwsParams::REGION, &|_| None)
        .or_else(|| model_region.map(str::to_string))
        .or_else(|| AwsParams::REGION.resolve(&|_| None, env_lookup))
}

pub fn resolve_bedrock_region(
    model_region: Option<&str>,
    params: &AwsParams,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> String {
    bedrock_region(model_region, params, env_lookup, &|name| {
        std::env::var(name).ok()
    })
}

fn bedrock_region(
    model_region: Option<&str>,
    params: &AwsParams,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    process_env: &dyn Fn(&str) -> Option<String>,
) -> String {
    resolve_aws_region(model_region, params, env_lookup)
        .or_else(|| session_region(env_lookup, process_env))
        .unwrap_or_else(|| DEFAULT_BEDROCK_REGION.to_string())
}

fn lookup_setting(
    params: &AwsParams,
    spec: &ParamSpec,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    spec.wire
        .iter()
        .find_map(|name| params.get(name))
        .or_else(|| spec.env.iter().find_map(|name| env_lookup(name)))
}

fn keys_are_the_environment_pair(
    config: &AwsAuthConfig,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> bool {
    let (Some(key), Some(secret)) = (&config.access_key_id, &config.secret_access_key) else {
        return false;
    };
    env_lookup(AWS_ACCESS_KEY_ID).as_deref() == Some(key.expose())
        && env_lookup(AWS_SECRET_ACCESS_KEY).as_deref() == Some(secret.expose())
}

fn env_session_token_for_key_pair(
    access_key_id: Option<&SecretValue>,
    secret_access_key: Option<&SecretValue>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<SecretValue> {
    if access_key_id.is_some_and(|key| key.expose().starts_with(LONG_TERM_ACCESS_KEY_ID_PREFIX)) {
        return None;
    }
    let belongs_to_the_pair = env_lookup(AWS_ACCESS_KEY_ID)
        .filter(|key| !key.is_empty())
        .is_none_or(|env_access_key_id| {
            access_key_id.map(SecretValue::expose) == Some(env_access_key_id.as_str())
                && env_lookup(AWS_SECRET_ACCESS_KEY)
                    .filter(|secret| !secret.is_empty())
                    .is_none_or(|env_secret_access_key| {
                        secret_access_key.map(SecretValue::expose)
                            == Some(env_secret_access_key.as_str())
                    })
        });
    belongs_to_the_pair
        .then(|| env_lookup(AWS_SESSION_TOKEN).map(SecretValue::new))
        .flatten()
}

pub fn aws_auth_config(
    params: &AwsParams,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> AwsAuthConfig {
    let secret = |spec: &ParamSpec| lookup_setting(params, spec, env_lookup).map(SecretValue::new);
    let setting = |spec: &ParamSpec| lookup_setting(params, spec, env_lookup);
    let access_key_id = secret(&AwsParams::ACCESS_KEY_ID);
    let secret_access_key = secret(&AwsParams::SECRET_ACCESS_KEY);
    let session_token = AwsParams::SESSION_TOKEN
        .wire
        .iter()
        .find_map(|name| params.get(name))
        .map(SecretValue::new)
        .or_else(|| {
            env_session_token_for_key_pair(
                access_key_id.as_ref(),
                secret_access_key.as_ref(),
                env_lookup,
            )
        });
    AwsAuthConfig {
        access_key_id,
        secret_access_key,
        session_token,
        region_name: setting(&AwsParams::REGION),
        session_name: setting(&AwsParams::SESSION_NAME),
        profile_name: setting(&AwsParams::PROFILE_NAME),
        role_name: setting(&AwsParams::ROLE_NAME),
        web_identity_token: secret(&AwsParams::WEB_IDENTITY_TOKEN),
        sts_endpoint: setting(&AwsParams::STS_ENDPOINT),
        external_id: secret(&AwsParams::EXTERNAL_ID),
        session_tags: params.aws_session_tags.clone().map(|mut tags| {
            tags.sort_by(|left, right| left.key.cmp(&right.key));
            tags
        }),
        session_policy: None,
        require_session_attribution: false,
    }
}

pub fn web_identity_session_policy(service: &str) -> Option<&'static str> {
    matches!(
        service,
        "bedrock" | "bedrock-agentcore" | "bedrock-mantle" | "aws-external-anthropic"
    )
    .then_some(BEDROCK_SESSION_POLICY)
}

/// Where the credentials that sign a request come from, decided when the request is
/// prepared and resolved when it is sent.
#[derive(Clone, Debug, PartialEq)]
pub enum AwsCredentialSource {
    HostSupplied(Credentials),
    Chain(Box<AwsAuthConfig>),
}

impl AwsCredentialSource {
    pub fn with_session_attribution(mut self, required: bool) -> Self {
        if let Self::Chain(config) = &mut self {
            config.require_session_attribution = required;
        }
        self
    }

    pub fn from_params(params: &AwsParams, env_lookup: &dyn Fn(&str) -> Option<String>) -> Self {
        match host_supplied_credentials(params) {
            Some(credentials) if names_only_static_keys(params) => Self::HostSupplied(credentials),
            _ => Self::Chain(Box::new(aws_auth_config(params, env_lookup))),
        }
    }

    pub async fn resolve(
        self,
        auth: &AwsAuthService,
        region: &str,
        service: &str,
        env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
    ) -> Result<Credentials, Error> {
        let config = match self {
            Self::HostSupplied(credentials) => AwsAuthConfig {
                access_key_id: Some(SecretValue::new(credentials.access_key_id())),
                secret_access_key: Some(SecretValue::new(credentials.secret_access_key())),
                session_token: credentials.session_token().map(SecretValue::new),
                ..AwsAuthConfig::default()
            },
            Self::Chain(config) => *config,
        };
        auth.resolve_credentials(
            AwsAuthConfig {
                region_name: Some(region.to_owned()),
                session_policy: config
                    .session_policy
                    .or_else(|| web_identity_session_policy(service)),
                ..config
            },
            env_lookup,
        )
        .await
    }
}

fn names_only_static_keys(params: &AwsParams) -> bool {
    let AwsParams {
        aws_session_token,
        aws_session_name,
        aws_profile_name,
        aws_role_name,
        aws_web_identity_token,
        aws_sts_endpoint,
        aws_external_id,
        aws_session_tags,
        ..
    } = params;
    aws_session_token
        .as_deref()
        .is_none_or(|token| !token.trim().is_empty())
        && [
            aws_session_name,
            aws_profile_name,
            aws_role_name,
            aws_web_identity_token,
            aws_sts_endpoint,
            aws_external_id,
        ]
        .iter()
        .all(|value| value.is_none())
        && aws_session_tags.is_none()
}

pub fn host_supplied_credentials(params: &AwsParams) -> Option<Credentials> {
    let value = |value: &Option<String>| {
        value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };
    let access_key_id = value(&params.aws_access_key_id)?;
    let secret_access_key = value(&params.aws_secret_access_key)?;
    Some(Credentials::new(
        access_key_id,
        secret_access_key,
        value(&params.aws_session_token),
        None,
        "litellm-host-supplied",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{AWS_REGION, BEDROCK_SERVICE};
    use crate::error::StsFailure;
    use reqwest::header::CONTENT_TYPE;

    #[cfg(unix)]
    #[rstest::fixture]
    fn process_profile() -> aws_runtime::env_config::file::EnvConfigFiles {
        let credentials = serde_json::json!({
            "Version": 1,
            "AccessKeyId": "process-access",
            "SecretAccessKey": "process-secret",
            "SessionToken": "process-session",
        });
        aws_runtime::env_config::file::EnvConfigFiles::builder()
            .include_default_config_file(false)
            .include_default_credentials_file(false)
            .with_contents(
                aws_runtime::env_config::file::EnvConfigFileKind::Config,
                format!(
                    "[profile smoke]\ncredential_process = /usr/bin/printf '%s' '{credentials}'\n"
                ),
            )
            .build()
    }

    #[cfg(unix)]
    #[rstest::rstest]
    #[tokio::test]
    async fn profile_process_credentials_can_be_loaded(
        process_profile: aws_runtime::env_config::file::EnvConfigFiles,
    ) {
        let provider = profile_provider(
            "smoke",
            Some("us-west-2".into()),
            aws_config::provider_config::ProviderConfig::without_region(),
            aws_config::profile::ProfileFileCredentialsProvider::builder()
                .profile_files(process_profile),
        )
        .await
        .unwrap();
        let credentials = provider.provide_credentials().await.unwrap();

        assert_eq!(credentials.access_key_id(), "process-access");
        assert_eq!(credentials.secret_access_key(), "process-secret");
        assert_eq!(credentials.session_token(), Some("process-session"));
    }

    #[derive(Debug)]
    struct StsConnector;

    impl aws_smithy_runtime_api::client::http::HttpConnector for StsConnector {
        fn call(
            &self,
            request: aws_smithy_runtime_api::client::orchestrator::HttpRequest,
        ) -> aws_smithy_runtime_api::client::http::HttpConnectorFuture {
            assert!(request.uri().contains("sts.us-west-2."));
            aws_smithy_runtime_api::client::http::HttpConnectorFuture::new(async {
                Ok(
                    aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                        200_u16.try_into().unwrap(),
                        aws_smithy_types::body::SdkBody::from(
                            r#"<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
                        <AssumeRoleResult><Credentials>
                        <AccessKeyId>role-access</AccessKeyId><SecretAccessKey>role-secret</SecretAccessKey>
                        <SessionToken>role-session</SessionToken><Expiration>2100-01-01T00:00:00Z</Expiration>
                        </Credentials><AssumedRoleUser><Arn>arn:aws:sts::123456789012:assumed-role/smoke/session</Arn>
                        <AssumedRoleId>smoke:session</AssumedRoleId></AssumedRoleUser></AssumeRoleResult>
                        <ResponseMetadata><RequestId>smoke</RequestId></ResponseMetadata></AssumeRoleResponse>"#,
                        ),
                    ),
                )
            })
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn role_profile_uses_region_when_acquiring_sts_credentials() {
        use aws_smithy_runtime_api::client::http::{SharedHttpConnector, http_client_fn};
        let files = aws_runtime::env_config::file::EnvConfigFiles::builder()
            .include_default_config_file(false)
            .include_default_credentials_file(false)
            .with_contents(
                aws_runtime::env_config::file::EnvConfigFileKind::Config,
                "[profile smoke]\nrole_arn = arn:aws:iam::123456789012:role/smoke\nsource_profile = source\n\n[profile source]\naws_access_key_id = source-access\naws_secret_access_key = source-secret\n",
            ).build();
        let config = aws_config::provider_config::ProviderConfig::without_region()
            .with_http_client(http_client_fn(|_, _| {
                SharedHttpConnector::new(StsConnector)
            }));
        let credentials = profile_provider(
            "smoke",
            Some("us-west-2".into()),
            config,
            aws_config::profile::ProfileFileCredentialsProvider::builder().profile_files(files),
        )
        .await
        .unwrap();
        let credentials = credentials.provide_credentials().await.unwrap();
        assert_eq!(credentials.access_key_id(), "role-access");
        assert_eq!(credentials.secret_access_key(), "role-secret");
        assert_eq!(credentials.session_token(), Some("role-session"));
        assert!(credentials.expiry().is_some());
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    const CALLER_PROFILES: &str = "[profile region-only]
region = us-east-1

[profile partial-keys]
region = us-east-1
aws_access_key_id = litellm-qa-access-key-id

[profile secret-only]
region = us-east-1
aws_secret_access_key = litellm-qa-secret-access-key

[profile sso-start-url]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
region = us-east-1

[profile sso-session]
sso_session = litellm-qa-never-logged-in
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
region = us-east-1

[sso-session litellm-qa-never-logged-in]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1

[profile credential-process]
credential_process = /bin/false
region = us-east-1

[profile assumed-role]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = region-only
region = us-east-1

[profile role-sso-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = sso-start-url
region = us-east-1

[profile role-partial-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = partial-keys
region = us-east-1

[profile loop-a]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = loop-b
region = us-east-1

[profile loop-b]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = loop-a
region = us-east-1

[profile process-with-stray-key]
credential_process = /bin/false
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile imds-source-with-stray-key]
credential_source = Ec2InstanceMetadata
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile sso-with-stray-key]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile role-process-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = process-with-stray-key
region = us-east-1

[profile role-imds-source-with-stray-key]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
credential_source = Ec2InstanceMetadata
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile role-imds-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
credential_source = Ec2InstanceMetadata
region = us-east-1

[profile role-self-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = role-self-source
region = us-east-1

[profile role-self-source-partial-keys]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = role-self-source-partial-keys
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1
";

    const DEFAULT_SSO_PROFILE: &str = "[default]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
region = us-east-1
";

    const NO_KEYS: KeyHalves = KeyHalves {
        access_key_id: false,
        secret_access_key: false,
    };

    fn profile_files(config: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config"), config).unwrap();
        std::fs::write(dir.path().join("credentials"), "").unwrap();
        dir
    }

    #[rstest::fixture]
    fn profile_dir() -> tempfile::TempDir {
        profile_files(CALLER_PROFILES)
    }

    fn profile_env(dir: &tempfile::TempDir, aws_profile: Option<&str>) -> Env {
        let config = dir.path().join("config");
        let credentials = dir.path().join("credentials");
        let files = [
            ("AWS_CONFIG_FILE", config.to_str().unwrap()),
            ("AWS_SHARED_CREDENTIALS_FILE", credentials.to_str().unwrap()),
        ];
        match aws_profile {
            Some(profile) => Env::from_slice(&[files[0], files[1], ("AWS_PROFILE", profile)]),
            None => Env::from_slice(&files),
        }
    }

    async fn profile_load_failure(dir: &tempfile::TempDir, name: &str) -> Error {
        use aws_runtime::env_config::file::{EnvConfigFileKind, EnvConfigFiles};
        let files = EnvConfigFiles::builder()
            .include_default_config_file(false)
            .include_default_credentials_file(false)
            .with_file(EnvConfigFileKind::Config, dir.path().join("config"))
            .with_file(
                EnvConfigFileKind::Credentials,
                dir.path().join("credentials"),
            )
            .build();
        let provider = profile_provider(
            name,
            Some("us-east-1".into()),
            aws_config::provider_config::ProviderConfig::without_region(),
            aws_config::profile::ProfileFileCredentialsProvider::builder().profile_files(files),
        )
        .await
        .unwrap();
        Error::credentials(CredentialFlow::Profile)(
            provider.provide_credentials().await.unwrap_err(),
        )
    }

    fn profile_provider_failure(
        flow: CredentialFlow,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Error {
        Error::credentials(flow)(CredentialsError::provider_error(
            CredentialsError::provider_error(cause),
        ))
    }

    fn sso_portal_answer(
        flow: CredentialFlow,
        answer: aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError,
        status: u16,
    ) -> Error {
        profile_provider_failure(
            flow,
            aws_smithy_runtime_api::client::result::SdkError::service_error(
                answer,
                aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                    status.try_into().unwrap(),
                    aws_smithy_types::body::SdkBody::empty(),
                ),
            ),
        )
    }

    fn sso_portal_code(
        code: &str,
    ) -> aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError {
        aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError::generic(
            aws_smithy_types::error::ErrorMetadata::builder()
                .code(code)
                .build(),
        )
    }

    fn sso_token_failure(flow: CredentialFlow) -> Error {
        profile_provider_failure(
            flow,
            aws_credential_types::provider::error::TokenError::provider_error(
                "the SSO token has expired and cannot be refreshed",
            ),
        )
    }

    fn unreachable_endpoint() -> aws_smithy_runtime_api::client::result::ConnectorError {
        aws_smithy_runtime_api::client::result::ConnectorError::io(
            std::io::Error::from(std::io::ErrorKind::ConnectionRefused).into(),
        )
    }

    async fn named_for(
        failure: Error,
        selection: ProfileSelection,
        environment_keys: KeyHalves,
        env: &Env,
    ) -> Error {
        named_credential_failure(
            failure,
            selection,
            NO_KEYS,
            environment_keys,
            &Fs::real(),
            env,
        )
        .await
    }

    #[rstest::rstest]
    #[case::missing_profile(
        "absent",
        "the AWS profile absent is not in the AWS config or credentials files"
    )]
    #[case::region_only(
        "region-only",
        "the AWS profile region-only has no credentials, add aws_access_key_id and aws_secret_access_key, an SSO login or another credential source to it"
    )]
    #[case::partial_keys(
        "partial-keys",
        "the AWS profile partial-keys sets aws_access_key_id without aws_secret_access_key, set both keys or neither"
    )]
    #[case::secret_only(
        "secret-only",
        "the AWS profile secret-only sets aws_secret_access_key without aws_access_key_id, set both keys or neither"
    )]
    #[case::sso_start_url_without_a_cached_token(
        "sso-start-url",
        "the AWS profile sso-start-url uses AWS SSO and has no valid login, run `aws sso login --profile sso-start-url`"
    )]
    #[case::sso_session_without_a_cached_token(
        "sso-session",
        "the AWS profile sso-session uses AWS SSO and has no valid login, run `aws sso login --profile sso-session`"
    )]
    #[case::role_whose_source_profile_has_no_sso_login(
        "role-sso-source",
        "the AWS profile sso-start-url uses AWS SSO and has no valid login, run `aws sso login --profile sso-start-url`"
    )]
    #[case::role_whose_source_profile_has_partial_keys(
        "role-partial-source",
        "the AWS profile partial-keys sets aws_access_key_id without aws_secret_access_key, set both keys or neither"
    )]
    #[case::sso_ahead_of_a_stray_key(
        "sso-with-stray-key",
        "the AWS profile sso-with-stray-key uses AWS SSO and has no valid login, run `aws sso login --profile sso-with-stray-key`"
    )]
    #[case::role_sourcing_its_own_partial_keys(
        "role-self-source-partial-keys",
        "the AWS profile role-self-source-partial-keys sets aws_access_key_id without aws_secret_access_key, set both keys or neither"
    )]
    #[tokio::test]
    async fn a_profile_failure_the_caller_must_fix_is_named_with_its_fix(
        profile_dir: tempfile::TempDir,
        #[case] name: &str,
        #[case] message: &str,
    ) {
        let failure = profile_load_failure(&profile_dir, name).await;
        let named = named_for(
            failure,
            ProfileSelection::Named(name.into()),
            NO_KEYS,
            &profile_env(&profile_dir, None),
        )
        .await;
        assert_eq!(named.to_string(), message);
        assert!(named.is_unusable_caller_credentials());
    }

    #[cfg(unix)]
    #[rstest::rstest]
    #[case::credential_process("credential-process")]
    #[case::role_whose_source_profile_has_no_credentials("assumed-role")]
    #[case::source_profile_loop("loop-a")]
    #[case::role_sourcing_itself_without_keys("role-self-source")]
    #[case::credential_process_ahead_of_a_stray_key("process-with-stray-key")]
    #[case::role_whose_source_runs_a_credential_process("role-process-source")]
    #[tokio::test]
    async fn a_profile_whose_credential_source_failed_keeps_its_error(
        profile_dir: tempfile::TempDir,
        #[case] name: &str,
    ) {
        let failure = profile_load_failure(&profile_dir, name).await;
        let named = named_for(
            failure.clone(),
            ProfileSelection::Named(name.into()),
            NO_KEYS,
            &profile_env(&profile_dir, None),
        )
        .await;
        assert_eq!(named, failure);
        assert!(!named.is_unusable_caller_credentials());
    }

    #[rstest::rstest]
    #[case::login_rejected(
        aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError::UnauthorizedException(
            aws_sdk_sso::types::error::UnauthorizedException::builder()
                .message("Session token not found or invalid")
                .build(),
        ),
        401,
        true
    )]
    #[case::throttled(
        aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError::TooManyRequestsException(
            aws_sdk_sso::types::error::TooManyRequestsException::builder().build(),
        ),
        429,
        false
    )]
    #[case::portal_error(sso_portal_code("InternalServerException"), 500, false)]
    #[case::forbidden(sso_portal_code("ForbiddenException"), 403, false)]
    #[tokio::test]
    async fn only_an_sso_portal_answer_that_rejects_the_login_is_named(
        profile_dir: tempfile::TempDir,
        #[case] answer: aws_sdk_sso::operation::get_role_credentials::GetRoleCredentialsError,
        #[case] status: u16,
        #[case] renamed: bool,
        #[values(CredentialFlow::Profile, CredentialFlow::DefaultChain)] flow: CredentialFlow,
    ) {
        let failure = sso_portal_answer(flow, answer, status);
        let selection = match flow {
            CredentialFlow::Profile => ProfileSelection::Named("sso-start-url".into()),
            _ => ProfileSelection::DefaultChain,
        };
        let named = named_for(
            failure.clone(),
            selection,
            NO_KEYS,
            &profile_env(&profile_dir, Some("sso-start-url")),
        )
        .await;
        assert_eq!(named != failure, renamed);
        assert_eq!(named.is_unusable_caller_credentials(), renamed);
    }

    #[rstest::rstest]
    #[case::named_profile(
        CredentialFlow::Profile,
        ProfileSelection::Named("sso-start-url".into())
    )]
    #[case::default_chain(CredentialFlow::DefaultChain, ProfileSelection::DefaultChain)]
    #[case::role_source(CredentialFlow::AssumeRole, ProfileSelection::RoleSource)]
    #[tokio::test]
    async fn an_unreachable_credential_endpoint_keeps_its_error(
        profile_dir: tempfile::TempDir,
        #[case] flow: CredentialFlow,
        #[case] selection: ProfileSelection,
    ) {
        let failure = profile_provider_failure(flow, unreachable_endpoint());
        let named = named_for(
            failure.clone(),
            selection,
            NO_KEYS,
            &profile_env(&profile_dir, Some("sso-start-url")),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[rstest::rstest]
    #[case::selected_sso_profile(
        sso_token_failure(CredentialFlow::DefaultChain),
        Some("sso-session"),
        Some(
            "the AWS profile sso-session uses AWS SSO and has no valid login, run `aws sso login --profile sso-session`"
        )
    )]
    #[case::selected_partial_keys(
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::invalid_configuration(
            "ProfileFile provider could not be built"
        )),
        Some("partial-keys"),
        Some(
            "the AWS profile partial-keys sets aws_access_key_id without aws_secret_access_key, set both keys or neither"
        )
    )]
    #[case::container_failure_behind_a_region_only_profile(
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::provider_error(
            "container credentials endpoint answered 500"
        )),
        Some("region-only"),
        None
    )]
    #[case::container_failure_behind_a_missing_profile(
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::provider_error(
            "container credentials endpoint answered 403"
        )),
        Some("absent"),
        None
    )]
    #[case::empty_chain_behind_a_missing_profile(
        empty_default_chain(),
        Some("absent"),
        Some(
            "the AWS profile absent that AWS_PROFILE selects is not in the AWS config or credentials files"
        )
    )]
    #[case::empty_chain(empty_default_chain(), Some("region-only"), Some(NO_CREDENTIALS_FOUND))]
    #[case::container_failure_with_no_default_profile(
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::provider_error(
            "container credentials endpoint answered 500"
        )),
        None,
        None
    )]
    #[tokio::test]
    async fn a_default_chain_failure_is_named_only_for_what_its_profile_provider_raised(
        profile_dir: tempfile::TempDir,
        #[case] failure: Error,
        #[case] aws_profile: Option<&str>,
        #[case] message: Option<&str>,
    ) {
        let named = named_for(
            failure.clone(),
            ProfileSelection::DefaultChain,
            NO_KEYS,
            &profile_env(&profile_dir, aws_profile),
        )
        .await;
        match message {
            Some(message) => assert_eq!(named.to_string(), message),
            None => assert_eq!(named, failure),
        }
    }

    #[tokio::test]
    async fn the_default_profile_a_file_defines_is_the_default_chain_profile() {
        let dir = profile_files(DEFAULT_SSO_PROFILE);
        let named = named_for(
            sso_token_failure(CredentialFlow::DefaultChain),
            ProfileSelection::DefaultChain,
            NO_KEYS,
            &profile_env(&dir, None),
        )
        .await;
        assert_eq!(
            named.to_string(),
            "the AWS profile default uses AWS SSO and has no valid login, run `aws sso login --profile default`"
        );
    }

    fn role_source_failure(
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> aws_smithy_runtime_api::client::result::SdkError<
        aws_sdk_sts::operation::assume_role::AssumeRoleError,
        aws_smithy_runtime_api::client::orchestrator::HttpResponse,
    > {
        aws_smithy_runtime_api::client::result::SdkError::dispatch_failure(
            aws_smithy_runtime_api::client::result::ConnectorError::other(cause.into(), None),
        )
    }

    #[rstest::rstest]
    #[case::source_profile_without_sso_login(
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::provider_error(
                aws_credential_types::provider::error::TokenError::provider_error(
                    "failed to load the cached SSO token"
                )
            ))
        )),
        "sso-session",
        true
    )]
    #[case::source_chain_found_nothing(
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::not_loaded(
                "no providers in chain provided credentials"
            ))
        )),
        "region-only",
        true
    )]
    #[case::source_profile_s_own_source_found_nothing(
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::not_loaded(
                "no providers in chain provided credentials"
            ))
        )),
        "role-imds-source",
        false
    )]
    #[case::sts_refused(
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            aws_smithy_runtime_api::client::result::SdkError::service_error(
                aws_sdk_sts::operation::assume_role::AssumeRoleError::generic(
                    aws_smithy_types::error::ErrorMetadata::builder()
                        .code("AccessDenied")
                        .build()
                ),
                aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                    403_u16.try_into().unwrap(),
                    aws_smithy_types::body::SdkBody::empty()
                )
            )
        )),
        "sso-session",
        false
    )]
    #[case::sts_unreachable(
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            aws_smithy_runtime_api::client::result::SdkError::<
                aws_sdk_sts::operation::assume_role::AssumeRoleError,
                aws_smithy_runtime_api::client::orchestrator::HttpResponse,
            >::dispatch_failure(unreachable_endpoint())
        )),
        "sso-session",
        false
    )]
    #[tokio::test]
    async fn a_role_is_named_after_its_source_profile_only_when_sts_was_not_reached(
        profile_dir: tempfile::TempDir,
        #[case] failure: Error,
        #[case] aws_profile: &str,
        #[case] renamed: bool,
    ) {
        let named = named_for(
            failure.clone(),
            ProfileSelection::RoleSource,
            NO_KEYS,
            &profile_env(&profile_dir, Some(aws_profile)),
        )
        .await;
        assert_eq!(named != failure, renamed);
        assert_eq!(named.is_unusable_caller_credentials(), renamed);
    }

    const NO_CREDENTIALS_FOUND: &str = "no AWS credentials were found, none are set for the call, in the environment or in the AWS config files, and no container or instance metadata endpoint supplied any";

    fn container_outage() -> Error {
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::provider_error(
            "container credentials endpoint answered 500",
        ))
    }

    fn empty_default_chain() -> Error {
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::not_loaded(
            "no providers in chain provided credentials",
        ))
    }

    #[rstest::rstest]
    #[case::access_key_only_empty_chain(
        KeyHalves { access_key_id: true, secret_access_key: false },
        empty_default_chain(),
        Some("the environment sets AWS_ACCESS_KEY_ID without AWS_SECRET_ACCESS_KEY, set both or neither")
    )]
    #[case::access_key_only_container_outage(
        KeyHalves { access_key_id: true, secret_access_key: false },
        container_outage(),
        None
    )]
    #[case::secret_only_empty_chain(
        KeyHalves { access_key_id: false, secret_access_key: true },
        empty_default_chain(),
        Some(NO_CREDENTIALS_FOUND)
    )]
    #[case::secret_only_container_outage(
        KeyHalves { access_key_id: false, secret_access_key: true },
        container_outage(),
        None
    )]
    #[case::neither_empty_chain(NO_KEYS, empty_default_chain(), Some(NO_CREDENTIALS_FOUND))]
    #[case::neither_container_outage(NO_KEYS, container_outage(), None)]
    #[tokio::test]
    async fn only_an_access_key_without_its_secret_names_the_environment(
        profile_dir: tempfile::TempDir,
        #[case] environment_keys: KeyHalves,
        #[case] failure: Error,
        #[case] message: Option<&str>,
    ) {
        let named = named_for(
            failure.clone(),
            ProfileSelection::DefaultChain,
            environment_keys,
            &profile_env(&profile_dir, None),
        )
        .await;
        match message {
            Some(message) => assert_eq!(named.to_string(), message),
            None => assert_eq!(named, failure),
        }
    }

    #[rstest::rstest]
    #[case::access_key_without_secret(&[("AWS_ACCESS_KEY_ID", "key")], true)]
    #[case::access_key_with_blank_secret(&[("AWS_ACCESS_KEY_ID", "key"), ("AWS_SECRET_ACCESS_KEY", " ")], true)]
    #[case::blank_access_key(&[("AWS_ACCESS_KEY_ID", "")], false)]
    #[case::blank_access_key_with_secret(&[("AWS_ACCESS_KEY_ID", " "), ("AWS_SECRET_ACCESS_KEY", "secret")], false)]
    #[case::secret_only(&[("AWS_SECRET_ACCESS_KEY", "secret")], false)]
    #[case::both(&[("AWS_ACCESS_KEY_ID", "key"), ("AWS_SECRET_ACCESS_KEY", "secret")], false)]
    fn a_blank_environment_key_counts_as_unset(
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] lacks_the_secret: bool,
    ) {
        let lookup = |name: &str| {
            variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| (*value).to_owned())
        };
        assert_eq!(
            KeyHalves::in_environment(&lookup).lack_the_secret(),
            lacks_the_secret
        );
    }

    fn sts_refused() -> Error {
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            aws_smithy_runtime_api::client::result::SdkError::service_error(
                aws_sdk_sts::operation::assume_role::AssumeRoleError::generic(
                    aws_smithy_types::error::ErrorMetadata::builder()
                        .code("AccessDenied")
                        .build(),
                ),
                aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                    403_u16.try_into().unwrap(),
                    aws_smithy_types::body::SdkBody::empty(),
                ),
            ),
        ))
    }

    fn sts_unreachable() -> Error {
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            aws_smithy_runtime_api::client::result::SdkError::<
                aws_sdk_sts::operation::assume_role::AssumeRoleError,
                aws_smithy_runtime_api::client::orchestrator::HttpResponse,
            >::dispatch_failure(unreachable_endpoint()),
        ))
    }

    fn role_source_found_nothing() -> Error {
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::not_loaded(
                "no providers in chain provided credentials",
            )),
        ))
    }

    fn role_source_outage() -> Error {
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::provider_error(
                "container credentials endpoint answered 500",
            )),
        ))
    }

    #[derive(Clone, Copy, Debug)]
    enum LookupEnd {
        EmptyDefaultChain,
        InstanceMetadataAbsent,
        RoleSourceFoundNothing,
        ContainerOutage,
        InstanceMetadataOutage,
        UnreachableProfileEndpoint,
        RoleSourceOutage,
        StsRefused,
        StsUnreachable,
    }

    impl LookupEnd {
        async fn failure(self) -> (ProfileSelection, Error) {
            match self {
                Self::EmptyDefaultChain => (ProfileSelection::DefaultChain, empty_default_chain()),
                Self::InstanceMetadataAbsent => (
                    ProfileSelection::DefaultChain,
                    instance_metadata_failure(405).await,
                ),
                Self::RoleSourceFoundNothing => {
                    (ProfileSelection::RoleSource, role_source_found_nothing())
                }
                Self::ContainerOutage => (ProfileSelection::DefaultChain, container_outage()),
                Self::InstanceMetadataOutage => (
                    ProfileSelection::DefaultChain,
                    instance_metadata_failure(500).await,
                ),
                Self::UnreachableProfileEndpoint => (
                    ProfileSelection::DefaultChain,
                    profile_provider_failure(CredentialFlow::DefaultChain, unreachable_endpoint()),
                ),
                Self::RoleSourceOutage => (ProfileSelection::RoleSource, role_source_outage()),
                Self::StsRefused => (ProfileSelection::RoleSource, sts_refused()),
                Self::StsUnreachable => (ProfileSelection::RoleSource, sts_unreachable()),
            }
        }
    }

    async fn named_at(
        end: LookupEnd,
        call_keys: KeyHalves,
        environment_keys: KeyHalves,
        env: &Env,
    ) -> (Error, Error) {
        let (selection, failure) = end.failure().await;
        let named = named_credential_failure(
            failure.clone(),
            selection,
            call_keys,
            environment_keys,
            &Fs::real(),
            env,
        )
        .await;
        (failure, named)
    }

    const ENVIRONMENT_ACCESS_KEY_ONLY: KeyHalves = KeyHalves {
        access_key_id: true,
        secret_access_key: false,
    };

    #[rstest::rstest]
    #[tokio::test]
    async fn an_aws_profile_no_file_defines_is_named_when_the_lookup_found_nothing(
        profile_dir: tempfile::TempDir,
        #[values(
            LookupEnd::EmptyDefaultChain,
            LookupEnd::InstanceMetadataAbsent,
            LookupEnd::RoleSourceFoundNothing
        )]
        end: LookupEnd,
    ) {
        let (_, named) = named_at(
            end,
            NO_KEYS,
            NO_KEYS,
            &profile_env(&profile_dir, Some("absent")),
        )
        .await;
        assert_eq!(
            named.to_string(),
            "the AWS profile absent that AWS_PROFILE selects is not in the AWS config or credentials files"
        );
        assert!(named.is_unusable_caller_credentials());
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn an_aws_profile_no_file_defines_leaves_an_outage_its_own_error(
        profile_dir: tempfile::TempDir,
        #[values(
            LookupEnd::ContainerOutage,
            LookupEnd::InstanceMetadataOutage,
            LookupEnd::UnreachableProfileEndpoint,
            LookupEnd::RoleSourceOutage,
            LookupEnd::StsRefused,
            LookupEnd::StsUnreachable
        )]
        end: LookupEnd,
    ) {
        let (failure, named) = named_at(
            end,
            NO_KEYS,
            NO_KEYS,
            &profile_env(&profile_dir, Some("absent")),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn an_environment_access_key_without_its_secret_is_named_when_the_lookup_found_nothing(
        profile_dir: tempfile::TempDir,
        #[values(
            LookupEnd::EmptyDefaultChain,
            LookupEnd::InstanceMetadataAbsent,
            LookupEnd::RoleSourceFoundNothing
        )]
        end: LookupEnd,
    ) {
        let (_, named) = named_at(
            end,
            NO_KEYS,
            ENVIRONMENT_ACCESS_KEY_ONLY,
            &profile_env(&profile_dir, None),
        )
        .await;
        assert_eq!(
            named.to_string(),
            "the environment sets AWS_ACCESS_KEY_ID without AWS_SECRET_ACCESS_KEY, set both or neither"
        );
        assert!(named.is_unusable_caller_credentials());
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn an_environment_access_key_without_its_secret_leaves_an_outage_its_own_error(
        profile_dir: tempfile::TempDir,
        #[values(
            LookupEnd::ContainerOutage,
            LookupEnd::InstanceMetadataOutage,
            LookupEnd::UnreachableProfileEndpoint,
            LookupEnd::RoleSourceOutage,
            LookupEnd::StsRefused,
            LookupEnd::StsUnreachable
        )]
        end: LookupEnd,
    ) {
        let (failure, named) = named_at(
            end,
            NO_KEYS,
            ENVIRONMENT_ACCESS_KEY_ONLY,
            &profile_env(&profile_dir, None),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[rstest::rstest]
    #[case::access_key_only(
        KeyHalves { access_key_id: true, secret_access_key: false },
        "this call's AWS settings give an access key ID without a secret access key, set both or neither"
    )]
    #[case::secret_only(
        KeyHalves { access_key_id: false, secret_access_key: true },
        "this call's AWS settings give a secret access key without an access key ID, set both or neither"
    )]
    #[tokio::test]
    async fn half_a_key_pair_the_call_set_is_named_when_the_lookup_found_nothing(
        profile_dir: tempfile::TempDir,
        #[case] call_keys: KeyHalves,
        #[case] message: &str,
        #[values(None, Some("absent"))] aws_profile: Option<&str>,
        #[values(
            LookupEnd::EmptyDefaultChain,
            LookupEnd::InstanceMetadataAbsent,
            LookupEnd::RoleSourceFoundNothing
        )]
        end: LookupEnd,
    ) {
        let (_, named) = named_at(
            end,
            call_keys,
            ENVIRONMENT_ACCESS_KEY_ONLY,
            &profile_env(&profile_dir, aws_profile),
        )
        .await;
        assert_eq!(named.to_string(), message);
        assert!(named.is_unusable_caller_credentials());
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn half_a_key_pair_the_call_set_leaves_an_outage_its_own_error(
        profile_dir: tempfile::TempDir,
        #[values(
            KeyHalves { access_key_id: true, secret_access_key: false },
            KeyHalves { access_key_id: false, secret_access_key: true }
        )]
        call_keys: KeyHalves,
        #[values(None, Some("absent"))] aws_profile: Option<&str>,
        #[values(
            LookupEnd::ContainerOutage,
            LookupEnd::InstanceMetadataOutage,
            LookupEnd::UnreachableProfileEndpoint,
            LookupEnd::RoleSourceOutage,
            LookupEnd::StsRefused,
            LookupEnd::StsUnreachable
        )]
        end: LookupEnd,
    ) {
        let (failure, named) = named_at(
            end,
            call_keys,
            ENVIRONMENT_ACCESS_KEY_ONLY,
            &profile_env(&profile_dir, aws_profile),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[rstest::rstest]
    #[case::access_key_only(Some("key"), None, &[], KeyHalves { access_key_id: true, secret_access_key: false })]
    #[case::secret_only(None, Some("secret"), &[], KeyHalves { access_key_id: false, secret_access_key: true })]
    #[case::blank_access_key(Some(" "), None, &[], NO_KEYS)]
    #[case::access_key_from_the_environment(
        Some("key"),
        None,
        &[("AWS_ACCESS_KEY_ID", "key")],
        NO_KEYS
    )]
    #[case::access_key_beside_another_environment_key(
        Some("key"),
        None,
        &[("AWS_ACCESS_KEY_ID", "other")],
        KeyHalves { access_key_id: true, secret_access_key: false }
    )]
    fn only_a_key_the_call_itself_set_counts_as_the_call_s(
        #[case] access_key_id: Option<&str>,
        #[case] secret_access_key: Option<&str>,
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] call_keys: KeyHalves,
    ) {
        let lookup = |name: &str| {
            variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| (*value).to_owned())
        };
        let config = AwsAuthConfig {
            access_key_id: access_key_id.map(SecretValue::new),
            secret_access_key: secret_access_key.map(SecretValue::new),
            ..AwsAuthConfig::default()
        };
        assert_eq!(KeyHalves::in_call(&config, &lookup), call_keys);
    }

    #[rstest::rstest]
    #[case::credential_source("imds-source-with-stray-key")]
    #[case::role_credential_source("role-imds-source-with-stray-key")]
    #[tokio::test]
    async fn a_stray_key_does_not_hide_a_named_credential_source(
        profile_dir: tempfile::TempDir,
        #[case] name: &str,
    ) {
        let failure = profile_provider_failure(
            CredentialFlow::Profile,
            std::io::Error::other("the instance metadata service did not answer"),
        );
        let named = named_for(
            failure.clone(),
            ProfileSelection::Named(name.into()),
            NO_KEYS,
            &profile_env(&profile_dir, None),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[derive(Debug)]
    struct InstanceMetadataConnector(u16);

    impl aws_smithy_runtime_api::client::http::HttpConnector for InstanceMetadataConnector {
        fn call(
            &self,
            _: aws_smithy_runtime_api::client::orchestrator::HttpRequest,
        ) -> aws_smithy_runtime_api::client::http::HttpConnectorFuture {
            let status = self.0;
            aws_smithy_runtime_api::client::http::HttpConnectorFuture::new(async move {
                Ok(
                    aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                        status.try_into().unwrap(),
                        aws_smithy_types::body::SdkBody::from("Method Not Allowed"),
                    ),
                )
            })
        }
    }

    async fn instance_metadata_answer(status: u16) -> aws_config::imds::client::error::ImdsError {
        use aws_smithy_runtime_api::client::http::{SharedHttpConnector, http_client_fn};
        let config = aws_config::provider_config::ProviderConfig::without_region()
            .with_http_client(http_client_fn(move |_, _| {
                SharedHttpConnector::new(InstanceMetadataConnector(status))
            }));
        aws_config::imds::Client::builder()
            .configure(&config)
            .max_attempts(1)
            .build()
            .get("/latest/meta-data/iam/security-credentials/")
            .await
            .unwrap_err()
    }

    async fn instance_metadata_failure(status: u16) -> Error {
        Error::credentials(CredentialFlow::DefaultChain)(CredentialsError::provider_error(
            instance_metadata_answer(status).await,
        ))
    }

    #[rstest::rstest]
    #[case::method_not_allowed(405, true)]
    #[case::not_found(404, true)]
    #[case::forbidden(403, true)]
    #[case::server_error(500, false)]
    #[case::unavailable(503, false)]
    #[tokio::test]
    async fn an_instance_metadata_service_that_is_not_aws_s_means_no_credentials(
        profile_dir: tempfile::TempDir,
        #[case] status: u16,
        #[case] renamed: bool,
        #[values(ProfileSelection::DefaultChain, ProfileSelection::RoleSource)]
        selection: ProfileSelection,
        #[values(None, Some("region-only"))] aws_profile: Option<&str>,
    ) {
        let failure = instance_metadata_failure(status).await;
        let named = named_for(
            failure.clone(),
            selection,
            NO_KEYS,
            &profile_env(&profile_dir, aws_profile),
        )
        .await;
        assert_eq!(named != failure, renamed);
        assert_eq!(named.is_unusable_caller_credentials(), renamed);
        if renamed {
            assert_eq!(named.to_string(), NO_CREDENTIALS_FOUND);
        }
    }

    #[rstest::rstest]
    #[case::role_credential_source("role-imds-source")]
    #[case::role_credential_source_with_stray_key("role-imds-source-with-stray-key")]
    #[case::credential_source_with_stray_key("imds-source-with-stray-key")]
    #[tokio::test]
    async fn an_instance_metadata_failure_a_selected_profile_asked_for_keeps_its_error(
        profile_dir: tempfile::TempDir,
        #[case] aws_profile: &str,
        #[values(ProfileSelection::DefaultChain, ProfileSelection::RoleSource)]
        selection: ProfileSelection,
    ) {
        let failure = instance_metadata_failure(405).await;
        let named = named_for(
            failure.clone(),
            selection,
            NO_KEYS,
            &profile_env(&profile_dir, Some(aws_profile)),
        )
        .await;
        assert_eq!(named, failure);
    }

    #[tokio::test]
    async fn a_profile_no_profile_file_names_is_not_found() {
        let profile = "litellm-auth-aws-test-profile-that-is-never-configured";
        let config = AwsAuthConfig {
            profile_name: Some(profile.into()),
            region_name: Some("us-east-1".into()),
            ..Default::default()
        };
        let error = AwsAuthService::default()
            .resolve_credentials(config, &no_env)
            .await
            .unwrap_err();
        assert_eq!(
            error,
            Error::ProfileNotFound {
                profile: profile.into()
            }
        );
    }

    #[rstest::rstest]
    #[case::access_key(Some("source-access"), None)]
    #[case::secret_key(None, Some("source-secret"))]
    #[case::source_pair(Some("source-access"), Some("source-secret"))]
    #[tokio::test]
    async fn explicit_source_keys_cannot_reuse_an_ambient_role(
        #[case] access_key: Option<&str>,
        #[case] secret_key: Option<&str>,
    ) {
        let role = "arn:aws:iam::123456789012:role/target";
        let running_as = RunningAs {
            role: role.to_string(),
            config: AwsAuthConfig {
                access_key_id: access_key.map(SecretValue::new),
                secret_access_key: secret_key.map(SecretValue::new),
                ..Default::default()
            },
            environment_keys: false,
            sts_region: None,
            loader: NativeProviderLoader::default(),
        };
        assert!(!running_as.is_target(Some(role)).await);
    }

    #[test]
    fn secret_names_cover_environment_reads() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::BTreeSet::<String>::new(),
        ));
        let recorded = seen.clone();
        let env = |name: &str| {
            recorded.lock().unwrap().insert(name.to_string());
            None
        };
        bedrock_region(None, &AwsParams::default(), &env, &|_| None);
        aws_auth_config(&AwsParams::default(), &env);
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .all(|name| AwsParams::secret_names().contains(&name.as_str()))
        );
    }

    #[rstest::rstest]
    #[case::param_wins(Some("from-params"), &[(AWS_SECRET_ACCESS_KEY, "from-env")], Some("from-params"))]
    #[case::blank_param_counts_as_set(Some("  "), &[(AWS_SECRET_ACCESS_KEY, "from-env")], Some("  "))]
    #[case::blank_environment_counts_as_set(None, &[(AWS_SECRET_ACCESS_KEY, "")], Some(""))]
    #[case::absent_param_falls_to_environment(None, &[(AWS_SECRET_ACCESS_KEY, "from-env")], Some("from-env"))]
    #[case::nothing(None, &[], None)]
    fn auth_config_reads_each_spec_from_params_then_the_environment(
        #[case] aws_secret_access_key: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: Option<&str>,
    ) {
        let params = AwsParams {
            aws_secret_access_key: aws_secret_access_key.map(str::to_string),
            ..AwsParams::default()
        };
        let env = |key: &str| {
            environment
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        };

        assert_eq!(
            aws_auth_config(&params, &env)
                .secret_access_key
                .as_ref()
                .map(SecretValue::expose),
            expected
        );
        assert_eq!(
            aws_auth_config(&AwsParams::default(), &|key: &str| (key == AWS_REGION)
                .then(|| "sa-east-1".to_string()))
            .region_name
            .as_deref(),
            Some("sa-east-1")
        );
    }

    #[rstest::rstest]
    #[case::call_params(Some("us-east-2"), Some("eu-west-1"), &[(AWS_REGION_NAME, "ap-south-1")], Some("eu-west-1"))]
    #[case::model_region(Some("us-east-2"), None, &[(AWS_REGION_NAME, "ap-south-1")], Some("us-east-2"))]
    #[case::aws_region_name(None, None, &[(AWS_REGION_NAME, "ap-south-1")], Some("ap-south-1"))]
    #[case::aws_region(None, None, &[(AWS_REGION, "sa-east-1"), (AWS_DEFAULT_REGION, "eu-north-1")], Some("sa-east-1"))]
    #[case::nothing(None, None, &[], None)]
    fn a_region_comes_from_the_call_then_the_model_then_the_environment(
        #[case] model_region: Option<&str>,
        #[case] aws_region_name: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: Option<&str>,
    ) {
        let params = AwsParams {
            aws_region_name: aws_region_name.map(str::to_string),
            ..AwsParams::default()
        };
        let env = |key: &str| {
            environment
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        };

        assert_eq!(
            resolve_aws_region(model_region, &params, &env).as_deref(),
            expected
        );
        assert_eq!(
            bedrock_region(model_region, &params, &env, &|_| None),
            expected.unwrap_or(DEFAULT_BEDROCK_REGION)
        );
    }

    #[rstest::rstest]
    #[case::default_region(&[(AWS_DEFAULT_REGION, "eu-north-1")], "eu-north-1")]
    #[case::blank_default_region(&[(AWS_DEFAULT_REGION, "")], DEFAULT_BEDROCK_REGION)]
    #[case::aws_region_outranks_it(&[(AWS_DEFAULT_REGION, "eu-north-1"), (AWS_REGION, "sa-east-1")], "sa-east-1")]
    fn bedrock_falls_back_to_the_boto3_session_region(
        #[case] environment: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let env = |key: &str| {
            environment
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        };

        assert_eq!(
            bedrock_region(None, &AwsParams::default(), &env, &|_| None),
            expected
        );
    }

    fn parity_inputs() -> (String, Vec<u8>, HeaderMap) {
        (
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-text-express-v1/invoke"
                .to_string(),
            br#"{"input":"hello"}"#.to_vec(),
            HeaderMap::from_iter([(CONTENT_TYPE, HeaderValue::from_static("application/json"))]),
        )
    }

    #[test]
    fn reads_the_region_field_of_a_model_arn_not_the_account_id() {
        // Python's `_get_aws_region_from_model_arn` splits the whole ARN and
        // takes field 3. Stripping `arn:` first shifts every field down one, so
        // the region is field 2 here. Taking field 3 after the strip returns
        // the account id, which is not a region at all.
        let (_, region) = bedrock_model_id_and_region(
            "bedrock/arn:aws:bedrock:us-west-2:123456789012:foundation-model/anthropic.claude-v2",
        );
        assert_eq!(region.as_deref(), Some("us-west-2"));
    }

    #[test]
    fn classification_preserves_python_precedence() {
        let config = AwsAuthConfig {
            access_key_id: Some("ak".into()),
            secret_access_key: Some("sk".into()),
            session_token: Some("token".into()),
            region_name: Some("us-east-1".into()),
            session_name: Some("session".into()),
            profile_name: Some("profile".into()),
            role_name: Some("role".into()),
            web_identity_token: Some("oidc".into()),
            ..Default::default()
        };
        assert!(matches!(
            classify_auth(config, &no_env),
            AwsAuthFlow::WebIdentity { .. }
        ));
    }

    #[test]
    fn classification_covers_fallthroughs() {
        let env = |key: &str| match key {
            AWS_PROFILE_NAME => Some("profile".into()),
            _ => None,
        };
        assert!(matches!(
            classify_auth(AwsAuthConfig::default(), &env),
            AwsAuthFlow::Profile { .. }
        ));
        assert!(matches!(
            classify_auth(
                AwsAuthConfig {
                    access_key_id: Some("ak".into()),
                    secret_access_key: Some("sk".into()),
                    session_token: Some("token".into()),
                    ..Default::default()
                },
                &no_env
            ),
            AwsAuthFlow::SessionToken { .. }
        ));
        assert!(matches!(
            classify_auth(
                AwsAuthConfig {
                    access_key_id: Some("ak".into()),
                    secret_access_key: Some("sk".into()),
                    region_name: Some("us-east-1".into()),
                    ..Default::default()
                },
                &no_env
            ),
            AwsAuthFlow::StaticKeys { .. }
        ));
        assert_eq!(
            classify_auth(AwsAuthConfig::default(), &no_env),
            AwsAuthFlow::DefaultChain
        );
    }

    #[rstest::rstest]
    #[case::running_with_web_identity("/var/run/token", Some("arn:aws:iam::1:role/current"))]
    #[case::empty_token_file("", None)]
    #[tokio::test]
    async fn assume_role_reads_the_ambient_role_from_the_secret_snapshot(
        #[case] token_file: &str,
        #[case] expected: Option<&str>,
    ) {
        use litellm_secrets::source::SecretSource;

        struct WebIdentitySecrets<'a>(&'a str);

        impl SecretSource for WebIdentitySecrets<'_> {
            fn get_secret_str<'a>(
                &'a self,
                name: &'a str,
            ) -> futures_util::future::BoxFuture<
                'a,
                Result<Option<SecretValue>, litellm_secrets::Error>,
            > {
                Box::pin(async move {
                    Ok(match name {
                        AWS_WEB_IDENTITY_TOKEN_FILE => Some(SecretValue::new(self.0)),
                        AWS_ROLE_ARN => Some(SecretValue::new("arn:aws:iam::1:role/current")),
                        _ => None,
                    })
                })
            }
        }

        let snapshot = WebIdentitySecrets(token_file)
            .resolve(AwsParams::secret_names())
            .await
            .unwrap();
        let config = AwsAuthConfig {
            role_name: Some("arn:aws:iam::1:role/target".into()),
            ..Default::default()
        };
        let AwsAuthFlow::AssumeRole {
            web_identity_role, ..
        } = classify_auth(config, &|name| snapshot.get(name))
        else {
            panic!("a role name selects AssumeRole");
        };
        assert_eq!(web_identity_role.as_deref(), expected);
    }

    #[tokio::test]
    async fn static_credentials_do_not_use_network() {
        let credentials = AwsAuthService::default()
            .resolve_credentials(
                AwsAuthConfig {
                    access_key_id: Some("ak".into()),
                    secret_access_key: Some("sk".into()),
                    region_name: Some("us-east-1".into()),
                    ..Default::default()
                },
                &no_env,
            )
            .await
            .expect("static credentials");
        assert_eq!(credentials.access_key_id(), "ak");
        assert_eq!(credentials.session_token(), None);
    }

    struct CountingLoader {
        loads: Arc<std::sync::atomic::AtomicUsize>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
        short_lifetime: Duration,
        short_calls: usize,
    }

    impl ProviderLoader for CountingLoader {
        fn load(&self, config: AwsAuthConfig, _: AwsAuthFlow) -> ProviderFuture<'_> {
            let loads = self.loads.clone();
            let provider = CountingProvider {
                calls: self.calls.clone(),
                short_lifetime: self.short_lifetime,
                short_calls: self.short_calls,
                key: config.access_key_id.unwrap(),
            };
            Box::pin(async move {
                loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(SharedCredentialsProvider::new(provider))
            })
        }
    }

    #[derive(Debug)]
    struct CountingProvider {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        short_lifetime: Duration,
        short_calls: usize,
        key: SecretValue,
    }

    impl ProvideCredentials for CountingProvider {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                tokio::task::yield_now().await;
                let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let lifetime = if call < self.short_calls {
                    self.short_lifetime
                } else {
                    Duration::from_secs(3600)
                };
                Ok(Credentials::new(
                    self.key.expose(),
                    "credential-value",
                    Some(format!("session-{call}")),
                    Some(SystemTime::now() + lifetime),
                    "counting",
                ))
            })
        }
    }

    #[derive(Default)]
    struct RecordingLoader {
        loads: std::sync::Mutex<Vec<(AwsAuthConfig, AwsAuthFlow)>>,
    }

    impl ProviderLoader for RecordingLoader {
        fn load(&self, config: AwsAuthConfig, flow: AwsAuthFlow) -> ProviderFuture<'_> {
            self.loads.lock().unwrap().push((config, flow));
            Box::pin(async {
                Ok(SharedCredentialsProvider::new(Credentials::new(
                    "ak",
                    "sk",
                    None,
                    None,
                    "recording",
                )))
            })
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn default_chain_credentials_do_not_share_a_configured_role_in_the_same_region() {
        let loader = Arc::new(RecordingLoader::default());
        let auth = AwsAuthService::new(loader.clone());
        let bedrock_env = |name: &str| match name {
            AWS_ROLE_NAME => Some("arn:aws:iam::123456789012:role/bedrock".to_string()),
            AWS_REGION_NAME => Some("us-east-1".to_string()),
            _ => None,
        };
        auth.resolve_credentials(AwsAuthConfig::default(), &bedrock_env)
            .await
            .unwrap();

        auth.default_chain_credentials("us-east-1").await.unwrap();
        auth.default_chain_credentials("us-east-1").await.unwrap();

        let loads = loader.loads.lock().unwrap();
        assert_eq!(loads.len(), 2);
        assert_eq!(
            loads[1],
            (
                AwsAuthConfig {
                    region_name: Some("us-east-1".to_string()),
                    ..Default::default()
                },
                AwsAuthFlow::DefaultChain
            )
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn near_expiry_credentials_are_refreshed_without_rebuilding_the_provider() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let loads = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let auth = AwsAuthService::new(Arc::new(CountingLoader {
            loads: loads.clone(),
            calls: calls.clone(),
            short_lifetime: Duration::from_secs(30),
            short_calls: 1,
        }));
        let config = AwsAuthConfig {
            access_key_id: Some("identity".into()),
            ..Default::default()
        };
        let first = auth
            .resolve_credentials(config.clone(), &no_env)
            .await
            .unwrap();
        let second = auth
            .clone()
            .resolve_credentials(config.clone(), &no_env)
            .await
            .unwrap();
        assert_eq!(first.session_token(), Some("session-1"));
        assert_eq!(first.session_token(), second.session_token());
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[rstest::rstest]
    #[case::recovered_by_one_refetch(1, Some("session-1"))]
    #[case::still_expired_after_refetch(2, None)]
    #[tokio::test]
    async fn expired_credentials_are_refetched_once(
        #[case] short_calls: usize,
        #[case] session: Option<&str>,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let auth = AwsAuthService::new(Arc::new(CountingLoader {
            loads: Arc::new(AtomicUsize::new(0)),
            calls: calls.clone(),
            short_lifetime: Duration::ZERO,
            short_calls,
        }));
        let config = AwsAuthConfig {
            access_key_id: Some("identity".into()),
            ..Default::default()
        };
        let result = auth.resolve_credentials(config, &no_env).await;
        assert_eq!(
            result.as_ref().ok().and_then(Credentials::session_token),
            session
        );
        assert!(session.is_some() || matches!(result, Err(Error::ExpiredCredentials)));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn near_expiry_credentials_are_used_when_the_refetch_is_no_fresher() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let auth = AwsAuthService::new(Arc::new(CountingLoader {
            loads: Arc::new(AtomicUsize::new(0)),
            calls: calls.clone(),
            short_lifetime: Duration::from_secs(30),
            short_calls: usize::MAX,
        }));
        let config = AwsAuthConfig {
            access_key_id: Some("identity".into()),
            ..Default::default()
        };
        let credentials = auth
            .resolve_credentials(config, &no_env)
            .await
            .expect("unexpired credentials inside the refresh buffer");
        assert_eq!(credentials.session_token(), Some("session-1"));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn requests_inside_the_buffer_reuse_a_no_fresher_refetch_instead_of_asking_again() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let auth = AwsAuthService::new(Arc::new(CountingLoader {
            loads: Arc::new(AtomicUsize::new(0)),
            calls: calls.clone(),
            short_lifetime: Duration::from_secs(30),
            short_calls: usize::MAX,
        }));
        let config = AwsAuthConfig {
            access_key_id: Some("identity".into()),
            ..Default::default()
        };
        for _ in 0..10 {
            let credentials = auth
                .resolve_credentials(config.clone(), &no_env)
                .await
                .expect("unexpired credentials inside the refresh buffer");
            assert_eq!(credentials.session_token(), Some("session-1"));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[rstest::rstest]
    #[case::fresh_until_the_buffer(Some(600), Duration::from_secs(540))]
    #[case::capped_at_the_cache_ttl(Some(3600), CREDENTIAL_CACHE_TTL)]
    #[case::inside_the_buffer_rechecked(Some(30), NEAR_EXPIRY_RECHECK)]
    #[case::expiring_before_the_recheck(Some(3), Duration::from_secs(3))]
    #[case::already_expired(Some(0), Duration::ZERO)]
    #[case::no_expiry(None, CREDENTIAL_CACHE_TTL)]
    fn credentials_are_cached_until_the_buffer_and_rechecked_inside_it(
        #[case] remaining_seconds: Option<u64>,
        #[case] expected: Duration,
    ) {
        let credentials = Credentials::new(
            "ak",
            "sk",
            None,
            remaining_seconds.map(|seconds| SystemTime::now() + Duration::from_secs(seconds)),
            "test",
        );
        let ttl = CredentialExpiry
            .expire_after_create(
                &AwsAuthConfig::default(),
                &credentials,
                std::time::Instant::now(),
            )
            .expect("a TTL");
        assert!(
            ttl <= expected && expected - ttl < Duration::from_secs(1),
            "{ttl:?} vs {expected:?}"
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn concurrent_calls_share_acquisition_and_distinct_identities_stay_isolated() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let loads = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let auth = AwsAuthService::new(Arc::new(CountingLoader {
            loads: loads.clone(),
            calls: calls.clone(),
            short_lifetime: Duration::from_secs(3600),
            short_calls: 0,
        }));
        let first = AwsAuthConfig {
            access_key_id: Some("first".into()),
            ..Default::default()
        };
        let second = AwsAuthConfig {
            access_key_id: Some("second".into()),
            ..Default::default()
        };
        let (a, b, c) = tokio::join!(
            auth.resolve_credentials(first.clone(), &no_env),
            auth.resolve_credentials(first, &no_env),
            auth.resolve_credentials(second, &no_env)
        );
        let a = a.unwrap();
        let b = b.unwrap();
        let c = c.unwrap();
        assert_eq!(a.session_token(), b.session_token());
        assert_ne!(a.access_key_id(), c.access_key_id());
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[rstest::rstest]
    fn auth_config_debug_never_discloses_credentials() {
        let config = AwsAuthConfig {
            access_key_id: Some("credential-value".into()),
            secret_access_key: Some("credential-value".into()),
            session_token: Some("credential-value".into()),
            web_identity_token: Some("credential-value".into()),
            external_id: Some("credential-value".into()),
            ..Default::default()
        };
        let output = format!("{config:?}");
        assert!(!output.contains("credential-value"));
        assert!(output.contains("[REDACTED]"));
    }

    #[rstest::rstest]
    #[case::session(AwsAuthFlow::SessionToken { access_key_id: "credential-value".into(), secret_access_key: "credential-value".into(), session_token: Some("credential-value".into()) })]
    #[case::static_keys(AwsAuthFlow::StaticKeys { access_key_id: "credential-value".into(), secret_access_key: "credential-value".into(), region_name: "region".into() })]
    #[case::web_identity(AwsAuthFlow::WebIdentity { token: "credential-value".into(), role: "role".into(), session_name: "session".into(), sts_region: None })]
    fn auth_flow_debug_never_discloses_credentials(#[case] flow: AwsAuthFlow) {
        let output = format!("{flow:?}");
        assert!(!output.contains("credential-value"));
        assert!(output.contains("[REDACTED]"));
    }

    #[test]
    fn same_role_comparison_matches_partition_account_and_role() {
        assert!(same_role_arns(
            "arn:aws:iam::123456789012:role/path/demo",
            "arn:aws:sts::123456789012:assumed-role/demo/session"
        ));
        assert!(!same_role_arns(
            "arn:aws:iam::123456789012:role/demo",
            "arn:aws:iam::999999999999:role/demo"
        ));
        assert!(!same_role_arns(
            "arn:aws:iam::123456789012:role/demo",
            "arn:aws-cn:iam::123456789012:role/demo"
        ));
        assert!(!same_role_arns(
            "arn:aws:iam::123456789012:user/demo",
            "arn:aws:iam::123456789012:role/demo"
        ));
    }

    #[test]
    fn a_forwarded_client_header_is_not_folded_into_the_signature() {
        // Python signs only the AWS header set, so a header a caller forwarded
        // cannot change the canonical request. Signing it instead makes the
        // request 403 the moment anything on the wire rewrites or drops it.
        let (url, body, mut headers) = parity_inputs();
        headers.insert("x-request-id", HeaderValue::from_static("abc-123"));
        headers.insert("Accept-Encoding", HeaderValue::from_static("gzip"));
        headers.insert("x-amzn-trace-id", HeaderValue::from_static("Root=1-abc"));
        let signable = aws_signature_headers(&headers);

        assert!(!signable.contains_key("x-request-id"));
        assert!(!signable.contains_key("Accept-Encoding"));
        // The AWS-prefixed one is genuinely part of the signature.
        assert!(signable.contains_key("x-amzn-trace-id"));
        assert!(signable.contains_key("Content-Type"));

        let credentials = Credentials::new(
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            None,
            None,
            "test",
        );
        let signed = sign_headers(
            "POST",
            &url,
            &body,
            &signable,
            SigningScope {
                region: "us-east-1",
                service: BEDROCK_SERVICE,
                credentials: &credentials,
                time: SystemTime::UNIX_EPOCH,
            },
        )
        .expect("signs");
        let authorization = signed["Authorization"]
            .to_str()
            .expect("carries an authorization header");
        assert!(
            !authorization.contains("x-request-id"),
            "forwarded header reached SignedHeaders: {authorization}"
        );
        assert!(
            !authorization.contains("accept-encoding"),
            "forwarded header reached SignedHeaders: {authorization}"
        );
    }

    #[test]
    fn signing_matches_botocore_golden_vector() {
        let (url, body, headers) = parity_inputs();
        let credentials = Credentials::new(
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            Some("session-token".to_string()),
            None,
            "test",
        );
        let signed = sign_headers(
            "POST",
            &url,
            &body,
            &headers,
            SigningScope {
                region: "us-east-1",
                service: BEDROCK_SERVICE,
                credentials: &credentials,
                time: UNIX_EPOCH + std::time::Duration::from_secs(1_704_164_645),
            },
        )
        .expect("golden signature");
        assert_eq!(signed["X-Amz-Date"], "20240102T030405Z");
        assert_eq!(signed["X-Amz-Security-Token"], "session-token");
        assert_eq!(
            signed["Authorization"],
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20240102/us-east-1/bedrock/aws4_request, SignedHeaders=content-type;host;x-amz-date;x-amz-security-token, Signature=55c027ef47527d3ad63f1735f9d099efdbc99f296ff914bd94e727e24ec0e464"
        );
    }

    #[test]
    fn signing_without_session_token_omits_security_header() {
        let (url, body, headers) = parity_inputs();
        let credentials = Credentials::new(
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            None,
            None,
            "test",
        );
        let signed = sign_headers(
            "POST",
            &url,
            &body,
            &headers,
            SigningScope {
                region: "us-east-1",
                service: BEDROCK_SERVICE,
                credentials: &credentials,
                time: UNIX_EPOCH + std::time::Duration::from_secs(1_704_164_645),
            },
        )
        .expect("signature");
        assert!(!signed.contains_key("X-Amz-Security-Token"));
    }

    #[test]
    fn a_header_value_outside_visible_ascii_is_named_instead_of_signed() {
        let (url, body, mut headers) = parity_inputs();
        headers.insert("x-amz-meta-note", HeaderValue::from_str("café").unwrap());
        let credentials = Credentials::new("AKIDEXAMPLE", "secret", None, None, "test");

        let error = sign_headers(
            "POST",
            &url,
            &body,
            &headers,
            SigningScope {
                region: "us-east-1",
                service: BEDROCK_SERVICE,
                credentials: &credentials,
                time: UNIX_EPOCH,
            },
        )
        .unwrap_err();

        assert_eq!(
            error,
            Error::NonAsciiHeader {
                name: "x-amz-meta-note".into()
            }
        );
    }

    #[test]
    fn the_shared_auth_error_nests_the_aws_failure_and_its_cause() {
        let cause = std::io::Error::new(std::io::ErrorKind::NotFound, "profile not found");
        let error =
            litellm_auth_types::Error::from(Error::credentials(CredentialFlow::Profile)(cause));

        assert!(matches!(
            litellm_error::find::<Error>(&error),
            Some(Error::Credentials {
                flow: CredentialFlow::Profile,
                ..
            })
        ));
        let report = litellm_error::Report::new(&error).to_string();
        assert!(
            report.contains("could not load AWS profile credentials"),
            "{report}"
        );
        assert_eq!(report.matches("profile not found").count(), 1, "{report}");
    }

    #[derive(Clone, Debug, Default)]
    struct Sts {
        requests: Arc<std::sync::Mutex<Vec<StsRequest>>>,
        outage: Option<u16>,
        deny_assume_role: bool,
        reject_session_name: bool,
        reject_web_identity: Option<&'static str>,
        unreachable: bool,
        caller_arns: Arc<std::sync::Mutex<Vec<Option<&'static str>>>>,
    }

    #[derive(Clone, Debug)]
    struct StsRequest {
        host: String,
        authorization: Option<String>,
        security_token: Option<String>,
        form: std::collections::BTreeMap<String, String>,
    }

    impl StsRequest {
        fn action(&self) -> &str {
            self.form["Action"].as_str()
        }
    }

    const STS_XMLNS: &str = "https://sts.amazonaws.com/doc/2011-06-15/";

    impl Sts {
        fn response(&self, request: &StsRequest) -> (u16, String) {
            let credentials = |prefix: &str| {
                format!(
                    "<Credentials><AccessKeyId>{prefix}-access</AccessKeyId><SecretAccessKey>{prefix}-secret</SecretAccessKey><SessionToken>{prefix}-session</SessionToken><Expiration>2100-01-01T00:00:00Z</Expiration></Credentials><AssumedRoleUser><Arn>arn:aws:sts::123456789012:assumed-role/{prefix}/s</Arn><AssumedRoleId>id:s</AssumedRoleId></AssumedRoleUser>"
                )
            };
            let error = |code: &str| {
                format!(
                    "<ErrorResponse xmlns=\"{STS_XMLNS}\"><Error><Type>Sender</Type><Code>{code}</Code><Message>denied</Message></Error><RequestId>r</RequestId></ErrorResponse>"
                )
            };
            if let Some(status) = self.outage {
                return (status, error("InternalFailure"));
            }
            match request.action() {
                "AssumeRole" if self.deny_assume_role => (403, error("AccessDenied")),
                "AssumeRole" if self.reject_session_name => (400, error("ValidationError")),
                "AssumeRoleWithWebIdentity" if self.reject_web_identity.is_some() => {
                    (400, error(self.reject_web_identity.unwrap_or_default()))
                }
                "AssumeRole" => (
                    200,
                    format!(
                        "<AssumeRoleResponse xmlns=\"{STS_XMLNS}\"><AssumeRoleResult>{}</AssumeRoleResult></AssumeRoleResponse>",
                        credentials("role")
                    ),
                ),
                "AssumeRoleWithWebIdentity" => (
                    200,
                    format!(
                        "<AssumeRoleWithWebIdentityResponse xmlns=\"{STS_XMLNS}\"><AssumeRoleWithWebIdentityResult>{}</AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>",
                        credentials("web")
                    ),
                ),
                "GetCallerIdentity" => match self.caller_arns.lock().unwrap().remove(0) {
                    Some(arn) => (
                        200,
                        format!(
                            "<GetCallerIdentityResponse xmlns=\"{STS_XMLNS}\"><GetCallerIdentityResult><Arn>{arn}</Arn><UserId>u</UserId><Account>123456789012</Account></GetCallerIdentityResult></GetCallerIdentityResponse>"
                        ),
                    ),
                    None => (400, error("InvalidClientTokenId")),
                },
                action => panic!("unexpected STS action {action}"),
            }
        }

        fn sent(&self) -> Vec<StsRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl aws_smithy_runtime_api::client::http::HttpConnector for Sts {
        fn call(
            &self,
            request: aws_smithy_runtime_api::client::orchestrator::HttpRequest,
        ) -> aws_smithy_runtime_api::client::http::HttpConnectorFuture {
            let recorded = StsRequest {
                host: url::Url::parse(request.uri())
                    .unwrap()
                    .host_str()
                    .unwrap()
                    .to_string(),
                authorization: request.headers().get("authorization").map(str::to_string),
                security_token: request
                    .headers()
                    .get("x-amz-security-token")
                    .map(str::to_string),
                form: url::form_urlencoded::parse(request.body().bytes().unwrap_or_default())
                    .into_owned()
                    .collect(),
            };
            let (status, body) = self.response(&recorded);
            self.requests.lock().unwrap().push(recorded);
            let unreachable = self.unreachable;
            aws_smithy_runtime_api::client::http::HttpConnectorFuture::new(async move {
                if unreachable {
                    return Err(aws_smithy_runtime_api::client::result::ConnectorError::io(
                        std::io::Error::from(std::io::ErrorKind::ConnectionRefused).into(),
                    ));
                }
                Ok(
                    aws_smithy_runtime_api::client::orchestrator::HttpResponse::new(
                        status.try_into().unwrap(),
                        aws_smithy_types::body::SdkBody::from(body),
                    ),
                )
            })
        }
    }

    #[derive(Debug)]
    struct Tokens(Option<&'static str>);

    impl WebIdentityTokenSource for Tokens {
        fn web_identity_token<'a>(&'a self, reference: &'a str) -> WebIdentityTokenFuture<'a> {
            Box::pin(async move {
                assert_eq!(reference, "oidc/file/var/run/secrets/token");
                Ok(self.0.map(SecretValue::new))
            })
        }
    }

    fn sts_service(sts: &Sts, tokens: Option<Arc<dyn WebIdentityTokenSource>>) -> AwsAuthService {
        sts_service_over(
            sts,
            tokens,
            SharedCredentialsProvider::new(Credentials::new(
                "ambient-access",
                "ambient-secret",
                None,
                None,
                "ambient",
            )),
        )
    }

    fn sts_service_over(
        sts: &Sts,
        tokens: Option<Arc<dyn WebIdentityTokenSource>>,
        ambient: SharedCredentialsProvider,
    ) -> AwsAuthService {
        use aws_smithy_runtime_api::client::http::{SharedHttpConnector, http_client_fn};
        let connector = sts.clone();
        AwsAuthService::new(Arc::new(NativeProviderLoader {
            tokens,
            session_policy: None,
            http_client: Some(SharedHttpClient::new(http_client_fn(move |_, _| {
                SharedHttpConnector::new(connector.clone())
            }))),
            ambient: Some(ambient),
        }))
    }

    fn lookup(
        environment: &'static [(&'static str, &'static str)],
    ) -> impl Fn(&str) -> Option<String> + Sync {
        |key: &str| {
            environment
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| value.to_string())
        }
    }

    const TARGET_ROLE: &str = "arn:aws:iam::123456789012:role/target";

    #[rstest::rstest]
    #[case::regional_endpoint(Some("https://sts.eu-west-1.amazonaws.com"), &[(AWS_REGION, "ap-south-1")], "sts.eu-west-1.amazonaws.com", "eu-west-1")]
    #[case::aws_region(None, &[(AWS_REGION, "ap-south-1"), (AWS_DEFAULT_REGION, "ca-central-1")], "sts.ap-south-1.amazonaws.com", "ap-south-1")]
    #[case::aws_default_region(None, &[(AWS_DEFAULT_REGION, "ca-central-1")], "sts.ca-central-1.amazonaws.com", "ca-central-1")]
    #[case::the_signing_region(None, &[], "sts.us-east-1.amazonaws.com", "us-east-1")]
    #[case::custom_endpoint_signs_for_the_signing_region(Some("https://sts.internal.test"), &[], "sts.internal.test", "us-east-1")]
    #[tokio::test]
    async fn params_keys_assume_the_role_with_tags_in_the_python_sts_region(
        #[case] sts_endpoint: Option<&str>,
        #[case] environment: &'static [(&'static str, &'static str)],
        #[case] host: &str,
        #[case] sts_region: &str,
    ) {
        let sts = Sts::default();
        let params = AwsParams {
            aws_access_key_id: Some("source-access".into()),
            aws_secret_access_key: Some("source-secret".into()),
            aws_role_name: Some(TARGET_ROLE.into()),
            aws_session_name: Some("attributed".into()),
            aws_sts_endpoint: sts_endpoint.map(str::to_string),
            aws_session_tags: Some(vec![
                AwsSessionTag {
                    key: "team".into(),
                    value: "genai".into(),
                },
                AwsSessionTag {
                    key: "cost".into(),
                    value: "42".into(),
                },
            ]),
            ..AwsParams::default()
        };

        let credentials = AwsCredentialSource::from_params(&params, &no_env)
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &lookup(environment),
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), "role-access");
        let [request] = sts.sent().try_into().unwrap();
        assert_eq!(request.action(), "AssumeRole");
        assert_eq!(request.host, host);
        assert!(
            request
                .authorization
                .as_deref()
                .unwrap()
                .contains("Credential=source-access/")
        );
        assert!(
            request
                .authorization
                .unwrap()
                .contains(&format!("/{sts_region}/sts/aws4_request"))
        );
        assert_eq!(request.form["RoleArn"], TARGET_ROLE);
        assert_eq!(request.form["RoleSessionName"], "attributed");
        assert_eq!(
            [
                request.form["Tags.member.1.Key"].as_str(),
                request.form["Tags.member.1.Value"].as_str(),
                request.form["Tags.member.2.Key"].as_str(),
                request.form["Tags.member.2.Value"].as_str(),
            ],
            ["cost", "42", "team", "genai"]
        );
    }

    const TEMPORARY_ENVIRONMENT_CREDENTIALS: &[(&str, &str)] = &[
        (AWS_ACCESS_KEY_ID, "ambient-access"),
        (AWS_SECRET_ACCESS_KEY, "ambient-secret"),
        (AWS_SESSION_TOKEN, "ambient-token"),
    ];

    #[rstest::rstest]
    #[case::params_keys(Some(("source-access", "source-secret")), "source-access", None)]
    #[case::params_keys_naming_the_environment_pair(
        Some(("ambient-access", "ambient-secret")),
        "ambient-access",
        Some("ambient-token")
    )]
    #[case::environment_keys(None, "ambient-access", Some("ambient-token"))]
    #[tokio::test]
    async fn a_role_source_signs_assume_role_with_only_the_session_token_of_its_keys(
        #[case] keys: Option<(&str, &str)>,
        #[case] signing_key: &str,
        #[case] expected_session_token: Option<&str>,
    ) {
        let sts = Sts::default();
        let environment = lookup(TEMPORARY_ENVIRONMENT_CREDENTIALS);
        let params = AwsParams {
            aws_access_key_id: keys.map(|(key, _)| key.to_string()),
            aws_secret_access_key: keys.map(|(_, secret)| secret.to_string()),
            aws_role_name: Some(TARGET_ROLE.into()),
            ..AwsParams::default()
        };

        AwsCredentialSource::from_params(&params, &environment)
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &environment,
            )
            .await
            .unwrap();

        let [request] = sts.sent().try_into().unwrap();
        assert!(
            request
                .authorization
                .unwrap()
                .contains(&format!("Credential={signing_key}/"))
        );
        assert_eq!(request.security_token.as_deref(), expected_session_token);
    }

    const TEMPORARY_ENVIRONMENT_CREDENTIALS_BESIDE_IRSA: &[(&str, &str)] = &[
        (AWS_ACCESS_KEY_ID, "ambient-access"),
        (AWS_SECRET_ACCESS_KEY, "ambient-secret"),
        (AWS_SESSION_TOKEN, "ambient-token"),
        (AWS_ROLE_ARN, TARGET_ROLE),
        (AWS_WEB_IDENTITY_TOKEN_FILE, "/var/run/token"),
    ];

    #[rstest::rstest]
    #[case::environment_keys(
        None,
        TEMPORARY_ENVIRONMENT_CREDENTIALS,
        vec![Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        Ok(("ambient-access", Some("ambient-token"))),
        &["AssumeRole", "GetCallerIdentity"]
    )]
    #[case::params_keys_naming_the_environment_pair(
        Some(("ambient-access", "ambient-secret")),
        TEMPORARY_ENVIRONMENT_CREDENTIALS,
        vec![Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        Ok(("ambient-access", Some("ambient-token"))),
        &["AssumeRole", "GetCallerIdentity"]
    )]
    #[case::params_keys_of_the_role(
        Some(("source-access", "source-secret")),
        TEMPORARY_ENVIRONMENT_CREDENTIALS,
        vec![Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        Err(()),
        &["AssumeRole"]
    )]
    #[case::keys_of_another_role(
        None,
        TEMPORARY_ENVIRONMENT_CREDENTIALS,
        vec![Some("arn:aws:sts::123456789012:assumed-role/other/i-1")],
        Err(()),
        &["AssumeRole", "GetCallerIdentity"]
    )]
    #[case::keys_beside_irsa_of_the_role(
        None,
        TEMPORARY_ENVIRONMENT_CREDENTIALS_BESIDE_IRSA,
        vec![Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        Err(()),
        &["AssumeRole"]
    )]
    #[case::keys_sts_rejects(
        None,
        TEMPORARY_ENVIRONMENT_CREDENTIALS,
        vec![None],
        Err(()),
        &["AssumeRole", "GetCallerIdentity"]
    )]
    #[tokio::test]
    async fn environment_keys_that_already_are_the_role_sign_as_it_once_assume_role_is_denied(
        #[case] keys: Option<(&str, &str)>,
        #[case] environment: &'static [(&'static str, &'static str)],
        #[case] caller_arns: Vec<Option<&'static str>>,
        #[case] expected: Result<(&str, Option<&str>), ()>,
        #[case] actions: &[&str],
    ) {
        let sts = Sts {
            deny_assume_role: true,
            caller_arns: Arc::new(std::sync::Mutex::new(caller_arns)),
            ..Sts::default()
        };
        let environment = lookup(environment);
        let params = AwsParams {
            aws_access_key_id: keys.map(|(key, _)| key.to_string()),
            aws_secret_access_key: keys.map(|(_, secret)| secret.to_string()),
            aws_role_name: Some(TARGET_ROLE.into()),
            ..AwsParams::default()
        };

        let result = AwsCredentialSource::from_params(&params, &environment)
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &environment,
            )
            .await;

        assert_eq!(
            result
                .as_ref()
                .map(|credentials| (credentials.access_key_id(), credentials.session_token()))
                .map_err(|_| ()),
            expected
        );
        let sent = sts.sent();
        assert_eq!(
            sent.iter().map(StsRequest::action).collect::<Vec<_>>(),
            actions
        );
        let signing_key = keys.map_or("ambient-access", |(key, _)| key);
        let session_token = (signing_key == "ambient-access").then_some("ambient-token");
        for request in &sent {
            assert!(
                request
                    .authorization
                    .as_deref()
                    .unwrap()
                    .contains(&format!("Credential={signing_key}/"))
            );
            assert_eq!(request.security_token.as_deref(), session_token);
        }
    }

    #[rstest::rstest]
    #[case::role_allows_itself(false, vec![], "role-access", &["AssumeRole"])]
    #[case::role_denies_itself(
        true,
        vec![Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        "ambient-access",
        &["AssumeRole", "GetCallerIdentity"]
    )]
    #[tokio::test]
    async fn environment_keys_with_a_session_name_assume_the_role_and_fall_back_when_denied(
        #[case] deny_assume_role: bool,
        #[case] caller_arns: Vec<Option<&'static str>>,
        #[case] signing_key: &str,
        #[case] actions: &[&str],
    ) {
        let sts = Sts {
            deny_assume_role,
            caller_arns: Arc::new(std::sync::Mutex::new(caller_arns)),
            ..Sts::default()
        };
        let environment = lookup(TEMPORARY_ENVIRONMENT_CREDENTIALS);
        let params = AwsParams {
            aws_role_name: Some(TARGET_ROLE.into()),
            aws_session_name: Some("audit-check".into()),
            ..AwsParams::default()
        };

        let credentials = AwsCredentialSource::from_params(&params, &environment)
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &environment,
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), signing_key);
        let sent = sts.sent();
        assert_eq!(
            sent.iter().map(StsRequest::action).collect::<Vec<_>>(),
            actions
        );
        assert_eq!(sent[0].form["RoleSessionName"], "audit-check");
        assert!(sent.iter().all(|request| {
            request
                .authorization
                .as_deref()
                .unwrap()
                .contains("Credential=ambient-access/")
        }));
    }

    #[rstest::rstest]
    #[case::caller_is_the_target_role(
        vec![None, Some("arn:aws:sts::123456789012:assumed-role/target/i-1")],
        Ok("ambient-access")
    )]
    #[case::caller_is_another_role(
        vec![None, Some("arn:aws:sts::123456789012:assumed-role/other/i-1")],
        Err(())
    )]
    #[tokio::test]
    async fn an_access_denied_assume_role_falls_back_only_when_already_running_as_the_role(
        #[case] caller_arns: Vec<Option<&'static str>>,
        #[case] expected: Result<&str, ()>,
    ) {
        let sts = Sts {
            deny_assume_role: true,
            caller_arns: Arc::new(std::sync::Mutex::new(caller_arns)),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            ..AwsAuthConfig::default()
        }));

        let result = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await;

        assert_eq!(
            result
                .as_ref()
                .map(Credentials::access_key_id)
                .map_err(|_| ()),
            expected
        );
        assert_eq!(
            sts.sent()
                .iter()
                .map(StsRequest::action)
                .collect::<Vec<_>>(),
            ["GetCallerIdentity", "AssumeRole", "GetCallerIdentity"]
        );
    }

    #[rstest::rstest]
    #[case::session_name(true)]
    #[case::session_tags(false)]
    #[tokio::test]
    async fn attributed_sessions_cannot_fall_back_to_the_gateway_role(
        #[case] named: bool,
        #[values(false, true)] denied: bool,
    ) {
        let sts = Sts {
            deny_assume_role: denied,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![Some(
                "arn:aws:sts::123456789012:assumed-role/target/gateway",
            )])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: named.then(|| "attributed".into()),
            require_session_attribution: named,
            session_tags: (!named).then(|| {
                vec![AwsSessionTag {
                    key: "team".into(),
                    value: "genai".into(),
                }]
            }),
            ..AwsAuthConfig::default()
        }));
        let result = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await;
        assert_eq!(result.is_err(), denied);
        assert_eq!(
            sts.sent()
                .iter()
                .map(StsRequest::action)
                .collect::<Vec<_>>(),
            ["AssumeRole"]
        );
    }

    #[rstest::rstest]
    #[case::allowed(false, "role-access", &["AssumeRole"])]
    #[case::denied(true, "ambient-access", &["AssumeRole", "GetCallerIdentity"])]
    #[tokio::test]
    async fn an_explicit_session_name_assumes_the_role_the_gateway_runs_as_and_falls_back_when_denied(
        #[case] denied: bool,
        #[case] expected_key: &str,
        #[case] expected_actions: &[&str],
    ) {
        let sts = Sts {
            deny_assume_role: denied,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![Some(
                "arn:aws:sts::123456789012:assumed-role/target/gateway",
            )])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: Some("named".into()),
            ..AwsAuthConfig::default()
        }));

        let credentials = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), expected_key);
        let sent = sts.sent();
        assert_eq!(
            sent.iter().map(StsRequest::action).collect::<Vec<_>>(),
            expected_actions
        );
        assert_eq!(sent[0].form["RoleSessionName"], "named");
    }

    #[rstest::rstest]
    #[case::gateway_runs_as_the_role(
        "arn:aws:sts::123456789012:assumed-role/target/gateway",
        Some("ambient-access")
    )]
    #[case::gateway_runs_as_another_role(
        "arn:aws:sts::123456789012:assumed-role/other/gateway",
        None
    )]
    #[tokio::test]
    async fn a_session_name_sts_rejects_falls_back_only_on_the_role_the_gateway_runs_as(
        #[case] caller_arn: &'static str,
        #[case] expected_key: Option<&str>,
    ) {
        let sts = Sts {
            reject_session_name: true,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![Some(caller_arn)])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: Some("not a valid name".into()),
            ..AwsAuthConfig::default()
        }));

        let credentials = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .ok();

        assert_eq!(
            credentials.as_ref().map(Credentials::access_key_id),
            expected_key
        );
        assert_eq!(
            sts.sent()
                .iter()
                .map(StsRequest::action)
                .collect::<Vec<_>>(),
            ["AssumeRole", "GetCallerIdentity"]
        );
    }

    #[rstest::rstest]
    #[case::gateway_runs_as_the_role(
        "arn:aws:sts::123456789012:assumed-role/target/gateway",
        "ambient-access",
        &["GetCallerIdentity"]
    )]
    #[case::gateway_runs_as_another_role(
        "arn:aws:sts::123456789012:assumed-role/other/gateway",
        "role-access",
        &["GetCallerIdentity", "AssumeRole"]
    )]
    #[tokio::test]
    async fn an_empty_session_name_counts_as_no_session_name(
        #[case] caller_arn: &'static str,
        #[case] expected_key: &str,
        #[case] expected_actions: &[&str],
    ) {
        let sts = Sts {
            caller_arns: Arc::new(std::sync::Mutex::new(vec![Some(caller_arn)])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: Some(String::new()),
            ..AwsAuthConfig::default()
        }));

        let credentials = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), expected_key);
        let sent = sts.sent();
        assert_eq!(
            sent.iter().map(StsRequest::action).collect::<Vec<_>>(),
            expected_actions
        );
        assert!(
            sent.iter()
                .filter_map(|request| request.form.get("RoleSessionName"))
                .all(|name| name.starts_with(DEFAULT_SESSION_NAME_PREFIX))
        );
    }

    #[rstest::rstest]
    #[case::allowed(false, "role-access")]
    #[case::denied(true, "ambient-access")]
    #[tokio::test]
    async fn an_explicit_session_name_on_the_irsa_role_assumes_it_and_falls_back_when_denied(
        #[case] denied: bool,
        #[case] expected_key: &str,
    ) {
        let token_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(token_file.path(), "irsa.jwt.value").unwrap();
        let token_path = token_file.path().to_str().unwrap().to_owned();
        let sts = Sts {
            deny_assume_role: denied,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![None])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: Some("named".into()),
            ..AwsAuthConfig::default()
        }));

        let credentials = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &|name: &str| match name {
                    AWS_WEB_IDENTITY_TOKEN_FILE => Some(token_path.clone()),
                    AWS_ROLE_ARN => Some(TARGET_ROLE.to_owned()),
                    _ => None,
                },
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), expected_key);
        let [web, _, assume] = sts.sent().try_into().unwrap();
        assert_eq!(web.form["RoleSessionName"], "named");
        assert_eq!(assume.form["RoleSessionName"], "named");
    }

    #[rstest::rstest]
    #[case::named_session(
        Some("attributed"),
        Some("arn:aws:sts::123456789012:assumed-role/irsa/attributed")
    )]
    #[case::default_session_and_a_failed_caller_probe(None, None)]
    #[tokio::test]
    async fn irsa_cross_account_assumes_the_irsa_role_with_the_session_name_before_the_target(
        #[case] session_name: Option<&str>,
        #[case] caller_arn: Option<&'static str>,
    ) {
        const IRSA_ROLE: &str = "arn:aws:iam::210987654321:role/irsa";
        let token_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(token_file.path(), " irsa.jwt.value\n").unwrap();
        let token_path = token_file.path().to_str().unwrap().to_owned();
        let sts = Sts {
            caller_arns: Arc::new(std::sync::Mutex::new(vec![caller_arn])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            session_name: session_name.map(str::to_owned),
            external_id: Some("external".into()),
            sts_endpoint: Some("https://sts.eu-west-1.amazonaws.com".into()),
            ..AwsAuthConfig::default()
        }));

        let credentials = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &|name: &str| match name {
                    AWS_WEB_IDENTITY_TOKEN_FILE => Some(token_path.clone()),
                    AWS_ROLE_ARN => Some(IRSA_ROLE.to_owned()),
                    _ => None,
                },
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), "role-access");
        let [web, caller, assume] = sts.sent().try_into().unwrap();
        assert_eq!(
            [web.action(), caller.action(), assume.action()],
            [
                "AssumeRoleWithWebIdentity",
                "GetCallerIdentity",
                "AssumeRole"
            ]
        );
        let session = web.form["RoleSessionName"].clone();
        match session_name {
            Some(name) => assert_eq!(session, name),
            None => assert!(session.starts_with("litellm-session-"), "{session}"),
        }
        assert_eq!(
            web.form,
            std::collections::BTreeMap::from([
                ("Action".to_owned(), "AssumeRoleWithWebIdentity".to_owned()),
                ("RoleArn".to_owned(), IRSA_ROLE.to_owned()),
                ("RoleSessionName".to_owned(), session.clone()),
                ("Version".to_owned(), "2011-06-15".to_owned()),
                ("WebIdentityToken".to_owned(), "irsa.jwt.value".to_owned()),
            ])
        );
        assert_eq!(web.authorization, None);
        assert_eq!(
            assume.form,
            std::collections::BTreeMap::from([
                ("Action".to_owned(), "AssumeRole".to_owned()),
                ("ExternalId".to_owned(), "external".to_owned()),
                ("RoleArn".to_owned(), TARGET_ROLE.to_owned()),
                ("RoleSessionName".to_owned(), session),
                ("Version".to_owned(), "2011-06-15".to_owned()),
            ])
        );
        for signed in [&caller, &assume] {
            let authorization = signed.authorization.as_deref().unwrap();
            assert!(
                authorization.contains("Credential=web-access/"),
                "{authorization}"
            );
            assert!(
                authorization.contains("/eu-west-1/sts/aws4_request"),
                "{authorization}"
            );
        }
        for request in [&web, &caller, &assume] {
            assert_eq!(request.host, "sts.eu-west-1.amazonaws.com");
        }
    }

    fn web_identity_source(token: &str) -> AwsCredentialSource {
        AwsCredentialSource::from_params(
            &AwsParams {
                aws_access_key_id: Some("ignored-access".into()),
                aws_secret_access_key: Some("ignored-secret".into()),
                aws_web_identity_token: Some(token.into()),
                aws_role_name: Some(TARGET_ROLE.into()),
                aws_session_name: Some("oidc-session".into()),
                ..AwsParams::default()
            },
            &no_env,
        )
    }

    #[rstest::rstest]
    #[case::bedrock_carries_the_session_policy(BEDROCK_SERVICE, Some(BEDROCK_SESSION_POLICY))]
    #[case::another_service_does_not("textract", None)]
    #[tokio::test]
    async fn a_web_identity_reference_is_resolved_before_sts_sees_it(
        #[case] service: &'static str,
        #[case] policy: Option<&str>,
    ) {
        let sts = Sts::default();

        let credentials = web_identity_source("oidc/file/var/run/secrets/token")
            .resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(Some("resolved.jwt.value"))))),
                "us-east-1",
                service,
                &no_env,
            )
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), "web-access");
        let [request] = sts.sent().try_into().unwrap();
        assert_eq!(request.action(), "AssumeRoleWithWebIdentity");
        assert_eq!(request.form["WebIdentityToken"], "resolved.jwt.value");
        assert_eq!(request.form["RoleArn"], TARGET_ROLE);
        assert_eq!(request.form["RoleSessionName"], "oidc-session");
        assert_eq!(request.form["DurationSeconds"], "3600");
        assert_eq!(request.form.get("Policy").map(String::as_str), policy);
    }

    #[derive(Clone, Default)]
    struct Warnings(Arc<std::sync::Mutex<Vec<String>>>);

    impl litellm_tracing::Sink for Warnings {
        fn is_enabled(&self, metadata: &litellm_tracing::Metadata<'_>) -> bool {
            *metadata.level() == litellm_tracing::Level::WARN
        }

        fn emit(&self, record: &litellm_tracing::Record) {
            self.0.lock().unwrap().push(record.message.clone());
        }
    }

    #[rstest::rstest]
    #[case::tags(Some(vec![AwsSessionTag { key: "team".into(), value: "growth".into() }]), 1)]
    #[case::no_tags(None, 0)]
    #[case::empty_tags(Some(vec![]), 0)]
    #[tokio::test]
    async fn a_web_identity_login_warns_that_session_tags_are_not_sent(
        #[case] aws_session_tags: Option<Vec<AwsSessionTag>>,
        #[case] expected_warnings: usize,
    ) {
        let sts = Sts::default();
        let warnings = Warnings::default();
        let source = AwsCredentialSource::from_params(
            &AwsParams {
                aws_web_identity_token: Some("oidc/file/var/run/secrets/token".into()),
                aws_role_name: Some(TARGET_ROLE.into()),
                aws_session_name: Some("oidc-session".into()),
                aws_session_tags,
                ..AwsParams::default()
            },
            &no_env,
        );

        let credentials = litellm_tracing::Logger::new(warnings.clone())
            .instrument(source.resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(Some("resolved.jwt.value"))))),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            ))
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), "web-access");
        let [request] = sts.sent().try_into().unwrap();
        assert!(
            request.form.keys().all(|key| !key.starts_with("Tags")),
            "{:?}",
            request.form
        );
        let logged = warnings.0.lock().unwrap().clone();
        let unapplied: Vec<&String> = logged
            .iter()
            .filter(|line| line.contains("aws_session_tags"))
            .collect();
        assert_eq!(unapplied.len(), expected_warnings, "{logged:?}");
        assert!(
            unapplied
                .iter()
                .all(|line| line.contains(TARGET_ROLE) && line.contains("\"team\"")),
            "{logged:?}"
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn a_web_identity_login_sts_refuses_logs_no_tag_warning() {
        let sts = Sts {
            unreachable: true,
            ..Sts::default()
        };
        let warnings = Warnings::default();
        let source = AwsCredentialSource::from_params(
            &AwsParams {
                aws_web_identity_token: Some("oidc/file/var/run/secrets/token".into()),
                aws_role_name: Some(TARGET_ROLE.into()),
                aws_session_name: Some("oidc-session".into()),
                aws_session_tags: Some(vec![AwsSessionTag {
                    key: "team".into(),
                    value: "growth".into(),
                }]),
                ..AwsParams::default()
            },
            &no_env,
        );

        let result = litellm_tracing::Logger::new(warnings.clone())
            .instrument(source.resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(Some("resolved.jwt.value"))))),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            ))
            .await;

        assert!(result.is_err());
        let logged = warnings.0.lock().unwrap().clone();
        assert!(
            logged.iter().all(|line| !line.contains("are not applied")),
            "{logged:?}"
        );
    }

    #[rstest::rstest]
    #[case::tags(Some(vec![AwsSessionTag { key: "team".into(), value: "growth".into() }]), 1)]
    #[case::no_tags(None, 0)]
    #[tokio::test]
    async fn session_tags_without_a_role_warn_that_no_assume_role_carries_them(
        #[case] aws_session_tags: Option<Vec<AwsSessionTag>>,
        #[case] expected_warnings: usize,
    ) {
        let sts = Sts::default();
        let warnings = Warnings::default();
        let source = AwsCredentialSource::from_params(
            &AwsParams {
                aws_access_key_id: Some("static-access".into()),
                aws_secret_access_key: Some("static-secret".into()),
                aws_region_name: Some("us-east-1".into()),
                aws_session_tags,
                ..AwsParams::default()
            },
            &no_env,
        );

        let credentials = litellm_tracing::Logger::new(warnings.clone())
            .instrument(source.resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            ))
            .await
            .unwrap();

        assert_eq!(credentials.access_key_id(), "static-access");
        assert!(sts.sent().is_empty());
        let logged = warnings.0.lock().unwrap().clone();
        let unapplied: Vec<&String> = logged
            .iter()
            .filter(|line| line.contains("sets no aws_role_name"))
            .collect();
        assert_eq!(unapplied.len(), expected_warnings, "{logged:?}");
        assert!(
            unapplied.iter().all(|line| line.contains("\"team\"")),
            "{logged:?}"
        );
    }

    #[rstest::rstest]
    #[case::invalid_web_identity_token(
        Sts { reject_web_identity: Some("InvalidIdentityToken"), ..Sts::default() },
        StsFailure::InvalidWebIdentityToken { message: "denied".into() }
    )]
    #[case::expired_web_identity_token(
        Sts { reject_web_identity: Some("ExpiredTokenException"), ..Sts::default() },
        StsFailure::Rejected {
            operation: "AssumeRoleWithWebIdentity",
            code: "ExpiredTokenException".into(),
            message: "denied".into(),
        }
    )]
    #[case::unreachable(Sts { unreachable: true, ..Sts::default() }, StsFailure::Unreachable)]
    #[tokio::test]
    async fn a_failed_web_identity_exchange_names_why_sts_failed(
        #[case] sts: Sts,
        #[case] expected: StsFailure,
    ) {
        let error = web_identity_source("oidc/file/var/run/secrets/token")
            .resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(Some("resolved.jwt.value"))))),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .unwrap_err();

        assert_eq!(
            litellm_error::find::<Error>(&error).and_then(Error::sts_failure),
            Some(expected)
        );
    }

    #[tokio::test]
    async fn a_denied_assume_role_names_the_sts_code() {
        let sts = Sts {
            deny_assume_role: true,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![None, None])),
            ..Sts::default()
        };
        let source = AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            ..AwsAuthConfig::default()
        }));

        let error = source
            .resolve(
                &sts_service(&sts, None),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .unwrap_err();

        assert_eq!(
            litellm_error::find::<Error>(&error).and_then(Error::sts_failure),
            Some(StsFailure::Rejected {
                operation: "AssumeRole",
                code: "AccessDenied".into(),
                message: "denied".into(),
            })
        );
    }

    #[rstest::rstest]
    #[case::environment_prefix("os.environ/OIDC_TOKEN")]
    #[case::environment_name("OIDC_TOKEN")]
    #[tokio::test]
    async fn a_web_identity_reference_to_the_environment_is_refused(#[case] token: &str) {
        let sts = Sts::default();

        let error = web_identity_source(token)
            .resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(Some("unused"))))),
                "us-east-1",
                BEDROCK_SERVICE,
                &lookup(&[("OIDC_TOKEN", "raw.jwt.value")]),
            )
            .await
            .unwrap_err();

        assert_eq!(error, Error::WebIdentityTokenReference);
        assert!(sts.sent().is_empty());
    }

    #[tokio::test]
    async fn a_web_identity_reference_that_resolves_to_nothing_never_reaches_sts() {
        let sts = Sts::default();

        let error = web_identity_source("oidc/file/var/run/secrets/token")
            .resolve(
                &sts_service(&sts, Some(Arc::new(Tokens(None)))),
                "us-east-1",
                BEDROCK_SERVICE,
                &no_env,
            )
            .await
            .unwrap_err();

        assert!(matches!(
            litellm_error::find::<Error>(&error),
            Some(Error::Credentials {
                flow: CredentialFlow::WebIdentity,
                ..
            })
        ));
        assert!(
            litellm_error::Report::new(&error)
                .to_string()
                .contains("resolved to no token")
        );
        assert!(sts.sent().is_empty());
    }

    fn recorded_flow(
        source: AwsCredentialSource,
        environment: &'static [(&'static str, &'static str)],
    ) -> (AwsAuthConfig, AwsAuthFlow) {
        let loader = Arc::new(RecordingLoader::default());
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(source.resolve(
                &AwsAuthService::new(loader.clone()),
                "eu-central-1",
                BEDROCK_SERVICE,
                &lookup(environment),
            ))
            .unwrap();
        loader.loads.lock().unwrap().remove(0)
    }

    fn params_keys(extra: AwsParams) -> AwsParams {
        AwsParams {
            aws_access_key_id: Some("params-access".into()),
            aws_secret_access_key: Some("params-secret".into()),
            ..extra
        }
    }

    #[rstest::rstest]
    #[case::keys_alone_sign_as_static_keys_in_the_signing_region(
        params_keys(AwsParams::default()),
        &[],
        AwsAuthFlow::StaticKeys { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), region_name: "eu-central-1".into() }
    )]
    #[case::keys_pick_up_the_session_token_the_environment_holds_alone(
        params_keys(AwsParams::default()),
        &[(AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: Some("ambient-token".into()) }
    )]
    #[case::keys_beside_a_blank_environment_key_id_pick_up_its_session_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, ""), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: Some("ambient-token".into()) }
    )]
    #[case::keys_beside_environment_temporary_credentials_sign_without_their_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, "ambient-access"), (AWS_SECRET_ACCESS_KEY, "ambient-secret"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: None }
    )]
    #[case::keys_naming_the_environment_pair_keep_its_session_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, "params-access"), (AWS_SECRET_ACCESS_KEY, "params-secret"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: Some("ambient-token".into()) }
    )]
    #[case::keys_naming_the_environment_key_with_another_secret_sign_without_its_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, "params-access"), (AWS_SECRET_ACCESS_KEY, "ambient-secret"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: None }
    )]
    #[case::keys_naming_the_environment_key_whose_secret_lives_elsewhere_keep_its_session_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, "params-access"), (AWS_SECRET_ACCESS_KEY, ""), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: Some("ambient-token".into()) }
    )]
    #[case::keys_beside_another_environment_key_with_no_secret_sign_without_its_token(
        params_keys(AwsParams::default()),
        &[(AWS_ACCESS_KEY_ID, "ambient-access"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: None }
    )]
    #[case::keys_with_their_own_session_token_keep_it(
        params_keys(AwsParams { aws_session_token: Some("params-token".into()), ..AwsParams::default() }),
        &[(AWS_ACCESS_KEY_ID, "ambient-access"), (AWS_SECRET_ACCESS_KEY, "ambient-secret"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "params-access".into(), secret_access_key: "params-secret".into(), session_token: Some("params-token".into()) }
    )]
    #[case::keys_with_a_role_assume_it(
        params_keys(AwsParams { aws_role_name: Some(TARGET_ROLE.into()), ..AwsParams::default() }),
        &[],
        AwsAuthFlow::AssumeRole { role: TARGET_ROLE.into(), session_name: None, web_identity_role: None, web_identity_token_file: None, sts_region: Some("eu-central-1".into()), environment_keys: false }
    )]
    #[case::keys_under_an_ambient_role_assume_it(
        params_keys(AwsParams::default()),
        &[(AWS_ROLE_NAME, TARGET_ROLE)],
        AwsAuthFlow::AssumeRole { role: TARGET_ROLE.into(), session_name: None, web_identity_role: None, web_identity_token_file: None, sts_region: Some("eu-central-1".into()), environment_keys: false }
    )]
    #[case::keys_with_a_profile_use_the_profile(
        params_keys(AwsParams { aws_profile_name: Some("work".into()), ..AwsParams::default() }),
        &[],
        AwsAuthFlow::Profile { name: "work".into() }
    )]
    #[case::a_blank_role_is_still_a_role(
        params_keys(AwsParams { aws_role_name: Some(String::new()), ..AwsParams::default() }),
        &[],
        AwsAuthFlow::AssumeRole { role: String::new(), session_name: None, web_identity_role: None, web_identity_token_file: None, sts_region: Some("eu-central-1".into()), environment_keys: false }
    )]
    fn params_keys_follow_python_credential_precedence(
        #[case] params: AwsParams,
        #[case] environment: &'static [(&'static str, &'static str)],
        #[case] expected: AwsAuthFlow,
    ) {
        let (config, flow) = recorded_flow(
            AwsCredentialSource::from_params(&params, &no_env),
            environment,
        );

        assert_eq!(flow, expected);
        assert_eq!(
            config.access_key_id.as_ref().map(SecretValue::expose),
            Some("params-access")
        );
        assert_eq!(config.region_name.as_deref(), Some("eu-central-1"));
    }

    #[rstest::rstest]
    #[case::params_keys_beside_an_environment_token_alone(
        AwsParams { aws_access_key_id: Some("AKIAPARAMS".into()), aws_secret_access_key: Some("params-secret".into()), ..AwsParams::default() },
        &[(AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "AKIAPARAMS".into(), secret_access_key: "params-secret".into(), session_token: None }
    )]
    #[case::environment_keys_beside_a_stray_token(
        AwsParams::default(),
        &[(AWS_ACCESS_KEY_ID, "AKIAAMBIENT"), (AWS_SECRET_ACCESS_KEY, "ambient-secret"), (AWS_SESSION_TOKEN, "ambient-token")],
        AwsAuthFlow::SessionToken { access_key_id: "AKIAAMBIENT".into(), secret_access_key: "ambient-secret".into(), session_token: None }
    )]
    fn long_term_keys_sign_without_a_session_token(
        #[case] params: AwsParams,
        #[case] environment: &'static [(&'static str, &'static str)],
        #[case] expected: AwsAuthFlow,
    ) {
        let (_, flow) = recorded_flow(
            AwsCredentialSource::from_params(&params, &no_env),
            environment,
        );

        assert_eq!(flow, expected);
    }

    #[rstest::rstest]
    #[case::bedrock(BEDROCK_SERVICE, Some(BEDROCK_SESSION_POLICY))]
    #[case::claude_platform("aws-external-anthropic", Some(BEDROCK_SESSION_POLICY))]
    #[case::textract("textract", None)]
    fn the_session_policy_follows_the_signing_service(
        #[case] service: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(web_identity_session_policy(service), expected);
    }

    #[ignore]
    #[tokio::test]
    async fn live_bedrock_invoke_model_returns_200() -> Result<(), Box<dyn std::error::Error>> {
        let access_key_id = std::env::var("AWS_BEDROCK_TEST_ACCESS_KEY_ID")?;
        let secret_access_key = std::env::var("AWS_BEDROCK_TEST_SECRET_ACCESS_KEY")?;
        let body = br#"{"anthropic_version":"bedrock-2023-05-31","max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"ping"}]}]}"#.to_vec();
        let headers =
            HeaderMap::from_iter([(CONTENT_TYPE, HeaderValue::from_static("application/json"))]);
        let credentials = AwsAuthService::default()
            .resolve_credentials(
                AwsAuthConfig {
                    access_key_id: Some(access_key_id.into()),
                    secret_access_key: Some(secret_access_key.into()),
                    region_name: Some("us-west-2".to_string()),
                    ..Default::default()
                },
                &no_env,
            )
            .await?;
        let client = litellm_http::Client::for_test();
        let mut failures = Vec::new();

        for region in ["us-west-2", "us-east-1"] {
            let url = format!(
                "https://bedrock-runtime.{region}.amazonaws.com/model/us.anthropic.claude-opus-4-8/invoke"
            );
            let signed_headers = sign_headers(
                "POST",
                &url,
                &body,
                &headers,
                SigningScope {
                    region,
                    service: BEDROCK_SERVICE,
                    credentials: &credentials,
                    time: SystemTime::now(),
                },
            )?;
            let response = client
                .post(&url)
                .headers(headers.clone())
                .headers(signed_headers)
                .body(body.clone())
                .send()
                .await?;
            let status = response.status();
            let response_body = response.text().await?;
            let snippet: String = response_body.chars().take(240).collect();
            println!("region={region} status={status} response={snippet}");
            if status == reqwest::StatusCode::OK {
                return Ok(());
            }
            failures.push(format!("{region}: {status} {snippet}"));
        }

        panic!(
            "no Bedrock region returned HTTP 200: {}",
            failures.join("; ")
        );
    }

    #[rstest::rstest]
    #[case::provisioned(
        None,
        "https://cache-1/?Action=connect&User=iam-user",
        "cache-1/?Action=connect&User=iam-user&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIDEXAMPLE%2F20261029%2Fus-east-1%2Felasticache%2Faws4_request&X-Amz-Date=20261029T120000Z&X-Amz-Expires=900&X-Amz-SignedHeaders=host&X-Amz-Signature=dfa58492a6ae9ba065088724170a52437329d03f3e9bc9a4c90a80cc8a18e2f6"
    )]
    #[case::serverless_with_a_session_token(
        Some("session-token"),
        "https://cache-1/?Action=connect&User=iam-user&ResourceType=ServerlessCache",
        "cache-1/?Action=connect&User=iam-user&ResourceType=ServerlessCache&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIDEXAMPLE%2F20261029%2Fus-east-1%2Felasticache%2Faws4_request&X-Amz-Date=20261029T120000Z&X-Amz-Expires=900&X-Amz-SignedHeaders=host&X-Amz-Security-Token=session-token&X-Amz-Signature=e48bdbb3bf9d5e8f1d325bf33d5260e333df1f6b8868e8edd1e4c3cc01b4c3f9"
    )]
    fn presigned_urls_match_botocore_sigv4_query_auth(
        #[case] session_token: Option<&str>,
        #[case] url: &str,
        #[case] expected: &str,
    ) {
        // Expected values from botocore 1.43.117 SigV4QueryAuth with get_current_datetime patched to
        // 2026-10-29T12:00:00Z (generated 2026-10-29), the signer Python's ElastiCache IAM provider uses
        let credentials = Credentials::new(
            "AKIDEXAMPLE",
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            session_token.map(str::to_owned),
            None,
            "test",
        );
        let signed = presign_url(
            url,
            Duration::from_secs(900),
            SigningScope {
                region: "us-east-1",
                service: "elasticache",
                credentials: &credentials,
                time: UNIX_EPOCH + Duration::from_secs(1_793_275_200),
            },
        )
        .unwrap();

        assert_eq!(signed.strip_prefix("https://"), Some(expected));
    }

    #[rstest::rstest]
    #[case::default_chain_empty(ProfileSelection::DefaultChain, empty_default_chain())]
    #[case::role_source_found_nothing(
        ProfileSelection::RoleSource,
        Error::credentials(CredentialFlow::AssumeRole)(CredentialsError::provider_error(
            role_source_failure(CredentialsError::not_loaded(
                "no providers in chain provided credentials"
            ))
        ))
    )]
    #[tokio::test]
    async fn an_aws_profile_role_sourcing_itself_without_keys_keeps_its_error(
        profile_dir: tempfile::TempDir,
        #[case] selection: ProfileSelection,
        #[case] failure: Error,
    ) {
        let named = named_for(
            failure.clone(),
            selection,
            NO_KEYS,
            &profile_env(&profile_dir, Some("role-self-source")),
        )
        .await;
        assert_eq!(named, failure);
        assert!(!named.is_unusable_caller_credentials());
    }

    #[derive(Clone, Debug)]
    enum ChainTail {
        Empty,
        Credentials,
        ContainerOutage,
        InstanceMetadataAbsent,
        Counted(CountingSource),
    }

    impl ChainTail {
        async fn provider(self) -> SharedCredentialsProvider {
            match self {
                Self::Empty => SharedCredentialsProvider::new(
                    aws_credential_types::credential_fn::provide_credentials_fn(|| async {
                        Err(CredentialsError::not_loaded(
                            "no providers in chain provided credentials",
                        ))
                    }),
                ),
                Self::Credentials => SharedCredentialsProvider::new(Credentials::new(
                    "chain-access",
                    "chain-secret",
                    None,
                    None,
                    "chain",
                )),
                Self::ContainerOutage => SharedCredentialsProvider::new(
                    aws_credential_types::credential_fn::provide_credentials_fn(|| async {
                        Err(CredentialsError::provider_error(
                            "container credentials endpoint answered 500",
                        ))
                    }),
                ),
                Self::InstanceMetadataAbsent => SharedCredentialsProvider::new(
                    aws_credential_types::credential_fn::provide_credentials_fn(|| async {
                        Err(CredentialsError::provider_error(
                            instance_metadata_answer(405).await,
                        ))
                    }),
                ),
                Self::Counted(source) => SharedCredentialsProvider::new(source),
            }
        }
    }

    #[derive(Debug)]
    struct RoleOverSource(SharedCredentialsProvider);

    impl ProvideCredentials for RoleOverSource {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                self.0.provide_credentials().await.map_err(|failure| {
                    CredentialsError::provider_error(role_source_failure(failure))
                })
            })
        }
    }

    struct ProfileChainLoader {
        files: std::path::PathBuf,
        aws_profile: Option<&'static str>,
        tail: ChainTail,
    }

    impl ProviderLoader for ProfileChainLoader {
        fn load(&self, _: AwsAuthConfig, flow: AwsAuthFlow) -> ProviderFuture<'_> {
            Box::pin(async move {
                use aws_runtime::env_config::file::{EnvConfigFileKind, EnvConfigFiles};
                let files = EnvConfigFiles::builder()
                    .include_default_config_file(false)
                    .include_default_credentials_file(false)
                    .with_file(EnvConfigFileKind::Config, self.files.join("config"))
                    .with_file(
                        EnvConfigFileKind::Credentials,
                        self.files.join("credentials"),
                    )
                    .build();
                let profile = profile_provider(
                    self.aws_profile.unwrap_or("default"),
                    Some("us-east-1".into()),
                    aws_config::provider_config::ProviderConfig::without_region(),
                    aws_config::profile::ProfileFileCredentialsProvider::builder()
                        .profile_files(files),
                )
                .await?;
                let chain = SharedCredentialsProvider::new(
                    aws_config::meta::credentials::CredentialsProviderChain::first_try(
                        "Profile", profile,
                    )
                    .or_else("Tail", self.tail.clone().provider().await),
                );
                Ok(match flow {
                    AwsAuthFlow::AssumeRole { .. } => {
                        SharedCredentialsProvider::new(RoleOverSource(chain))
                    }
                    _ => chain,
                })
            })
        }
    }

    fn chain_service(
        dir: &tempfile::TempDir,
        aws_profile: Option<&'static str>,
        tail: ChainTail,
    ) -> AwsAuthService {
        AwsAuthService {
            env: profile_env(dir, aws_profile),
            fs: Fs::real(),
            ..AwsAuthService::new(Arc::new(ProfileChainLoader {
                files: dir.path().to_path_buf(),
                aws_profile,
                tail,
            }))
        }
    }

    fn full_text(error: &Error) -> String {
        std::iter::successors(Some(error as &dyn std::error::Error), |cause| {
            cause.source()
        })
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
    }

    fn environment(
        variables: &'static [(&'static str, &'static str)],
    ) -> impl Fn(&str) -> Option<String> + Sync {
        move |name: &str| {
            variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    const MISSING_AWS_PROFILE: &str = "the AWS profile absent that AWS_PROFILE selects is not in the AWS config or credentials files";

    fn region_only_call() -> AwsAuthConfig {
        AwsAuthConfig {
            region_name: Some("us-east-1".into()),
            ..AwsAuthConfig::default()
        }
    }

    fn role_call() -> AwsAuthConfig {
        AwsAuthConfig {
            role_name: Some("arn:aws:iam::123456789012:role/litellm-qa".into()),
            ..region_only_call()
        }
    }

    fn call_access_key_only() -> AwsAuthConfig {
        AwsAuthConfig {
            access_key_id: Some("litellm-qa-call-key".into()),
            ..region_only_call()
        }
    }

    #[rstest::rstest]
    #[case::missing_aws_profile(
        Some("absent"),
        ChainTail::Empty,
        region_only_call(),
        &[],
        Some(MISSING_AWS_PROFILE)
    )]
    #[case::missing_aws_profile_behind_a_role(
        Some("absent"),
        ChainTail::Empty,
        role_call(),
        &[],
        Some(MISSING_AWS_PROFILE)
    )]
    #[case::missing_aws_profile_on_a_host_without_aws_instance_metadata(
        Some("absent"),
        ChainTail::InstanceMetadataAbsent,
        region_only_call(),
        &[],
        Some(MISSING_AWS_PROFILE)
    )]
    #[case::missing_aws_profile_beside_an_environment_access_key(
        Some("absent"),
        ChainTail::Empty,
        region_only_call(),
        &[(AWS_ACCESS_KEY_ID, "litellm-qa-environment-key")],
        Some(MISSING_AWS_PROFILE)
    )]
    #[case::call_access_key_beside_a_missing_aws_profile(
        Some("absent"),
        ChainTail::Empty,
        call_access_key_only(),
        &[],
        Some("this call's AWS settings give an access key ID without a secret access key, set both or neither")
    )]
    #[case::container_outage_behind_a_missing_aws_profile(
        Some("absent"),
        ChainTail::ContainerOutage,
        region_only_call(),
        &[],
        None
    )]
    #[case::empty_default_chain(None, ChainTail::Empty, region_only_call(), &[], Some(NO_CREDENTIALS_FOUND))]
    #[case::role_source_found_nothing(None, ChainTail::Empty, role_call(), &[], Some(NO_CREDENTIALS_FOUND))]
    #[case::no_aws_instance_metadata(
        None,
        ChainTail::InstanceMetadataAbsent,
        region_only_call(),
        &[],
        Some(NO_CREDENTIALS_FOUND)
    )]
    #[case::environment_access_key_only(
        None,
        ChainTail::Empty,
        region_only_call(),
        &[(AWS_ACCESS_KEY_ID, "litellm-qa-environment-key")],
        Some("the environment sets AWS_ACCESS_KEY_ID without AWS_SECRET_ACCESS_KEY, set both or neither")
    )]
    #[tokio::test]
    async fn a_failed_lookup_answers_the_same_on_every_call(
        profile_dir: tempfile::TempDir,
        #[case] aws_profile: Option<&'static str>,
        #[case] tail: ChainTail,
        #[case] call: AwsAuthConfig,
        #[case] variables: &'static [(&'static str, &'static str)],
        #[case] message: Option<&str>,
    ) {
        let auth = chain_service(&profile_dir, aws_profile, tail);
        let lookup = environment(variables);
        let first = auth
            .resolve_credentials(call.clone(), &lookup)
            .await
            .unwrap_err();
        let second = auth
            .resolve_credentials(call.clone(), &lookup)
            .await
            .unwrap_err();
        let third = auth.resolve_credentials(call, &lookup).await.unwrap_err();
        assert_eq!(full_text(&second), full_text(&first));
        assert_eq!(full_text(&third), full_text(&first));
        assert_eq!(
            second.is_unusable_caller_credentials(),
            first.is_unusable_caller_credentials()
        );
        assert_eq!(
            third.is_unusable_caller_credentials(),
            first.is_unusable_caller_credentials()
        );
        assert_eq!(first.is_unusable_caller_credentials(), message.is_some());
        if let Some(message) = message {
            assert_eq!(first.to_string(), message);
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn a_provider_kept_from_an_earlier_call_gets_a_fresh_try_when_it_fails(
        profile_dir: tempfile::TempDir,
    ) {
        let auth = chain_service(&profile_dir, Some("absent"), ChainTail::Credentials);
        let first = auth
            .resolve_credentials(region_only_call(), &no_env)
            .await
            .unwrap();
        auth.invalidate_credentials(region_only_call(), &no_env)
            .await;
        let second = auth
            .resolve_credentials(region_only_call(), &no_env)
            .await
            .unwrap();
        assert_eq!(second.access_key_id(), first.access_key_id());
    }

    #[derive(Clone, Copy, Debug)]
    enum SourceAnswer {
        Credentials,
        Outage,
        Hang,
    }

    #[derive(Clone, Debug)]
    struct CountingSource {
        asks: Arc<std::sync::atomic::AtomicUsize>,
        answer: Arc<std::sync::Mutex<SourceAnswer>>,
    }

    impl CountingSource {
        fn answering(answer: SourceAnswer) -> Self {
            Self {
                asks: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                answer: Arc::new(std::sync::Mutex::new(answer)),
            }
        }

        fn answer_with(&self, answer: SourceAnswer) {
            *self.answer.lock().unwrap() = answer;
        }

        fn asks(&self) -> usize {
            self.asks.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl ProvideCredentials for CountingSource {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                self.asks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let answer = *self.answer.lock().unwrap();
                match answer {
                    SourceAnswer::Credentials => Ok(Credentials::new(
                        "source-access",
                        "source-secret",
                        None,
                        None,
                        "counting-source",
                    )),
                    SourceAnswer::Outage => Err(CredentialsError::provider_error(
                        "container credentials endpoint answered 500",
                    )),
                    SourceAnswer::Hang => {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Err(CredentialsError::unhandled(
                            aws_smithy_runtime_api::client::result::SdkError::<
                                CredentialsError,
                                aws_smithy_runtime_api::client::orchestrator::HttpResponse,
                            >::dispatch_failure(
                                aws_smithy_runtime_api::client::result::ConnectorError::timeout(
                                    "container credentials endpoint timed out".into(),
                                ),
                            ),
                        ))
                    }
                }
            })
        }
    }

    const OTHER_CALLER: &str = "arn:aws:sts::123456789012:assumed-role/other/gateway";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct CallCost {
        sts_requests: usize,
        source_asks: usize,
    }

    impl CallCost {
        fn total(self) -> usize {
            self.sts_requests + self.source_asks
        }
    }

    async fn failing_role_call(
        auth: &AwsAuthService,
        sts: &Sts,
        source: &CountingSource,
    ) -> CallCost {
        let (sts_before, asks_before) = (sts.sent().len(), source.asks());
        AwsCredentialSource::Chain(Box::new(AwsAuthConfig {
            role_name: Some(TARGET_ROLE.into()),
            ..AwsAuthConfig::default()
        }))
        .resolve(auth, "us-east-1", BEDROCK_SERVICE, &no_env)
        .await
        .unwrap_err();
        CallCost {
            sts_requests: sts.sent().len() - sts_before,
            source_asks: source.asks() - asks_before,
        }
    }

    #[rstest::rstest]
    #[case::sts_outage(Sts { outage: Some(500), ..Sts::default() }, SourceAnswer::Credentials)]
    #[case::sts_denies_the_role(
        Sts {
            deny_assume_role: true,
            caller_arns: Arc::new(std::sync::Mutex::new(vec![Some(OTHER_CALLER); 9])),
            ..Sts::default()
        },
        SourceAnswer::Credentials
    )]
    #[case::source_outage(Sts::default(), SourceAnswer::Outage)]
    #[case::source_hangs(Sts::default(), SourceAnswer::Hang)]
    #[tokio::test]
    async fn a_failing_role_lookup_repeats_only_the_requests_that_failed(
        #[case] sts: Sts,
        #[case] answer: SourceAnswer,
    ) {
        let source = CountingSource::answering(answer);
        let auth = sts_service_over(&sts, None, SharedCredentialsProvider::new(source.clone()));
        let first = failing_role_call(&auth, &sts, &source).await;
        let second = failing_role_call(&auth, &sts, &source).await;
        let third = failing_role_call(&auth, &sts, &source).await;
        assert_eq!(third, second);
        assert!(second.total() < first.total(), "{first:?} then {second:?}");
    }

    #[rstest::rstest]
    #[case::outage(SourceAnswer::Outage)]
    #[case::hang(SourceAnswer::Hang)]
    #[tokio::test]
    async fn a_source_that_fails_after_working_is_asked_the_same_on_every_failing_call(
        profile_dir: tempfile::TempDir,
        #[case] failure: SourceAnswer,
    ) {
        let source = CountingSource::answering(SourceAnswer::Credentials);
        let auth = chain_service(&profile_dir, None, ChainTail::Counted(source.clone()));
        auth.resolve_credentials(region_only_call(), &no_env)
            .await
            .unwrap();
        source.answer_with(failure);
        auth.invalidate_credentials(region_only_call(), &no_env)
            .await;
        let before_second = source.asks();
        auth.resolve_credentials(region_only_call(), &no_env)
            .await
            .unwrap_err();
        let second = source.asks() - before_second;
        auth.resolve_credentials(region_only_call(), &no_env)
            .await
            .unwrap_err();
        let third = source.asks() - before_second - second;
        assert_eq!(second, third);
    }
}
