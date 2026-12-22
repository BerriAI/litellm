//! How a provider call authenticates, decided by the provider config when the request is
//! prepared and applied once here when it is sent.
//!
//! Python folds this into `validate_environment` plus `sign_request`. The Rust configs keep
//! that split: `validate_environment` shapes the forwarded headers and names the credential
//! as an [`AuthScheme`], and [`resolve_auth`] turns the scheme into headers and a signer.

use std::{fmt, sync::Arc};

use futures_util::future::BoxFuture;
use litellm_auth::{
    AuthServices, CredentialPlacement, TokenProviderHandle, client_credentials::ClientCredentials,
};
use litellm_auth_azure::AzureAuthInputs;
use litellm_secret_value::SecretValue;

use litellm_auth::VertexParams;
use litellm_auth_aws::{
    AwsCredentialSource, CallerSigningHeaders, SigV4Signer, bedrock_host_region,
};
use litellm_auth_gcp::vertex::{vertex_credentials, vertex_project};
use litellm_http::request::with_header;

pub type Headers = Vec<(String, String)>;

const PYTHON_AUTHORIZATION_KEY: &str = "Authorization";

#[derive(Clone, Debug)]
pub enum AuthScheme {
    /// The caller's own credential is already in the headers and is sent as is.
    Forwarded,
    /// A credential in hand, placed in its header. A forwarded header of the same name is
    /// replaced: the deployment's identity outranks the caller's.
    Credential {
        placement: CredentialPlacement,
        secret: SecretValue,
    },
    /// A bearer acquired when the request is sent, from a token source such as a cloud SDK
    /// or a caller-supplied callable.
    Token { provider: TokenProviderHandle },
    /// An Entra ID token minted from the config's Azure inputs when the request is sent, as
    /// Python's `get_azure_ad_token` does. Inputs that yield no token leave the call
    /// unauthenticated.
    AzureAdToken { inputs: Box<AzureAuthInputs> },
    /// A configured Entra ID token (`azure_ad_token`), set under Python's `Authorization` key
    /// as an Entra ID token minted at send time is.
    AzureAdTokenValue { secret: SecretValue },
    /// An Entra ID token only Python's `get_azure_ad_token` can mint (username and password,
    /// OIDC references, token refresh), asked of the host when the request is sent. A host
    /// answer without a token leaves the call unauthenticated.
    HostAzureAdToken,
    /// Entra ID auth for a call without a key, which only a call with a Python host runs
    /// ([`AzureAdTokenHosts::host`]). Without one the call is what it was when the config took
    /// only a key: `Ok` forwards the caller's own credential, `Err` is the missing key.
    PythonHostedAzureAdToken {
        entra: Box<AuthScheme>,
        unhosted: Result<(), litellm_auth::Error>,
    },
    /// Claude on Vertex AI's Google login, Python's `VertexBase.load_auth`, from the deployment's
    /// Vertex params. [`log_in_to_vertex`] runs it before the URL is built, since the login can
    /// name the project the URL is addressed to.
    GcpAccessToken { params: Box<VertexParams> },
    /// The same Google login for a route that names its own credentials and project, so none of
    /// Vertex AI's environment variables apply.
    GoogleLogin(Box<GoogleLogin>),
    /// A bearer from an OAuth client credentials exchange, set under Python's `Authorization` key.
    ClientCredentials(Box<ClientCredentials>),
    /// A login only Python implements, such as the provider's own SDK, asked of the host.
    HostLogin(Box<HostLogin>),
    /// AWS SigV4 over the bytes that go on the wire, so the handler signs after the body is
    /// serialized.
    AwsSigV4 {
        region: String,
        service: &'static str,
        credentials: Box<AwsCredentialSource>,
        caller_headers: CallerSigningHeaders,
    },
}

/// What a Google login outside Vertex AI runs from, and what it must resolve.
#[derive(Clone, Debug)]
pub struct GoogleLogin {
    /// The credentials JSON or its path. Without any, application default credentials log in.
    pub credentials: Option<SecretValue>,
    pub project: Option<String>,
    /// A token to send in place of the one the login mints, which then only names the project.
    pub token: Option<SecretValue>,
    /// The error when neither the call nor its credentials name a project.
    pub missing_project: litellm_auth::Error,
}

#[derive(Clone, Debug)]
pub struct HostLogin {
    pub provider: &'static str,
    pub model: String,
    pub key: Option<SecretValue>,
    pub api_base: Option<String>,
    /// The error of a call without a host to log it in.
    pub unhosted: litellm_auth::Error,
}

/// What a host's login settled: every header the call goes out with, and its base.
#[derive(Clone, PartialEq, Eq, veil::Redact)]
pub struct HostSession {
    #[redact(with = "[REDACTED]")]
    pub headers: Headers,
    pub api_base: String,
}

pub trait HostLogins: Send + Sync {
    fn log_in(
        &self,
        login: HostLogin,
        headers: Headers,
    ) -> BoxFuture<'static, Result<HostSession, litellm_auth::Error>>;
}

/// The logins a call's host runs: Entra ID token sources and the providers only Python logs in.
#[derive(Clone, Default)]
pub struct AuthHosts {
    pub azure_ad_tokens: AzureAdTokenHosts,
    pub logins: Option<Arc<dyn HostLogins>>,
}

impl fmt::Debug for AuthHosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthHosts")
            .field("azure_ad_tokens", &self.azure_ad_tokens)
            .field("logins", &self.logins.is_some())
            .finish()
    }
}

impl AuthScheme {
    pub fn signed_for_aws_host(self, url: &str) -> Self {
        match (self, bedrock_host_region(url)) {
            (
                AuthScheme::AwsSigV4 {
                    service,
                    credentials,
                    caller_headers,
                    ..
                },
                Some(region),
            ) => AuthScheme::AwsSigV4 {
                region,
                service,
                credentials,
                caller_headers,
            },
            (auth, _) => auth,
        }
    }
}

/// The outcome of a config's `validate_environment`: the headers it shaped and how the
/// call authenticates.
#[derive(Clone, Debug)]
pub struct ValidatedEnvironment {
    pub headers: Headers,
    pub auth: AuthScheme,
}

/// The Entra ID token sources a call's host supplies: the caller's `azure_ad_token_provider`
/// and the host's own `get_azure_ad_token`.
#[derive(Clone, Debug, Default)]
pub struct AzureAdTokenHosts {
    pub caller: Option<TokenProviderHandle>,
    pub host: Option<TokenProviderHandle>,
}

impl ValidatedEnvironment {
    /// Hands an Entra ID scheme the token source it names. Other schemes never read them.
    pub fn with_azure_ad_token_hosts(self, hosts: AzureAdTokenHosts) -> Result<Self, crate::Error> {
        let auth = match (self.auth, &hosts.host) {
            (AuthScheme::PythonHostedAzureAdToken { unhosted, .. }, None) => {
                unhosted.map(|()| AuthScheme::Forwarded)?
            }
            (AuthScheme::PythonHostedAzureAdToken { entra, .. }, Some(_)) => *entra,
            (auth, _) => auth,
        };
        let provider = match &auth {
            AuthScheme::AzureAdToken { .. } => hosts.caller,
            AuthScheme::HostAzureAdToken => hosts.host,
            _ => None,
        };
        Ok(match (auth, provider) {
            (AuthScheme::AzureAdToken { inputs }, Some(provider)) => Self {
                auth: AuthScheme::AzureAdToken {
                    inputs: Box::new(AzureAuthInputs {
                        azure_ad_token_provider: Some(provider),
                        ..*inputs
                    }),
                },
                headers: self.headers,
            },
            (AuthScheme::HostAzureAdToken, Some(provider)) => Self {
                auth: AuthScheme::AzureAdToken {
                    inputs: Box::new(AzureAuthInputs {
                        azure_ad_token_provider: Some(provider),
                        ..AzureAuthInputs::default()
                    }),
                },
                headers: self.headers,
            },
            (auth, _) => Self {
                auth,
                headers: self.headers,
            },
        })
    }
}

#[derive(Debug)]
pub struct Authenticated {
    pub headers: Headers,
    pub signer: Option<SigV4Signer>,
}

/// What a login before the URL resolved about where the call goes: the project a Vertex AI
/// login names, or the base a host's login found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoggedIn {
    pub project: Option<String>,
    pub api_base: Option<String>,
}

/// The scheme steps that must run before the URL is built: an Entra ID scheme takes the token
/// source it names, and a Vertex AI login runs. Any other scheme passes through.
pub async fn prepare_auth(
    services: &AuthServices,
    validated: ValidatedEnvironment,
    hosts: AuthHosts,
    secrets: &(dyn Fn(&str) -> Option<String> + Sync),
) -> Result<(ValidatedEnvironment, LoggedIn), crate::Error> {
    let ValidatedEnvironment { headers, auth } =
        validated.with_azure_ad_token_hosts(hosts.azure_ad_tokens)?;
    match auth {
        AuthScheme::ClientCredentials(credentials) => {
            let token = services
                .client_credentials
                .exchange(&credentials)
                .await
                .map_err(|failure| {
                    litellm_http::Error::upstream(
                        failure.status,
                        format!("OAuth M2M token request failed: {failure}"),
                    )
                })?;
            Ok((
                ValidatedEnvironment {
                    headers: with_python_authorization_bearer(headers, token.expose()),
                    auth: AuthScheme::Forwarded,
                },
                LoggedIn::default(),
            ))
        }
        AuthScheme::HostLogin(login) => {
            let logins = hosts.logins.ok_or_else(|| login.unhosted.clone())?;
            let session = logins.log_in(*login, headers).await?;
            Ok((
                ValidatedEnvironment {
                    headers: session.headers,
                    auth: AuthScheme::Forwarded,
                },
                LoggedIn {
                    api_base: Some(session.api_base),
                    ..LoggedIn::default()
                },
            ))
        }
        auth => {
            let (validated, project) =
                log_in_to_vertex(services, ValidatedEnvironment { headers, auth }, secrets).await?;
            Ok((
                validated,
                LoggedIn {
                    project,
                    ..LoggedIn::default()
                },
            ))
        }
    }
}

/// Logs a Claude on Vertex AI call in before its URL is built, as Python's
/// `validate_anthropic_messages_environment` does, reading `VERTEXAI_CREDENTIALS` and
/// `VERTEXAI_PROJECT` through the host's `secrets`. Returns the call's environment with the
/// token in hand and the project the login resolved; any other scheme passes through.
pub async fn log_in_to_vertex(
    services: &AuthServices,
    validated: ValidatedEnvironment,
    secrets: &(dyn Fn(&str) -> Option<String> + Sync),
) -> Result<(ValidatedEnvironment, Option<String>), litellm_auth::Error> {
    let ValidatedEnvironment { headers, auth } = validated;
    let params = match auth {
        AuthScheme::GcpAccessToken { params } => params,
        AuthScheme::GoogleLogin(login) => return log_in_to_google(services, headers, *login).await,
        auth => return Ok((ValidatedEnvironment { headers, auth }, None)),
    };
    let login = services
        .vertex_login
        .login(
            vertex_credentials(&params, secrets),
            vertex_project(&params, secrets),
        )
        .await?;
    // Deliberately keeps Python's exact-key behaviour: a caller's `authorization` header in another
    // casing is not replaced, so both tokens reach the provider joined as "Bearer <caller>, Bearer
    // <google>", as they do in Python.
    Ok((
        ValidatedEnvironment {
            headers: with_python_authorization_bearer(headers, login.token.expose()),
            auth: AuthScheme::Forwarded,
        },
        Some(login.project_id),
    ))
}

async fn log_in_to_google(
    services: &AuthServices,
    headers: Headers,
    login: GoogleLogin,
) -> Result<(ValidatedEnvironment, Option<String>), litellm_auth::Error> {
    let minted = services
        .vertex_login
        .token(
            login.credentials.map(|text| text.expose().to_owned()),
            login.project,
        )
        .await?;
    let project = minted.project_id.ok_or(login.missing_project)?;
    Ok((
        ValidatedEnvironment {
            headers,
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret: login.token.unwrap_or(minted.token),
            },
        },
        Some(project),
    ))
}

pub async fn resolve_auth(
    services: &AuthServices,
    validated: ValidatedEnvironment,
    env_lookup: &(dyn Fn(&str) -> Option<String> + Sync),
) -> Result<Authenticated, litellm_auth::Error> {
    let ValidatedEnvironment { headers, auth } = validated;
    match auth {
        AuthScheme::Forwarded => Ok(Authenticated {
            headers,
            signer: None,
        }),
        AuthScheme::Credential { placement, secret } => Ok(Authenticated {
            headers: with_credential(headers, placement, secret.expose()),
            signer: None,
        }),
        AuthScheme::Token { provider } => {
            let token = provider.acquire().await?;
            Ok(Authenticated {
                headers: with_credential(
                    headers,
                    CredentialPlacement::Bearer,
                    token.secret().expose(),
                ),
                signer: None,
            })
        }
        AuthScheme::AzureAdToken { inputs } => {
            let token = services
                .azure
                .get_azure_ad_token(&inputs, env_lookup)
                .await
                .or_else(|error| match error {
                    litellm_auth::Error::EmptyCallerCredential { .. } => Ok(None),
                    other => Err(other),
                })?;
            Ok(Authenticated {
                headers: match token {
                    Some(token) => {
                        with_python_authorization_bearer(headers, token.value().secret().expose())
                    }
                    None => headers,
                },
                signer: None,
            })
        }
        AuthScheme::AzureAdTokenValue { secret } => Ok(Authenticated {
            headers: with_python_authorization_bearer(headers, secret.expose()),
            signer: None,
        }),
        AuthScheme::PythonHostedAzureAdToken { unhosted, .. } => unhosted.map(|()| Authenticated {
            headers,
            signer: None,
        }),
        AuthScheme::HostAzureAdToken => Err(litellm_auth::Error::CredentialAcquisition(
            litellm_auth::ErrorDetail::Unresolved {
                subject: "Azure AD token without a Python host",
            },
        )),
        // `prepare_auth` logs in and forwards the token before auth resolves.
        AuthScheme::ClientCredentials(_) | AuthScheme::HostLogin(_) => Err(
            litellm_auth::Error::CredentialAcquisition(litellm_auth::ErrorDetail::Unresolved {
                subject: "bearer without its login",
            }),
        ),
        AuthScheme::GcpAccessToken { .. } | AuthScheme::GoogleLogin(_) => Err(
            litellm_auth::Error::CredentialAcquisition(litellm_auth::ErrorDetail::Unresolved {
                subject: "Google token without its login",
            }),
        ),
        AuthScheme::AwsSigV4 {
            region,
            service,
            credentials,
            caller_headers,
        } => Ok(Authenticated {
            headers,
            signer: Some(
                SigV4Signer::resolve(&services.aws, region, service, *credentials, env_lookup)
                    .await?
                    .with_caller_headers(caller_headers),
            ),
        }),
    }
}

/// Python's `headers["Authorization"] = f"Bearer {token}"`, as the Azure and Vertex configs set
/// it: only that exact key is replaced, and a caller `authorization` in another casing is joined
/// with it on the wire.
fn with_python_authorization_bearer(headers: Headers, token: &str) -> Headers {
    headers
        .into_iter()
        .filter(|(name, _)| name != PYTHON_AUTHORIZATION_KEY)
        .chain([(
            PYTHON_AUTHORIZATION_KEY.to_string(),
            format!("Bearer {token}"),
        )])
        .collect()
}

fn with_credential(headers: Headers, placement: CredentialPlacement, credential: &str) -> Headers {
    let name = placement.header_name();
    let value = match placement {
        CredentialPlacement::Bearer => format!("Bearer {credential}"),
        CredentialPlacement::Header(_) => credential.to_string(),
    };
    with_header(headers, name, value)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_auth::{AuthServices, ResolvedCredential, TokenFuture, TokenProvider};
    use litellm_auth_aws::Credentials;
    use rstest::rstest;

    use litellm_auth_gcp::{google::OnGce, vertex::VertexLoginService};

    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect()
    }

    async fn resolve(headers: Headers, auth: AuthScheme) -> Authenticated {
        resolve_auth(
            &AuthServices::default(),
            ValidatedEnvironment { headers, auth },
            &no_env,
        )
        .await
        .unwrap()
    }

    #[rstest]
    #[case::header_is_appended(
        &[("content-type", "application/json")],
        CredentialPlacement::Header("x-api-key"),
        &[("content-type", "application/json"), ("x-api-key", "sk")],
    )]
    #[case::forwarded_header_of_the_same_name_is_replaced_in_any_casing(
        &[("X-Api-Key", "caller"), ("x-trace", "1")],
        CredentialPlacement::Header("x-api-key"),
        &[("x-trace", "1"), ("x-api-key", "sk")],
    )]
    #[case::bearer_replaces_a_forwarded_authorization(
        &[("Authorization", "Bearer caller")],
        CredentialPlacement::Bearer,
        &[("authorization", "Bearer sk")],
    )]
    #[tokio::test]
    async fn a_credential_lands_in_its_header_and_outranks_the_forwarded_one(
        #[case] forwarded: &[(&str, &str)],
        #[case] placement: CredentialPlacement,
        #[case] expected: &[(&str, &str)],
    ) {
        let authenticated = resolve(
            headers(forwarded),
            AuthScheme::Credential {
                placement,
                secret: SecretValue::new("sk"),
            },
        )
        .await;
        assert_eq!(authenticated.headers, headers(expected));
        assert!(authenticated.signer.is_none());
    }

    #[tokio::test]
    async fn forwarded_auth_sends_the_headers_untouched() {
        let forwarded = headers(&[("x-api-key", "caller"), ("authorization", "Bearer caller")]);
        let authenticated = resolve(forwarded.clone(), AuthScheme::Forwarded).await;
        assert_eq!(authenticated.headers, forwarded);
        assert!(authenticated.signer.is_none());
    }

    struct EchoingHost;

    impl HostLogins for EchoingHost {
        fn log_in(
            &self,
            login: HostLogin,
            headers: Headers,
        ) -> BoxFuture<'static, Result<HostSession, litellm_auth::Error>> {
            Box::pin(async move {
                Ok(HostSession {
                    headers: headers
                        .into_iter()
                        .chain([("x-provider".to_owned(), login.provider.to_owned())])
                        .collect(),
                    api_base: "https://host.test".to_owned(),
                })
            })
        }
    }

    #[rstest]
    fn a_host_session_hides_its_headers_from_debug_output() {
        let printed = format!(
            "{:?}",
            HostSession {
                headers: headers(&[("Authorization", "credential-value")]),
                api_base: "https://host.test".to_owned(),
            }
        );
        assert!(!printed.contains("credential-value"), "{printed}");
        assert!(printed.contains("[REDACTED]"), "{printed}");
    }

    fn missing_key() -> litellm_auth::Error {
        litellm_auth::Error::MissingApiKey {
            provider: "Test",
            environment_variable: "TEST_API_KEY",
        }
    }

    async fn prepare(
        auth: AuthScheme,
        hosts: AuthHosts,
    ) -> Result<(ValidatedEnvironment, LoggedIn), crate::Error> {
        prepare_auth(
            &AuthServices::default(),
            ValidatedEnvironment {
                headers: headers(&[("x-trace", "1")]),
                auth,
            },
            hosts,
            &no_env,
        )
        .await
    }

    fn host_login() -> AuthScheme {
        AuthScheme::HostLogin(Box::new(HostLogin {
            provider: "test",
            model: "m".into(),
            key: None,
            api_base: None,
            unhosted: missing_key(),
        }))
    }

    #[rstest]
    #[tokio::test]
    async fn a_host_login_settles_the_headers_and_the_base() {
        let hosts = AuthHosts {
            logins: Some(Arc::new(EchoingHost)),
            ..AuthHosts::default()
        };
        let (validated, logged_in) = prepare(host_login(), hosts).await.unwrap();
        assert!(matches!(validated.auth, AuthScheme::Forwarded));
        assert_eq!(
            validated.headers,
            headers(&[("x-trace", "1"), ("x-provider", "test")])
        );
        assert_eq!(logged_in.api_base.as_deref(), Some("https://host.test"));
    }

    #[rstest]
    #[tokio::test]
    async fn a_host_login_without_a_host_is_its_missing_credential() {
        assert_eq!(
            prepare(host_login(), AuthHosts::default())
                .await
                .unwrap_err(),
            crate::Error::Auth(missing_key())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_failed_exchange_is_an_upstream_failure() {
        let failure = prepare(
            AuthScheme::ClientCredentials(Box::new(ClientCredentials {
                token_url: "not a url".into(),
                client_id: "client".into(),
                client_secret: SecretValue::new("hidden"),
                scope: "all-apis",
            })),
            AuthHosts::default(),
        )
        .await
        .unwrap_err();
        let crate::Error::Http(failure) = failure else {
            panic!("the exchange answered for the provider")
        };
        let (status, body) = failure.upstream_response().unwrap();
        assert_eq!(status, 500);
        assert!(body.starts_with("OAuth M2M token request failed: "));
    }

    #[derive(Debug)]
    struct StaticToken(&'static str);

    impl TokenProvider for StaticToken {
        fn acquire(&self) -> TokenFuture<'_> {
            Box::pin(async move {
                Ok(ResolvedCredential::AccessToken {
                    token: SecretValue::new(self.0),
                    expires_on: None,
                })
            })
        }
    }

    #[tokio::test]
    async fn a_token_is_acquired_at_send_time_and_sent_as_a_bearer() {
        let authenticated = resolve(
            headers(&[("authorization", "Bearer stale")]),
            AuthScheme::Token {
                provider: TokenProviderHandle::new(Arc::new(StaticToken("fresh"))),
            },
        )
        .await;
        assert_eq!(
            authenticated.headers,
            headers(&[("authorization", "Bearer fresh")])
        );
    }

    fn entra_inputs(token: Option<&str>) -> AzureAuthInputs {
        AzureAuthInputs {
            azure_ad_token: token.map_or(litellm_auth_azure::ConfigValue::Absent, |token| {
                litellm_auth_azure::ConfigValue::Value(litellm_auth::Sourced::new(
                    SecretValue::new(token),
                    litellm_auth::InputSource::Deployment,
                ))
            }),
            ..AzureAuthInputs::default()
        }
    }

    #[rstest]
    #[case::a_configured_token_is_sent_as_a_bearer(Some("entra"), None, &[("Authorization", "Bearer entra")])]
    #[case::the_caller_provider_outranks_a_configured_token(
        Some("entra"),
        Some("from-provider"),
        &[("Authorization", "Bearer from-provider")]
    )]
    #[case::an_empty_provider_token_sends_no_credential(None, Some(""), &[])]
    #[case::no_entra_input_sends_no_credential(None, None, &[])]
    #[tokio::test]
    async fn an_entra_scheme_sends_the_token_python_would_mint(
        #[case] token: Option<&'static str>,
        #[case] provider: Option<&'static str>,
        #[case] expected: &[(&str, &str)],
    ) {
        let validated = ValidatedEnvironment {
            headers: Vec::new(),
            auth: AuthScheme::AzureAdToken {
                inputs: Box::new(entra_inputs(token)),
            },
        }
        .with_azure_ad_token_hosts(AzureAdTokenHosts {
            caller: provider.map(|token| TokenProviderHandle::new(Arc::new(StaticToken(token)))),
            host: None,
        })
        .unwrap();
        let authenticated = resolve(validated.headers, validated.auth).await;
        assert_eq!(authenticated.headers, headers(expected));
    }

    #[rstest]
    #[case::pythons_exact_key_is_replaced(
        &[("Authorization", "Bearer caller"), ("x-trace", "1")],
        &[("x-trace", "1"), ("Authorization", "Bearer entra")]
    )]
    #[case::another_casing_stays_beside_it(
        &[("authorization", "Bearer caller"), ("x-api-key", "caller")],
        &[("authorization", "Bearer caller"), ("x-api-key", "caller"), ("Authorization", "Bearer entra")]
    )]
    #[tokio::test]
    async fn an_entra_token_is_set_under_pythons_authorization_key(
        #[case] forwarded: &[(&str, &str)],
        #[case] expected: &[(&str, &str)],
    ) {
        let authenticated = resolve(
            headers(forwarded),
            AuthScheme::AzureAdToken {
                inputs: Box::new(entra_inputs(Some("entra"))),
            },
        )
        .await;
        assert_eq!(authenticated.headers, headers(expected));
    }

    async fn log_in(
        forwarded: &[(&str, &str)],
    ) -> Result<(ValidatedEnvironment, Option<String>), litellm_auth::Error> {
        let services = AuthServices {
            vertex_login: VertexLoginService::new(Arc::new(OnGce {
                project: "gce-project",
                token: "google",
            })),
            ..AuthServices::default()
        };
        log_in_to_vertex(
            &services,
            ValidatedEnvironment {
                headers: headers(forwarded),
                auth: AuthScheme::GcpAccessToken {
                    params: Box::default(),
                },
            },
            &no_env,
        )
        .await
    }

    #[rstest]
    #[case::pythons_exact_key_is_replaced(
        &[("Authorization", "Bearer caller"), ("x-trace", "1")],
        &[("x-trace", "1"), ("Authorization", "Bearer google")]
    )]
    #[case::another_casing_stays_beside_it(
        &[("authorization", "Bearer caller")],
        &[("authorization", "Bearer caller"), ("Authorization", "Bearer google")]
    )]
    #[case::no_caller_credential(&[], &[("Authorization", "Bearer google")])]
    #[tokio::test]
    async fn a_google_token_is_set_under_pythons_authorization_key(
        #[case] forwarded: &[(&str, &str)],
        #[case] expected: &[(&str, &str)],
    ) {
        let (validated, project) = log_in(forwarded).await.unwrap();
        let authenticated = resolve_auth(&AuthServices::default(), validated, &no_env)
            .await
            .unwrap();
        assert_eq!(authenticated.headers, headers(expected));
        assert_eq!(project.as_deref(), Some("gce-project"));
    }

    #[rstest]
    #[case::the_host_token_is_sent_as_a_bearer(Some("from-python"), &[("Authorization", "Bearer from-python")])]
    #[case::no_host_token_sends_no_credential(Some(""), &[])]
    #[tokio::test]
    async fn a_host_entra_scheme_sends_the_token_python_minted(
        #[case] host: Option<&'static str>,
        #[case] expected: &[(&str, &str)],
    ) {
        let validated = ValidatedEnvironment {
            headers: Vec::new(),
            auth: AuthScheme::HostAzureAdToken,
        }
        .with_azure_ad_token_hosts(AzureAdTokenHosts {
            caller: Some(TokenProviderHandle::new(Arc::new(StaticToken("caller")))),
            host: host.map(|token| TokenProviderHandle::new(Arc::new(StaticToken(token)))),
        })
        .unwrap();
        let authenticated = resolve(validated.headers, validated.auth).await;
        assert_eq!(authenticated.headers, headers(expected));
    }

    #[tokio::test]
    async fn a_host_entra_scheme_without_a_host_fails() {
        let error = resolve_auth(
            &AuthServices::default(),
            ValidatedEnvironment {
                headers: Vec::new(),
                auth: AuthScheme::HostAzureAdToken,
            },
            &no_env,
        )
        .await
        .expect_err("no host to ask");
        assert!(matches!(
            error,
            litellm_auth::Error::CredentialAcquisition(_)
        ));
    }

    #[tokio::test]
    async fn sigv4_leaves_the_headers_to_the_signer() {
        let forwarded = headers(&[("x-request-id", "abc")]);
        let authenticated = resolve(
            forwarded.clone(),
            AuthScheme::AwsSigV4 {
                region: "us-east-1".into(),
                service: "bedrock",
                credentials: Box::new(AwsCredentialSource::HostSupplied(Credentials::new(
                    "AKIDEXAMPLE",
                    "secret",
                    None,
                    None,
                    "test",
                ))),
                caller_headers: CallerSigningHeaders::Dropped,
            },
        )
        .await;
        assert_eq!(authenticated.headers, forwarded);
        assert!(authenticated.signer.is_some());
    }
}
