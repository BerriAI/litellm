use std::{collections::BTreeMap, sync::Arc};

use litellm_env::Lookup;
use litellm_secrets::{Error, OidcResolver, Secret, SecretManagerState, SecretResolver};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path, query_param},
};

fn environment(pairs: &[(&str, &str)]) -> Arc<dyn Lookup + Send + Sync> {
    let values: BTreeMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    Arc::new(move |name: &str| values.get(name).cloned())
}

#[rstest::rstest]
#[case::environment("oidc/env/TOKEN", "true")]
#[case::circleci("oidc/circleci/audience", "circle")]
#[case::circleci_v2("oidc/circleci_v2/audience", "circle-v2")]
#[tokio::test]
async fn environment_sources_resolve_expected_value(
    #[case] reference: &str,
    #[case] expected: &str,
) {
    let env = environment(&[
        ("TOKEN", "true"),
        ("CIRCLE_OIDC_TOKEN", "circle"),
        ("CIRCLE_OIDC_TOKEN_V2", "circle-v2"),
    ]);
    assert_eq!(
        OidcResolver::new(litellm_http::Client::for_test())
            .resolve(reference, env.as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        expected
    );
}

#[tokio::test]
async fn environment_sources_bypass_boolean_conversion_and_defaults() {
    let env = environment(&[("TOKEN", "true")]);
    let oidc = OidcResolver::new(litellm_http::Client::for_test());
    let resolver = SecretResolver::new(Arc::new(SecretManagerState::default()), env, oidc);
    assert_eq!(
        resolver
            .get_secret_str("os.environ/oidc/env/TOKEN", None)
            .await
            .unwrap()
            .unwrap()
            .expose(),
        "true"
    );
    assert_eq!(
        resolver
            .get_secret_bool("oidc/env/TOKEN", None)
            .await
            .unwrap(),
        Some(true)
    );
    assert!(matches!(
        resolver
            .get_secret("oidc/env/MISSING", Some(Secret::Bool(true)))
            .await,
        Err(Error::MissingEnvironment)
    ));
    assert!(matches!(
        resolver.get_secret("oidc/invalid", None).await,
        Err(Error::InvalidOidc)
    ));
}

#[tokio::test]
async fn github_requests_are_authenticated_cached_and_revalidate_environment() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/token"))
        .and(query_param("audience", "https://service/oidc/path"))
        .and(header("authorization", "Bearer request-token"))
        .and(header("accept", "application/json; api-version=2.0"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({"value":"identity-token"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let env = environment(&[
        (
            "ACTIONS_ID_TOKEN_REQUEST_URL",
            &format!("{}/token", server.uri()),
        ),
        ("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "request-token"),
    ]);
    let oidc = OidcResolver::new(litellm_http::Client::for_test());
    for _ in 0..2 {
        assert_eq!(
            oidc.resolve("oidc/github/https://service/oidc/path", env.as_ref())
                .await
                .unwrap()
                .unwrap()
                .expose(),
            "identity-token"
        );
    }
    assert!(matches!(
        oidc.resolve(
            "oidc/github/https://service/oidc/path",
            environment(&[]).as_ref()
        )
        .await,
        Err(Error::MissingEnvironment)
    ));
}

#[tokio::test]
async fn file_allowlist_resolves_symlinks_while_environment_paths_remain_explicit() {
    let allowed = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let token = allowed.path().join("token");
    let private = outside.path().join("private");
    std::fs::write(&token, "token\r\n").unwrap();
    std::fs::write(&private, "outside").unwrap();
    let env = environment(&[
        (
            "LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS",
            allowed.path().to_str().unwrap(),
        ),
        ("PATH_TOKEN", private.to_str().unwrap()),
        ("AZURE_FEDERATED_TOKEN_FILE", token.to_str().unwrap()),
    ]);
    let oidc = OidcResolver::new(litellm_http::Client::for_test());
    assert_eq!(
        oidc.resolve(&format!("oidc/file/{}", token.display()), env.as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        "token\n"
    );
    assert!(matches!(
        oidc.resolve("oidc/file/relative", env.as_ref()).await,
        Err(Error::UnsafeOidcPath)
    ));
    assert!(matches!(
        oidc.resolve(&format!("oidc/file/{}", private.display()), env.as_ref())
            .await,
        Err(Error::UnsafeOidcPath)
    ));
    assert_eq!(
        oidc.resolve("oidc/env_path/PATH_TOKEN", env.as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        "outside"
    );
    assert_eq!(
        oidc.resolve("oidc/azure/scope", env.as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        "token\n"
    );
    #[cfg(unix)]
    {
        let link = allowed.path().join("link");
        std::os::unix::fs::symlink(&private, &link).unwrap();
        assert!(matches!(
            oidc.resolve(&format!("oidc/file/{}", link.display()), env.as_ref())
                .await,
            Err(Error::UnsafeOidcPath)
        ));
    }
}

#[cfg(feature = "google")]
#[rstest::rstest]
#[case::at_refresh_boundary(serde_json::json!(1060), 1)]
#[case::beyond_refresh_boundary(serde_json::json!(1061), 1)]
#[case::already_expired(serde_json::json!(999), 2)]
#[case::string_expiry(serde_json::json!("999"), 2)]
#[case::fractional_expiry(serde_json::json!(1060.9), 1)]
#[case::negative_expiry(serde_json::json!(-1), 2)]
#[case::boolean_expiry(serde_json::json!(true), 2)]
#[case::padded_numeric_expiry(serde_json::json!(" 999 "), 2)]
#[case::null_expiry(serde_json::Value::Null, 1)]
#[case::unreadable_expiry(serde_json::json!("invalid"), 1)]
#[case::nonfinite_expiry(serde_json::json!("NaN"), 1)]
#[tokio::test]
async fn google_tokens_are_held_until_their_expiry_and_keep_their_audience(
    #[case] expiry: serde_json::Value,
    #[case] calls: u64,
) {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    fn now() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1000)
    }
    let server = MockServer::start().await;
    let token = format!(
        "{}.{}.signature",
        URL_SAFE_NO_PAD.encode(serde_json::json!({"alg":"RS256","typ":"JWT"}).to_string()),
        URL_SAFE_NO_PAD.encode(serde_json::json!({"exp":expiry}).to_string())
    );
    Mock::given(method("GET"))
        .and(header("metadata-flavor", "Google"))
        .and(query_param("audience", "https://service/oidc/path"))
        .respond_with(ResponseTemplate::new(200).set_body_string(&token))
        .expect(calls)
        .mount(&server)
        .await;
    let oidc = OidcResolver::new(litellm_http::Client::for_test())
        .with_google_identity_endpoint(server.uri().parse().unwrap())
        .with_clock(now);
    for _ in 0..2 {
        assert_eq!(
            oidc.resolve(
                "oidc/google/https://service/oidc/path",
                environment(&[]).as_ref()
            )
            .await
            .unwrap()
            .unwrap()
            .expose(),
            token
        );
    }
}

#[cfg(not(feature = "google"))]
#[tokio::test]
async fn google_oidc_requires_its_build_feature() {
    assert!(matches!(
        OidcResolver::new(litellm_http::Client::for_test())
            .resolve("oidc/google/audience", environment(&[]).as_ref())
            .await,
        Err(Error::UnsupportedOidc)
    ));
}

#[cfg(not(feature = "azure"))]
#[tokio::test]
async fn azure_oidc_without_a_token_file_requires_its_build_feature() {
    assert!(matches!(
        OidcResolver::new(litellm_http::Client::for_test())
            .resolve("oidc/azure/scope", environment(&[]).as_ref())
            .await,
        Err(Error::UnsupportedOidc)
    ));
}

#[rstest::rstest]
#[case::missing_prefix("env/TOKEN", false)]
#[case::missing_audience_separator("oidc/env", false)]
#[case::unknown_provider("oidc/unknown/TOKEN", true)]
#[tokio::test]
async fn invalid_references_fail_before_environment_lookup(
    #[case] reference: &str,
    #[case] unsupported: bool,
) {
    let error = OidcResolver::new(litellm_http::Client::for_test())
        .resolve(reference, &|_: &str| {
            panic!("invalid reference reached environment lookup")
        })
        .await
        .unwrap_err();
    assert!(matches!(error, Error::UnsupportedOidc) == unsupported);
    assert!(matches!(error, Error::InvalidOidc) != unsupported);
}

#[cfg(feature = "google")]
#[rstest::rstest]
#[case::opaque("opaque-token")]
#[case::missing_expiry("header.e30.signature")]
#[tokio::test]
async fn unreadable_expiry_keeps_python_cache_fallback(#[case] token: &str) {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_string(token))
        .expect(1)
        .mount(&server)
        .await;
    let resolver = OidcResolver::new(litellm_http::Client::for_test())
        .with_google_identity_endpoint(server.uri().parse().unwrap());
    for _ in 0..2 {
        assert_eq!(
            resolver
                .resolve("oidc/google/audience", environment(&[]).as_ref())
                .await
                .unwrap()
                .unwrap()
                .expose(),
            token,
        );
    }
}

#[cfg(feature = "azure")]
#[rstest::rstest]
#[case::success(false)]
#[case::failed(true)]
#[tokio::test]
async fn azure_oidc_acquires_the_requested_scope_and_preserves_failures(#[case] failed: bool) {
    struct Provider(bool);
    impl litellm_secrets::azure::AzureTokenProvider for Provider {
        fn get_token<'a>(
            &'a self,
            scope: &'a str,
            environment: &'a (dyn Lookup + Send + Sync),
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<
                            litellm_secret_value::SecretValue,
                            litellm_secrets::azure::Error,
                        >,
                    > + Send
                    + 'a,
            >,
        > {
            Box::pin(async move {
                assert_eq!(scope, "api://audience/path");
                assert_eq!(
                    environment.get("AZURE_CLIENT_ID").as_deref(),
                    Some("client-id")
                );
                if self.0 {
                    Err(litellm_secrets::azure::Error::MissingCredentials)
                } else {
                    Ok(litellm_secret_value::SecretValue::new("azure-token"))
                }
            })
        }
    }
    let oidc = OidcResolver::new(litellm_http::Client::for_test())
        .with_azure_token_provider(Arc::new(Provider(failed)));
    let resolver = SecretResolver::new_python_compatible(
        Arc::new(SecretManagerState::default()),
        environment(&[("AZURE_CLIENT_ID", "client-id")]),
        oidc,
    );
    let result = resolver
        .get_secret_str(
            "oidc/azure/api://audience/path",
            Some(litellm_secret_value::SecretValue::new("fallback")),
        )
        .await;
    if failed {
        assert!(matches!(result, Err(Error::Azure(_))));
    } else {
        assert_eq!(result.unwrap().unwrap().expose(), "azure-token");
    }
}

#[rstest::rstest]
#[case::circleci("oidc/circleci/audience")]
#[case::circleci_v2("oidc/circleci_v2/audience")]
#[case::env("oidc/env/MISSING")]
#[case::env_path("oidc/env_path/MISSING")]
#[tokio::test]
async fn missing_oidc_environment_is_an_error(#[case] reference: &str) {
    assert!(matches!(
        OidcResolver::new(litellm_http::Client::for_test())
            .resolve(reference, environment(&[]).as_ref())
            .await,
        Err(Error::MissingEnvironment)
    ));
}

#[cfg(feature = "google")]
#[tokio::test]
async fn google_oidc_failures_are_not_cached_or_hidden_by_defaults() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(403))
        .expect(2)
        .mount(&server)
        .await;
    let resolver = SecretResolver::new_python_compatible(
        Arc::new(SecretManagerState::default()),
        environment(&[]),
        OidcResolver::new(litellm_http::Client::for_test())
            .with_google_identity_endpoint(server.uri().parse().unwrap()),
    );
    for _ in 0..2 {
        assert!(matches!(
            resolver
                .get_secret("oidc/google/audience", Some(Secret::Bool(true)))
                .await,
            Err(Error::OidcStatus(403))
        ));
    }
}

#[cfg(feature = "google")]
#[rstest::rstest]
#[case::short_lived(Some(1180), 120)]
#[case::long_lived(Some(100000), 3540)]
#[case::opaque(None, 3540)]
#[tokio::test]
async fn google_tokens_expire_at_the_python_cache_deadline(
    #[case] expiry: Option<u64>,
    #[case] ttl: u64,
) {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use std::time::{Duration, UNIX_EPOCH};
    let server = MockServer::start().await;
    let token = expiry.map_or_else(
        || "opaque-token".to_owned(),
        |expiry| {
            format!(
                "{}.{}.signature",
                URL_SAFE_NO_PAD.encode(r#"{"alg":"RS256"}"#),
                URL_SAFE_NO_PAD.encode(serde_json::json!({"exp":expiry}).to_string())
            )
        },
    );
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_string(&token))
        .expect(2)
        .mount(&server)
        .await;
    let resolver = OidcResolver::new(litellm_http::Client::for_test())
        .with_google_identity_endpoint(server.uri().parse().unwrap())
        .with_clock(|| UNIX_EPOCH + Duration::from_secs(1000));
    assert_eq!(
        resolver
            .resolve("oidc/google/audience", environment(&[]).as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        token
    );
    let before_deadline = match ttl {
        120 => resolver.with_clock(|| UNIX_EPOCH + Duration::from_secs(1119)),
        3540 => resolver.with_clock(|| UNIX_EPOCH + Duration::from_secs(4539)),
        _ => unreachable!(),
    };
    assert_eq!(
        before_deadline
            .resolve("oidc/google/audience", environment(&[]).as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        token
    );
    let at_deadline = match ttl {
        120 => before_deadline.with_clock(|| UNIX_EPOCH + Duration::from_secs(1120)),
        3540 => before_deadline.with_clock(|| UNIX_EPOCH + Duration::from_secs(4540)),
        _ => unreachable!(),
    };
    assert_eq!(
        at_deadline
            .resolve("oidc/google/audience", environment(&[]).as_ref())
            .await
            .unwrap()
            .unwrap()
            .expose(),
        token
    );
}

#[cfg(feature = "google")]
#[tokio::test]
async fn google_cache_uses_payload_expiry_without_requiring_a_jwt_header() {
    use std::time::{Duration, UNIX_EPOCH};
    let server = MockServer::start().await;
    let token = "ignored.eyJleHAiOjF9.ignored";
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_string(token))
        .expect(2)
        .mount(&server)
        .await;
    let resolver = OidcResolver::new(litellm_http::Client::for_test())
        .with_google_identity_endpoint(server.uri().parse().unwrap())
        .with_clock(|| UNIX_EPOCH + Duration::from_secs(1000));
    for _ in 0..2 {
        assert_eq!(
            resolver
                .resolve("oidc/google/audience", environment(&[]).as_ref())
                .await
                .unwrap()
                .unwrap()
                .expose(),
            token
        );
    }
}

#[cfg(feature = "google")]
mod google_conformance {
    use std::{
        sync::{Arc, OnceLock},
        time::UNIX_EPOCH,
    };

    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use litellm_credential_refresh::{Clock, Policy};
    use litellm_credential_refresh_testing::{Case, Refused, Reply, Script, Subject, check};
    use litellm_secrets::OidcResolver;
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

    use super::environment;

    struct Identity(OidcResolver);

    impl Subject for Identity {
        async fn get(&self) -> Result<u32, Refused> {
            let token = self
                .0
                .resolve("oidc/google/audience", environment(&[]).as_ref())
                .await
                .map_err(|_| Refused::Source)?
                .unwrap();
            let payload = token.expose().split('.').nth(1).unwrap();
            let claims: serde_json::Value =
                serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).unwrap()).unwrap();
            Ok(claims["serial"].as_u64().unwrap().try_into().unwrap())
        }
    }

    fn identity_answer(script: &Script) -> ResponseTemplate {
        let Reply::Granted { serial, expires_at } = script.pop() else {
            return ResponseTemplate::new(503);
        };
        let exp = expires_at.map(|at| at.duration_since(UNIX_EPOCH).unwrap().as_secs());
        let claims = match exp {
            Some(exp) => serde_json::json!({"serial": serial, "exp": exp}),
            None => serde_json::json!({"serial": serial}),
        };
        ResponseTemplate::new(200).set_body_string(format!(
            "header.{}.signature",
            URL_SAFE_NO_PAD.encode(claims.to_string())
        ))
    }

    /// The policy `OidcResolver` declares for Google identity tokens, which the crate keeps
    /// private. `google_tokens_expire_at_the_python_cache_deadline` pins both numbers.
    const GOOGLE: Policy = Policy::before_expiry(std::time::Duration::from_secs(60))
        .refresh_undated_after(std::time::Duration::from_secs(3540));

    /// Every case but `ExpiredExpiredFetch`: Python hands on the token the metadata server
    /// answered whatever its `exp` says, which `google_tokens_are_held_until_their_expiry_and_keep_their_audience`
    /// pins, so an expired answer is passed on and not refused.
    #[rstest::rstest]
    #[tokio::test]
    async fn a_google_identity_token_keeps_the_shared_refresh_rules(
        #[values(
            Case::Fresh,
            Case::StaleFresherFetch,
            Case::StaleSameFetch,
            Case::StaleFailedFetch,
            Case::StaleExpiredFetch,
            Case::StaleBurst,
            Case::ExpiredFreshFetch,
            Case::ExpiredFailedFetch,
            Case::Undated,
            Case::ConcurrentCold
        )]
        case: Case,
    ) {
        let server = MockServer::start().await;
        let scripted = Arc::new(OnceLock::<Script>::new());
        let answering = scripted.clone();
        Mock::given(method("GET"))
            .respond_with(move |_: &wiremock::Request| identity_answer(answering.get().unwrap()))
            .mount(&server)
            .await;

        check(case, GOOGLE, |script, clock: Clock| {
            scripted.set(script).ok();
            Identity(
                OidcResolver::new(litellm_http::Client::for_test())
                    .with_google_identity_endpoint(server.uri().parse().unwrap())
                    .with_clock(move || clock()),
            )
        })
        .await;
    }
}
