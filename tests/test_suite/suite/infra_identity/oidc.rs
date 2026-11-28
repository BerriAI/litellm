//! The OpenID Connect client against a scripted local provider (plan Task 20, design §8.21.4):
//! the authorization request, the code exchange, id-token verification and the limits on
//! everything fetched. Every malicious variant is minted by the provider with a valid transport
//! and a failing token, so each case isolates one check.

use std::time::Duration;

use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{
    ClaimMap, EmailTrust, OidcConfig, OidcTemplate, ProviderKind,
};
use litellm_domain::ids::OrgId;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::{OidcSettings, OpenIdClient};
use litellm_ports::identity::{IdpError, OidcClient, OidcExchange, ProviderRow};
use litellm_util::secret::SecretValue;
use serde_json::json;
use ulid::Ulid;
use url::Url;

use super::webhook::{loopback_policy, provider_row};
use crate::support::bounded;
use crate::support::fake_idp::{
    FakeClient, FakeIdp, FakeUser, Fault, KeyChoice, Mint, SignAlg, now_s,
};

const CLIENT_ID: &str = "gateway";
const CLIENT_SECRET: &str = "client-secret-for-tests";

fn redirect() -> Url {
    Url::parse("https://gw.example.test/auth/v1/oidc/callback").unwrap()
}

fn rejected(check: &str) -> IdpError {
    IdpError::IdTokenRejected(check.to_owned())
}

struct Env {
    idp: FakeIdp,
    client: OpenIdClient,
    row: ProviderRow,
    cfg: OidcConfig,
    secret: Option<SecretValue>,
}

fn config(issuer: Url, template: OidcTemplate, trust: EmailTrust) -> OidcConfig {
    OidcConfig {
        template,
        issuer,
        client_id: CLIENT_ID.to_owned(),
        scopes: vec!["openid".to_owned(), "email".to_owned()],
        email_trust: trust,
        claim_map: ClaimMap {
            groups: Some("groups".to_owned()),
            ..ClaimMap::default()
        },
        allowed_email_domains: Vec::new(),
        required_groups: Vec::new(),
        end_session_endpoint: None,
    }
}

fn settings(idp: &FakeIdp) -> OidcSettings {
    let (graph_login_base, graph_base) = idp.graph_bases();
    OidcSettings {
        platform_policy: loopback_policy(),
        request_timeout: Duration::from_secs(5),
        jwks_refresh_cooldown: Duration::ZERO,
        graph_login_base,
        graph_base,
        ..OidcSettings::default()
    }
}

impl Env {
    async fn new() -> Env {
        Env::with(false, |_| {}).await
    }

    async fn with(confidential: bool, tweak: impl FnOnce(&mut OidcSettings)) -> Env {
        Env::build(confidential, OidcTemplate::Generic, tweak).await
    }

    async fn build(
        confidential: bool,
        template: OidcTemplate,
        tweak: impl FnOnce(&mut OidcSettings),
    ) -> Env {
        let idp = FakeIdp::start(FakeClient {
            client_id: CLIENT_ID.to_owned(),
            secret: confidential.then(|| CLIENT_SECRET.to_owned()),
            redirect_uri: redirect(),
            require_pkce: true,
        })
        .await
        .unwrap();
        let mut s = settings(&idp);
        tweak(&mut s);
        let trust = match template {
            OidcTemplate::Generic => EmailTrust::VerifiedClaim,
            _ => EmailTrust::TenantPinned,
        };
        let cfg = config(idp.issuer(), template, trust);
        let client =
            OpenIdClient::with_settings(HttpClients::new(HttpConfig::default()).unwrap(), s);
        Env {
            idp,
            client,
            row: provider_row(ProviderKind::Oidc),
            cfg,
            secret: confidential.then(|| SecretValue::new(CLIENT_SECRET)),
        }
    }

    async fn trip(&self, user: &FakeUser) -> Result<VerifiedAssertion, IdpError> {
        let begun = self.client.begin(&self.row, &self.cfg, &redirect()).await?;
        let callback = self.idp.authorize(&begun.authorize_url, user).unwrap();
        let code = FakeIdp::code_of(&callback).unwrap();
        self.client
            .complete(
                &self.row,
                &self.cfg,
                self.secret.as_ref(),
                OidcExchange {
                    code: SecretValue::new(code),
                    pkce_verifier: begun.pkce_verifier,
                    nonce: &begun.nonce,
                    redirect_uri: &redirect(),
                },
            )
            .await
            .map(|completed| completed.assertion)
    }

    async fn minted(&self, mint: Mint) -> Result<VerifiedAssertion, IdpError> {
        self.idp.set_mint(mint);
        self.trip(&alice()).await
    }
}

fn alice() -> FakeUser {
    FakeUser::new("sub-alice", "alice@example.test")
}

#[tokio::test]
async fn pkce_s256_is_always_sent() {
    bounded(async {
        let env = Env::new().await;
        let begun = env
            .client
            .begin(&env.row, &env.cfg, &redirect())
            .await
            .unwrap();
        let query: std::collections::BTreeMap<String, String> =
            begun.authorize_url.query_pairs().into_owned().collect();
        assert_eq!(query["code_challenge_method"], "S256");
        assert_eq!(query["response_type"], "code");
        assert_eq!(query["client_id"], CLIENT_ID);
        assert_eq!(query["redirect_uri"], redirect().as_str());
        assert_eq!(query["scope"], "openid email");
        assert_eq!(query["state"], begun.state);
        assert_eq!(query["nonce"], begun.nonce.expose());
        assert_ne!(query["code_challenge"], begun.pkce_verifier.expose());
        assert!(begun.state.len() >= 43 && begun.nonce.expose().len() >= 43);

        let a = env.trip(&alice()).await.unwrap();
        assert_eq!(a.subject, "sub-alice");
        let call = env.idp.token_calls().pop().unwrap();
        assert!(
            call.form.contains_key("code_verifier"),
            "the verifier is sent"
        );
        assert_eq!(call.form["redirect_uri"], redirect().as_str());
        let again = env
            .client
            .begin(&env.row, &env.cfg, &redirect())
            .await
            .unwrap();
        assert_ne!(again.state, begun.state, "state is fresh per login");
        assert_ne!(again.nonce, begun.nonce);
        assert_ne!(again.pkce_verifier, begun.pkce_verifier);
    })
    .await;
}

#[tokio::test]
async fn a_provider_without_s256_is_refused() {
    bounded(async {
        let env = Env::new().await;
        env.idp.advertise_pkce(Some(&["plain"]));
        let refused = env.client.begin(&env.row, &env.cfg, &redirect()).await;
        assert_eq!(refused.unwrap_err(), IdpError::Discovery);

        let silent = Env::new().await;
        silent.idp.advertise_pkce(None);
        assert!(
            silent.trip(&alice()).await.is_ok(),
            "providers that do not advertise PKCE still enforce what we send"
        );
    })
    .await;
}

#[tokio::test]
async fn confidential_clients_authenticate_with_basic_unless_post_is_the_only_method() {
    bounded(async {
        let basic = Env::with(true, |_| {}).await;
        basic.trip(&alice()).await.unwrap();
        let call = basic.idp.token_calls().pop().unwrap();
        assert!(call.basic_auth);
        assert!(
            !call.form.contains_key("client_secret"),
            "the secret is not in the body"
        );

        let post = Env::with(true, |_| {}).await;
        post.idp.advertise_token_auth(Some(&["client_secret_post"]));
        post.trip(&alice()).await.unwrap();
        let call = post.idp.token_calls().pop().unwrap();
        assert!(!call.basic_auth);
        assert_eq!(call.form["client_secret"], CLIENT_SECRET);

        let wrong = Env::with(true, |_| {}).await;
        let wrong = Env {
            secret: Some(SecretValue::new("not-the-secret")),
            ..wrong
        };
        assert_eq!(wrong.trip(&alice()).await.unwrap_err(), IdpError::Token);
    })
    .await;
}

#[tokio::test]
async fn an_authorization_code_works_once_and_only_with_its_verifier_and_redirect() {
    bounded(async {
        let env = Env::new().await;
        let begun = env
            .client
            .begin(&env.row, &env.cfg, &redirect())
            .await
            .unwrap();
        let code = || {
            let callback = env.idp.authorize(&begun.authorize_url, &alice()).unwrap();
            FakeIdp::code_of(&callback).unwrap()
        };
        let other = Url::parse("https://evil.example.test/cb").unwrap();
        let verifier = |v: &str| SecretValue::new(v);
        let attempt = |code: String, pkce: SecretValue, uri: Url| {
            let client = env.client.clone();
            let (row, cfg, nonce) = (env.row.clone(), env.cfg.clone(), begun.nonce.clone());
            async move {
                client
                    .complete(
                        &row,
                        &cfg,
                        None,
                        OidcExchange {
                            code: SecretValue::new(code),
                            pkce_verifier: pkce,
                            nonce: &nonce,
                            redirect_uri: &uri,
                        },
                    )
                    .await
            }
        };
        let wrong_verifier = attempt(code(), verifier(&"x".repeat(43)), redirect()).await;
        assert_eq!(wrong_verifier.unwrap_err(), IdpError::Token);
        let wrong_redirect = attempt(code(), begun.pkce_verifier.clone(), other).await;
        assert_eq!(wrong_redirect.unwrap_err(), IdpError::Token);
        let used = code();
        attempt(used.clone(), begun.pkce_verifier.clone(), redirect())
            .await
            .unwrap();
        let replay = attempt(used, begun.pkce_verifier.clone(), redirect()).await;
        assert_eq!(replay.unwrap_err(), IdpError::Token, "a code is single-use");
    })
    .await;
}

#[tokio::test]
async fn the_authorization_request_is_refused_by_a_provider_that_checks_the_redirect_uri() {
    bounded(async {
        let env = Env::new().await;
        let other = Url::parse("https://evil.example.test/cb").unwrap();
        let begun = env.client.begin(&env.row, &env.cfg, &other).await.unwrap();
        assert!(
            env.idp.authorize(&begun.authorize_url, &alice()).is_err(),
            "the redirect_uri sent is exactly the one given to begin"
        );
    })
    .await;
}

#[tokio::test]
async fn id_token_checks_name_the_check_that_failed() {
    bounded(async {
        let env = Env::new().await;
        let now = now_s();
        let cases: Vec<(&str, Mint, &str)> = vec![
            (
                "nonce differs",
                Mint::default().claim("nonce", json!("attacker")),
                "nonce",
            ),
            ("nonce missing", Mint::default().without("nonce"), "nonce"),
            (
                "audience differs",
                Mint::default().claim("aud", json!("other-client")),
                "aud",
            ),
            (
                "audience list without client",
                Mint::default().claim("aud", json!(["a", "b"])),
                "aud",
            ),
            (
                "several audiences without azp",
                Mint::default().claim("aud", json!([CLIENT_ID, "other"])),
                "azp",
            ),
            (
                "several audiences with foreign azp",
                Mint::default()
                    .claim("aud", json!([CLIENT_ID, "other"]))
                    .claim("azp", json!("other")),
                "azp",
            ),
            (
                "foreign azp",
                Mint::default().claim("azp", json!("other")),
                "azp",
            ),
            (
                "issuer differs",
                Mint::default().claim("iss", json!("http://evil.example")),
                "iss",
            ),
            (
                "issuer with a trailing slash",
                Mint::default().claim("iss", json!(format!("{}/", env.idp.issuer()))),
                "iss",
            ),
            ("issuer missing", Mint::default().without("iss"), "iss"),
            (
                "expired",
                Mint::default().claim("exp", json!(now - 3600)),
                "exp",
            ),
            ("expiry missing", Mint::default().without("exp"), "exp"),
            (
                "expiry not a number",
                Mint::default().claim("exp", json!("tomorrow")),
                "exp",
            ),
            (
                "not yet valid",
                Mint::default().claim("nbf", json!(now + 3600)),
                "nbf",
            ),
            (
                "nbf not a number",
                Mint::default().claim("nbf", json!("soon")),
                "nbf",
            ),
            (
                "issued in the future",
                Mint::default().claim("iat", json!(now + 3600)),
                "iat",
            ),
            (
                "issued long ago",
                Mint::default().claim("iat", json!(now - 7200)),
                "iat",
            ),
            ("issue time missing", Mint::default().without("iat"), "iat"),
            ("subject missing", Mint::default().without("sub"), "sub"),
            (
                "subject empty",
                Mint::default().claim("sub", json!("")),
                "sub",
            ),
            (
                "subject too long",
                Mint::default().claim("sub", json!("s".repeat(300))),
                "sub",
            ),
        ];
        let mut wrong = Vec::new();
        for (name, mint, check) in cases {
            let got = env.minted(mint).await;
            if got != Err(rejected(check)) {
                wrong.push(format!("{name}: {got:?}, expected rejection by {check}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    })
    .await;
}

#[tokio::test]
async fn forged_and_confused_tokens_are_refused() {
    bounded(async {
        let env = Env::new().await;
        let key = |key| Mint {
            key,
            ..Mint::default()
        };
        let kid = |kid: Option<&str>, key| Mint {
            kid: Some(kid.map(str::to_owned)),
            key,
            ..Mint::default()
        };
        let cases = [
            (
                "tampered signature",
                Mint {
                    tamper_signature: true,
                    ..Mint::default()
                },
                "signature",
            ),
            (
                "alg none",
                Mint {
                    alg: SignAlg::None,
                    ..Mint::default()
                },
                "alg",
            ),
            (
                "hmac keyed with the public key",
                Mint {
                    alg: SignAlg::Hs256WithPublicKey,
                    ..Mint::default()
                },
                "alg",
            ),
            (
                "forger's key under a published kid",
                key(KeyChoice::Rogue),
                "signature",
            ),
            (
                "forger's key without kid",
                kid(None, KeyChoice::Rogue),
                "signature",
            ),
            ("unknown kid", kid(Some("nobody"), KeyChoice::Rsa1), "kid"),
            ("key that is not published", key(KeyChoice::Rsa2), "kid"),
            (
                "kid of a key of another type",
                kid(Some("ec1"), KeyChoice::Rsa1),
                "kid",
            ),
        ];
        let mut wrong = Vec::new();
        for (name, mint, check) in cases {
            let got = env.minted(mint).await;
            if got != Err(rejected(check)) {
                wrong.push(format!("{name}: {got:?}, expected rejection by {check}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        env.idp.publish(&[KeyChoice::Rsa1, KeyChoice::Rsa2]);
        let pinned = Mint {
            alg: SignAlg::Rs384,
            key: KeyChoice::Rsa2,
            ..Mint::default()
        };
        assert_eq!(
            env.minted(pinned).await,
            Err(rejected("kid")),
            "a key that names RS256 does not verify RS384"
        );
        assert!(env.minted(key(KeyChoice::Rsa2)).await.is_ok());
    })
    .await;
}

#[tokio::test]
async fn every_allowed_algorithm_verifies_and_clock_skew_is_tolerated() {
    bounded(async {
        let env = Env::new().await;
        let now = now_s();
        for (name, alg, key) in [
            ("RS256", SignAlg::Rs256, KeyChoice::Rsa1),
            ("RS384", SignAlg::Rs384, KeyChoice::Rsa1),
            ("RS512", SignAlg::Rs512, KeyChoice::Rsa1),
            ("PS256", SignAlg::Ps256, KeyChoice::Rsa1),
            ("ES256", SignAlg::Es256, KeyChoice::Ec),
            ("EdDSA", SignAlg::EdDsa, KeyChoice::Ed),
        ] {
            let mint = Mint {
                alg,
                key,
                ..Mint::default()
            };
            let a = env
                .minted(mint)
                .await
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a.subject, "sub-alice", "{name}");
        }
        let without_kid = Mint {
            kid: Some(None),
            ..Mint::default()
        };
        assert!(
            env.minted(without_kid).await.is_ok(),
            "one RSA key can verify without a kid"
        );
        for (name, mint) in [
            (
                "expired inside the skew",
                Mint::default().claim("exp", json!(now - 30)),
            ),
            (
                "not valid yet inside the skew",
                Mint::default().claim("nbf", json!(now + 30)),
            ),
            (
                "issued inside the skew",
                Mint::default().claim("iat", json!(now + 30)),
            ),
        ] {
            assert!(env.minted(mint).await.is_ok(), "{name}");
        }
    })
    .await;
}

#[tokio::test]
async fn claims_become_the_assertion() {
    bounded(async {
        let env = Env::new().await;
        let mut user = FakeUser::new("sub-bob", "Bob@Example.test");
        user.groups = vec!["eng".to_owned(), "ops".to_owned()];
        user.extra
            .insert("department".to_owned(), json!(["platform", "sre"]));
        user.extra.insert("level".to_owned(), json!(7));
        env.idp.set_mint(Mint::default());
        let a = env.trip(&user).await.unwrap();
        assert_eq!(a.provider, env.row.id);
        assert_eq!(a.subject, "sub-bob");
        assert_eq!(a.email.as_deref(), Some("Bob@Example.test"));
        assert_eq!(a.email_verified, Some(true));
        assert_eq!(a.display_name.as_deref(), Some("Test User"));
        assert_eq!(a.groups, vec!["eng", "ops"]);
        assert_eq!(a.tenant, None);
        assert_eq!(a.claims["department"], vec!["platform", "sre"]);
        assert_eq!(a.claims["level"], vec!["7"]);

        for (claim, expected) in [
            (json!("true"), Some(true)),
            (json!("false"), Some(false)),
            (json!(false), Some(false)),
            (json!("yes"), None),
            (json!(1), None),
        ] {
            let got = env
                .minted(Mint::default().claim("email_verified", claim.clone()))
                .await
                .unwrap();
            assert_eq!(got.email_verified, expected, "{claim}");
        }
        let absent = env
            .minted(Mint::default().without("email_verified"))
            .await
            .unwrap();
        assert_eq!(absent.email_verified, None);
        let mut bare = alice();
        bare.email_verified = None;
        bare.email = None;
        env.idp.set_mint(Mint::default());
        let got = env.trip(&bare).await.unwrap();
        assert_eq!((got.email, got.email_verified), (None, None));
    })
    .await;
}

#[tokio::test]
async fn tenant_pinning_checks_hd_and_tid() {
    bounded(async {
        let google = Env::build(
            false,
            OidcTemplate::Google {
                hd: Some("acme.example".to_owned()),
            },
            |_| {},
        )
        .await;
        let ok = google
            .minted(Mint::default().claim("hd", json!("ACME.example")))
            .await
            .unwrap();
        assert_eq!(ok.tenant.as_deref(), Some("ACME.example"));
        for (name, mint) in [
            (
                "other hd",
                Mint::default().claim("hd", json!("other.example")),
            ),
            ("no hd", Mint::default()),
        ] {
            assert_eq!(google.minted(mint).await, Err(rejected("hd")), "{name}");
        }

        let microsoft = Env::build(
            false,
            OidcTemplate::Microsoft {
                tenant_id: "6f1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d".to_owned(),
                graph_groups: false,
            },
            |_| {},
        )
        .await;
        let ok = microsoft
            .minted(Mint::default().claim("tid", json!("6F1B2C3D-4E5F-4A6B-8C7D-9E0F1A2B3C4D")))
            .await
            .unwrap();
        assert!(ok.tenant.is_some());
        for (name, mint) in [
            (
                "other tid",
                Mint::default().claim("tid", json!("0a0b0c0d-1e1f-4a4b-8c8d-9e9f0a1b2c3d")),
            ),
            ("no tid", Mint::default()),
        ] {
            assert_eq!(microsoft.minted(mint).await, Err(rejected("tid")), "{name}");
        }
    })
    .await;
}

#[tokio::test]
async fn discovery_is_cached_validated_and_bound_to_the_configured_issuer() {
    bounded(async {
        let env = Env::new().await;
        env.trip(&alice()).await.unwrap();
        env.trip(&alice()).await.unwrap();
        assert_eq!(
            env.idp.discovery_hits(),
            1,
            "discovery is read once per provider"
        );
        assert_eq!(env.idp.jwks_hits(), 1, "the key set is cached");

        let liar = Env::new().await;
        liar.idp
            .set_discovery_issuer("https://login.evil.example/realms/test");
        assert_eq!(
            liar.client
                .begin(&liar.row, &liar.cfg, &redirect())
                .await
                .unwrap_err(),
            IdpError::Discovery
        );
        let placeholder = Env::new().await;
        placeholder
            .idp
            .set_discovery_issuer("https://login.example/{tenantid}/v2.0");
        assert_eq!(
            placeholder
                .client
                .begin(&placeholder.row, &placeholder.cfg, &redirect())
                .await
                .unwrap_err(),
            IdpError::Discovery
        );
        let expiring = Env::with(false, |s| s.discovery_ttl = Duration::from_millis(50)).await;
        expiring.trip(&alice()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        expiring.trip(&alice()).await.unwrap();
        assert_eq!(
            expiring.idp.discovery_hits(),
            2,
            "a stale document is fetched again"
        );
    })
    .await;
}

#[tokio::test]
async fn jwks_rotation_follows_the_provider_but_cannot_be_forced() {
    bounded(async {
        let env = Env::new().await;
        env.trip(&alice()).await.unwrap();
        assert_eq!(env.idp.jwks_hits(), 1);
        env.idp.publish(&[KeyChoice::Rsa2]);
        let rotated = Mint {
            key: KeyChoice::Rsa2,
            ..Mint::default()
        };
        assert!(
            env.minted(rotated).await.is_ok(),
            "a new key id triggers one refresh"
        );
        assert_eq!(env.idp.jwks_hits(), 2);
        assert_eq!(
            env.minted(Mint::default()).await,
            Err(rejected("kid")),
            "a token under the retired key is refused after the refresh"
        );

        let guarded = Env::with(false, |s| {
            s.jwks_refresh_cooldown = Duration::from_secs(3600)
        })
        .await;
        guarded.trip(&alice()).await.unwrap();
        guarded.idp.publish(&[KeyChoice::Rsa2]);
        let rotated = Mint {
            key: KeyChoice::Rsa2,
            ..Mint::default()
        };
        assert_eq!(guarded.minted(rotated.clone()).await, Err(rejected("kid")));
        for _ in 0..5 {
            let unknown = Mint {
                kid: Some(Some("made-up".to_owned())),
                ..Mint::default()
            };
            assert_eq!(guarded.minted(unknown).await, Err(rejected("kid")));
        }
        assert_eq!(
            guarded.idp.jwks_hits(),
            1,
            "unknown key ids cannot make us refetch inside the cooldown"
        );

        let expiring = Env::with(false, |s| s.jwks_ttl = Duration::from_millis(50)).await;
        expiring.trip(&alice()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        expiring.trip(&alice()).await.unwrap();
        assert_eq!(expiring.idp.jwks_hits(), 2);
    })
    .await;
}

#[tokio::test]
async fn replies_are_bounded_and_redirects_are_not_followed() {
    bounded(async {
        let env = Env::with(false, |s| s.request_timeout = Duration::from_millis(400)).await;
        for (name, fault) in [
            ("oversize", Fault::Oversize),
            ("garbage", Fault::Garbage),
            ("server error", Fault::Status(500)),
            (
                "redirect",
                Fault::Redirect("http://127.0.0.1:9/elsewhere".to_owned()),
            ),
            ("slow", Fault::Slow(Duration::from_secs(3))),
        ] {
            let fresh = Env::with(false, |s| s.request_timeout = Duration::from_millis(400)).await;
            fresh.idp.set_discovery_fault(Some(fault.clone()));
            assert_eq!(
                fresh
                    .client
                    .begin(&fresh.row, &fresh.cfg, &redirect())
                    .await
                    .unwrap_err(),
                IdpError::Discovery,
                "discovery {name}"
            );

            let jwks = Env::with(false, |s| s.request_timeout = Duration::from_millis(400)).await;
            jwks.idp.set_jwks_fault(Some(fault.clone()));
            assert_eq!(
                jwks.trip(&alice()).await.unwrap_err(),
                IdpError::Jwks,
                "jwks {name}"
            );

            let token = Env::with(false, |s| s.request_timeout = Duration::from_millis(400)).await;
            token.idp.set_token_fault(Some(fault));
            assert_eq!(
                token.trip(&alice()).await.unwrap_err(),
                IdpError::Token,
                "token {name}"
            );
        }
        assert!(
            env.trip(&alice()).await.is_ok(),
            "the healthy provider is unaffected"
        );
    })
    .await;
}

#[tokio::test]
async fn an_organization_provider_cannot_reach_internal_addresses() {
    bounded(async {
        let env = Env::new().await;
        let org_row = ProviderRow {
            owner_org: Some(OrgId::new(Ulid::new())),
            ..env.row.clone()
        };
        let refused = env.client.begin(&org_row, &env.cfg, &redirect()).await;
        assert_eq!(refused.unwrap_err(), IdpError::PolicyViolation);
        assert_eq!(env.idp.discovery_hits(), 0, "nothing was sent");

        let public_only = Env::with(false, |s| s.platform_policy = UrlPolicy::public_only()).await;
        let refused = public_only
            .client
            .begin(&public_only.row, &public_only.cfg, &redirect())
            .await;
        assert_eq!(refused.unwrap_err(), IdpError::PolicyViolation);
        assert_eq!(public_only.idp.discovery_hits(), 0);
    })
    .await;
}

fn graph_claims(mint: Mint) -> Mint {
    mint.claim("tid", json!("t-1"))
        .claim("oid", json!("0a0b0c0d-1e1f-4a4b-8c8d-9e9f0a1b2c3d"))
        .claim("_claim_names", json!({"groups": "src1"}))
}

async fn graph_env(graph_groups: bool) -> Env {
    Env::build(
        true,
        OidcTemplate::Microsoft {
            tenant_id: "t-1".to_owned(),
            graph_groups,
        },
        |_| {},
    )
    .await
}

#[tokio::test]
async fn group_overage_is_read_from_graph_with_the_applications_credentials() {
    bounded(async {
        let env = graph_env(true).await;
        let groups: Vec<String> = (0..5).map(|n| format!("group-{n}")).collect();
        env.idp.set_graph_groups(groups.clone(), 2);
        let a = env.minted(graph_claims(Mint::default())).await.unwrap();
        assert_eq!(a.groups, groups, "every page is read");
        assert_eq!(env.idp.graph_hits(), (1, 3));

        let inline = graph_env(true).await;
        let mut user = alice();
        user.groups = vec!["inline".to_owned()];
        inline.idp.set_mint(
            Mint::default()
                .claim("tid", json!("t-1"))
                .claim("oid", json!("0a0b0c0d-1e1f-4a4b-8c8d-9e9f0a1b2c3d")),
        );
        let a = inline.trip(&user).await.unwrap();
        assert_eq!(a.groups, vec!["inline"]);
        assert_eq!(
            inline.idp.graph_hits(),
            (0, 0),
            "no overage marker, no Graph call"
        );

        let off = graph_env(false).await;
        off.idp.set_graph_groups(vec!["g".to_owned()], 5);
        off.minted(graph_claims(Mint::default())).await.unwrap();
        assert_eq!(off.idp.graph_hits(), (0, 0), "graph_groups switched off");
    })
    .await;
}

#[tokio::test]
async fn graph_paging_is_bounded_and_stays_on_graph() {
    bounded(async {
        let endless = graph_env(true).await;
        endless.idp.set_graph_endless();
        let outcome = endless.minted(graph_claims(Mint::default())).await;
        assert_eq!(outcome, Err(IdpError::Unavailable));
        assert_eq!(endless.idp.graph_hits().1, 50, "at most 50 pages");

        let foreign = graph_env(true).await;
        foreign
            .idp
            .set_graph_groups(vec!["a".to_owned(), "b".to_owned()], 1);
        foreign.idp.set_graph_link_origin("http://127.0.0.1:9");
        let outcome = foreign.minted(graph_claims(Mint::default())).await;
        assert_eq!(
            outcome,
            Err(IdpError::PolicyViolation),
            "a paging link never moves the bearer token"
        );
        assert_eq!(foreign.idp.graph_hits().1, 1);

        let bad_oid = graph_env(true).await;
        let outcome = bad_oid
            .minted(graph_claims(Mint::default()).claim("oid", json!("../../x")))
            .await;
        assert_eq!(outcome, Err(rejected("oid")));
        assert_eq!(bad_oid.idp.graph_hits(), (0, 0));

        let public = Env::build(
            false,
            OidcTemplate::Microsoft {
                tenant_id: "t-1".to_owned(),
                graph_groups: true,
            },
            |_| {},
        )
        .await;
        let outcome = public.minted(graph_claims(Mint::default())).await;
        assert_eq!(
            outcome,
            Err(IdpError::Unavailable),
            "Graph needs a client secret"
        );
    })
    .await;
}

#[tokio::test]
async fn a_token_is_never_echoed_in_errors() {
    bounded(async {
        let env = Env::new().await;
        let marker = "needle-claim-value";
        let err = env
            .minted(Mint::default().claim("aud", json!(marker)))
            .await
            .unwrap_err();
        let text = format!("{err} {err:?}");
        assert!(!text.contains(marker), "{text}");
        let begun = env
            .client
            .begin(&env.row, &env.cfg, &redirect())
            .await
            .unwrap();
        let shown = format!("{begun:?}");
        assert!(!shown.contains(begun.pkce_verifier.expose()));
    })
    .await;
}

#[tokio::test]
async fn protected_header_tricks_do_not_help() {
    bounded(async {
        let env = Env::new().await;
        let rogue_jwk = crate::support::fake_idp::jwk(KeyChoice::Rogue);
        let rogue = |kid: Option<Option<String>>| Mint {
            key: KeyChoice::Rogue,
            kid,
            ..Mint::default()
        };
        let cases = [
            (
                "crit header",
                Mint::default().header("crit", json!(["exp"])),
                "alg",
            ),
            (
                "embedded jwk of the forger",
                rogue(None).header("jwk", rogue_jwk.clone()),
                "signature",
            ),
            (
                "embedded jwk of the forger without kid",
                rogue(Some(None)).header("jwk", rogue_jwk),
                "signature",
            ),
            (
                "jku pointing at a key set the forger controls",
                rogue(None).header("jku", json!(format!("{}/jwks", env.idp.issuer()))),
                "signature",
            ),
            (
                "ES256 signature in DER form",
                Mint {
                    alg: SignAlg::Es256Der,
                    key: KeyChoice::Ec,
                    ..Mint::default()
                },
                "signature",
            ),
            (
                "P-256 key presented as ES384",
                Mint {
                    alg: SignAlg::Es384WithP256Key,
                    key: KeyChoice::Ec,
                    ..Mint::default()
                },
                "kid",
            ),
        ];
        let mut wrong = Vec::new();
        for (name, mint, check) in cases {
            let got = env.minted(mint).await;
            if got != Err(rejected(check)) {
                wrong.push(format!("{name}: {got:?}, expected rejection by {check}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        let hits = env.idp.jwks_hits();
        let jku = Mint::default().header("jku", json!("http://127.0.0.1:9/never-fetched"));
        assert!(
            env.minted(jku).await.is_ok(),
            "jku is ignored, not followed"
        );
        assert_eq!(env.idp.jwks_hits(), hits);
    })
    .await;
}

#[tokio::test]
async fn a_token_without_kid_is_verified_only_against_keys_that_allow_its_algorithm() {
    bounded(async {
        let env = Env::new().await;
        env.idp.publish(&[KeyChoice::Rsa1, KeyChoice::Rsa2]);
        let no_kid = |alg, key| Mint {
            alg,
            key,
            kid: Some(None),
            ..Mint::default()
        };
        assert!(
            env.minted(no_kid(SignAlg::Rs256, KeyChoice::Rsa2))
                .await
                .is_ok(),
            "each allowed key is tried"
        );
        assert!(
            env.minted(no_kid(SignAlg::Rs256, KeyChoice::Rsa1))
                .await
                .is_ok()
        );
        assert!(
            env.minted(no_kid(SignAlg::Rs384, KeyChoice::Rsa1))
                .await
                .is_ok(),
            "the key that is pinned to RS256 is not a candidate for RS384"
        );
        assert_eq!(
            env.minted(no_kid(SignAlg::Rs384, KeyChoice::Rsa2)).await,
            Err(rejected("signature")),
            "the signer's own key is pinned to RS256, so it is not tried for RS384"
        );
        assert_eq!(
            env.minted(no_kid(SignAlg::Rs256, KeyChoice::Rogue)).await,
            Err(rejected("signature"))
        );
    })
    .await;
}
