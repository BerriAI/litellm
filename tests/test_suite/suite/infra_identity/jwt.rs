//! API JWT verification against a scripted local provider (plan Task 23, design §8.21.8, D16):
//! the header is judged before any key is fetched, the JWK Set cache fetches at most once per
//! minute and serves a stale copy for an hour, and every claim rule is isolated in its own case.
//! Tokens are minted by the provider with a valid transport and one failing check.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::provider::{JwtClaimMap, JwtConfig, Unregistered};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::{JwtSettings, JwtVerifier};
use litellm_ports::identity::{JwksSource, ProviderRow, VerifiedJwt};
use litellm_test_suite::spans::SpanCapture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::webhook::{loopback_policy, provider_row};
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, Fault, KeyChoice, Mint, SignAlg, now_s};

const AUDIENCE: &str = "gateway-api";

fn at(offset_s: i64) -> Timestamp {
    Timestamp::from_second(now_s() + offset_s).unwrap()
}

struct Env {
    idp: FakeIdp,
    verifier: JwtVerifier,
    row: ProviderRow,
    cfg: JwtConfig,
}

fn config(idp: &FakeIdp) -> JwtConfig {
    JwtConfig {
        issuer: idp.issuer().to_string(),
        audience: AUDIENCE.to_owned(),
        jwks_uri: Url::parse(&format!("{}/jwks", idp.issuer())).unwrap(),
        tenant_claim: None,
        claim_map: JwtClaimMap::default(),
        max_token_lifetime_s: 86_400,
        unregistered_behavior: Unregistered::Reject,
        user_id_upsert: false,
        allow_admin_scopes: false,
        userinfo: None,
    }
}

impl Env {
    async fn new() -> Env {
        Env::with(|_| {}, |_| {}).await
    }

    async fn with(
        settings: impl FnOnce(&mut JwtSettings),
        tweak: impl FnOnce(&mut JwtConfig),
    ) -> Env {
        let idp = FakeIdp::start(FakeClient {
            client_id: "unused".to_owned(),
            secret: None,
            redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
            require_pkce: false,
        })
        .await
        .unwrap();
        let mut s = JwtSettings {
            platform_policy: loopback_policy(),
            request_timeout: Duration::from_secs(5),
            ..JwtSettings::default()
        };
        settings(&mut s);
        let mut cfg = config(&idp);
        tweak(&mut cfg);
        Env {
            verifier: JwtVerifier::with_settings(
                HttpClients::new(HttpConfig::default()).unwrap(),
                s,
            ),
            idp,
            row: provider_row(litellm_domain::identity::provider::ProviderKind::Jwt),
            cfg,
        }
    }

    fn claims(&self) -> Value {
        let now = now_s();
        json!({"iss": self.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "iat": now, "exp": now + 3600})
    }

    fn token(&self, claims: Value, mint: &Mint) -> SecretValue {
        SecretValue::new(self.idp.mint_jwt(claims, mint))
    }

    async fn verify(
        &self,
        token: &SecretValue,
        now: Timestamp,
    ) -> Result<VerifiedJwt, JwtRejection> {
        self.verifier
            .verify_jwt(&self.row, &self.cfg, token, now)
            .await
    }

    async fn verify_now(&self, claims: Value, mint: Mint) -> Result<VerifiedJwt, JwtRejection> {
        let token = self.token(claims, &mint);
        self.verify(&token, at(0)).await
    }
}

#[tokio::test]
async fn token_verifies_with_published_jwks() {
    bounded(async {
        let env = Env::new().await;
        let verified = env.verify_now(env.claims(), Mint::default()).await.unwrap();
        assert_eq!(verified.subject, "alice");
        assert_eq!(verified.provider, env.row.id);
        assert_eq!(verified.claims["aud"], json!(AUDIENCE));
        assert!(verified.expires_at.as_second() > now_s());
        for (alg, key) in [
            (SignAlg::Es256, KeyChoice::Ec),
            (SignAlg::EdDsa, KeyChoice::Ed),
            (SignAlg::Ps256, KeyChoice::Rsa1),
        ] {
            let mint = Mint {
                alg,
                key,
                ..Mint::default()
            };
            assert!(env.verify_now(env.claims(), mint).await.is_ok(), "{alg:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn keycloak_token_verifies_with_jwks() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "infra_identity::jwt::keycloak_token_verifies_with_jwks",
    )
    .unwrap() else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .oidc_client(litellm_test_suite::keycloak::OidcClientSpec {
            client_id: "svc".to_owned(),
            redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
            confidential: true,
            require_pkce: false,
        })
        .await
        .unwrap();
    let token = realm.service_account_token(&client).await.unwrap();
    let cfg = JwtConfig {
        issuer: realm.issuer.to_string(),
        audience: "account".to_owned(),
        jwks_uri: Url::parse(&format!("{}/protocol/openid-connect/certs", realm.issuer)).unwrap(),
        tenant_claim: None,
        claim_map: JwtClaimMap::default(),
        max_token_lifetime_s: 86_400,
        unregistered_behavior: Unregistered::Reject,
        user_id_upsert: false,
        allow_admin_scopes: false,
        userinfo: None,
    };
    let verifier = JwtVerifier::with_settings(
        HttpClients::new(HttpConfig::default()).unwrap(),
        JwtSettings {
            platform_policy: loopback_policy(),
            ..JwtSettings::default()
        },
    );
    let row = provider_row(litellm_domain::identity::provider::ProviderKind::Jwt);
    let verified = verifier
        .verify_jwt(&row, &cfg, &token, Timestamp::now())
        .await;
    realm.delete().await.unwrap();
    assert!(verified.is_ok(), "{verified:?}");
}

#[tokio::test]
async fn keycloak_stale_jwks_served_for_one_hour() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "infra_identity::jwt::keycloak_stale_jwks_served_for_one_hour",
    )
    .unwrap() else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    realm
        .set_access_token_lifespan(Duration::from_secs(2 * 3600))
        .await
        .unwrap();
    let client = realm
        .oidc_client(litellm_test_suite::keycloak::OidcClientSpec {
            client_id: "svc".to_owned(),
            redirect_uri: Url::parse("https://gw.example.test/cb").unwrap(),
            confidential: true,
            require_pkce: false,
        })
        .await
        .unwrap();
    let token = realm.service_account_token(&client).await.unwrap();
    let cfg = JwtConfig {
        issuer: realm.issuer.to_string(),
        audience: "account".to_owned(),
        jwks_uri: Url::parse(&format!("{}/protocol/openid-connect/certs", realm.issuer)).unwrap(),
        tenant_claim: None,
        claim_map: JwtClaimMap::default(),
        max_token_lifetime_s: 86_400,
        unregistered_behavior: Unregistered::Reject,
        user_id_upsert: false,
        allow_admin_scopes: false,
        userinfo: None,
    };
    let verifier = JwtVerifier::with_settings(
        HttpClients::new(HttpConfig::default()).unwrap(),
        JwtSettings {
            platform_policy: loopback_policy(),
            ..JwtSettings::default()
        },
    );
    let row = provider_row(litellm_domain::identity::provider::ProviderKind::Jwt);
    let start = Timestamp::now();
    let minutes = |m: i64| {
        start
            .checked_add(jiff::SignedDuration::from_mins(m))
            .unwrap()
    };
    let first = verifier.verify_jwt(&row, &cfg, &token, start).await;
    realm.delete().await.unwrap();
    let within = verifier.verify_jwt(&row, &cfg, &token, minutes(59)).await;
    let beyond = verifier.verify_jwt(&row, &cfg, &token, minutes(61)).await;
    assert!(first.is_ok(), "{first:?}");
    assert!(within.is_ok(), "{within:?}");
    assert_eq!(beyond, Err(JwtRejection::JwksUnavailable));
}

#[tokio::test]
async fn algorithm_confusion_rejected() {
    bounded(async {
        let env = Env::new().await;
        let confused = Mint {
            alg: SignAlg::Hs256WithPublicKey,
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), confused).await,
            Err(JwtRejection::AlgNotAllowed)
        );
        let none = Mint {
            alg: SignAlg::None,
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), none).await,
            Err(JwtRejection::AlgNotAllowed)
        );
        assert_eq!(
            env.idp.jwks_hits(),
            0,
            "the algorithm is refused before any key is fetched"
        );
    })
    .await;
}

#[tokio::test]
async fn header_without_kid_is_refused_before_any_fetch() {
    bounded(async {
        let env = Env::new().await;
        let mint = Mint {
            kid: Some(None),
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), mint).await,
            Err(JwtRejection::MissingKid)
        );
        let crit = Mint::default().header("crit", json!(["exp"]));
        assert_eq!(
            env.verify_now(env.claims(), crit).await,
            Err(JwtRejection::AlgNotAllowed)
        );
        assert_eq!(env.idp.jwks_hits(), 0);
    })
    .await;
}

#[tokio::test]
async fn signature_failures_are_bad_signature() {
    bounded(async {
        let env = Env::new().await;
        let tampered = Mint {
            tamper_signature: true,
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), tampered).await,
            Err(JwtRejection::BadSignature)
        );
        let forged = Mint {
            key: KeyChoice::Rogue,
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), forged).await,
            Err(JwtRejection::BadSignature),
            "a forger's key that claims the published kid"
        );
        let wrong_curve = Mint {
            alg: SignAlg::Es384WithP256Key,
            key: KeyChoice::Ec,
            ..Mint::default()
        };
        assert!(env.verify_now(env.claims(), wrong_curve).await.is_err());
        let der = Mint {
            alg: SignAlg::Es256Der,
            key: KeyChoice::Ec,
            ..Mint::default()
        };
        assert_eq!(
            env.verify_now(env.claims(), der).await,
            Err(JwtRejection::BadSignature)
        );
    })
    .await;
}

#[tokio::test]
async fn malformed_tokens_are_refused_without_a_fetch() {
    bounded(async {
        let env = Env::new().await;
        for text in ["", "a.b", "a.b.c.d", "not-a-token", "@@@.@@@.@@@"] {
            assert_eq!(
                env.verify(&SecretValue::new(text), at(0)).await,
                Err(JwtRejection::Malformed),
                "{text:?}"
            );
        }
        let huge = SecretValue::new("a".repeat(20 * 1024));
        assert_eq!(env.verify(&huge, at(0)).await, Err(JwtRejection::Malformed));
        assert_eq!(env.idp.jwks_hits(), 0);
    })
    .await;
}

#[tokio::test]
async fn peek_reads_only_issuer_and_audience() {
    bounded(async {
        let env = Env::new().await;
        let tampered = env.token(
            env.claims(),
            &Mint {
                tamper_signature: true,
                ..Mint::default()
            },
        );
        let peeked = env.verifier.peek(&tampered).unwrap();
        assert_eq!(peeked.issuer, env.cfg.issuer);
        assert_eq!(peeked.audiences, vec![AUDIENCE.to_owned()]);
        let many = env.token(json!({"iss": "i", "aud": ["a", "b"]}), &Mint::default());
        assert_eq!(
            env.verifier.peek(&many).unwrap().audiences,
            vec!["a".to_owned(), "b".to_owned()]
        );
        for text in ["", "a.b", "a.b.c.d", "x.e30.y", "x.bm90LWpzb24.y"] {
            assert_eq!(env.verifier.peek(&SecretValue::new(text)), None, "{text:?}");
        }
        let no_iss = env.token(json!({"aud": "a"}), &Mint::default());
        assert_eq!(env.verifier.peek(&no_iss), None);
        assert_eq!(env.idp.jwks_hits(), 0, "peeking never fetches");
    })
    .await;
}

#[tokio::test]
async fn unknown_kid_refreshes_at_most_once_per_minute() {
    bounded(async {
        let capture = SpanCapture::install();
        let env = Env::new().await;
        let ghost = |env: &Env| {
            env.token(
                env.claims(),
                &Mint {
                    kid: Some(Some("ghost".to_owned())),
                    ..Mint::default()
                },
            )
        };
        let fetches = || capture.closed("jwks.fetch").len();

        assert_eq!(
            env.verify(&ghost(&env), at(0)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert_eq!(fetches(), 1);
        assert_eq!(
            env.verify(&ghost(&env), at(10)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert_eq!(fetches(), 1, "ten seconds later no second fetch");
        let known = env.token(env.claims(), &Mint::default());
        assert!(env.verify(&known, at(20)).await.is_ok());
        assert_eq!(fetches(), 1, "a known kid is served from the copy");
        assert_eq!(
            env.verify(&ghost(&env), at(61)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert_eq!(fetches(), 2, "a minute later the provider is asked again");
    })
    .await;
}

#[tokio::test]
async fn a_rotated_in_key_is_found_after_the_cooldown() {
    bounded(async {
        let env = Env::new().await;
        let rsa2 = Mint {
            key: KeyChoice::Rsa2,
            ..Mint::default()
        };
        assert!(env.verify_now(env.claims(), Mint::default()).await.is_ok());
        env.idp.publish(&[KeyChoice::Rsa1, KeyChoice::Rsa2]);
        let token = env.token(env.claims(), &rsa2);
        assert_eq!(
            env.verify(&token, at(10)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert!(env.verify(&token, at(61)).await.is_ok());
    })
    .await;
}

#[tokio::test]
async fn jwks_copy_is_fresh_for_ten_minutes() {
    bounded(async {
        let capture = SpanCapture::install();
        let env = Env::new().await;
        let token = env.token(
            json!({"iss": env.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "iat": now_s(), "exp": now_s() + 7200}),
            &Mint::default(),
        );
        assert!(env.verify(&token, at(0)).await.is_ok());
        assert!(env.verify(&token, at(599)).await.is_ok());
        assert_eq!(capture.closed("jwks.fetch").len(), 1);
        assert!(env.verify(&token, at(601)).await.is_ok());
        assert_eq!(capture.closed("jwks.fetch").len(), 2, "past the ttl the set is fetched again");
    })
    .await;
}

#[tokio::test]
async fn stale_jwks_served_for_one_hour() {
    bounded(async {
        let env = Env::new().await;
        let long_lived = json!({"iss": env.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "iat": now_s(), "exp": now_s() + 7200});
        let token = env.token(long_lived, &Mint::default());
        assert!(env.verify(&token, at(0)).await.is_ok());

        env.idp.set_jwks_fault(Some(Fault::Status(404)));
        assert!(
            env.verify(&token, at(59 * 60)).await.is_ok(),
            "a copy younger than an hour serves while the provider is gone"
        );
        assert_eq!(
            env.verify(&token, at(61 * 60)).await,
            Err(JwtRejection::JwksUnavailable)
        );
    })
    .await;
}

#[tokio::test]
async fn failed_refresh_is_not_retried_within_the_cooldown() {
    bounded(async {
        let capture = SpanCapture::install();
        let env = Env::new().await;
        let long_lived = json!({"iss": env.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "iat": now_s(), "exp": now_s() + 7200});
        let token = env.token(long_lived, &Mint::default());
        assert!(env.verify(&token, at(0)).await.is_ok());
        env.idp.set_jwks_fault(Some(Fault::Status(500)));
        for offset in [700, 710, 720] {
            assert!(env.verify(&token, at(offset)).await.is_ok());
        }
        assert_eq!(
            capture.closed("jwks.fetch").len(),
            2,
            "one failed refresh, then the cooldown holds the provider back"
        );
    })
    .await;
}

#[tokio::test]
async fn no_copy_and_no_provider_is_unavailable() {
    bounded(async {
        let env = Env::new().await;
        env.idp.set_jwks_fault(Some(Fault::Status(503)));
        assert_eq!(
            env.verify_now(env.claims(), Mint::default()).await,
            Err(JwtRejection::JwksUnavailable)
        );
        let garbled = Env::new().await;
        garbled.idp.set_jwks_fault(Some(Fault::Garbage));
        assert_eq!(
            garbled.verify_now(garbled.claims(), Mint::default()).await,
            Err(JwtRejection::JwksUnavailable)
        );
    })
    .await;
}

#[tokio::test]
async fn oversized_jwks_rejected() {
    bounded(async {
        let at_limit = Env::new().await;
        at_limit.idp.set_jwks_extra(47);
        assert!(
            at_limit
                .verify_now(at_limit.claims(), Mint::default())
                .await
                .is_ok(),
            "fifty keys are accepted"
        );

        let env = Env::new().await;
        env.idp.set_jwks_extra(48);
        assert_eq!(
            env.verify_now(env.claims(), Mint::default()).await,
            Err(JwtRejection::JwksUnavailable),
            "fifty-one keys are refused"
        );
        let body_cap = Env::with(|s| s.max_body_bytes = 64, |_| {}).await;
        assert_eq!(
            body_cap
                .verify_now(body_cap.claims(), Mint::default())
                .await,
            Err(JwtRejection::JwksUnavailable),
            "a reply over the body limit is refused"
        );
        let endless = Env::new().await;
        endless.idp.set_jwks_fault(Some(Fault::Oversize));
        assert_eq!(
            endless.verify_now(endless.claims(), Mint::default()).await,
            Err(JwtRejection::JwksUnavailable)
        );
    })
    .await;
}

#[tokio::test]
async fn jwks_fetch_obeys_the_outbound_policy() {
    bounded(async {
        let public_only = Env::with(|s| s.platform_policy = UrlPolicy::public_only(), |_| {}).await;
        assert_eq!(
            public_only
                .verify_now(public_only.claims(), Mint::default())
                .await,
            Err(JwtRejection::JwksUnavailable)
        );
        assert_eq!(
            public_only.idp.jwks_hits(),
            0,
            "a loopback address is never connected to"
        );

        let org = Env::new().await;
        let org_row = ProviderRow {
            owner_org: Some(litellm_domain::ids::OrgId::new(ulid::Ulid::new())),
            max_role: Role::Member,
            ..org.row.clone()
        };
        let token = org.token(org.claims(), &Mint::default());
        assert_eq!(
            org.verifier
                .verify_jwt(&org_row, &org.cfg, &token, at(0))
                .await,
            Err(JwtRejection::JwksUnavailable),
            "an organization's provider is held to public addresses whatever the platform allows"
        );
        assert_eq!(org.idp.jwks_hits(), 0);

        let redirect = Env::new().await;
        redirect
            .idp
            .set_jwks_fault(Some(Fault::Redirect("http://127.0.0.1:1/".to_owned())));
        assert_eq!(
            redirect
                .verify_now(redirect.claims(), Mint::default())
                .await,
            Err(JwtRejection::JwksUnavailable),
            "redirects are never followed"
        );
        let slow = Env::with(|s| s.request_timeout = Duration::from_millis(200), |_| {}).await;
        slow.idp
            .set_jwks_fault(Some(Fault::Slow(Duration::from_secs(2))));
        assert_eq!(
            slow.verify_now(slow.claims(), Mint::default()).await,
            Err(JwtRejection::JwksUnavailable),
            "the request timeout bounds the fetch"
        );
    })
    .await;
}

#[tokio::test]
async fn claim_rules_each_reject_alone() {
    bounded(async {
        let env = Env::with(
            |_| {},
            |cfg| {
                cfg.tenant_claim = Some(("tid".to_owned(), "tenant-a".to_owned()));
                cfg.max_token_lifetime_s = 7200;
            },
        )
        .await;
        let now = now_s();
        let good = || {
            json!({"iss": env.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "tid": "tenant-a",
                   "iat": now, "exp": now + 3600})
        };
        let with = |name: &str, value: Value| {
            let mut claims = good();
            claims[name] = value;
            claims
        };
        let ended = |ago: i64| {
            let mut claims = good();
            claims["iat"] = json!(now - 3600);
            claims["exp"] = json!(now - ago);
            claims
        };
        let without = |name: &str| {
            let mut claims = good();
            claims.as_object_mut().unwrap().remove(name);
            claims
        };
        let cases: Vec<(&str, Value, Result<(), JwtRejection>)> = vec![
            ("baseline", good(), Ok(())),
            (
                "aud as list",
                with("aud", json!(["other", AUDIENCE])),
                Ok(()),
            ),
            (
                "iss",
                with("iss", json!("https://evil.example")),
                Err(JwtRejection::IssuerMismatch),
            ),
            (
                "iss missing",
                without("iss"),
                Err(JwtRejection::IssuerMismatch),
            ),
            (
                "aud",
                with("aud", json!("other")),
                Err(JwtRejection::AudienceMismatch),
            ),
            (
                "aud list",
                with("aud", json!(["a", "b"])),
                Err(JwtRejection::AudienceMismatch),
            ),
            (
                "aud missing",
                without("aud"),
                Err(JwtRejection::AudienceMismatch),
            ),
            (
                "tid",
                with("tid", json!("tenant-b")),
                Err(JwtRejection::TenantMismatch),
            ),
            (
                "tid missing",
                without("tid"),
                Err(JwtRejection::TenantMismatch),
            ),
            (
                "tid wrong type",
                with("tid", json!(["tenant-a"])),
                Err(JwtRejection::TenantMismatch),
            ),
            ("exp within skew", ended(30), Ok(())),
            ("exp", ended(61), Err(JwtRejection::Expired)),
            (
                "exp missing",
                without("exp"),
                Err(JwtRejection::MissingClaim),
            ),
            (
                "iat missing",
                without("iat"),
                Err(JwtRejection::MissingClaim),
            ),
            ("nbf within skew", with("nbf", json!(now + 30)), Ok(())),
            (
                "nbf",
                with("nbf", json!(now + 120)),
                Err(JwtRejection::NotYetValid),
            ),
            (
                "iat in the future",
                with("iat", json!(now + 120)),
                Err(JwtRejection::NotYetValid),
            ),
            (
                "exp before iat",
                with("exp", json!(now - 10)),
                Err(JwtRejection::NonPositiveLifetime),
            ),
            (
                "exp equals iat",
                with("exp", json!(now)),
                Err(JwtRejection::NonPositiveLifetime),
            ),
            (
                "lifetime",
                with("exp", json!(now + 7201)),
                Err(JwtRejection::LifetimeTooLong),
            ),
            (
                "lifetime at the maximum",
                with("exp", json!(now + 7200)),
                Ok(()),
            ),
        ];
        for (label, claims, expected) in cases {
            let got = env.verify_now(claims, Mint::default()).await.map(|_| ());
            assert_eq!(got, expected, "{label}");
        }
    })
    .await;
}

#[tokio::test]
async fn subject_comes_from_the_configured_claim() {
    bounded(async {
        let env = Env::with(|_| {}, |cfg| cfg.claim_map.user_id = "oid".to_owned()).await;
        let mut claims = env.claims();
        claims["oid"] = json!("object-1");
        let verified = env.verify_now(claims, Mint::default()).await.unwrap();
        assert_eq!(verified.subject, "object-1");
        assert_eq!(
            env.verify_now(env.claims(), Mint::default()).await,
            Err(JwtRejection::MissingClaim)
        );
        let mut long = env.claims();
        long["oid"] = json!("x".repeat(256));
        assert_eq!(
            env.verify_now(long, Mint::default()).await,
            Err(JwtRejection::MissingClaim)
        );
    })
    .await;
}

#[tokio::test]
async fn refusals_never_carry_the_token() {
    bounded(async {
        let env = Env::new().await;
        let token = env.token(
            env.claims(),
            &Mint {
                tamper_signature: true,
                ..Mint::default()
            },
        );
        let refusal = env.verify(&token, at(0)).await.unwrap_err();
        let shown = format!("{refusal} {refusal:?}");
        for part in token.expose().split('.') {
            assert!(!shown.contains(part));
        }
    })
    .await;
}

#[test]
fn jws_implementation_lives_only_in_util() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates");
    let forbidden = [
        "verify_strict(",
        "from_sec1_bytes(",
        "pkcs1v15::VerifyingKey",
        "rsplit_once('.')",
        "jsonwebtoken",
    ];
    for krate in [
        "infra-identity",
        "infra-mcp",
        "sandbox-runner",
        "infra-sandbox-client",
    ] {
        let dir = root.join(krate);
        if !dir.exists() {
            continue;
        }
        let mut stack = vec![dir.clone()];
        while let Some(path) = stack.pop() {
            for entry in std::fs::read_dir(&path).unwrap() {
                let path = entry.unwrap().path();
                let in_src_or_manifest =
                    path.is_dir() || path.extension().is_some_and(|e| e == "rs" || e == "toml");
                if path.is_dir() {
                    stack.push(path);
                } else if in_src_or_manifest {
                    let text = std::fs::read_to_string(&path).unwrap();
                    for needle in forbidden {
                        assert!(
                            !text.contains(needle),
                            "{} holds `{needle}`: JWS parsing, signing and verification live in util::jws",
                            path.display()
                        );
                    }
                }
            }
        }
    }
}

mod gateway_tokens {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use base64::Engine;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use litellm_app::OsSecretRng;
    use litellm_domain::ids::{OAuthGrantId, TeamId, UserId};
    use litellm_domain::oauth::scope::OAuthScope;
    use litellm_infra_identity::{
        GatewayKeys, GatewayTokenSigner, GatewayTokenVerifier, KeyRingError,
    };
    use litellm_ports::clock::Clock;
    use litellm_ports::oauth::{AccessClaims, AccessTokenSigner, AccessTokenVerifier, VerifyError};
    use litellm_util::jws::{SigningKey, sign_compact};
    use litellm_util::secret::SecretValue;
    use serde_json::{Map, Value, json};
    use ulid::Ulid;
    use url::Url;

    use super::*;

    const ISSUER: &str = "https://gateway.example.test";

    struct FixedClock(Timestamp);

    impl Clock for FixedClock {
        fn now(&self) -> Timestamp {
            self.0
        }
    }

    fn ed(seed: u8) -> SigningKey {
        SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(&[seed; 32]))
    }

    fn claims() -> AccessClaims {
        AccessClaims {
            sub: UserId::new(Ulid::new()),
            client_id: "client-1".to_owned(),
            team_id: TeamId::new(Ulid::new()),
            grant_id: OAuthGrantId::new(Ulid::new()),
            aud: Url::parse("https://gateway.example.test/mcp").unwrap(),
            scopes: BTreeSet::from([OAuthScope::Mcp]),
            ttl: Duration::from_secs(3_600),
        }
    }

    fn signer(keys: &Arc<GatewayKeys>, issued_at: Timestamp) -> GatewayTokenSigner {
        GatewayTokenSigner::new(
            Arc::clone(keys),
            ISSUER.to_owned(),
            Arc::new(FixedClock(issued_at)),
            Arc::new(OsSecretRng),
        )
    }

    fn ring(keys: Vec<(&str, SigningKey)>) -> Arc<GatewayKeys> {
        Arc::new(
            GatewayKeys::new(keys.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()).unwrap(),
        )
    }

    fn verifier(keys: &Arc<GatewayKeys>) -> GatewayTokenVerifier {
        GatewayTokenVerifier::new(Arc::clone(keys), ISSUER.to_owned())
    }

    #[test]
    fn gateway_token_roundtrip_claims_and_expiry() {
        let keys = ring(vec![("k1", ed(1))]);
        let issued = at(0);
        let given = claims();
        let token = signer(&keys, issued).sign(&given).unwrap();
        let verified = verifier(&keys).verify(&token, at(10)).unwrap();
        assert_eq!(verified.sub, given.sub);
        assert_eq!(verified.team_id, given.team_id);
        assert_eq!(verified.grant_id, given.grant_id);
        assert_eq!(verified.aud, given.aud);
        assert_eq!(verified.client_id, "client-1");
        assert_eq!(verified.scopes, given.scopes);
        assert!(!verified.jti.is_empty());
        assert_eq!(
            verifier(&keys).verify(&token, at(3_601)).unwrap_err(),
            VerifyError::Expired
        );
        // Two tokens never share a jti.
        let other = signer(&keys, issued).sign(&given).unwrap();
        assert_ne!(
            verifier(&keys).verify(&other, at(10)).unwrap().jti,
            verified.jti
        );
    }

    fn forged(header: Value) -> SecretValue {
        let body = json!({
            "iss": ISSUER, "aud": "https://gateway.example.test/mcp",
            "sub": Ulid::new().to_string(), "client_id": "c", "team_id": Ulid::new().to_string(),
            "grant_id": Ulid::new().to_string(), "scope": "mcp", "jti": "j",
            "iat": now_s(), "exp": now_s() + 600,
        });
        let head = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header).unwrap());
        let payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&body).unwrap());
        SecretValue::new(format!("{head}.{payload}.{}", URL_SAFE_NO_PAD.encode(b"x")))
    }

    #[test]
    fn gateway_token_rejects_none_hs256_and_unknown_kid() {
        let keys = ring(vec![("k1", ed(1))]);
        let verifier = verifier(&keys);
        for alg in ["none", "HS256", "HS512"] {
            let token = forged(json!({"alg": alg, "kid": "k1", "typ": "JWT"}));
            assert_eq!(
                verifier.verify(&token, at(0)).unwrap_err(),
                VerifyError::AlgNotAllowed,
                "{alg}"
            );
        }
        // A token signed by a key the ring does not hold, under a kid the ring does not hold.
        let mut body = Map::new();
        body.insert("iss".to_owned(), json!(ISSUER));
        body.insert("exp".to_owned(), json!(now_s() + 600));
        let stranger = sign_compact(&ed(9), Some("unknown"), &body).unwrap();
        assert_eq!(
            verifier
                .verify(&SecretValue::new(stranger), at(0))
                .unwrap_err(),
            VerifyError::BadSignature
        );
        // The right kid with someone else's signature.
        let impostor = sign_compact(&ed(9), Some("k1"), &body).unwrap();
        assert_eq!(
            verifier
                .verify(&SecretValue::new(impostor), at(0))
                .unwrap_err(),
            VerifyError::BadSignature
        );
    }

    #[test]
    fn gateway_token_checks_issuer_and_requires_a_key_id() {
        let keys = ring(vec![("k1", ed(1))]);
        let wrong = GatewayTokenSigner::new(
            Arc::clone(&keys),
            "https://elsewhere.example.test".to_owned(),
            Arc::new(FixedClock(at(0))),
            Arc::new(OsSecretRng),
        )
        .sign(&claims())
        .unwrap();
        assert_eq!(
            verifier(&keys).verify(&wrong, at(1)).unwrap_err(),
            VerifyError::WrongIssuer
        );
        let mut body = Map::new();
        body.insert("iss".to_owned(), json!(ISSUER));
        let no_kid = sign_compact(&ed(1), None, &body).unwrap();
        assert_eq!(
            verifier(&keys)
                .verify(&SecretValue::new(no_kid), at(0))
                .unwrap_err(),
            VerifyError::Malformed
        );
    }

    #[test]
    fn signing_key_rotation_old_kid_verifies_new_kid_signs() {
        let old = ring(vec![("k1", ed(1))]);
        let rotated = ring(vec![("k1", ed(1)), ("k2", ed(2))]);
        let old_token = signer(&old, at(0)).sign(&claims()).unwrap();
        let new_token = signer(&rotated, at(0)).sign(&claims()).unwrap();
        // The rotated ring verifies both; the old ring does not know the new key.
        assert!(verifier(&rotated).verify(&old_token, at(1)).is_ok());
        assert!(verifier(&rotated).verify(&new_token, at(1)).is_ok());
        assert!(verifier(&old).verify(&new_token, at(1)).is_err());
        let header = new_token.expose().split('.').next().unwrap();
        let header: Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(header).unwrap()).unwrap();
        assert_eq!(header["kid"], "k2");
        assert_eq!(header["alg"], "EdDSA");
    }

    #[test]
    fn jwks_publishes_only_public_keys_and_the_ring_refuses_bad_input() {
        let keys = ring(vec![("k1", ed(1)), ("k2", ed(2))]);
        let document = keys.jwks().to_string();
        assert!(!document.contains("\"d\""), "{document}");
        assert_eq!(keys.jwks()["keys"].as_array().unwrap().len(), 2);
        assert_eq!(keys.jwks()["keys"][0]["kid"], "k1");
        assert_eq!(
            GatewayKeys::new(Vec::new()).unwrap_err(),
            KeyRingError::Empty
        );
        assert_eq!(
            GatewayKeys::new(vec![("k".to_owned(), ed(1)), ("k".to_owned(), ed(2))]).unwrap_err(),
            KeyRingError::BadKeyId
        );
        let p256 = SigningKey::P256(p256::ecdsa::SigningKey::from_bytes(&[3; 32].into()).unwrap());
        assert_eq!(
            GatewayKeys::new(vec![("p".to_owned(), p256)]).unwrap_err(),
            KeyRingError::NotEd25519(0)
        );
    }

    struct PemSecrets(std::collections::HashMap<String, String>);

    impl litellm_ports::secrets::SecretResolver for PemSecrets {
        async fn resolve(
            &self,
            r: &litellm_domain::secret_ref::SecretRef,
        ) -> Result<SecretValue, litellm_ports::secrets::SecretError> {
            self.0
                .get(&r.to_string())
                .map(|value| SecretValue::new(value.clone()))
                .ok_or(litellm_ports::secrets::SecretError::NotFound)
        }
    }

    /// An unencrypted PKCS#8 Ed25519 private key in PEM: the fixed v1 prefix, then the seed.
    fn pem_of(seed: u8) -> String {
        let mut der = vec![
            0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22,
            0x04, 0x20,
        ];
        der.extend_from_slice(&[seed; 32]);
        format!(
            "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n",
            base64::engine::general_purpose::STANDARD.encode(der)
        )
    }

    fn reference(var: &str) -> litellm_domain::secret_ref::SecretRef {
        format!("secret://env/{var}").parse().unwrap()
    }

    #[tokio::test]
    async fn signing_keys_are_resolved_through_the_secret_resolver_and_refuse_bad_entries() {
        use litellm_infra_identity::KeyLoadError;

        let secrets = PemSecrets(
            [
                ("secret://env/KEY_ONE".to_owned(), pem_of(1)),
                ("secret://env/KEY_TWO".to_owned(), pem_of(2)),
                (
                    "secret://env/NOT_A_KEY".to_owned(),
                    "hunter2-not-pem".to_owned(),
                ),
            ]
            .into(),
        );
        let entries = vec![
            ("k1".to_owned(), reference("KEY_ONE")),
            ("k2".to_owned(), reference("KEY_TWO")),
        ];
        let resolved = Arc::new(GatewayKeys::resolve(&secrets, &entries).await.unwrap());
        let expected = ring(vec![("k1", ed(1)), ("k2", ed(2))]);
        assert_eq!(resolved.jwks(), expected.jwks());
        // The last entry is the newest and signs.
        let token = signer(&resolved, at(0)).sign(&claims()).unwrap();
        let header = token.expose().split('.').next().unwrap();
        let header: Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(header).unwrap()).unwrap();
        assert_eq!(header["kid"], "k2");
        assert!(verifier(&expected).verify(&token, at(1)).is_ok());

        let missing = vec![
            ("k1".to_owned(), reference("KEY_ONE")),
            ("k2".to_owned(), reference("ABSENT")),
        ];
        assert_eq!(
            GatewayKeys::resolve(&secrets, &missing).await.unwrap_err(),
            KeyLoadError::Unresolved(1)
        );
        let garbage = vec![("k1".to_owned(), reference("NOT_A_KEY"))];
        let refused = GatewayKeys::resolve(&secrets, &garbage).await.unwrap_err();
        assert_eq!(refused, KeyLoadError::NotPem(0));
        let rendered = format!("{refused} {refused:?}");
        assert!(!rendered.contains("hunter2") && !rendered.contains("NOT_A_KEY"));
        assert_eq!(
            GatewayKeys::resolve(&secrets, &[]).await.unwrap_err(),
            KeyLoadError::Ring(KeyRingError::Empty)
        );
    }
}

async fn verify_with(
    env: &Env,
    row: &ProviderRow,
    token: &SecretValue,
    now: Timestamp,
) -> Result<VerifiedJwt, JwtRejection> {
    env.verifier.verify_jwt(row, &env.cfg, token, now).await
}

fn marked(env: &Env, offset_s: i64) -> ProviderRow {
    ProviderRow {
        jwks_refreshed_at: Some(at(offset_s)),
        ..env.row.clone()
    }
}

/// A second gateway instance: its own verifier, so its own JWK Set cache, over the same provider.
fn second_instance() -> JwtVerifier {
    JwtVerifier::with_settings(
        HttpClients::new(HttpConfig::default()).unwrap(),
        JwtSettings {
            platform_policy: loopback_policy(),
            request_timeout: Duration::from_secs(5),
            ..JwtSettings::default()
        },
    )
}

#[tokio::test]
async fn an_administrator_refresh_drops_the_older_copy_and_fetches_once_per_refresh() {
    bounded(async {
        let capture = SpanCapture::install();
        let env = Env::new().await;
        let old_key = env.token(env.claims(), &Mint::default());
        let fetches = || capture.closed("jwks.fetch").len();
        assert!(env.verify(&old_key, at(0)).await.is_ok());
        env.idp.publish(&[KeyChoice::Rsa2]);
        assert!(
            env.verify(&old_key, at(10)).await.is_ok(),
            "without a refresh the fresh copy still serves the withdrawn key"
        );
        assert_eq!(fetches(), 1);

        let refreshed = marked(&env, 5);
        |row: &ProviderRow, now: Timestamp| env.verifier.verify_jwt(row, &env.cfg, &old_key, now);
        assert_eq!(
            verify_with(&env, &refreshed, &old_key, at(11)).await,
            Err(JwtRejection::UnknownKid),
            "the copy fetched before the refresh serves nothing"
        );
        assert_eq!(fetches(), 2);
        assert_eq!(
            verify_with(&env, &refreshed, &old_key, at(12)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert_eq!(
            fetches(),
            2,
            "one fetch answers the refresh, not one per token"
        );

        let again = marked(&env, 30);
        assert_eq!(
            verify_with(&env, &again, &old_key, at(40)).await,
            Err(JwtRejection::UnknownKid)
        );
        assert_eq!(fetches(), 3, "a later refresh asks for another fetch");
    })
    .await;
}

#[tokio::test]
async fn an_administrator_refresh_reaches_a_second_instance_through_the_provider_row() {
    bounded(async {
        let env = Env::new().await;
        let other = second_instance();
        let old_key = env.token(env.claims(), &Mint::default());
        assert!(env.verify(&old_key, at(0)).await.is_ok());
        assert!(
            other
                .verify_jwt(&env.row, &env.cfg, &old_key, at(0))
                .await
                .is_ok()
        );
        env.idp.publish(&[KeyChoice::Rsa2]);
        assert!(
            other
                .verify_jwt(&env.row, &env.cfg, &old_key, at(10))
                .await
                .is_ok(),
            "the other instance keeps serving its copy until the refresh arrives"
        );

        // The instance that served the refresh wrote the row; the other reloads it.
        let row = marked(&env, 5);
        assert_eq!(
            other.verify_jwt(&row, &env.cfg, &old_key, at(11)).await,
            Err(JwtRejection::UnknownKid),
            "the second instance dropped the copy it fetched before the refresh"
        );
    })
    .await;
}

#[tokio::test]
async fn a_copy_fetched_after_the_refresh_is_kept() {
    bounded(async {
        let capture = SpanCapture::install();
        let env = Env::new().await;
        let row = marked(&env, -5);
        let token = env.token(env.claims(), &Mint::default());
        for offset in [0, 10, 20] {
            assert!(
                env.verifier
                    .verify_jwt(&row, &env.cfg, &token, at(offset))
                    .await
                    .is_ok()
            );
        }
        assert_eq!(
            capture.closed("jwks.fetch").len(),
            1,
            "a copy newer than the refresh is not asked for again"
        );
    })
    .await;
}

#[tokio::test]
async fn a_refresh_that_cannot_be_answered_leaves_no_stale_key_serving() {
    bounded(async {
        let env = Env::new().await;
        let long_lived = json!({"iss": env.cfg.issuer, "aud": AUDIENCE, "sub": "alice", "iat": now_s(), "exp": now_s() + 7200});
        let token = env.token(long_lived, &Mint::default());
        assert!(env.verify(&token, at(0)).await.is_ok());
        env.idp.set_jwks_fault(Some(Fault::Status(500)));
        assert!(
            env.verify(&token, at(10)).await.is_ok(),
            "without a refresh the copy serves while the provider is gone"
        );
        let row = marked(&env, 5);
        assert_eq!(
            env.verifier
                .verify_jwt(&row, &env.cfg, &token, at(70))
                .await,
            Err(JwtRejection::JwksUnavailable),
            "the refresh asked for the old keys to go, so the old copy is not used"
        );
    })
    .await;
}
