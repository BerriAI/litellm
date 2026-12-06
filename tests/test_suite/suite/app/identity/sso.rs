//! Browser single sign-on with OpenID Connect and SAML (plan Tasks 20 and 21, design §8.21.4): the
//! flow around the protocol client, over PostgreSQL, Redis and a scripted local provider (OIDC) or
//! the test identity provider of `support::saml_idp` (SAML). The live Keycloak and Entra variants
//! follow the OIDC cases and are skipped without their environment.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::identity::login::LoginFailure;
use litellm_app::identity::login::{LoginOrchestrator, NoSsoWebhook};
use litellm_app::identity::sso::{OidcStarted, Sso, SsoError};
use litellm_domain::authz::Role;
use litellm_domain::identity::login::LoginDenied;
use litellm_domain::identity::provider::{OidcConfig, ProviderKind};
use litellm_domain::ids::{IdentityProviderId, LicenseId};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::saml::{
    BergshamraSamlVerifier, ExtractedAssertion, to_verified_assertion,
};
use litellm_infra_identity::{OidcSettings, OpenIdClient};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisClient, RedisFlowStore, RedisSessionStore};
use litellm_ports::identity::{
    IdentityRepo, IdpError, OidcBegin, OidcClient, OidcCompleted, OidcCredentials, OidcExchange,
    ProviderRow, SamlCredentials, SamlRejection, SpKeypair, SpKeys,
};
use litellm_ports::mcp::{LoginCapture, LoginCaptureSink};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::login::{Rig, ctx, oidc_config, rig};
use crate::app::keys::TestClock;
use crate::infra_identity::webhook::loopback_policy;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, FakeUser, Fault, Mint};
use crate::support::saml_idp::{
    IDP_ENTITY, IdpKey, SP_ENTITY, Sign, Spec, metadata_xml, rsa_key, second_rsa_key,
};
use litellm_app::identity::sessions::IssuedSession;
use litellm_test_suite::redis::kill_client;

const CLIENT_ID: &str = "gateway";

fn callback_url() -> Url {
    Url::parse("https://gw.example.test/auth/v1/oidc/callback").unwrap()
}

struct SamlSecrets(Option<SpKeys>);

impl SamlCredentials for SamlSecrets {
    async fn sp_keys(&self, _p: &ProviderRow) -> Result<Option<SpKeys>, IdpError> {
        Ok(self.0.clone())
    }
}

struct Secret(Option<SecretValue>);

impl OidcCredentials for Secret {
    async fn client_secret(&self, _p: &ProviderRow) -> Result<Option<SecretValue>, IdpError> {
        Ok(self.0.clone())
    }
}

/// The protocol client, with organization providers pointed at the local provider: the domain
/// refuses a plain-http organization issuer, so an organization provider is configured with a
/// public name and its traffic is redirected here, treated as platform traffic for the address
/// check (which `an_organization_provider_cannot_reach_internal_addresses` covers separately).
struct Via {
    inner: OpenIdClient,
    local_issuer: Url,
}

impl Via {
    fn adapt(&self, p: &ProviderRow, cfg: &OidcConfig) -> (ProviderRow, OidcConfig) {
        if p.owner_org.is_some() {
            (
                ProviderRow {
                    owner_org: None,
                    ..p.clone()
                },
                OidcConfig {
                    issuer: self.local_issuer.clone(),
                    ..cfg.clone()
                },
            )
        } else {
            (p.clone(), cfg.clone())
        }
    }
}

impl OidcClient for Via {
    async fn begin(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        redirect_uri: &Url,
    ) -> Result<OidcBegin, IdpError> {
        let (row, cfg) = self.adapt(p, cfg);
        self.inner.begin(&row, &cfg, redirect_uri).await
    }

    async fn complete(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        client_secret: Option<&SecretValue>,
        exchange: OidcExchange<'_>,
    ) -> Result<OidcCompleted, IdpError> {
        let (row, cfg) = self.adapt(p, cfg);
        self.inner
            .complete(&row, &cfg, client_secret, exchange)
            .await
    }
}

type TestSso = Sso<
    PgLoginRepo,
    RedisSessionStore,
    TestClock,
    PgIdentityRepo,
    UlidGen,
    NoSsoWebhook,
    RedisFlowStore,
    Via,
    Secret,
    BergshamraSamlVerifier,
    SamlSecrets,
>;

struct SsoRig {
    rig: Rig<NoSsoWebhook>,
    idp: FakeIdp,
    sso: TestSso,
    provider: IdentityProviderId,
}

async fn build_sso(
    rig: &Rig<NoSsoWebhook>,
    local_issuer: Url,
    secret: Option<SecretValue>,
) -> TestSso {
    build_sso_with(
        rig,
        local_issuer,
        secret,
        SamlSecrets(None),
        connect(&rig._redis).await,
    )
    .await
}

async fn build_sso_with(
    rig: &Rig<NoSsoWebhook>,
    local_issuer: Url,
    secret: Option<SecretValue>,
    saml: SamlSecrets,
    client: RedisClient,
) -> TestSso {
    let settings = OidcSettings {
        platform_policy: loopback_policy(),
        jwks_refresh_cooldown: std::time::Duration::ZERO,
        ..OidcSettings::default()
    };
    let via = Via {
        inner: OpenIdClient::with_settings(
            HttpClients::new(HttpConfig::default()).unwrap(),
            settings,
        ),
        local_issuer,
    };
    let flows = RedisFlowStore::new(client, KeySpace::new(rig._redis.prefix()));
    let login = LoginOrchestrator::new(
        Arc::clone(&rig.sessions),
        rig.license.clone(),
        UlidGen,
        NoSsoWebhook,
    );
    Sso::new(
        Arc::clone(&rig.sessions),
        login,
        flows,
        via,
        Secret(secret),
        BergshamraSamlVerifier::new(),
        saml,
        rig.license.clone(),
        &Url::parse("https://gw.example.test/").unwrap(),
    )
    .unwrap()
}

fn merged(base: Value, extra: Value) -> Value {
    let (mut base, extra) = (base, extra);
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        b.extend(e.clone());
    }
    base
}

impl SsoRig {
    async fn new(case: &str) -> SsoRig {
        SsoRig::with(case, json!({})).await
    }

    async fn with(case: &str, extra: Value) -> SsoRig {
        let rig = rig(case).await;
        let idp = FakeIdp::start(FakeClient {
            client_id: CLIENT_ID.to_owned(),
            secret: None,
            redirect_uri: callback_url(),
            require_pkce: true,
        })
        .await
        .unwrap();
        let sso = build_sso(&rig, idp.issuer(), None).await;
        let config = merged(
            oidc_config(json!({
                "issuer": idp.issuer().as_str(),
                "client_id": CLIENT_ID,
                "claim_map": {"groups": "groups"},
            })),
            extra,
        );
        let provider = rig
            .provider(None, ProviderKind::Oidc, config, Role::OrgAdmin)
            .await;
        SsoRig {
            rig,
            idp,
            sso,
            provider,
        }
    }

    async fn start(&self) -> OidcStarted {
        self.sso
            .oidc_start(self.provider, Some("/ui/keys?tab=1"), &ctx())
            .await
            .unwrap()
    }

    /// The whole browser round trip for `user` at `provider`.
    async fn login_at(
        &self,
        provider: IdentityProviderId,
        user: &FakeUser,
    ) -> Result<(IssuedSession, String), SsoError> {
        let started = self
            .sso
            .oidc_start(provider, Some("/ui/keys?tab=1"), &ctx())
            .await?;
        self.callback(&started, user).await
    }

    async fn login(&self, user: &FakeUser) -> Result<(IssuedSession, String), SsoError> {
        self.login_at(self.provider, user).await
    }

    async fn callback(
        &self,
        started: &OidcStarted,
        user: &FakeUser,
    ) -> Result<(IssuedSession, String), SsoError> {
        let back = self.idp.authorize(&started.authorize_url, user).unwrap();
        self.sso
            .oidc_callback(
                &FakeIdp::state_of(&back).unwrap(),
                SecretValue::new(FakeIdp::code_of(&back).unwrap()),
                &started.binding,
                &ctx(),
            )
            .await
    }

    async fn minted(&self, mint: Mint) -> Result<(IssuedSession, String), SsoError> {
        self.idp.set_mint(mint);
        self.login(&alice()).await
    }
}

fn alice() -> FakeUser {
    FakeUser::new("sub-alice", "alice@example.test")
}

#[tokio::test]
async fn oidc_end_to_end_platform_jit() {
    bounded(async {
        let s = SsoRig::new("sso_end_to_end").await;
        let users = s.rig.users().await;
        let started = s.start().await;
        let query: std::collections::BTreeMap<String, String> =
            started.authorize_url.query_pairs().into_owned().collect();
        assert_eq!(query["code_challenge_method"], "S256");
        assert_eq!(query["redirect_uri"], callback_url().as_str());
        assert!(started.binding.expose().len() >= 43);

        let (session, return_to) = s.callback(&started, &alice()).await.unwrap();

        assert_eq!(return_to, "/ui/keys?tab=1");
        assert!(
            s.rig.authenticate(&session).await.unwrap().is_empty(),
            "a platform JIT user has no role"
        );
        assert_eq!(s.rig.users().await, users + 1);
        assert_eq!(s.rig.identities().await, 1);
        let user = s.rig.user_id("alice@example.test").await;
        assert!(s.rig.memberships(user).await.is_empty());

        let started = s.sso.oidc_start(s.provider, None, &ctx()).await.unwrap();
        let (again, default_return) = s.callback(&started, &alice()).await.unwrap();
        assert_eq!(default_return, "/");
        assert!(s.rig.authenticate(&again).await.is_ok());
        assert_eq!(
            s.rig.users().await,
            users + 1,
            "the second login finds the link"
        );
    })
    .await;
}

#[tokio::test]
async fn state_replay_is_rejected() {
    bounded(async {
        let s = SsoRig::new("sso_state_replay").await;
        let started = s.start().await;
        let back = s.idp.authorize(&started.authorize_url, &alice()).unwrap();
        let state = FakeIdp::state_of(&back).unwrap();
        let code = || SecretValue::new(FakeIdp::code_of(&back).unwrap());
        let users = s.rig.users().await;

        s.sso
            .oidc_callback(&state, code(), &started.binding, &ctx())
            .await
            .unwrap();
        let replay = s
            .sso
            .oidc_callback(&state, code(), &started.binding, &ctx())
            .await;

        assert_eq!(replay.unwrap_err(), SsoError::UnknownState);
        assert_eq!(s.rig.users().await, users + 1);
        for junk in ["", "nope", "../../x", &"a".repeat(500), "state with spaces"] {
            let outcome = s
                .sso
                .oidc_callback(junk, code(), &started.binding, &ctx())
                .await;
            assert_eq!(outcome.unwrap_err(), SsoError::UnknownState, "{junk:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_callback_from_another_browser_does_not_sign_in() {
    bounded(async {
        let s = SsoRig::new("sso_login_csrf").await;
        let attacker = s.start().await;
        let victim = s.start().await;
        let users = s.rig.users().await;

        let from_victim = s.callback(&victim_with(&attacker, &victim), &alice()).await;
        assert_eq!(from_victim.unwrap_err(), SsoError::UnknownState);
        let stolen = s.callback(&attacker, &alice()).await;
        assert_eq!(
            stolen.unwrap_err(),
            SsoError::UnknownState,
            "the state is burned by the failed attempt"
        );
        assert_eq!(s.rig.users().await, users);

        let fresh = s.start().await;
        assert!(s.callback(&fresh, &alice()).await.is_ok());
        assert_ne!(fresh.binding, attacker.binding);
    })
    .await;
}

/// The attacker's authorization URL (state, code) delivered to the victim's browser, which
/// holds only its own binding secret.
fn victim_with(attacker: &OidcStarted, victim: &OidcStarted) -> OidcStarted {
    OidcStarted {
        authorize_url: attacker.authorize_url.clone(),
        binding: victim.binding.clone(),
    }
}

#[tokio::test]
async fn bad_id_tokens_end_the_login_with_the_failed_check() {
    bounded(async {
        let s = SsoRig::new("sso_bad_tokens").await;
        let users = s.rig.users().await;
        let now = crate::support::fake_idp::now_s();
        let cases = [
            (
                "nonce",
                Mint::default().claim("nonce", json!("from-another-flow")),
            ),
            ("aud", Mint::default().claim("aud", json!("someone-else"))),
            (
                "iss",
                Mint::default().claim("iss", json!("https://evil.example")),
            ),
            ("exp", Mint::default().claim("exp", json!(now - 3600))),
        ];
        for (check, mint) in cases {
            let outcome = s.minted(mint).await;
            assert_eq!(
                outcome.unwrap_err(),
                SsoError::Idp(IdpError::IdTokenRejected(check.to_owned())),
                "{check}"
            );
        }
        let forged = Mint {
            tamper_signature: true,
            ..Mint::default()
        };
        assert_eq!(
            s.minted(forged).await.unwrap_err(),
            SsoError::Idp(IdpError::IdTokenRejected("signature".to_owned()))
        );
        assert_eq!(s.rig.users().await, users, "no refused login leaves a user");
        assert_eq!(s.rig.identities().await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_failed_exchange_still_burns_the_state() {
    bounded(async {
        let s = SsoRig::new("sso_failed_exchange").await;
        let started = s.start().await;
        let back = s.idp.authorize(&started.authorize_url, &alice()).unwrap();
        s.idp.set_token_fault(Some(Fault::Status(500)));
        let state = FakeIdp::state_of(&back).unwrap();
        let code = || SecretValue::new(FakeIdp::code_of(&back).unwrap());

        let failed = s
            .sso
            .oidc_callback(&state, code(), &started.binding, &ctx())
            .await;
        assert_eq!(failed.unwrap_err(), SsoError::Idp(IdpError::Token));
        s.idp.set_token_fault(None);
        let retried = s
            .sso
            .oidc_callback(&state, code(), &started.binding, &ctx())
            .await;

        assert_eq!(retried.unwrap_err(), SsoError::UnknownState);
    })
    .await;
}

#[tokio::test]
async fn email_verified_false_is_untrusted() {
    bounded(async {
        let s = SsoRig::new("sso_email_unverified").await;
        let mut user = alice();
        user.email_verified = Some(false);

        let (session, _) = s.login(&user).await.unwrap();

        assert!(s.rig.authenticate(&session).await.is_ok());
        assert_eq!(
            s.rig.users_with_email("alice@example.test").await,
            0,
            "an unverified address is never stored as the account's e-mail"
        );
        let linked = s.rig.user_id_by_subject("sub-alice").await;
        assert!(s.rig.memberships(linked).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn hd_pinning() {
    bounded(async {
        let s = SsoRig::with(
            "sso_hd_pinning",
            json!({"template": {"google": {"hd": "acme.example"}}, "email_trust": "tenant_pinned"}),
        )
        .await;
        let outcome = s
            .minted(Mint::default().claim("hd", json!("other.example")))
            .await;
        assert_eq!(
            outcome.unwrap_err(),
            SsoError::Idp(IdpError::IdTokenRejected("hd".to_owned()))
        );
        let (session, _) = s
            .minted(Mint::default().claim("hd", json!("acme.example")))
            .await
            .unwrap();
        assert!(s.rig.authenticate(&session).await.is_ok());
        assert_eq!(
            s.rig.users_with_email("alice@example.test").await,
            1,
            "a pinned tenant makes the e-mail trusted"
        );
    })
    .await;
}

#[tokio::test]
async fn an_invitation_is_consumed_through_the_whole_oidc_flow_only_for_a_verified_email() {
    bounded(async {
        let s = SsoRig::new("sso_invitation").await;
        s.rig.verify_domain("acme.test", s.rig.org()).await;
        let invitation = s
            .rig
            .invite(
                "pat@acme.test",
                s.rig.org(),
                Some(s.rig.team()),
                "member",
                3600,
            )
            .await;
        let mut unverified = FakeUser::new("sub-pat-1", "pat@acme.test");
        unverified.email_verified = Some(false);

        s.login(&unverified).await.unwrap();
        assert!(
            !s.rig.accepted(invitation).await,
            "an unverified address does not consume it"
        );

        let (session, _) = s
            .login(&FakeUser::new("sub-pat-2", "Pat@Acme.test"))
            .await
            .unwrap();

        assert!(s.rig.accepted(invitation).await);
        let pat = s.rig.user_id("pat@acme.test").await;
        assert_eq!(
            s.rig.memberships(pat).await,
            vec![("member".to_owned(), Some(s.rig.team().ulid()), false)]
        );
        assert!(s.rig.authenticate(&session).await.is_ok());
    })
    .await;
}

#[tokio::test]
async fn unlicensed_org_idp_blocks_login_but_platform_oidc_works() {
    bounded(async {
        let s = SsoRig::new("sso_org_license").await;
        let org_provider = s
            .rig
            .provider(
                Some(s.rig.org()),
                ProviderKind::Oidc,
                oidc_config(json!({"client_id": CLIENT_ID, "claim_map": {"groups": "groups"}})),
                Role::OrgAdmin,
            )
            .await;
        s.rig.verify_domain("example.test", s.rig.org()).await;

        let unlicensed = s.sso.oidc_start(org_provider, None, &ctx()).await;
        assert_eq!(
            unlicensed.unwrap_err(),
            SsoError::LicenseRequired(FeatureId::OrgIdp)
        );

        let license: LicenseId = s.rig.grant(&["org_idp"], json!({})).await;
        let parked = s.sso.oidc_start(org_provider, None, &ctx()).await.unwrap();
        let (session, _) = s
            .login_at(
                org_provider,
                &FakeUser::new("sub-org-1", "org1@example.test"),
            )
            .await
            .unwrap();
        assert!(s.rig.authenticate(&session).await.is_ok());

        s.rig
            .service
            .remove(&s.rig.fx.h.root, license)
            .await
            .unwrap();
        s.rig.evaluator.evaluate_once().await.unwrap();

        let stale_callback = s
            .callback(&parked, &FakeUser::new("sub-org-2", "org2@example.test"))
            .await;
        assert_eq!(
            stale_callback.unwrap_err(),
            SsoError::LicenseRequired(FeatureId::OrgIdp),
            "a flow started under the license stops with it"
        );
        let blocked = s
            .login_at(
                org_provider,
                &FakeUser::new("sub-org-1", "org1@example.test"),
            )
            .await;
        assert_eq!(
            blocked.unwrap_err(),
            SsoError::LicenseRequired(FeatureId::OrgIdp)
        );

        let (platform, _) = s.login(&alice()).await.unwrap();
        assert!(
            s.rig.authenticate(&platform).await.is_ok(),
            "platform OIDC is core"
        );
    })
    .await;
}

#[tokio::test]
async fn only_enabled_active_oidc_providers_start_a_login() {
    bounded(async {
        let s = SsoRig::new("sso_provider_kinds").await;
        let unknown = IdentityProviderId::new(ulid::Ulid::new());
        assert_eq!(
            s.sso.oidc_start(unknown, None, &ctx()).await.unwrap_err(),
            SsoError::UnknownProvider
        );
        let jwt = s
            .rig
            .provider(
                None,
                ProviderKind::Jwt,
                json!({"issuer": "https://jwt.example.test", "audience": "api"}),
                Role::OrgAdmin,
            )
            .await;
        assert_eq!(
            s.sso.oidc_start(jwt, None, &ctx()).await.unwrap_err(),
            SsoError::UnknownProvider
        );

        sqlx::query!(
            "UPDATE identity_providers SET enabled = false WHERE id = $1",
            to_uuid(s.provider.ulid())
        )
        .execute(&s.rig.fx.h.pool)
        .await
        .unwrap();
        s.rig.directory.reload().await.unwrap();
        assert_eq!(
            s.sso
                .oidc_start(s.provider, None, &ctx())
                .await
                .unwrap_err(),
            SsoError::UnknownProvider
        );
    })
    .await;
}

#[tokio::test]
async fn a_provider_disabled_mid_flow_ends_the_flow() {
    bounded(async {
        let s = SsoRig::new("sso_disabled_mid_flow").await;
        let started = s.start().await;
        sqlx::query!(
            "UPDATE identity_providers SET enabled = false WHERE id = $1",
            to_uuid(s.provider.ulid())
        )
        .execute(&s.rig.fx.h.pool)
        .await
        .unwrap();
        s.rig.directory.reload().await.unwrap();

        let outcome = s.callback(&started, &alice()).await;

        assert_eq!(outcome.unwrap_err(), SsoError::UnknownState);
        assert_eq!(s.rig.identities().await, 0);
    })
    .await;
}

#[tokio::test]
async fn return_to_must_be_a_same_origin_path() {
    bounded(async {
        let s = SsoRig::new("sso_return_to").await;
        for bad in [
            "https://evil.example/",
            "//evil.example/",
            "/\\evil.example",
            "evil",
            "",
            "/ok\r\nSet-Cookie: x=1",
            "/tab\tbed",
            &format!("/{}", "a".repeat(3000)),
        ] {
            let outcome = s.sso.oidc_start(s.provider, Some(bad), &ctx()).await;
            assert_eq!(outcome.unwrap_err(), SsoError::InvalidReturnTo, "{bad:?}");
        }
        for good in ["/", "/ui/keys", "/ui/keys?tab=1&x=%2F#frag"] {
            let started = s
                .sso
                .oidc_start(s.provider, Some(good), &ctx())
                .await
                .unwrap();
            let (_, back) = s.callback(&started, &alice()).await.unwrap();
            assert_eq!(back, good);
        }
    })
    .await;
}

#[tokio::test]
async fn every_login_gets_a_fresh_session_id() {
    bounded(async {
        let s = SsoRig::new("sso_fresh_session").await;
        let (first, _) = s.login(&alice()).await.unwrap();
        let (second, _) = s.login(&alice()).await.unwrap();

        assert_ne!(first.session_id, second.session_id);
        assert_ne!(first.session_id, first.csrf);
        assert_ne!(first.csrf, second.csrf);
        assert!(s.rig.authenticate(&first).await.is_ok());
        assert!(s.rig.authenticate(&second).await.is_ok());
        let secrets = format!("{first:?}");
        assert!(
            !secrets.contains(first.session_id.expose()),
            "Debug never prints the session id"
        );
    })
    .await;
}

#[tokio::test]
async fn the_login_allowlist_covers_single_sign_on() {
    bounded(async {
        let s = SsoRig::new("sso_allowlist").await;
        let started = s.start().await;
        let (mut settings, version) = s.rig.repo.get_auth_settings().await.unwrap();
        settings.login_ip_allowlist = Some(vec!["198.51.100.0/24".parse().unwrap()]);
        s.rig
            .repo
            .update_auth_settings(&super::login::audit(), version, &settings, false)
            .await
            .unwrap();
        s.rig.directory.reload().await.unwrap();

        let start = s.sso.oidc_start(s.provider, None, &ctx()).await;
        assert_eq!(start.unwrap_err(), SsoError::AddressNotAllowed);
        let callback = s.callback(&started, &alice()).await;
        assert_eq!(callback.unwrap_err(), SsoError::AddressNotAllowed);
        assert_eq!(s.rig.identities().await, 0);
    })
    .await;
}

#[tokio::test]
async fn refusals_do_not_reveal_whether_an_account_exists() {
    bounded(async {
        let s = SsoRig::new("sso_no_enumeration").await;
        s.login(&FakeUser::new("sub-dana", "dana@example.test"))
            .await
            .unwrap();
        let other = s
            .rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(json!({
                    "issuer": s.idp.issuer().as_str(), "client_id": CLIENT_ID,
                    "claim_map": {"groups": "groups"},
                })),
                Role::OrgAdmin,
            )
            .await;
        let closed = s
            .rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(json!({
                    "issuer": s.idp.issuer().as_str(), "client_id": CLIENT_ID,
                    "claim_map": {"groups": "groups"},
                })),
                Role::OrgAdmin,
            )
            .await;
        sqlx::query!(
            "UPDATE identity_providers SET jit_enabled = false WHERE id = $1",
            to_uuid(closed.ulid())
        )
        .execute(&s.rig.fx.h.pool)
        .await
        .unwrap();
        s.rig.directory.reload().await.unwrap();

        let taken = s
            .login_at(other, &FakeUser::new("sub-impostor", "dana@example.test"))
            .await;
        let free = s
            .login_at(closed, &FakeUser::new("sub-nobody", "nobody@example.test"))
            .await;
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE lower(email) = 'dana@example.test'"
        )
        .execute(&s.rig.fx.h.pool)
        .await
        .unwrap();
        let disabled = s
            .login(&FakeUser::new("sub-dana", "dana@example.test"))
            .await;

        assert_eq!(
            taken.unwrap_err(),
            SsoError::Refused,
            "address already in use"
        );
        assert_eq!(free.unwrap_err(), SsoError::Refused, "not provisioned");
        assert_eq!(disabled.unwrap_err(), SsoError::Refused, "disabled account");
    })
    .await;
}

fn loopback_nets() -> Vec<ipnet::IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

/// A real Keycloak realm with one client and one user, and the gateway's side of it: the rig,
/// a platform provider for the realm and the Sso that talks to it.
struct KeycloakFlow {
    realm: litellm_test_suite::keycloak::Realm,
    rig: Rig<NoSsoWebhook>,
    sso: TestSso,
    provider: IdentityProviderId,
}

async fn keycloak_flow(
    case: &str,
    admin: &litellm_test_suite::keycloak::KeycloakAdmin,
    require_pkce: bool,
    email_verified: bool,
    extra: Value,
) -> KeycloakFlow {
    use litellm_test_suite::keycloak::{OidcClientSpec, UserSpec};
    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .oidc_client(OidcClientSpec {
            client_id: "lgw".to_owned(),
            redirect_uri: callback_url(),
            confidential: true,
            require_pkce,
        })
        .await
        .unwrap();
    realm
        .user(UserSpec {
            username: "bob".to_owned(),
            email: "bob@example.test".to_owned(),
            email_verified,
            password: SecretValue::new("bob-pw-1"),
            groups: Vec::new(),
            attributes: Default::default(),
        })
        .await
        .unwrap();
    let rig = rig(case).await;
    let sso = build_sso(&rig, realm.issuer.clone(), client.secret.clone()).await;
    let config = merged(
        oidc_config(json!({"issuer": realm.issuer.as_str(), "client_id": "lgw"})),
        extra,
    );
    let provider = rig
        .provider(None, ProviderKind::Oidc, config, Role::OrgAdmin)
        .await;
    KeycloakFlow {
        realm,
        rig,
        sso,
        provider,
    }
}

impl KeycloakFlow {
    async fn browser_login(&self) -> Result<(IssuedSession, String), SsoError> {
        let started = self
            .sso
            .oidc_start(self.provider, Some("/ui/keys"), &ctx())
            .await?;
        let mut browser = litellm_test_suite::browser::Browser::new(loopback_nets()).unwrap();
        let first = browser.get(&started.authorize_url).await.unwrap();
        let login_page = browser.follow(first, |_| false).await.unwrap();
        let done = browser
            .keycloak_login(&login_page, "bob", &SecretValue::new("bob-pw-1"))
            .await
            .unwrap();
        let back = done.location.unwrap();
        self.sso
            .oidc_callback(
                &FakeIdp::state_of(&back).unwrap(),
                SecretValue::new(FakeIdp::code_of(&back).unwrap()),
                &started.binding,
                &ctx(),
            )
            .await
    }

    async fn finish(self) {
        self.realm.delete().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn oidc_end_to_end_platform_jit_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::sso::oidc_end_to_end_platform_jit_keycloak",
    )
    .unwrap() else {
        return;
    };
    let k = keycloak_flow("sso_kc_e2e", &admin, false, true, json!({})).await;

    let (session, return_to) = k.browser_login().await.unwrap();

    assert_eq!(return_to, "/ui/keys");
    assert!(k.rig.authenticate(&session).await.is_ok());
    assert_eq!(k.rig.users_with_email("bob@example.test").await, 1);
    k.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn pkce_s256_is_always_sent_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::sso::pkce_s256_is_always_sent_keycloak",
    )
    .unwrap() else {
        return;
    };
    let k = keycloak_flow("sso_kc_pkce", &admin, true, true, json!({})).await;

    let (session, _) = k.browser_login().await.unwrap();

    assert!(
        k.rig.authenticate(&session).await.is_ok(),
        "a client that requires PKCE signs in"
    );
    k.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn email_verified_false_is_untrusted_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::sso::email_verified_false_is_untrusted_keycloak",
    )
    .unwrap() else {
        return;
    };
    let k = keycloak_flow("sso_kc_unverified", &admin, false, false, json!({})).await;

    let (session, _) = k.browser_login().await.unwrap();

    assert!(k.rig.authenticate(&session).await.is_ok());
    assert_eq!(k.rig.users_with_email("bob@example.test").await, 0);
    k.finish().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn hd_pinning_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::sso::hd_pinning_keycloak",
    )
    .unwrap() else {
        return;
    };
    let k = keycloak_flow(
        "sso_kc_hd",
        &admin,
        false,
        true,
        json!({"template": {"google": {"hd": "acme.example"}}, "email_trust": "tenant_pinned"}),
    )
    .await;
    k.realm
        .hardcoded_claim("lgw", "hd", "other.example")
        .await
        .unwrap();

    let outcome = k.browser_login().await;

    assert_eq!(
        outcome.unwrap_err(),
        SsoError::Idp(IdpError::IdTokenRejected("hd".to_owned()))
    );
    k.finish().await;
}

const ENTRA_TENANT: &str = "LITELLM_TEST_ENTRA_TENANT_ID";
const ENTRA_CLIENT: &str = "LITELLM_TEST_ENTRA_CLIENT_ID";
const ENTRA_SECRET: &str = "LITELLM_TEST_ENTRA_CLIENT_SECRET";
const ENTRA_MIN_GROUPS: &str = "LITELLM_TEST_ENTRA_EXPECT_MIN_GROUPS";
const NETWORK: &str = "LITELLM_TEST_NETWORK";

fn entra_row_and_config(
    tenant: &str,
    client: &str,
    issuer_tenant: &str,
) -> (ProviderRow, OidcConfig) {
    use litellm_domain::identity::provider::{ClaimMap, EmailTrust, OidcTemplate};
    let row = crate::infra_identity::webhook::provider_row(ProviderKind::Oidc);
    let cfg = OidcConfig {
        template: OidcTemplate::Microsoft {
            tenant_id: tenant.to_owned(),
            graph_groups: true,
        },
        issuer: Url::parse(&format!(
            "https://login.microsoftonline.com/{issuer_tenant}/v2.0"
        ))
        .unwrap(),
        client_id: client.to_owned(),
        scopes: vec!["openid".to_owned(), "email".to_owned()],
        email_trust: EmailTrust::TenantPinned,
        claim_map: ClaimMap::default(),
        allowed_email_domains: Vec::new(),
        required_groups: Vec::new(),
        end_session_endpoint: None,
    };
    (row, cfg)
}

#[tokio::test]
async fn entra_tid_pinning() {
    let Some(vars) = litellm_test_suite::live::require(
        "app::identity::sso::entra_tid_pinning",
        &[ENTRA_TENANT, ENTRA_CLIENT, NETWORK],
    )
    .unwrap() else {
        return;
    };
    let client = OpenIdClient::new(HttpClients::new(HttpConfig::default()).unwrap());
    let (row, cfg) = entra_row_and_config(
        &vars[ENTRA_TENANT],
        &vars[ENTRA_CLIENT],
        &vars[ENTRA_TENANT],
    );
    let begun = client.begin(&row, &cfg, &callback_url()).await.unwrap();
    assert_eq!(
        begun.authorize_url.host_str(),
        Some("login.microsoftonline.com")
    );
    assert!(begun.authorize_url.path().contains(&vars[ENTRA_TENANT]));

    let (row, cfg) = entra_row_and_config(&vars[ENTRA_TENANT], &vars[ENTRA_CLIENT], "common");
    let refused = client.begin(&row, &cfg, &callback_url()).await;
    assert_eq!(
        refused.unwrap_err(),
        IdpError::Discovery,
        "the multi-tenant discovery document names a placeholder issuer, never the tenant's"
    );
}

#[tokio::test]
async fn entra_group_overage_falls_back_to_graph() {
    const CODE: &str = "LITELLM_TEST_ENTRA_AUTH_CODE";
    const VERIFIER: &str = "LITELLM_TEST_ENTRA_PKCE_VERIFIER";
    const NONCE: &str = "LITELLM_TEST_ENTRA_NONCE";
    let Some(vars) = litellm_test_suite::live::require(
        "app::identity::sso::entra_group_overage_falls_back_to_graph",
        &[
            ENTRA_TENANT,
            ENTRA_CLIENT,
            ENTRA_SECRET,
            CODE,
            VERIFIER,
            NONCE,
            ENTRA_MIN_GROUPS,
            NETWORK,
        ],
    )
    .unwrap() else {
        return;
    };
    let client = OpenIdClient::new(HttpClients::new(HttpConfig::default()).unwrap());
    let (row, cfg) = entra_row_and_config(
        &vars[ENTRA_TENANT],
        &vars[ENTRA_CLIENT],
        &vars[ENTRA_TENANT],
    );
    let nonce = SecretValue::new(vars[NONCE].clone());

    let assertion = client
        .complete(
            &row,
            &cfg,
            Some(&SecretValue::new(vars[ENTRA_SECRET].clone())),
            OidcExchange {
                code: SecretValue::new(vars[CODE].clone()),
                pkce_verifier: SecretValue::new(vars[VERIFIER].clone()),
                nonce: &nonce,
                redirect_uri: &callback_url(),
            },
        )
        .await
        .unwrap()
        .assertion;

    let expected: usize = vars[ENTRA_MIN_GROUPS].parse().unwrap();
    assert!(
        assertion.groups.len() >= expected,
        "{} groups, expected at least {expected}",
        assertion.groups.len()
    );
}

fn saml_acs_of(provider: IdentityProviderId) -> String {
    format!("https://gw.example.test/auth/v1/saml/{provider}/acs")
}

fn saml_config(keys: &[&IdpKey], extra: Value) -> Value {
    let mut config = json!({
        "idp_metadata_xml": metadata_xml(keys),
        "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": SP_ENTITY,
        "max_issue_delay_s": 300,
        "attribute_map": {"email": "email", "display_name": "displayName", "groups": "groups"},
    });
    if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    config
}

fn sp_keypair(key: &IdpKey) -> SpKeypair {
    SpKeypair::validated(SecretValue::new(key.key_pem.clone()), key.cert_pem.clone()).unwrap()
}

struct SamlRig {
    rig: Rig<NoSsoWebhook>,
    sso: TestSso,
    client: RedisClient,
    provider: IdentityProviderId,
}

impl SamlRig {
    async fn new(case: &str) -> SamlRig {
        SamlRig::with(case, json!({}), None).await
    }

    async fn with(case: &str, extra: Value, sp_keys: Option<SpKeys>) -> SamlRig {
        let rig = rig(case).await;
        rig.grant(&["saml_sso", "org_idp"], json!({})).await;
        let client = connect(&rig._redis).await;
        let sso = build_sso_with(
            &rig,
            Url::parse("https://unused.example.test/").unwrap(),
            None,
            SamlSecrets(sp_keys),
            client.clone(),
        )
        .await;
        let provider = rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], extra),
                Role::OrgAdmin,
            )
            .await;
        SamlRig {
            rig,
            sso,
            client,
            provider,
        }
    }

    fn now(&self) -> jiff::Timestamp {
        use litellm_ports::clock::Clock;
        self.rig.fx.clock.now()
    }

    fn spec(&self) -> Spec {
        self.spec_for(self.provider)
    }

    /// A login response addressed to the ACS of `provider`.
    fn spec_for(&self, provider: IdentityProviderId) -> Spec {
        let acs = saml_acs_of(provider);
        Spec {
            destination: Some(acs.clone()),
            recipient: Some(acs),
            ..Spec::at(self.now())
        }
    }

    async fn post(
        &self,
        sso: &TestSso,
        spec: &Spec,
        relay_state: Option<&str>,
        binding: Option<&SecretValue>,
    ) -> Result<(IssuedSession, String), SsoError> {
        sso.saml_acs(
            self.provider,
            SecretValue::new(spec.b64(rsa_key())),
            relay_state,
            binding,
            &ctx(),
        )
        .await
    }

    async fn solicited(&self, return_to: Option<&str>) -> (String, Spec, SecretValue) {
        let started = self
            .sso
            .saml_start(self.provider, return_to, &ctx())
            .await
            .unwrap();
        let id = started
            .redirect_url
            .query_pairs()
            .find(|(k, _)| k == "RelayState")
            .unwrap()
            .1
            .into_owned();
        let spec = Spec {
            in_response_to: Some(id.clone()),
            ..self.spec()
        };
        (id, spec, started.binding)
    }
}

fn refusal(error: SsoError) -> SamlRejection {
    match error {
        SsoError::Saml(rejection) => rejection,
        other => panic!("expected a saml refusal, got {other:?}"),
    }
}

#[tokio::test]
async fn saml_end_to_end_with_sp_signed_authn_request() {
    bounded(async {
        let sp_keys = SpKeys {
            current: sp_keypair(second_rsa_key()),
            next: Some(sp_keypair(rsa_key())),
        };
        let s = SamlRig::with(
            "sso_saml_e2e",
            json!({"authn_requests_signed": true}),
            Some(sp_keys),
        )
        .await;
        let users = s.rig.users().await;

        let started = s
            .sso
            .saml_start(s.provider, Some("/ui/keys?tab=1"), &ctx())
            .await
            .unwrap();
        let binding = started.binding.clone();
        let query: std::collections::BTreeMap<String, String> =
            started.redirect_url.query_pairs().into_owned().collect();
        assert!(query.contains_key("Signature") && query.contains_key("SigAlg"));
        let id = query["RelayState"].clone();
        let spec = Spec {
            in_response_to: Some(id.clone()),
            ..s.spec()
        };

        let (session, return_to) = s
            .post(&s.sso, &spec, Some(&id), Some(&binding))
            .await
            .unwrap();

        assert_eq!(return_to, "/ui/keys?tab=1");
        assert!(s.rig.authenticate(&session).await.unwrap().is_empty());
        assert_eq!(s.rig.users().await, users + 1);
        let metadata = s.sso.saml_metadata(s.provider).await.unwrap();
        assert!(metadata.contains(&second_rsa_key().cert_b64()));
        assert!(
            metadata.contains(&rsa_key().cert_b64()),
            "the rotation certificate is published"
        );
        assert!(metadata.contains("AuthnRequestsSigned=\"true\""));

        let again = s.post(&s.sso, &spec, Some(&id), Some(&binding)).await;
        assert_eq!(
            refusal(again.unwrap_err()),
            SamlRejection::InResponseTo,
            "the request id is spent"
        );
    })
    .await;
}

#[tokio::test]
async fn saml_replay_rejected_across_two_instances() {
    bounded(async {
        let s = SamlRig::with(
            "sso_saml_replay",
            json!({"allow_idp_initiated": true}),
            None,
        )
        .await;
        let second = build_sso_with(
            &s.rig,
            Url::parse("https://unused.example.test/").unwrap(),
            None,
            SamlSecrets(None),
            connect(&s.rig._redis).await,
        )
        .await;
        let spec = Spec {
            assertion_id: "_replayed-assertion".to_owned(),
            ..s.spec().unsolicited()
        };

        s.post(&s.sso, &spec, None, None).await.unwrap();
        let replay = s.post(&second, &spec, None, None).await;
        assert_eq!(refusal(replay.unwrap_err()), SamlRejection::Replay);

        let fresh = Spec {
            assertion_id: "_after-the-cache-went-away".to_owned(),
            response_id: "_resp-after".to_owned(),
            ..s.spec().unsolicited()
        };
        kill_client(&s.rig._redis, s.client.connection_id().await.unwrap())
            .await
            .unwrap();
        let down = s.post(&s.sso, &fresh, None, None).await;
        assert_eq!(
            refusal(down.unwrap_err()),
            SamlRejection::ReplayCacheUnavailable,
            "an unknown replay answer is a refusal"
        );
    })
    .await;
}

#[tokio::test]
async fn the_same_assertion_id_at_two_providers_is_not_a_replay() {
    bounded(async {
        let s = SamlRig::with(
            "sso_saml_replay_scope",
            json!({"allow_idp_initiated": true}),
            None,
        )
        .await;
        let other = s
            .rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({"allow_idp_initiated": true})),
                Role::OrgAdmin,
            )
            .await;
        let spec = Spec {
            assertion_id: "_shared-id".to_owned(),
            ..s.spec().unsolicited()
        };
        s.post(&s.sso, &spec, None, None).await.unwrap();
        let other_user = Spec {
            name_id: "bob@acme.example".to_owned(),
            assertion_id: spec.assertion_id.clone(),
            ..s.spec_for(other).unsolicited()
        };
        let elsewhere = s
            .sso
            .saml_acs(
                other,
                SecretValue::new(other_user.b64(rsa_key())),
                None,
                None,
                &ctx(),
            )
            .await;
        assert!(elsewhere.is_ok(), "{elsewhere:?}");
    })
    .await;
}

#[tokio::test]
async fn idp_initiated_off_by_default() {
    bounded(async {
        let s = SamlRig::new("sso_saml_unsolicited").await;
        let unsolicited = Spec {
            assertion_id: "_idp-initiated".to_owned(),
            ..s.spec().unsolicited()
        };
        let refused = s.post(&s.sso, &unsolicited, None, None).await;
        assert_eq!(
            refusal(refused.unwrap_err()),
            SamlRejection::UnsolicitedNotAllowed
        );

        let (_, answering, binding) = s.solicited(None).await;
        let wrong_state = s
            .post(
                &s.sso,
                &answering,
                Some("unknown-relay-state"),
                Some(&binding),
            )
            .await;
        assert_eq!(
            refusal(wrong_state.unwrap_err()),
            SamlRejection::InResponseTo,
            "an answer to a request this gateway does not know"
        );
        let allowing = SamlRig::with(
            "sso_saml_unsolicited_on",
            json!({"allow_idp_initiated": true}),
            None,
        )
        .await;
        let unsolicited = Spec {
            assertion_id: "_idp-initiated".to_owned(),
            ..allowing.spec().unsolicited()
        };
        let ok = allowing.post(&allowing.sso, &unsolicited, None, None).await;
        assert!(ok.is_ok(), "{ok:?}");
        let replay = allowing.post(&allowing.sso, &unsolicited, None, None).await;
        assert_eq!(refusal(replay.unwrap_err()), SamlRejection::Replay);
    })
    .await;
}

#[tokio::test]
async fn a_request_started_for_another_provider_is_refused() {
    bounded(async {
        let s = SamlRig::new("sso_saml_other_provider").await;
        let other = s
            .rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({})),
                Role::OrgAdmin,
            )
            .await;
        let (id, spec, binding) = s.solicited(None).await;
        let outcome = s
            .sso
            .saml_acs(
                other,
                SecretValue::new(spec.b64(rsa_key())),
                Some(&id),
                Some(&binding),
                &ctx(),
            )
            .await;
        assert_eq!(refusal(outcome.unwrap_err()), SamlRejection::InResponseTo);
        let spent = s.post(&s.sso, &spec, Some(&id), Some(&binding)).await;
        assert!(
            spent.is_err(),
            "the parked request was taken by the first attempt"
        );
    })
    .await;
}

#[tokio::test]
async fn non_success_status_rejected() {
    bounded(async {
        let s = SamlRig::new("sso_saml_status").await;
        let users = s.rig.users().await;
        let (id, spec, binding) = s.solicited(None).await;
        let denied = Spec {
            status: "urn:oasis:names:tc:SAML:2.0:status:AuthnFailed".to_owned(),
            omit_assertion: true,
            sign: Sign::Response,
            ..spec
        };
        let outcome = s.post(&s.sso, &denied, Some(&id), Some(&binding)).await;
        assert_eq!(
            refusal(outcome.unwrap_err()),
            SamlRejection::Status("urn:oasis:names:tc:SAML:2.0:status:AuthnFailed".to_owned())
        );
        assert_eq!(s.rig.users().await, users);
    })
    .await;
}

#[tokio::test]
async fn the_error_a_browser_sees_names_no_reason() {
    bounded(async {
        let s = SamlRig::new("sso_saml_uniform").await;
        let (id, spec, binding) = s.solicited(None).await;
        let tampered = Spec {
            audience: Some("https://elsewhere.example".to_owned()),
            ..spec
        };
        let error = s
            .post(&s.sso, &tampered, Some(&id), Some(&binding))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "saml login refused");
        assert!(!format!("{error}").contains("udience"));
        let unsigned = s
            .sso
            .saml_acs(s.provider, SecretValue::new("###"), None, None, &ctx())
            .await
            .unwrap_err();
        assert_eq!(unsigned.to_string(), "saml login refused");
        for bad_return in ["//evil.example", "https://evil.example", "/ok\\evil"] {
            let outcome = s.sso.saml_start(s.provider, Some(bad_return), &ctx()).await;
            assert_eq!(
                outcome.unwrap_err(),
                SsoError::InvalidReturnTo,
                "{bad_return}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn saml_requires_the_licensed_features() {
    bounded(async {
        let rig = rig("sso_saml_license").await;
        let client = connect(&rig._redis).await;
        let sso = build_sso_with(
            &rig,
            Url::parse("https://unused.example.test/").unwrap(),
            None,
            SamlSecrets(None),
            client,
        )
        .await;
        let platform = rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({})),
                Role::OrgAdmin,
            )
            .await;
        let org_provider = rig
            .provider(
                Some(rig.org()),
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({})),
                Role::OrgAdmin,
            )
            .await;
        for entry in [platform, org_provider] {
            assert_eq!(
                sso.saml_start(entry, None, &ctx()).await.unwrap_err(),
                SsoError::LicenseRequired(FeatureId::SamlSso)
            );
            assert_eq!(
                sso.saml_metadata(entry).await.unwrap_err(),
                SsoError::LicenseRequired(FeatureId::SamlSso)
            );
        }
        let license = rig.grant(&["saml_sso"], json!({})).await;
        assert!(sso.saml_start(platform, None, &ctx()).await.is_ok());
        assert_eq!(
            sso.saml_start(org_provider, None, &ctx())
                .await
                .unwrap_err(),
            SsoError::LicenseRequired(FeatureId::OrgIdp)
        );
        rig.service.remove(&rig.fx.h.root, license).await.unwrap();
        rig.evaluator.evaluate_once().await.unwrap();
        let spec = Spec::at(litellm_ports::clock::Clock::now(&rig.fx.clock));
        let blocked = sso
            .saml_acs(
                platform,
                SecretValue::new(spec.b64(rsa_key())),
                None,
                None,
                &ctx(),
            )
            .await;
        assert_eq!(
            blocked.unwrap_err(),
            SsoError::LicenseRequired(FeatureId::SamlSso)
        );
        let oidc_only = sso.oidc_start(platform, None, &ctx()).await;
        assert_eq!(oidc_only.unwrap_err(), SsoError::UnknownProvider);
        let unknown = IdentityProviderId::new(ulid::Ulid::new());
        assert_eq!(
            sso.saml_start(unknown, None, &ctx()).await.unwrap_err(),
            SsoError::UnknownProvider
        );
    })
    .await;
}

#[tokio::test]
async fn saml_email_trusted_only_when_covered_by_signature() {
    bounded(async {
        let s = SamlRig::new("sso_saml_email_trust").await;
        let org_provider = s
            .rig
            .provider(
                Some(s.rig.org()),
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({})),
                Role::OrgAdmin,
            )
            .await;
        s.rig.verify_domain("acme.example", s.rig.org()).await;
        let cfg = saml_cfg_of(&saml_config(&[rsa_key()], json!({})));
        let extracted = ExtractedAssertion {
            name_id: "alice@acme.example".to_owned(),
            name_id_format: Some(
                "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress".to_owned(),
            ),
            attributes: Default::default(),
        };
        let users = s.rig.users().await;

        let uncovered = to_verified_assertion(org_provider, &cfg, &extracted, false);
        assert_eq!(uncovered.email_verified, None);
        assert_eq!(
            s.rig.complete(uncovered).await,
            Err(LoginFailure::Denied(LoginDenied::EmailUntrusted))
        );
        assert_eq!(s.rig.users().await, users);

        let covered = to_verified_assertion(org_provider, &cfg, &extracted, true);
        assert_eq!(covered.email_verified, Some(true));
        assert!(s.rig.complete(covered).await.is_ok());
        assert_eq!(s.rig.users().await, users + 1);
    })
    .await;
}

fn saml_cfg_of(json: &Value) -> litellm_domain::identity::provider::SamlConfig {
    use litellm_domain::identity::provider::{ProviderConfig, ProviderScope, validate_config};
    let Ok(ProviderConfig::Saml(cfg)) =
        validate_config(ProviderKind::Saml, ProviderScope::Platform, json)
    else {
        panic!("saml config must validate");
    };
    cfg
}

#[tokio::test]
async fn saml_org_jit_still_requires_verified_domain() {
    bounded(async {
        let s = SamlRig::new("sso_saml_org_domain").await;
        let org_provider = s
            .rig
            .provider(
                Some(s.rig.org()),
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({"allow_idp_initiated": true})),
                Role::OrgAdmin,
            )
            .await;
        let other = s.rig.fx.h.org("other").await;
        s.rig.pending_domain("pending.example", s.rig.org()).await;
        s.rig.verify_domain("other.example", other).await;
        let users = s.rig.users().await;
        let post = |spec: Spec| {
            let sso = &s.sso;
            async move {
                sso.saml_acs(
                    org_provider,
                    SecretValue::new(spec.b64(rsa_key())),
                    None,
                    None,
                    &ctx(),
                )
                .await
            }
        };

        let pending = post(Spec {
            assertion_id: "_pending".to_owned(),
            name_id: "alice@pending.example".to_owned(),
            ..s.spec_for(org_provider).unsolicited()
        })
        .await;
        let foreign = post(Spec {
            assertion_id: "_foreign".to_owned(),
            name_id: "mallory@other.example".to_owned(),
            ..s.spec_for(org_provider).unsolicited()
        })
        .await;
        assert_eq!(pending.unwrap_err(), SsoError::Refused);
        assert_eq!(foreign.unwrap_err(), SsoError::Refused);
        assert_eq!(s.rig.users().await, users);

        let extracted = ExtractedAssertion {
            name_id: "alice@pending.example".to_owned(),
            name_id_format: Some(
                "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress".to_owned(),
            ),
            attributes: Default::default(),
        };
        let cfg = saml_cfg_of(&saml_config(&[rsa_key()], json!({})));
        let exact = s
            .rig
            .complete(to_verified_assertion(org_provider, &cfg, &extracted, true))
            .await;
        assert_eq!(
            exact,
            Err(LoginFailure::Denied(LoginDenied::NotProvisioned))
        );

        s.rig.verify_domain("acme.example", s.rig.org()).await;
        let verified = post(Spec {
            assertion_id: "_verified".to_owned(),
            ..s.spec_for(org_provider).unsolicited()
        })
        .await;
        assert!(verified.is_ok(), "{verified:?}");
        assert_eq!(s.rig.users().await, users + 1);
    })
    .await;
}

#[tokio::test]
async fn saml_email_in_use_does_not_auto_link() {
    bounded(async {
        let s = SamlRig::with(
            "sso_saml_email_in_use",
            json!({"allow_idp_initiated": true}),
            None,
        )
        .await;
        let first = Spec {
            assertion_id: "_first".to_owned(),
            ..s.spec().unsolicited()
        };
        s.post(&s.sso, &first, None, None).await.unwrap();
        let existing = s.rig.user_id("alice@acme.example").await;
        let other_provider = s
            .rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({"allow_idp_initiated": true})),
                Role::OrgAdmin,
            )
            .await;
        let (users, identities) = (s.rig.users().await, s.rig.identities().await);

        let clash = Spec {
            assertion_id: "_second".to_owned(),
            name_id: "alice@acme.example".to_owned(),
            ..s.spec_for(other_provider).unsolicited()
        };
        let outcome = s
            .sso
            .saml_acs(
                other_provider,
                SecretValue::new(clash.b64(rsa_key())),
                None,
                None,
                &ctx(),
            )
            .await;

        assert_eq!(outcome.unwrap_err(), SsoError::Refused);
        assert_eq!(s.rig.users().await, users);
        assert_eq!(s.rig.identities().await, identities);
        assert_eq!(s.rig.user_id("alice@acme.example").await, existing);
    })
    .await;
}

#[tokio::test]
async fn saml_email_normalized_by_domain_function() {
    bounded(async {
        let s = SamlRig::with(
            "sso_saml_email_norm",
            json!({"allow_idp_initiated": true}),
            None,
        )
        .await;
        let first = Spec {
            assertion_id: "_first".to_owned(),
            ..s.spec().unsolicited()
        };
        s.post(&s.sso, &first, None, None).await.unwrap();
        let other_provider = s
            .rig
            .provider(
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({"allow_idp_initiated": true})),
                Role::OrgAdmin,
            )
            .await;
        let users = s.rig.users().await;

        let shouting = Spec {
            assertion_id: "_shouting".to_owned(),
            name_id: "  ALICE@Acme.Example ".to_owned(),
            ..s.spec_for(other_provider).unsolicited()
        };
        let outcome = s
            .sso
            .saml_acs(
                other_provider,
                SecretValue::new(shouting.b64(rsa_key())),
                None,
                None,
                &ctx(),
            )
            .await;

        assert_eq!(
            outcome.unwrap_err(),
            SsoError::Refused,
            "the same address, spelled differently"
        );
        assert_eq!(s.rig.users().await, users);
        assert_eq!(s.rig.users_with_email("alice@acme.example").await, 1);
    })
    .await;
}

#[tokio::test]
async fn saml_login_consumes_an_invitation_only_for_the_inviting_orgs_verified_domain() {
    bounded(async {
        let s = SamlRig::new("sso_saml_invitation").await;
        let org_provider = s
            .rig
            .provider(
                Some(s.rig.org()),
                ProviderKind::Saml,
                saml_config(&[rsa_key()], json!({"allow_idp_initiated": true})),
                Role::OrgAdmin,
            )
            .await;
        s.rig.verify_domain("acme.example", s.rig.org()).await;
        let invitation = s
            .rig
            .invite(
                "alice@acme.example",
                s.rig.org(),
                Some(s.rig.team()),
                "member",
                3600,
            )
            .await;

        let spec = Spec {
            assertion_id: "_invited".to_owned(),
            ..s.spec_for(org_provider).unsolicited()
        };
        let (session, _) = s
            .sso
            .saml_acs(
                org_provider,
                SecretValue::new(spec.b64(rsa_key())),
                None,
                None,
                &ctx(),
            )
            .await
            .unwrap();

        assert!(s.rig.accepted(invitation).await);
        let member = s.rig.user_id("alice@acme.example").await;
        assert_eq!(
            s.rig.memberships(member).await,
            vec![("member".to_owned(), Some(s.rig.team().ulid()), false)]
        );
        assert!(s.rig.authenticate(&session).await.is_ok());
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn saml_end_to_end_keycloak() {
    let Some(admin) = litellm_test_suite::keycloak::KeycloakAdmin::connect(
        "app::identity::sso::saml_end_to_end_keycloak",
    )
    .unwrap() else {
        return;
    };
    use litellm_test_suite::browser::{Browser, saml_post_form};
    use litellm_test_suite::keycloak::{SamlClientSpec, UserSpec};
    let provider_id = IdentityProviderId::new(ulid::Ulid::new());
    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .saml_client(SamlClientSpec {
            entity_id: SP_ENTITY.to_owned(),
            acs_url: saml_acs_of(provider_id).parse().unwrap(),
            sign_document: true,
            sign_assertions: true,
            signature_algorithm: "RSA_SHA256",
            encrypt_assertions: false,
        })
        .await
        .unwrap();
    realm
        .user(UserSpec {
            username: "bob".to_owned(),
            email: "bob@example.test".to_owned(),
            email_verified: true,
            password: SecretValue::new("bob-pw-1"),
            groups: Vec::new(),
            attributes: Default::default(),
        })
        .await
        .unwrap();
    let case = "sso_saml_keycloak";
    let s = bounded(async {
        let rig = rig(case).await;
        rig.grant(&["saml_sso"], json!({})).await;
        let client_conn = connect(&rig._redis).await;
        let sso = build_sso_with(
            &rig,
            Url::parse("https://unused.example.test/").unwrap(),
            None,
            SamlSecrets(None),
            client_conn.clone(),
        )
        .await;
        let provider = rig
            .provider_as(
                provider_id,
                None,
                ProviderKind::Saml,
                json!({
                    "idp_metadata_xml": client.idp_metadata_xml,
                    "idp_entity_id": realm.issuer.as_str(),
                    "sp_entity_id": SP_ENTITY,
                    "max_issue_delay_s": 300,
                }),
                Role::OrgAdmin,
            )
            .await;
        SamlRig {
            rig,
            sso,
            client: client_conn,
            provider,
        }
    })
    .await;

    let started = s
        .sso
        .saml_start(s.provider, Some("/ui/keys"), &ctx())
        .await
        .unwrap();
    let url = started.redirect_url.clone();
    let relay = url
        .query_pairs()
        .find(|(k, _)| k == "RelayState")
        .unwrap()
        .1
        .into_owned();
    let mut browser = Browser::new(vec!["127.0.0.0/8".parse().unwrap()]).unwrap();
    let first = browser.get(&url).await.unwrap();
    let login_page = browser.follow(first, |_| false).await.unwrap();
    let done = browser
        .keycloak_login(&login_page, "bob", &SecretValue::new("bob-pw-1"))
        .await
        .unwrap();
    let post = saml_post_form(&done).unwrap();
    let (session, return_to) = s
        .sso
        .saml_acs(
            s.provider,
            SecretValue::new(post.saml_response),
            Some(&relay),
            Some(&started.binding),
            &ctx(),
        )
        .await
        .unwrap();
    assert_eq!(return_to, "/ui/keys");
    assert!(s.rig.authenticate(&session).await.is_ok());
    realm.delete().await.unwrap();
}

#[tokio::test]
async fn saml_acs_needs_the_binding_of_the_browser_that_started_the_login() {
    bounded(async {
        let s = SamlRig::new("sso_saml_binding").await;
        let users = s.rig.users().await;
        for (case, given) in [
            ("missing", None),
            ("wrong", Some(SecretValue::new("another-browsers-secret"))),
        ] {
            let (id, spec, _) = s.solicited(Some("/ui")).await;
            let outcome = s.post(&s.sso, &spec, Some(&id), given.as_ref()).await;
            assert_eq!(
                refusal(outcome.unwrap_err()),
                SamlRejection::BindingMismatch,
                "{case}"
            );
            assert_eq!(s.rig.users().await, users, "{case}");
        }

        let (id, spec, binding) = s.solicited(Some("/ui")).await;
        let tampered = Spec {
            audience: Some("https://elsewhere.example".to_owned()),
            ..spec.clone()
        };
        let before_verification = s.post(&s.sso, &tampered, Some(&id), None).await;
        assert_eq!(
            refusal(before_verification.unwrap_err()),
            SamlRejection::BindingMismatch,
            "the binding is checked before the response is verified"
        );

        let (id, spec, binding_ok) = s.solicited(Some("/ui")).await;
        let (session, return_to) = s
            .post(&s.sso, &spec, Some(&id), Some(&binding_ok))
            .await
            .unwrap();
        assert_eq!(return_to, "/ui");
        assert!(s.rig.authenticate(&session).await.is_ok());
        assert!(binding.expose().len() >= 43);
        assert_ne!(binding.expose(), binding_ok.expose());
    })
    .await;
}

#[tokio::test]
async fn the_default_return_path_is_configurable_and_same_origin_only() {
    bounded(async {
        let s = SsoRig::new("sso_default_return_to").await;
        let rebuilt = || build_sso(&s.rig, s.idp.issuer(), None);

        for bad in ["https://evil.example/", "//evil.example/", "evil", ""] {
            assert_eq!(
                rebuilt().await.with_default_return_to(bad).err(),
                Some(SsoError::InvalidReturnTo),
                "{bad:?}"
            );
        }

        let sso = rebuilt().await.with_default_return_to("/ui/home").unwrap();
        let started = sso.oidc_start(s.provider, None, &ctx()).await.unwrap();
        let back = s.idp.authorize(&started.authorize_url, &alice()).unwrap();
        let (_, location) = sso
            .oidc_callback(
                &FakeIdp::state_of(&back).unwrap(),
                SecretValue::new(FakeIdp::code_of(&back).unwrap()),
                &started.binding,
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(location, "/ui/home");
    })
    .await;
}

#[derive(Clone, Default)]
struct Captured(Arc<std::sync::Mutex<Vec<LoginCapture>>>);

impl LoginCaptureSink for Captured {
    fn capture<'a>(&'a self, login: LoginCapture) -> BoxFuture<'a, ()> {
        Box::pin(async move { self.0.lock().unwrap().push(login) })
    }
}

#[tokio::test]
async fn completed_oidc_login_hands_the_idp_tokens_to_the_capture_sink() {
    bounded(async {
        let s = SsoRig::new("sso_login_capture").await;
        let captured = Captured::default();
        let s = SsoRig {
            sso: s.sso.with_login_capture(Arc::new(captured.clone())),
            ..s
        };
        let bad = s
            .minted(Mint::default().claim("aud", json!("someone-else")))
            .await;
        assert!(bad.is_err());
        assert!(
            captured.0.lock().unwrap().is_empty(),
            "a refused login captures nothing"
        );

        s.idp.set_mint(Mint::default());
        s.login(&alice()).await.unwrap();
        let seen = captured.0.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].provider, s.provider);
        let parts = seen[0].tokens.id_token.expose().split('.').count();
        assert_eq!(parts, 3, "the verified id token itself is kept");
        assert!(seen[0].tokens.expires_at > jiff::Timestamp::now());
        let again = s.login(&alice()).await.unwrap();
        let seen = captured.0.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].user, seen[1].user, "the same account both times");
        drop(again);
    })
    .await;
}

const ENROLL_TENANT: &str = "tenant-1";
const ENROLL_ISSUER: &str = "https://login.microsoftonline.com/tenant-1/v2.0";

/// A user of the fake provider whose id token carries the Microsoft tenant and, when given,
/// the person's object id.
fn entra_user(sub: &str, email: &str, oid: Option<&str>) -> FakeUser {
    let mut user = FakeUser::new(sub, email);
    user.extra.insert("tid".to_owned(), json!(ENROLL_TENANT));
    if let Some(oid) = oid {
        user.extra.insert("oid".to_owned(), json!(oid));
    }
    user
}

/// Design A.3.7 "agent subject enrollment" and §8.23.7: the enrollment of `verified_subjects`
/// hangs on the OIDC login flow. A completed interactive login at an organization's Microsoft
/// provider pinned to one tenant records (tenant issuer, tenant, oid) as a `human` subject of the
/// user who signed in, through the production sink (`PgAgentIdentityRepo`, as `identity_wiring`
/// installs it). A login without `oid`, or at a provider that is not a tenant-pinned Microsoft
/// one, enrolls nobody, and a second account presenting the same `oid` does not take it over.
#[tokio::test]
async fn a_tenant_pinned_microsoft_login_enrolls_the_person_as_a_verified_subject_and_other_logins_enroll_nobody()
 {
    use litellm_infra_postgres::agent_identities::PgAgentIdentityRepo;
    use litellm_ports::agent_identity::AgentIdentityRepo;
    bounded(async {
        let s = SsoRig::new("sso_verified_subject_enrollment").await;
        let repo = PgAgentIdentityRepo::admin(&s.rig.fx.h.pools);
        let s = SsoRig {
            sso: s.sso.with_verified_subjects(Arc::new(repo.clone())),
            ..s
        };
        let microsoft = s
            .rig
            .provider(
                Some(s.rig.org()),
                ProviderKind::Oidc,
                oidc_config(json!({
                    "template": {"microsoft": {"tenant_id": ENROLL_TENANT}},
                    "issuer": ENROLL_ISSUER,
                    "client_id": CLIENT_ID,
                    "email_trust": "tenant_pinned",
                })),
                Role::OrgAdmin,
            )
            .await;
        s.rig.verify_domain("example.test", s.rig.org()).await;
        let _license: LicenseId = s.rig.grant(&["org_idp"], json!({})).await;
        let enrolled = |oid: &'static str| {
            let repo = repo.clone();
            async move {
                repo.verified_subject(ENROLL_ISSUER, ENROLL_TENANT, oid)
                    .await
                    .unwrap()
            }
        };

        // A login that carries no object id enrolls nobody.
        s.login_at(
            microsoft,
            &entra_user("sub-no-oid", "nooid@example.test", None),
        )
        .await
        .unwrap();
        assert_eq!(
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM verified_subjects"#)
                .fetch_one(&s.rig.fx.h.pool)
                .await
                .unwrap(),
            0,
            "an assertion without oid is not enrolled"
        );

        // The generic platform provider passes the same claims through and enrolls nobody.
        s.login(&entra_user("sub-generic", "generic@example.test", Some("human-oid")))
            .await
            .unwrap();
        assert!(
            !enrolled("human-oid").await,
            "only a tenant-pinned Microsoft provider enrolls"
        );

        // The tenant-pinned Microsoft login enrolls the person who signed in.
        s.login_at(
            microsoft,
            &entra_user("sub-first", "first@example.test", Some("human-oid")),
        )
        .await
        .unwrap();
        assert!(enrolled("human-oid").await);
        let first = s.rig.user_id_by_subject("sub-first").await;
        let owner =
            sqlx::query_scalar!("SELECT user_id FROM verified_subjects WHERE oid = 'human-oid'")
                .fetch_one(&s.rig.fx.h.pool)
                .await
                .unwrap();
        assert_eq!(owner, Some(to_uuid(first.ulid())));
        assert!(
            !repo
                .verified_subject(ENROLL_ISSUER, "tenant-2", "human-oid")
                .await
                .unwrap(),
            "the subject is enrolled for its own tenant only"
        );

        // Another account arriving with the same object id does not take the subject over.
        s.login_at(
            microsoft,
            &entra_user("sub-second", "second@example.test", Some("human-oid")),
        )
        .await
        .unwrap();
        let owner =
            sqlx::query_scalar!("SELECT user_id FROM verified_subjects WHERE oid = 'human-oid'")
                .fetch_one(&s.rig.fx.h.pool)
                .await
                .unwrap();
        assert_eq!(
            owner,
            Some(to_uuid(first.ulid())),
            "the first account keeps the object id"
        );
    })
    .await;
}
