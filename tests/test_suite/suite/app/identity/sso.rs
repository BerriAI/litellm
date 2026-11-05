//! Browser single sign-on with OpenID Connect (plan Task 20, design §8.21.4): the flow around
//! the protocol client, over PostgreSQL, Redis and a scripted local provider. The live Keycloak
//! and Entra variants follow at the end and are skipped without their environment.

use std::sync::Arc;

use litellm_app::UlidGen;
use litellm_app::identity::login::{LoginOrchestrator, NoSsoWebhook};
use litellm_app::identity::sso::{OidcStarted, Sso, SsoError};
use litellm_domain::authz::Role;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::{OidcConfig, ProviderKind};
use litellm_domain::ids::{IdentityProviderId, LicenseId};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::{OidcSettings, OpenIdClient};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisFlowStore, RedisSessionStore};
use litellm_ports::identity::{
    IdentityRepo, IdpError, OidcBegin, OidcClient, OidcCredentials, OidcExchange, ProviderRow,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::login::{Rig, ctx, oidc_config, rig};
use crate::app::keys::TestClock;
use crate::infra_identity::webhook::loopback_policy;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, FakeUser, Fault, Mint};
use litellm_app::identity::sessions::IssuedSession;

const CLIENT_ID: &str = "gateway";

fn callback_url() -> Url {
    Url::parse("https://gw.example.test/auth/v1/oidc/callback").unwrap()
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
    ) -> Result<VerifiedAssertion, IdpError> {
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
    let flows = RedisFlowStore::new(
        connect(&rig._redis).await,
        KeySpace::new(rig._redis.prefix()),
    );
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
async fn the_login_allowlist_covers_single_sign_on() {
    bounded(async {
        let s = SsoRig::new("sso_allowlist").await;
        let started = s.start().await;
        let (mut settings, version) = s.rig.repo.get_auth_settings().await.unwrap();
        settings.login_ip_allowlist = Some(vec!["198.51.100.0/24".parse().unwrap()]);
        s.rig
            .repo
            .update_auth_settings(&super::login::audit(), version, &settings)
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
        .unwrap();

    let expected: usize = vars[ENTRA_MIN_GROUPS].parse().unwrap();
    assert!(
        assertion.groups.len() >= expected,
        "{} groups, expected at least {expected}",
        assertion.groups.len()
    );
}
