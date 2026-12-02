//! `/onboarding/get_token` and `/onboarding/claim_token` (plan Task 28; design §8.23.23; D21,
//! E-T27-2, E-T27-3, E-T26-1): the legacy field names, the error shapes, and the per-source
//! throttle of tokens that do not work.

use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::StatusCode;
use litellm_api_http::onboarding::{OnboardingState, router};
use litellm_app::admin::throttle::{AdminThrottle, AdminThrottleConfig};
use litellm_app::identity::onboarding::{InviteRequest, Onboarding};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::Role;
use litellm_infra_identity::{Argon2Hasher, HibpClient};
use litellm_infra_postgres::invitations::PgInvitationRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{KeySpace, RedisLimiter};
use litellm_infra_secrets::{KeyRing, KeyRingSubkeys};
use litellm_ports::identity::{DeliveryError, InvitationDelivery};
use litellm_ports::secrets::{KekId, KekState, RewrapPhase};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use url::Url;

use super::{
    BASE_URL, Base, PASSWORD, Req, body_json, cookie_named, ctx, edge, header, set_cookies,
};
use crate::support::bounded;

#[derive(Clone, Default)]
pub(super) struct Recording {
    sent: Arc<Mutex<Vec<(String, SecretValue)>>>,
}

impl Recording {
    pub(super) fn link_to(&self, email: &str) -> SecretValue {
        let wanted = email.to_lowercase();
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .rev()
            .find(|(to, _)| *to == wanted)
            .map(|(_, link)| link.clone())
            .unwrap()
    }
}

impl Recording {
    pub(super) fn is_empty(&self) -> bool {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }
}

impl InvitationDelivery for Recording {
    async fn deliver(&self, email: &str, link: SecretValue) -> Result<(), DeliveryError> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((email.to_owned(), link));
        Ok(())
    }
}

fn subkeys() -> KeyRingSubkeys {
    let mut bytes = [0_u8; 32];
    OsRng.fill_bytes(&mut bytes);
    let id = KekId("kek-a".to_owned());
    let ring =
        KeyRing::from_material(id.clone(), SecretValue::new(STANDARD.encode(bytes))).unwrap();
    let state = KekState {
        active: id,
        target: None,
        phase: RewrapPhase::Idle,
    };
    KeyRingSubkeys::new(Arc::new(ring), &state)
}

struct Rig {
    base: Base,
    delivery: Recording,
    app: Router,
    onboarding: Arc<TestOnboarding>,
}

pub(super) type TestOnboarding = Onboarding<
    PgInvitationRepo,
    PgTenancyRepo,
    litellm_infra_postgres::logins::PgLoginRepo,
    Argon2Hasher,
    HibpClient,
    litellm_infra_redis::RedisSessionStore,
    SystemClock,
    litellm_infra_postgres::identity::PgIdentityRepo,
    UlidGen,
    KeyRingSubkeys,
    Recording,
>;

/// The invitation use cases over `base` and the delivery that records every link sent.
pub(super) fn build_onboarding(base: &Base) -> (Arc<TestOnboarding>, Recording) {
    let delivery = Recording::default();
    let onboarding = Arc::new(Onboarding {
        invitations: PgInvitationRepo::new(&base.pools),
        delivery: delivery.clone(),
        tenancy: PgTenancyRepo::new(&base.pools),
        hasher: Argon2Hasher::new(),
        breached: HibpClient::new(&base.http),
        sessions: Arc::clone(&base.sessions),
        subkeys: subkeys(),
        clock: SystemClock,
        ids: UlidGen,
        license: base.license.clone(),
        invite_throttle: Arc::new(AdminThrottle::new(
            Arc::new(RedisLimiter::new(
                base.client.clone(),
                KeySpace::new(base.redis.prefix()),
                std::time::Duration::from_secs(30),
            )),
            AdminThrottleConfig {
                invitation_per_min: 1_000,
                ..AdminThrottleConfig::default()
            },
        )),
        public_base_url: Url::parse(BASE_URL).unwrap(),
    });
    (onboarding, delivery)
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let base = Base::new(case).await;
        let (onboarding, delivery) = build_onboarding(&base);
        let app = router(OnboardingState {
            onboarding: Arc::clone(&onboarding),
            throttle: Arc::new(base.gate()),
            edge: edge(&[], true, None),
        });
        Rig {
            base,
            delivery,
            app,
            onboarding,
        }
    }

    /// The link token the invited address received.
    async fn invite(&self, email: &str) -> String {
        self.onboarding
            .invite(
                &self.base.root,
                InviteRequest {
                    org: self.base.org,
                    team: Some(self.base.team),
                    email: email.to_owned(),
                    role: Role::Member,
                },
            )
            .await
            .unwrap();
        let link = self.delivery.link_to(email);
        Url::parse(link.expose())
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "invite")
            .unwrap()
            .1
            .into_owned()
    }
}

fn token_query(link: &str) -> String {
    format!(
        "/onboarding/get_token?{}",
        url::form_urlencoded::Serializer::new(String::new())
            .append_pair("invite_link", link)
            .finish()
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn legacy_field_names_round_trip() {
    bounded(async {
        let rig = Rig::new("http_onboarding_legacy").await;
        let link = rig.invite("new@example.test").await;

        let got = Req::get(&token_query(&link)).send(&rig.app).await;
        assert_eq!(got.status(), StatusCode::OK);
        assert_eq!(header(&got, "cache-control").as_deref(), Some("no-store"));
        let body = body_json(got).await;
        let token = body["token"].as_str().unwrap().to_owned();
        assert!(body["login_url"].is_string());
        assert!(body["expires_at"].is_string());

        let claimed = Req::post("/onboarding/claim_token")
            .json(&json!({
                "invitation_link": token,
                "user_id": "ignored-legacy-field",
                "password": PASSWORD,
            }))
            .send(&rig.app)
            .await;
        assert_eq!(claimed.status(), StatusCode::OK);
        let session = cookie_named(&claimed, "__Host-litellm_session");
        assert!(session.has("HttpOnly") && session.has("Secure"));
        assert!(!cookie_named(&claimed, "litellm_csrf").has("HttpOnly"));
        assert!(
            rig.base
                .sessions
                .authenticate(&SecretValue::new(session.value), None, None, false, &ctx())
                .await
                .is_ok(),
            "the claim signs the new account in"
        );

        let again = Req::post("/onboarding/claim_token")
            .json(&json!({"invitation_link": token, "password": PASSWORD}))
            .send(&rig.app)
            .await;
        assert!(again.status().is_client_error());
        assert!(set_cookies(&again).is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bad_requests_get_fixed_error_codes() {
    bounded(async {
        let rig = Rig::new("http_onboarding_errors").await;
        let link = rig.invite("new@example.test").await;

        let no_link = Req::get("/onboarding/get_token").send(&rig.app).await;
        assert_eq!(no_link.status(), StatusCode::BAD_REQUEST);
        let unknown = Req::get(&token_query("not-a-link")).send(&rig.app).await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_json(unknown).await, json!({"code": "invalid_token"}));

        let token = body_json(Req::get(&token_query(&link)).send(&rig.app).await).await["token"]
            .as_str()
            .unwrap()
            .to_owned();
        let weak = Req::post("/onboarding/claim_token")
            .json(&json!({"invitation_link": token, "password": "short"}))
            .send(&rig.app)
            .await;
        assert_eq!(weak.status(), StatusCode::BAD_REQUEST);
        let body: Value = body_json(weak).await;
        assert_eq!(body["code"], "password_rejected");

        let form = Req::post("/onboarding/claim_token")
            .raw("application/x-www-form-urlencoded", b"password=x".to_vec())
            .send(&rig.app)
            .await;
        assert_eq!(form.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let forged = Req::post("/onboarding/claim_token")
            .json(&json!({"invitation_link": "forged", "password": PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(forged.status(), StatusCode::BAD_REQUEST);

        let still_valid = Req::post("/onboarding/claim_token")
            .json(&json!({"invitation_link": token, "password": PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(
            still_valid.status(),
            StatusCode::OK,
            "refused requests did not spend the token"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_source_presenting_bad_tokens_is_throttled() {
    bounded(async {
        let rig = Rig::new("http_onboarding_throttle").await;
        let link = rig.invite("new@example.test").await;

        for i in 0..10 {
            let bad = Req::get(&token_query(&format!("garbage-{i}")))
                .send(&rig.app)
                .await;
            assert!(
                matches!(
                    bad.status(),
                    StatusCode::BAD_REQUEST | StatusCode::TOO_MANY_REQUESTS
                ),
                "attempt {i}"
            );
        }
        let banned = Req::get(&token_query(&link)).send(&rig.app).await;
        assert_eq!(banned.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(header(&banned, "retry-after").is_some());
        let claim = Req::post("/onboarding/claim_token")
            .json(&json!({"invitation_link": "x", "password": PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(
            claim.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "both routes share the source's count"
        );

        let elsewhere = Req::get(&token_query(&link))
            .from([203, 0, 113, 77])
            .send(&rig.app)
            .await;
        assert_eq!(elsewhere.status(), StatusCode::OK);
    })
    .await;
}
