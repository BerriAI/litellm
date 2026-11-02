//! The single API authentication entry over the virtual-key authenticator (plan Task 9′, D3,
//! R-7, R-8): the request context's client IP is the source the failure throttle counts.

use std::collections::BTreeMap;
use std::net::IpAddr;

use litellm_app::auth::{AuthConfig, AuthError, Credentials, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, ApiAuthenticator};
use litellm_domain::authz::{AuthMethod, Caller};

use crate::app::auth::{random_key, start};
use crate::app::keys::fixture;
use crate::support::bounded;

const PROXY: [u8; 4] = [10, 0, 0, 2];

fn ctx(client: [u8; 4]) -> RequestContext {
    RequestContext {
        peer: IpAddr::from(PROXY),
        client_ip: IpAddr::from(client),
        route: "/v1/chat/completions".to_owned(),
        trusted_peer: true,
        identity_headers: BTreeMap::new(),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn virtual_key_principal_reports_its_method() {
    bounded(async {
        let fx = fixture("api_auth_method").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_method", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let creds = Credentials::Bearer(issued.secret.clone());

        let p = api
            .authenticate_inference(Some(&creds), &ctx([203, 0, 113, 9]))
            .await
            .unwrap();
        assert_eq!(p.key, Some(issued.key));
        assert_eq!(p.via, AuthMethod::VirtualKey);
        assert!(
            matches!(p.subject.caller, Caller::Key { key, .. } if key == issued.key),
            "{:?}",
            p.subject.caller
        );
        assert!(p.facts.key.is_some());

        let actor = api
            .authenticate_admin(Some(&creds), &ctx([203, 0, 113, 9]))
            .await
            .unwrap();
        assert!(matches!(actor.subject.caller, Caller::Key { key, .. } if key == issued.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn client_ip_from_context_feeds_failure_throttle() {
    bounded(async {
        let fx = fixture("api_auth_client_ip").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "api_auth_client_ip", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let attacker = ctx([203, 0, 113, 9]);
        for n in 1..=AuthConfig::default().fail_threshold {
            let guess = Credentials::Bearer(random_key());
            assert_eq!(
                api.authenticate_inference(Some(&guess), &attacker).await,
                Err(AuthError::Unauthenticated),
                "failure {n}"
            );
        }
        let valid = Credentials::Bearer(issued.secret.clone());
        let throttled = api.authenticate_inference(Some(&valid), &attacker).await;
        assert!(
            matches!(throttled, Err(AuthError::Throttled { .. })),
            "{throttled:?}"
        );
        assert!(matches!(
            api.authenticate_admin(Some(&valid), &attacker).await,
            Err(AuthError::Throttled { .. })
        ));
        // Same proxy, another client behind it: not throttled.
        let neighbour = api
            .authenticate_inference(Some(&valid), &ctx([203, 0, 113, 10]))
            .await
            .unwrap();
        assert_eq!(neighbour.key, Some(issued.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_credentials_is_unauthenticated() {
    bounded(async {
        let fx = fixture("api_auth_no_creds").await;
        let run = start(&fx, "api_auth_no_creds", AuthConfig::default()).await;
        let api = ApiAuthenticator::new(run.authenticator());
        let here = ctx([203, 0, 113, 9]);
        assert_eq!(
            api.authenticate_inference(None, &here).await,
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            api.authenticate_admin(None, &here).await.map(|_| ()),
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}
