//! Provider-stored conversations (plan P4 Task 8; design §8.18.4.6): a request with
//! `conversation` goes only to deployments that declare conversation storage, is sent to the
//! upstream as it is (no gateway-stored history), and once the gateway has seen the conversation
//! it stays with the credential that first served it. The upstream is the typed stub of the
//! plan's OD-8 exception.

use std::sync::atomic::Ordering;

use litellm_app::error::AppError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{CredentialId, DeploymentId};
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::responses::ResponseRepo;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use ulid::Ulid;

use super::super::inference::rig::{Rig, STUB_RESPONSES, closed_base};
use super::{MODEL, count_rows, create, create_as, member_key, world};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const PRICED_MODEL: &str = "gpt-4o";

struct Convo {
    rig: Rig,
    stores: [(DeploymentId, CredentialId); 2],
    plain: DeploymentId,
}

async fn credential(rig: &Rig, name: &str) -> CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id) \
         VALUES ($1, $2, 'api_key', $3, $3, 'test-kek')",
        to_uuid(id),
        name,
        &[0u8][..]
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    CredentialId::new(id)
}

/// A group of two deployments that declare conversation storage, each with its own credential,
/// and one that does not.
async fn convo(case: &str) -> Convo {
    let mut rig = Rig::open_full(case, Setup::default(), false, Vec::new()).await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let declares = DeploymentParams {
        conversation_store: true,
        ..DeploymentParams::default()
    };
    let mut stores = Vec::new();
    for name in ["first", "second"] {
        let deployment = rig
            .deployment_with(
                group,
                STUB_RESPONSES,
                closed_base(),
                PRICED_MODEL,
                &declares,
            )
            .await;
        let credential = credential(&rig, name).await;
        sqlx::query!(
            "UPDATE deployments SET credential_id = $2 WHERE id = $1",
            to_uuid(deployment.ulid()),
            to_uuid(credential.ulid())
        )
        .execute(&rig.stack.fx.h.pool)
        .await
        .unwrap();
        stores.push((deployment, credential));
    }
    let plain = rig
        .deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    let [first, second] = <[_; 2]>::try_from(stores).unwrap();
    Convo {
        rig,
        stores: [first, second],
        plain,
    }
}

fn talk(conversation: &str) -> Value {
    json!({"model": MODEL, "input": "hello", "conversation": conversation})
}

async fn served_by(rig: &Rig, body: Value) -> DeploymentId {
    let response = create(rig, body).await.expect("the request is served");
    response
        .headers
        .deployment
        .expect("the response names its deployment")
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn conversation_and_previous_response_id_together_is_400() {
    bounded(async {
        let c = convo("conv_exclusive").await;
        let both = create(
            &c.rig,
            json!({
                "model": MODEL, "input": "hi", "conversation": "conv_1",
                "previous_response_id": "resp_anything",
            }),
        )
        .await;
        assert!(
            matches!(both, Err(AppError::InvalidRequest { .. })),
            "{:?}",
            both.map(|_| ())
        );
        assert_eq!(c.rig.stub_responses.calls.load(Ordering::SeqCst), 0);
        c.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn conversation_without_a_declaring_deployment_is_400() {
    bounded(async {
        let w = world("conv_unsupported").await;
        let refused = create(&w.rig, talk("conv_1")).await;
        assert!(
            matches!(refused, Err(AppError::ConversationNotSupported)),
            "{:?}",
            refused.map(|_| ())
        );
        assert_eq!(w.rig.stub_responses.calls.load(Ordering::SeqCst), 0);
        for malformed in [json!(7), json!({}), json!(""), json!({"id": 3})] {
            let bad = create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "conversation": malformed}),
            )
            .await;
            assert!(
                matches!(bad, Err(AppError::InvalidRequest { .. })),
                "{:?}",
                bad.map(|_| ())
            );
        }
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn conversation_routes_only_to_supporting_deployments_and_pins_credential() {
    bounded(async {
        let c = convo("conv_pinning").await;
        let supporting = [c.stores[0].0, c.stores[1].0];

        for n in 0..6 {
            let served = served_by(&c.rig, talk(&format!("conv_new_{n}"))).await;
            assert!(
                supporting.contains(&served),
                "a deployment that does not declare conversation storage served it"
            );
            assert_ne!(served, c.plain);
        }
        let sent = c.rig.stub_responses.requests();
        let last = sent.last().unwrap();
        assert_eq!(last.conversation, Some(json!("conv_new_5")));
        assert_ne!(
            last.store,
            Some(false),
            "the provider stores the conversation, the request is not made stateless"
        );
        assert_eq!(count_rows(&c.rig).await, 0, "the gateway stores no resource");

        let default_pick = served_by(&c.rig, talk("conv_probe")).await;
        let (other, other_credential) = *c
            .stores
            .iter()
            .find(|(deployment, _)| *deployment != default_pick)
            .unwrap();
        let first_use = c
            .rig
            .responses_repo
            .get_conversation("conv_probe")
            .await
            .unwrap()
            .expect("the first use is recorded with the settlement");
        let picked_credential = c
            .stores
            .iter()
            .find(|(deployment, _)| *deployment == default_pick)
            .map(|(_, credential)| *credential)
            .unwrap();
        assert_eq!(first_use.credential, picked_credential);
        assert_eq!(first_use.owner.user, Some(c.rig.stack.fx.owner));

        let fx = &c.rig.stack.fx;
        sqlx::query!(
            "INSERT INTO provider_conversations (conversation_id, team_id, owner_user_id, credential_id) \
             VALUES ('conv_pinned', $1, $2, $3)",
            to_uuid(fx.team.ulid()),
            to_uuid(fx.owner.ulid()),
            to_uuid(other_credential.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        for _ in 0..5 {
            assert_eq!(
                served_by(&c.rig, talk("conv_pinned")).await,
                other,
                "a conversation stays with the credential that first served it"
            );
        }

        let colleague = member_key(&c.rig, "colleague@example.test").await;
        let stranger = create_as(&c.rig, &colleague, talk("conv_pinned")).await;
        assert!(
            matches!(stranger, Err(AppError::NotFound)),
            "{:?}",
            stranger.map(|_| ())
        );

        sqlx::query!(
            "UPDATE deployments SET admin_state = 'disabled' WHERE id = $1",
            to_uuid(other.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let mut rig = c.rig;
        rig.publish().await;
        let calls = rig.stub_responses.calls.load(Ordering::SeqCst);
        let stranded = create(&rig, talk("conv_pinned")).await;
        assert!(
            matches!(stranded, Err(AppError::Routing(_))),
            "a pinned conversation does not fall back to another credential: {:?}",
            stranded.map(|_| ())
        );
        assert_eq!(
            rig.stub_responses.calls.load(Ordering::SeqCst),
            calls,
            "no other credential was asked"
        );
        rig.close().await;
    })
    .await;
}
