//! A credential owned by one user is used only for that user's keys (plan P5 Task 16): the
//! router never offers a deployment that references it to anyone else, on any path that picks
//! a deployment.

use litellm_app::router::{RouterError, group_deployments};
use litellm_domain::ids::UserId;
use ulid::Ulid;

use super::fixture::{World, ask, credential, credential_row};
use crate::support::bounded;

fn user() -> UserId {
    UserId::new(Ulid::new())
}

struct Setup {
    world: World,
    group: litellm_domain::ids::ModelGroupId,
    shared: litellm_domain::ids::DeploymentId,
    owned: litellm_domain::ids::DeploymentId,
    owner: UserId,
    other: UserId,
}

fn setup() -> Setup {
    let mut world = World::new();
    let owner = user();
    let other = user();
    let group = world.private_group(None, "private");
    let credential = credential_row(Some(world.org), Some(owner));
    let credential_id = credential.id;
    world.org_credentials.push(credential);
    let shared = world.deployment(group, "openai");
    let owned = world.deployment_with(group, "openai", |row| {
        row.credential_id = Some(credential_id);
        row.weight = 1000;
    });
    Setup {
        world,
        group,
        shared,
        owned,
        owner,
        other,
    }
}

#[tokio::test]
async fn user_owned_credential_routes_only_for_its_owner() {
    bounded(async {
        let s = setup();
        let mut fx = s.world.start("p5_owner_filter_route").await;
        let mut pinned = ask(s.group);
        pinned.controls.deployment_id = Some(s.owned);

        fx.principal.user = Some(s.owner);
        assert_eq!(fx.route(&pinned).await.unwrap().deployment.id, s.owned);

        for stranger in [Some(s.other), None] {
            fx.principal.user = stranger;
            assert_eq!(
                fx.route(&pinned).await.unwrap_err(),
                RouterError::NoAuthorizedCandidate
            );
            for _ in 0..5 {
                assert_eq!(fx.chosen(s.group).await, s.shared);
            }
        }
    })
    .await;
}

#[tokio::test]
async fn the_deployments_a_user_may_use_exclude_other_users_credentials() {
    bounded(async {
        let s = setup();
        let snapshot = s.world.publish().await;
        let mut principal = s.world.principal();

        principal.user = Some(s.other);
        let seen = group_deployments(&snapshot.load(), &principal, s.group);
        assert_eq!(
            seen.iter().map(|row| row.id).collect::<Vec<_>>(),
            vec![s.shared]
        );

        principal.user = Some(s.owner);
        let seen = group_deployments(&snapshot.load(), &principal, s.group);
        assert_eq!(
            seen.iter().map(|row| row.id).collect::<Vec<_>>(),
            vec![s.shared, s.owned]
        );
    })
    .await;
}

#[tokio::test]
async fn a_mock_answer_never_borrows_another_users_deployment() {
    bounded(async {
        let mut s = setup();
        s.world.deployments.clear();
        s.world.org_deployments.retain(|row| row.id == s.owned);
        let mut fx = s.world.start("p5_owner_filter_any").await;

        fx.principal.user = Some(s.other);
        assert!(fx.router.any_deployment(&fx.principal, s.group).is_none());

        fx.principal.user = Some(s.owner);
        assert_eq!(
            fx.router
                .any_deployment(&fx.principal, s.group)
                .map(|row| row.id),
            Some(s.owned)
        );
    })
    .await;
}

#[tokio::test]
async fn credentials_without_an_owner_user_are_open_to_every_key() {
    bounded(async {
        let mut world = World::new();
        let group = world.private_group(None, "private");
        let shared_credential = credential_row(Some(world.org), None);
        let id = shared_credential.id;
        world.org_credentials.push(shared_credential);
        let deployment = world.deployment_with(group, "openai", |row| row.credential_id = Some(id));
        let global_group = world.group("global", Default::default());
        let global_credential = credential_row(None, None);
        let global_id = global_credential.id;
        world.credentials.push(global_credential);
        let global_deployment = world.deployment_with(global_group, "openai", |row| {
            row.credential_id = Some(global_id)
        });
        let mut fx = world.start("p5_owner_filter_open").await;

        for caller in [Some(user()), None] {
            fx.principal.user = caller;
            assert_eq!(fx.chosen(group).await, deployment);
            assert_eq!(fx.chosen(global_group).await, global_deployment);
        }
    })
    .await;
}

#[tokio::test]
async fn a_deployment_whose_credential_row_is_absent_from_its_scope_is_refused() {
    bounded(async {
        let mut world = World::new();
        let group = world.private_group(None, "private");
        let shared = world.deployment(group, "openai");
        let missing = world.deployment_with(group, "openai", |row| {
            row.credential_id = Some(credential());
            row.weight = 1000;
        });
        let global_credential = credential_row(None, None);
        let global_id = global_credential.id;
        world.credentials.push(global_credential);
        let in_wrong_scope = world.deployment_with(group, "openai", |row| {
            row.credential_id = Some(global_id);
            row.weight = 1000;
        });
        let snapshot = world.publish().await;
        let mut principal = world.principal();
        let mut fx = world.start("p5_owner_filter_missing").await;

        for caller in [Some(user()), None] {
            principal.user = caller;
            fx.principal.user = caller;
            let seen = group_deployments(&snapshot.load(), &principal, group);
            assert_eq!(
                seen.iter().map(|row| row.id).collect::<Vec<_>>(),
                vec![shared]
            );
            for _ in 0..5 {
                assert_eq!(fx.chosen(group).await, shared);
            }
            for refused in [missing, in_wrong_scope] {
                let mut pinned = ask(group);
                pinned.controls.deployment_id = Some(refused);
                assert_eq!(
                    fx.route(&pinned).await.unwrap_err(),
                    RouterError::NoAuthorizedCandidate
                );
            }
        }
    })
    .await;
}
