//! Grants and access groups (plan P10 Task 10) over real PostgreSQL.

use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::config::Grantee;
use litellm_ports::tenancy::{ConflictKind, GrantFilter, NewGrant, TenancyError};
use ulid::Ulid;

use super::rig::{Rig, actor, rig};

async fn model_group(rig: &Rig, owner: Option<OrgId>, name: &str) -> ModelGroupId {
    let id = ModelGroupId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        owner.map(|o| to_uuid(o.ulid())),
        name
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
async fn org_admin_grants_global_model_group_to_own_team_but_not_to_other_orgs() {
    let rig = rig("grants_authz").await;
    let global = model_group(&rig, None, "global-chat").await;
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    // A global group is the platform's to grant.
    assert_eq!(
        rig.grants
            .create_grant(
                &boss,
                NewGrant {
                    model_group: global,
                    grantee: Grantee::Team(rig.team_a)
                }
            )
            .await,
        Err(TenancyError::Forbidden)
    );
    rig.grants
        .create_grant(
            &rig.root,
            NewGrant {
                model_group: global,
                grantee: Grantee::Team(rig.team_a),
            },
        )
        .await
        .unwrap();
    // An organization's own group goes to its own team, never to another organization's.
    let own = model_group(&rig, Some(rig.org_a), "own-chat").await;
    rig.grants
        .create_grant(
            &boss,
            NewGrant {
                model_group: own,
                grantee: Grantee::Team(rig.team_a),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        rig.grants
            .create_grant(
                &boss,
                NewGrant {
                    model_group: own,
                    grantee: Grantee::Team(rig.team_b)
                }
            )
            .await,
        Err(TenancyError::Forbidden)
    );
    // A group owned by another organization is never grantable.
    let foreign = model_group(&rig, Some(rig.org_b), "foreign-chat").await;
    assert_eq!(
        rig.grants
            .create_grant(
                &boss,
                NewGrant {
                    model_group: foreign,
                    grantee: Grantee::Team(rig.team_a)
                }
            )
            .await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn duplicate_grant_is_conflict_and_list_is_scope_filtered_in_sql() {
    let rig = rig("grants_list").await;
    let global = model_group(&rig, None, "global-chat").await;
    let grant = NewGrant {
        model_group: global,
        grantee: Grantee::Team(rig.team_a),
    };
    let id = rig.grants.create_grant(&rig.root, grant).await.unwrap();
    assert!(matches!(
        rig.grants.create_grant(&rig.root, grant).await,
        Err(TenancyError::Conflict(_))
    ));
    rig.grants
        .create_grant(
            &rig.root,
            NewGrant {
                model_group: global,
                grantee: Grantee::Team(rig.team_b),
            },
        )
        .await
        .unwrap();
    let boss_a = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let listed = rig
        .grants
        .list_grants(&boss_a, GrantFilter::default(), None, 100)
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, id);
    assert_eq!(listed[0].resource_kind, "model_group");
    assert_eq!(listed[0].grantee, Grantee::Team(rig.team_a));
    // Every grant for the platform, filtered by grantee for a narrower view.
    let all = rig
        .grants
        .list_grants(&rig.root, GrantFilter::default(), None, 100)
        .await
        .unwrap();
    assert_eq!(all.len(), 2);
    let team_b = rig
        .grants
        .list_grants(
            &rig.root,
            GrantFilter {
                grantee_team: Some(rig.team_b),
                ..GrantFilter::default()
            },
            None,
            100,
        )
        .await
        .unwrap();
    assert_eq!(team_b.len(), 1);
    // A grant to another organization's team is not found.
    let foreign = team_b[0].id;
    assert_eq!(
        rig.grants.get_grant(&boss_a, foreign).await,
        Err(TenancyError::NotFound)
    );
    // Revoking removes it.
    rig.grants.revoke_grant(&rig.root, id).await.unwrap();
    assert_eq!(
        rig.grants.get_grant(&rig.root, id).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn member_rules_for_global_and_private_groups() {
    let rig = rig("access_groups_members").await;
    let global_a = model_group(&rig, None, "global-a").await;
    let global_b = model_group(&rig, None, "global-b").await;
    let private_a = model_group(&rig, Some(rig.org_a), "private-a").await;
    let private_b = model_group(&rig, Some(rig.org_b), "private-b").await;
    // A global access group holds global model groups only.
    let platform_group = rig
        .grants
        .create_access_group(&rig.root, None, "everyone".into(), None)
        .await
        .unwrap();
    let version = rig
        .grants
        .get_access_group(&rig.root, platform_group)
        .await
        .unwrap()
        .version;
    assert!(matches!(
        rig.grants
            .set_model_group_members(
                &rig.root,
                platform_group,
                version,
                vec![global_a, private_a]
            )
            .await,
        Err(TenancyError::Validation(_))
    ));
    let version = rig
        .grants
        .set_model_group_members(
            &rig.root,
            platform_group,
            version,
            vec![global_a, global_b, global_a],
        )
        .await
        .unwrap();
    let members = rig
        .grants
        .access_group_members(&rig.root, platform_group)
        .await
        .unwrap();
    assert_eq!(members.len(), 2, "a duplicate is one member");
    assert_eq!(version, 2);
    // An organization's group holds its own private groups and the global ones granted to it.
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let group = rig
        .grants
        .create_access_group(
            &boss,
            Some(rig.org_a),
            "team-a-models".into(),
            Some("d".into()),
        )
        .await
        .unwrap();
    let v = rig
        .grants
        .get_access_group(&boss, group)
        .await
        .unwrap()
        .version;
    assert!(matches!(
        rig.grants
            .set_model_group_members(&boss, group, v, vec![private_b])
            .await,
        Err(TenancyError::Validation(_))
    ));
    assert!(
        matches!(
            rig.grants
                .set_model_group_members(&boss, group, v, vec![global_a])
                .await,
            Err(TenancyError::Validation(_))
        ),
        "a global group not granted to the organization"
    );
    rig.grants
        .create_grant(
            &rig.root,
            NewGrant {
                model_group: global_a,
                grantee: Grantee::Org(rig.org_a),
            },
        )
        .await
        .unwrap();
    let v = rig
        .grants
        .set_model_group_members(&boss, group, v, vec![global_a, private_a])
        .await
        .unwrap();
    assert_eq!(
        rig.grants
            .access_group_members(&boss, group)
            .await
            .unwrap()
            .len(),
        2
    );
    // The organization administrator cannot change the global group.
    assert_eq!(
        rig.grants
            .set_model_group_members(&boss, platform_group, 2, vec![global_a])
            .await,
        Err(TenancyError::Forbidden)
    );
    // A stale version conflicts.
    assert!(matches!(
        rig.grants
            .set_model_group_members(&boss, group, v + 7, vec![private_a])
            .await,
        Err(TenancyError::Conflict(_))
    ));
}

#[tokio::test]
async fn access_group_referenced_by_a_grant_cannot_be_deleted() {
    let rig = rig("access_groups_delete").await;
    let group = rig
        .grants
        .create_access_group(&rig.root, None, "everyone".into(), None)
        .await
        .unwrap();
    sqlx::query!(
        "INSERT INTO grants (id, access_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(group.ulid()),
        to_uuid(rig.org_a.ulid()),
        to_uuid(rig.root_user.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    assert_eq!(
        rig.grants.delete_access_group(&rig.root, group).await,
        Err(TenancyError::CascadeConflict {
            kind: ConflictKind::Grants,
            count: 1
        })
    );
    let listed = rig
        .grants
        .list_grants(
            &rig.root,
            GrantFilter {
                resource_kind: Some("access_group".into()),
                ..GrantFilter::default()
            },
            None,
            10,
        )
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    sqlx::query!(
        "DELETE FROM grants WHERE access_group_id = $1",
        to_uuid(group.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    rig.grants
        .delete_access_group(&rig.root, group)
        .await
        .unwrap();
}
