//! Grants and access groups (plan P10 Task 10) over real PostgreSQL.

use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::{McpServerId, ModelGroupId, OrgId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::config::Grantee;
use litellm_ports::tenancy::{ConflictKind, GrantFilter, MemberSet, NewGrant, TenancyError};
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
            .set_members(
                &rig.root,
                platform_group,
                version,
                MemberSet {
                    model_groups: Some(vec![global_a, private_a]),
                    ..MemberSet::default()
                }
            )
            .await,
        Err(TenancyError::Validation(_))
    ));
    let version = rig
        .grants
        .set_members(
            &rig.root,
            platform_group,
            version,
            MemberSet {
                model_groups: Some(vec![global_a, global_b, global_a]),
                ..MemberSet::default()
            },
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
            .set_members(
                &boss,
                group,
                v,
                MemberSet {
                    model_groups: Some(vec![private_b]),
                    ..MemberSet::default()
                }
            )
            .await,
        Err(TenancyError::Validation(_))
    ));
    assert!(
        matches!(
            rig.grants
                .set_members(
                    &boss,
                    group,
                    v,
                    MemberSet {
                        model_groups: Some(vec![global_a]),
                        ..MemberSet::default()
                    }
                )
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
        .set_members(
            &boss,
            group,
            v,
            MemberSet {
                model_groups: Some(vec![global_a, private_a]),
                ..MemberSet::default()
            },
        )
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
            .set_members(
                &boss,
                platform_group,
                2,
                MemberSet {
                    model_groups: Some(vec![global_a]),
                    ..MemberSet::default()
                }
            )
            .await,
        Err(TenancyError::Forbidden)
    );
    // A stale version conflicts.
    assert!(matches!(
        rig.grants
            .set_members(
                &boss,
                group,
                v + 7,
                MemberSet {
                    model_groups: Some(vec![private_a]),
                    ..MemberSet::default()
                }
            )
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

async fn mcp_server(rig: &Rig, owner: Option<OrgId>, name: &str, status: &str) -> McpServerId {
    let id = McpServerId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO mcp_servers (id, owner_org, name, transport, url, auth, approval_status)
         VALUES ($1, $2, $3, 'http', 'https://mcp.example.test', '{}', $4)",
        to_uuid(id.ulid()),
        owner.map(|o| to_uuid(o.ulid())),
        name,
        status
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    id
}

async fn org_revision(rig: &Rig, org: OrgId) -> i64 {
    sqlx::query_scalar!(
        "SELECT revision FROM config_revision WHERE org_id = $1",
        to_uuid(org.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

fn servers(list: Vec<McpServerId>) -> MemberSet {
    MemberSet {
        mcp_servers: Some(list),
        ..MemberSet::default()
    }
}

#[tokio::test]
async fn mcp_server_members_follow_the_owner_scope_and_the_approval_of_the_server() {
    let rig = rig("access_groups_mcp_members").await;
    let global = mcp_server(&rig, None, "global_srv", "active").await;
    let own = mcp_server(&rig, Some(rig.org_a), "own_srv", "active").await;
    let foreign = mcp_server(&rig, Some(rig.org_b), "foreign_srv", "active").await;
    let pending = mcp_server(&rig, Some(rig.org_a), "pending_srv", "pending_review").await;
    let missing = McpServerId::new(Ulid::new());
    // A global group holds global servers only.
    let platform_group = rig
        .grants
        .create_access_group(&rig.root, None, "all-servers".into(), None)
        .await
        .unwrap();
    let v = rig
        .grants
        .get_access_group(&rig.root, platform_group)
        .await
        .unwrap()
        .version;
    for refused in [vec![global, own], vec![missing]] {
        assert!(matches!(
            rig.grants
                .set_members(&rig.root, platform_group, v, servers(refused))
                .await,
            Err(TenancyError::Validation(_))
        ));
    }
    let v = rig
        .grants
        .set_members(&rig.root, platform_group, v, servers(vec![global, global]))
        .await
        .unwrap();
    assert_eq!(v, 2);
    let members = rig
        .grants
        .access_group_members(&rig.root, platform_group)
        .await
        .unwrap();
    assert_eq!(members.len(), 1, "a duplicate is one member");
    assert_eq!(members[0].mcp_server, Some(global));
    // An organization's group holds global servers and its own, live and approved.
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let group = rig
        .grants
        .create_access_group(&boss, Some(rig.org_a), "team-a-servers".into(), None)
        .await
        .unwrap();
    let v = rig
        .grants
        .get_access_group(&boss, group)
        .await
        .unwrap()
        .version;
    for refused in [vec![foreign], vec![pending]] {
        assert!(matches!(
            rig.grants
                .set_members(&boss, group, v, servers(refused))
                .await,
            Err(TenancyError::Validation(_))
        ));
    }
    let before = org_revision(&rig, rig.org_a).await;
    let v = rig
        .grants
        .set_members(&boss, group, v, servers(vec![global, own]))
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
    assert!(
        org_revision(&rig, rig.org_a).await > before,
        "the write publishes a new snapshot of the organization"
    );
    // The organization administrator cannot change the global group; a stale version conflicts.
    assert_eq!(
        rig.grants
            .set_members(&boss, platform_group, 2, servers(vec![global]))
            .await,
        Err(TenancyError::Forbidden)
    );
    assert!(matches!(
        rig.grants
            .set_members(&boss, group, v + 7, servers(vec![own]))
            .await,
        Err(TenancyError::Conflict(_))
    ));
}

#[tokio::test]
async fn setting_one_kind_of_member_leaves_the_other_kinds() {
    let rig = rig("access_groups_mixed_members").await;
    let model = model_group(&rig, None, "mixed-model").await;
    let server = mcp_server(&rig, None, "mixed_srv", "active").await;
    let group = rig
        .grants
        .create_access_group(&rig.root, None, "mixed".into(), None)
        .await
        .unwrap();
    let v = rig
        .grants
        .get_access_group(&rig.root, group)
        .await
        .unwrap()
        .version;
    let v = rig
        .grants
        .set_members(
            &rig.root,
            group,
            v,
            MemberSet {
                model_groups: Some(vec![model]),
                mcp_servers: Some(vec![server]),
                ..MemberSet::default()
            },
        )
        .await
        .unwrap();
    let v = rig
        .grants
        .set_members(&rig.root, group, v, servers(vec![]))
        .await
        .unwrap();
    let members = rig
        .grants
        .access_group_members(&rig.root, group)
        .await
        .unwrap();
    assert_eq!(
        members.len(),
        1,
        "emptying the servers kept the model group"
    );
    assert_eq!(members[0].model_group, Some(model));
    rig.grants
        .set_members(
            &rig.root,
            group,
            v,
            MemberSet {
                model_groups: Some(vec![]),
                mcp_servers: None,
                ..MemberSet::default()
            },
        )
        .await
        .unwrap();
    assert!(
        rig.grants
            .access_group_members(&rig.root, group)
            .await
            .unwrap()
            .is_empty()
    );
}

async fn plugin(
    rig: &Rig,
    owner: Option<OrgId>,
    name: &str,
) -> litellm_domain::ids::ClaudeCodePluginId {
    let id = litellm_domain::ids::ClaudeCodePluginId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO claude_code_plugins (id, owner_org, name, manifest) VALUES ($1, $2, $3, $4)",
        to_uuid(id.ulid()),
        owner.map(|o| to_uuid(o.ulid())),
        name,
        serde_json::json!({"source": {"source": "github", "repo": "o/r"}})
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    id
}

fn plugins(list: Vec<litellm_domain::ids::ClaudeCodePluginId>) -> MemberSet {
    MemberSet {
        claude_code_plugins: Some(list),
        ..MemberSet::default()
    }
}

#[tokio::test]
async fn plugin_members_follow_the_owner_scope_and_keep_the_other_member_kinds() {
    let rig = rig("access_groups_plugin_members").await;
    let global = plugin(&rig, None, "global-plugin").await;
    let own = plugin(&rig, Some(rig.org_a), "own-plugin").await;
    let foreign = plugin(&rig, Some(rig.org_b), "foreign-plugin").await;
    let missing = litellm_domain::ids::ClaudeCodePluginId::new(Ulid::new());
    // A global group holds global plugins only.
    let platform_group = rig
        .grants
        .create_access_group(&rig.root, None, "all-plugins".into(), None)
        .await
        .unwrap();
    let v = rig
        .grants
        .get_access_group(&rig.root, platform_group)
        .await
        .unwrap()
        .version;
    for refused in [vec![global, own], vec![missing]] {
        assert!(matches!(
            rig.grants
                .set_members(&rig.root, platform_group, v, plugins(refused))
                .await,
            Err(TenancyError::Validation(_))
        ));
    }
    let v = rig
        .grants
        .set_members(&rig.root, platform_group, v, plugins(vec![global, global]))
        .await
        .unwrap();
    let members = rig
        .grants
        .access_group_members(&rig.root, platform_group)
        .await
        .unwrap();
    assert_eq!(members.len(), 1, "a duplicate is one member");
    assert_eq!(members[0].claude_code_plugin, Some(global));
    // An organization's group holds global plugins and its own, never another organization's.
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let group = rig
        .grants
        .create_access_group(&boss, Some(rig.org_a), "team-a-plugins".into(), None)
        .await
        .unwrap();
    let gv = rig
        .grants
        .get_access_group(&boss, group)
        .await
        .unwrap()
        .version;
    assert!(matches!(
        rig.grants
            .set_members(&boss, group, gv, plugins(vec![foreign]))
            .await,
        Err(TenancyError::Validation(_))
    ));
    rig.grants
        .set_members(&boss, group, gv, plugins(vec![global, own]))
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
    // writing another kind leaves the plugins, and emptying the plugins leaves the other kinds
    let model = model_group(&rig, None, "global-chat").await;
    let v = rig
        .grants
        .set_members(
            &rig.root,
            platform_group,
            v,
            MemberSet {
                model_groups: Some(vec![model]),
                ..MemberSet::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        rig.grants
            .access_group_members(&rig.root, platform_group)
            .await
            .unwrap()
            .len(),
        2
    );
    rig.grants
        .set_members(&rig.root, platform_group, v, plugins(vec![]))
        .await
        .unwrap();
    let left = rig
        .grants
        .access_group_members(&rig.root, platform_group)
        .await
        .unwrap();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].model_group, Some(model));
}
