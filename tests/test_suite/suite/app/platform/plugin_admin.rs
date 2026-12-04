//! The Claude Code plugin administration (design §8.23.16, §8.23.26): who may register, read,
//! toggle and delete a plugin, and that another organization's plugin does not exist for an
//! administrator. The repository is a typed in-memory stand-in (D2 exception: the authorization
//! decisions under test are the use case's, not the SQL's); the actors are real `Subject`s.

use std::sync::Mutex;

use litellm_app::UlidGen;
use litellm_app::platform::claude_code_marketplace::{
    NewPlugin, PluginAdmin, PluginAdminFlows, PluginError, PluginSubmission,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ClaudeCodePluginId, OrgId, TeamId, UserId};
use litellm_ports::platform::{
    AdminReach, ClaudeCodePlugin, ClaudeCodePluginRepo, ClaudeCodePluginRepoError,
    ClaudeCodePluginSpec,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use serde_json::json;
use ulid::Ulid;

fn org(n: u128) -> OrgId {
    OrgId::new(Ulid::from_parts(1_793_491_200_000, n))
}

fn actor(grants: Vec<RoleGrant>) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(Ulid::from_parts(1_793_491_200_000, 100)),
            },
            grants,
        },
        audit_id: "user:test".to_owned(),
    }
}

fn platform_admin() -> Actor {
    actor(vec![RoleGrant {
        role: Role::PlatformAdmin,
        scope: RoleScope::Platform,
    }])
}

fn org_admin(n: u128) -> Actor {
    actor(vec![RoleGrant {
        role: Role::OrgAdmin,
        scope: RoleScope::Org(org(n)),
    }])
}

fn member() -> Actor {
    actor(vec![RoleGrant {
        role: Role::Member,
        scope: RoleScope::Team(TeamId::new(Ulid::from_parts(1_793_491_200_000, 7))),
    }])
}

#[derive(Default)]
struct Rows(Mutex<Vec<ClaudeCodePlugin>>);

impl Rows {
    fn all(&self) -> Vec<ClaudeCodePlugin> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

fn now() -> jiff::Timestamp {
    jiff::Timestamp::from_second(1_793_491_200).unwrap_or(jiff::Timestamp::UNIX_EPOCH)
}

impl ClaudeCodePluginRepo for Rows {
    async fn create(
        &self,
        _audit: &AuditEntry,
        id: ClaudeCodePluginId,
        owner_org: Option<OrgId>,
        name: &str,
        spec: &ClaudeCodePluginSpec,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if rows
            .iter()
            .any(|row| row.owner_org == owner_org && row.name == name)
        {
            return Err(ClaudeCodePluginRepoError::DuplicateName);
        }
        let plugin = ClaudeCodePlugin {
            id,
            owner_org,
            name: name.to_owned(),
            plugin_version: spec.plugin_version.clone(),
            description: spec.description.clone(),
            manifest: spec.manifest.clone(),
            enabled: spec.enabled,
            created_at: now(),
            updated_at: now(),
            version: 1,
        };
        rows.push(plugin.clone());
        Ok(plugin)
    }

    async fn get(
        &self,
        id: ClaudeCodePluginId,
    ) -> Result<Option<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        Ok(self.all().into_iter().find(|row| row.id == id))
    }

    async fn list_in(
        &self,
        reach: &AdminReach,
    ) -> Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        Ok(self
            .all()
            .into_iter()
            .filter(|row| match reach {
                AdminReach::All => true,
                AdminReach::Orgs(orgs) => row.owner_org.is_some_and(|o| orgs.contains(&o)),
            })
            .collect())
    }

    async fn replace(
        &self,
        _audit: &AuditEntry,
        id: ClaudeCodePluginId,
        expected: u64,
        spec: &ClaudeCodePluginSpec,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let row = rows
            .iter_mut()
            .find(|row| row.id == id)
            .ok_or(ClaudeCodePluginRepoError::NotFound)?;
        if row.version != expected {
            return Err(ClaudeCodePluginRepoError::VersionConflict);
        }
        row.plugin_version = spec.plugin_version.clone();
        row.description = spec.description.clone();
        row.manifest = spec.manifest.clone();
        row.enabled = spec.enabled;
        row.version += 1;
        Ok(row.clone())
    }

    async fn set_enabled(
        &self,
        _audit: &AuditEntry,
        id: ClaudeCodePluginId,
        expected: u64,
        enabled: bool,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let row = rows
            .iter_mut()
            .find(|row| row.id == id)
            .ok_or(ClaudeCodePluginRepoError::NotFound)?;
        if row.version != expected {
            return Err(ClaudeCodePluginRepoError::VersionConflict);
        }
        row.enabled = enabled;
        row.version += 1;
        Ok(row.clone())
    }

    async fn delete(
        &self,
        _audit: &AuditEntry,
        id: ClaudeCodePluginId,
    ) -> Result<(), ClaudeCodePluginRepoError> {
        let mut rows = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let before = rows.len();
        rows.retain(|row| row.id != id);
        if rows.len() == before {
            Err(ClaudeCodePluginRepoError::NotFound)
        } else {
            Ok(())
        }
    }

    async fn enabled_global(&self) -> Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        Ok(self
            .all()
            .into_iter()
            .filter(|row| row.owner_org.is_none() && row.enabled)
            .collect())
    }
}

fn submission() -> PluginSubmission {
    PluginSubmission {
        plugin_version: Some("1.0.0".to_owned()),
        description: None,
        manifest: json!({"source": {"source": "github", "repo": "o/r"}}),
        enabled: true,
    }
}

fn new_plugin(owner: Option<OrgId>, name: &str) -> NewPlugin {
    NewPlugin {
        owner_org: owner,
        name: name.to_owned(),
        plugin: submission(),
    }
}

fn service() -> PluginAdmin<Rows, UlidGen> {
    PluginAdmin::new(Rows::default(), UlidGen)
}

#[tokio::test]
async fn a_global_plugin_is_the_platform_administrators_alone() {
    let admin = service();
    assert_eq!(
        admin
            .create(&org_admin(1), new_plugin(None, "global-one"))
            .await,
        Err(PluginError::Forbidden)
    );
    assert_eq!(
        admin
            .create(&member(), new_plugin(None, "global-one"))
            .await,
        Err(PluginError::Forbidden)
    );
    let made = admin
        .create(&platform_admin(), new_plugin(None, "global-one"))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(made.owner_org, None);
    // an organization administrator neither sees the global row nor changes it
    assert_eq!(
        admin.get(&org_admin(1), made.id).await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        admin
            .set_enabled(&org_admin(1), made.id, made.version, false)
            .await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        admin.delete(&org_admin(1), made.id).await,
        Err(PluginError::NotFound)
    );
}

#[tokio::test]
async fn an_organizations_plugin_does_not_exist_for_another_organization() {
    let admin = service();
    let mine = admin
        .create(&org_admin(1), new_plugin(Some(org(1)), "mine"))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        admin
            .create(&org_admin(1), new_plugin(Some(org(2)), "theirs"))
            .await,
        Err(PluginError::Forbidden)
    );
    assert_eq!(
        admin.get(&org_admin(2), mine.id).await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        admin
            .replace(&org_admin(2), mine.id, mine.version, submission())
            .await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        admin.delete(&org_admin(2), mine.id).await,
        Err(PluginError::NotFound)
    );
    let listed = admin
        .list(&org_admin(2))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(listed.is_empty());
    let listed = admin
        .list(&org_admin(1))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(listed.len(), 1);
    assert_eq!(
        admin.list(&platform_admin()).await.map(|rows| rows.len()),
        Ok(1)
    );
}

#[tokio::test]
async fn a_member_cannot_list_read_or_change_plugins() {
    let admin = service();
    let made = admin
        .create(&org_admin(1), new_plugin(Some(org(1)), "mine"))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(admin.list(&member()).await, Err(PluginError::Forbidden));
    assert_eq!(
        admin.get(&member(), made.id).await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        admin.delete(&member(), made.id).await,
        Err(PluginError::NotFound)
    );
}

#[tokio::test]
async fn an_invalid_name_or_manifest_is_refused_before_anything_is_stored() {
    let admin = service();
    assert!(matches!(
        admin
            .create(&platform_admin(), new_plugin(None, "Bad_Name"))
            .await,
        Err(PluginError::Invalid(_))
    ));
    let mut broken = new_plugin(None, "fine-name");
    broken.plugin.manifest =
        json!({"source": {"source": "archive", "url": "http://x.example/p.zip"}});
    assert!(matches!(
        admin.create(&platform_admin(), broken).await,
        Err(PluginError::Invalid(_))
    ));
    let mut blank = new_plugin(None, "fine-name");
    blank.plugin.description = Some("  ".to_owned());
    assert_eq!(
        admin.create(&platform_admin(), blank).await,
        Err(PluginError::InvalidField)
    );
    assert!(
        admin
            .list(&platform_admin())
            .await
            .unwrap_or_else(|e| panic!("{e}"))
            .is_empty()
    );
}

#[tokio::test]
async fn toggles_and_replacements_need_the_version_last_read() {
    let admin = service();
    let made = admin
        .create(&platform_admin(), new_plugin(None, "toggled"))
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    let off = admin
        .set_enabled(&platform_admin(), made.id, made.version, false)
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!off.enabled);
    assert_eq!(
        admin
            .set_enabled(&platform_admin(), made.id, made.version, true)
            .await,
        Err(PluginError::VersionConflict)
    );
    assert_eq!(
        admin
            .replace(&platform_admin(), made.id, made.version, submission())
            .await,
        Err(PluginError::VersionConflict)
    );
    assert_eq!(
        admin
            .create(&platform_admin(), new_plugin(None, "toggled"))
            .await,
        Err(PluginError::Duplicate)
    );
}
