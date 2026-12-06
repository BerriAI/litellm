//! Provider budget management (design §8.11, §8.24.8): who may write the platform scope and an
//! organization's, and what a caller can see.

use std::sync::Mutex;

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admin::provider_budgets::{
    CreateProviderBudget, ProviderBudgetError, ProviderBudgetService, ProviderBudgetUpdate,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, ProviderBudgetId, UserId};
use litellm_ports::budget_window::{
    NewProviderBudget, ProviderBudgetRepo, ProviderBudgetRepoError, ProviderBudgetSettings,
    StoredProviderBudget,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use rust_decimal::Decimal;
use ulid::Ulid;

#[derive(Default)]
struct MemRepo(Mutex<Vec<StoredProviderBudget>>);

impl ProviderBudgetRepo for MemRepo {
    async fn create(
        &self,
        _: &AuditEntry,
        new: &NewProviderBudget,
    ) -> Result<StoredProviderBudget, ProviderBudgetRepoError> {
        let mut rows = self.0.lock().unwrap();
        if rows
            .iter()
            .any(|row| row.owner_org == new.owner_org && row.provider == new.provider)
        {
            return Err(ProviderBudgetRepoError::Duplicate);
        }
        let stored = StoredProviderBudget {
            id: new.id,
            owner_org: new.owner_org,
            provider: new.provider.clone(),
            budget_limit: new.budget_limit,
            period: new.period,
            created_at: Timestamp::UNIX_EPOCH,
            updated_at: Timestamp::UNIX_EPOCH,
            version: 1,
        };
        rows.push(stored.clone());
        Ok(stored)
    }

    async fn get(
        &self,
        id: ProviderBudgetId,
    ) -> Result<Option<StoredProviderBudget>, ProviderBudgetRepoError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .iter()
            .find(|row| row.id == id)
            .cloned())
    }

    async fn list_all(&self) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        Ok(self.0.lock().unwrap().clone())
    }

    async fn list_in(
        &self,
        reach: &litellm_ports::platform::AdminReach,
    ) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        let rows = self.0.lock().unwrap().clone();
        Ok(match reach {
            litellm_ports::platform::AdminReach::All => rows,
            litellm_ports::platform::AdminReach::Orgs(orgs) => rows
                .into_iter()
                .filter(|row| row.owner_org.is_some_and(|org| orgs.contains(&org)))
                .collect(),
        })
    }

    async fn update(
        &self,
        _: &AuditEntry,
        id: ProviderBudgetId,
        expected_version: u64,
        settings: &ProviderBudgetSettings,
    ) -> Result<u64, ProviderBudgetRepoError> {
        let mut rows = self.0.lock().unwrap();
        let row = rows
            .iter_mut()
            .find(|row| row.id == id)
            .ok_or(ProviderBudgetRepoError::NotFound)?;
        if row.version != expected_version {
            return Err(ProviderBudgetRepoError::VersionConflict);
        }
        row.budget_limit = settings.budget_limit;
        row.period = settings.period;
        row.version += 1;
        Ok(row.version)
    }

    async fn delete(
        &self,
        _: &AuditEntry,
        id: ProviderBudgetId,
    ) -> Result<(), ProviderBudgetRepoError> {
        let mut rows = self.0.lock().unwrap();
        let before = rows.len();
        rows.retain(|row| row.id != id);
        if rows.len() == before {
            Err(ProviderBudgetRepoError::NotFound)
        } else {
            Ok(())
        }
    }
}

fn actor(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

fn platform_admin() -> Actor {
    actor(Role::PlatformAdmin, RoleScope::Platform)
}

fn org_admin(org: OrgId) -> Actor {
    actor(Role::OrgAdmin, RoleScope::Org(org))
}

fn service() -> ProviderBudgetService<MemRepo, UlidGen> {
    ProviderBudgetService::new(MemRepo::default(), UlidGen)
}

fn request(owner_org: Option<OrgId>, provider: &str) -> CreateProviderBudget {
    CreateProviderBudget {
        owner_org,
        provider: provider.to_owned(),
        budget_limit: Some(Decimal::new(100, 0)),
        time_period: "1d".to_owned(),
    }
}

#[tokio::test]
async fn provider_budget_admin_requires_platform_admin_for_global_scope() {
    let svc = service();
    let org = OrgId::new(Ulid::new());
    // An organization administrator cannot create, change or delete the platform budget.
    assert_eq!(
        svc.create(&org_admin(org), request(None, "openai")).await,
        Err(ProviderBudgetError::Forbidden)
    );
    let global = svc
        .create(&platform_admin(), request(None, "openai"))
        .await
        .unwrap();
    let update = || ProviderBudgetUpdate {
        budget_limit: None,
        time_period: "1h".to_owned(),
    };
    // It cannot even see it: the platform budget does not exist for it.
    assert_eq!(
        svc.get(&org_admin(org), global.id).await,
        Err(ProviderBudgetError::NotFound)
    );
    assert_eq!(
        svc.update(&org_admin(org), global.id, 1, update()).await,
        Err(ProviderBudgetError::NotFound)
    );
    assert_eq!(
        svc.delete(&org_admin(org), global.id).await,
        Err(ProviderBudgetError::NotFound)
    );
    // A platform viewer reads it and writes nothing.
    let viewer = actor(Role::PlatformViewer, RoleScope::Platform);
    assert!(svc.get(&viewer, global.id).await.is_ok());
    assert_eq!(
        svc.update(&viewer, global.id, 1, update()).await,
        Err(ProviderBudgetError::Forbidden)
    );
    assert_eq!(
        svc.update(&platform_admin(), global.id, 1, update()).await,
        Ok(2)
    );
}

#[tokio::test]
async fn org_admin_manages_only_own_org_budgets_and_sees_nothing_else() {
    let svc = service();
    let (mine, other) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let own = svc
        .create(&org_admin(mine), request(Some(mine), "openai"))
        .await
        .unwrap();
    assert_eq!(
        svc.create(&org_admin(mine), request(Some(other), "openai"))
            .await,
        Err(ProviderBudgetError::Forbidden)
    );
    svc.create(&platform_admin(), request(Some(other), "openai"))
        .await
        .unwrap();
    svc.create(&platform_admin(), request(None, "anthropic"))
        .await
        .unwrap();

    let listed = svc.list(&org_admin(mine)).await.unwrap();
    assert_eq!(
        listed.iter().map(|b| b.id).collect::<Vec<_>>(),
        vec![own.id]
    );
    assert_eq!(svc.list(&platform_admin()).await.unwrap().len(), 3);
    let member = actor(
        Role::Member,
        RoleScope::Team(litellm_domain::ids::TeamId::new(Ulid::new())),
    );
    assert_eq!(
        svc.create(&member, request(Some(mine), "x")).await,
        Err(ProviderBudgetError::Forbidden)
    );
    assert!(svc.list(&member).await.unwrap().is_empty());
}

#[tokio::test]
async fn invalid_scope_provider_limit_and_period_are_refused() {
    let svc = service();
    let root = platform_admin();
    let bad_provider = request(None, "has space");
    assert_eq!(
        svc.create(&root, bad_provider).await,
        Err(ProviderBudgetError::InvalidProvider)
    );
    let zero = CreateProviderBudget {
        budget_limit: Some(Decimal::ZERO),
        ..request(None, "openai")
    };
    assert_eq!(
        svc.create(&root, zero).await,
        Err(ProviderBudgetError::InvalidLimit)
    );
    let bad_period = CreateProviderBudget {
        time_period: "1w".to_owned(),
        ..request(None, "openai")
    };
    assert_eq!(
        svc.create(&root, bad_period).await,
        Err(ProviderBudgetError::InvalidPeriod)
    );
    svc.create(&root, request(None, "openai")).await.unwrap();
    assert_eq!(
        svc.create(&root, request(None, "openai")).await,
        Err(ProviderBudgetError::Duplicate)
    );
}
