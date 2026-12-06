//! Provider budget routing (design §8.24.8): the `budget_window` filter, its counters and the
//! provider budget scopes.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::router::RouterError;
use litellm_app::router::budget_window::{BudgetWindows, provider_counter_id};
use litellm_domain::ids::{DeploymentId, OrgId, ProviderBudgetId};
use litellm_domain::router::budget_window::{
    BudgetKind, BudgetPeriod, CounterKey, RoutingBudget, window_start,
};
use litellm_domain::router::policy::DeploymentParams;
use litellm_ports::budget_window::{
    BudgetWindow, BudgetWindowError, DeploymentSpend, NewProviderBudget, ProviderBudgetRepo,
    ProviderBudgetRepoError, ProviderBudgetSettings, SettledSpend, StoredProviderBudget,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::fixture::{FixedClock, World, ask};
use crate::support::bounded;

const NOW_MS: i64 = 1_793_491_200_000;

fn day() -> BudgetPeriod {
    "1d".parse().unwrap()
}

fn window_of(period: &BudgetPeriod) -> i64 {
    window_start(period, Timestamp::from_millisecond(NOW_MS).unwrap())
        .unwrap()
        .as_second()
}

#[derive(Default)]
struct Counters {
    values: Mutex<HashMap<CounterKey, Decimal>>,
    down: AtomicBool,
}

impl BudgetWindow for Counters {
    fn add<'a>(
        &'a self,
        key: &'a CounterKey,
        amount: Decimal,
        _ttl: Duration,
    ) -> BoxFuture<'a, Result<(), BudgetWindowError>> {
        Box::pin(async move {
            *self.values.lock().unwrap().entry(key.clone()).or_default() += amount;
            Ok(())
        })
    }

    fn read_many<'a>(
        &'a self,
        keys: &'a [CounterKey],
    ) -> BoxFuture<'a, Result<Vec<Decimal>, BudgetWindowError>> {
        Box::pin(async move {
            if self.down.load(Ordering::SeqCst) {
                return Err(BudgetWindowError::Unavailable);
            }
            let values = self.values.lock().unwrap();
            Ok(keys
                .iter()
                .map(|key| values.get(key).copied().unwrap_or_default())
                .collect())
        })
    }
}

struct Budgets(Vec<StoredProviderBudget>);

impl ProviderBudgetRepo for Budgets {
    async fn create(
        &self,
        _: &AuditEntry,
        _: &NewProviderBudget,
    ) -> Result<StoredProviderBudget, ProviderBudgetRepoError> {
        Err(ProviderBudgetRepoError::Db("read only".to_owned()))
    }

    async fn get(
        &self,
        id: ProviderBudgetId,
    ) -> Result<Option<StoredProviderBudget>, ProviderBudgetRepoError> {
        Ok(self.0.iter().find(|budget| budget.id == id).cloned())
    }

    async fn list_all(&self) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        Ok(self.0.clone())
    }

    async fn list_in(
        &self,
        _: &litellm_ports::platform::AdminReach,
    ) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        Err(ProviderBudgetRepoError::Db("the router never lists for an administrator".to_owned()))
    }

    async fn update(
        &self,
        _: &AuditEntry,
        _: ProviderBudgetId,
        _: u64,
        _: &ProviderBudgetSettings,
    ) -> Result<u64, ProviderBudgetRepoError> {
        Err(ProviderBudgetRepoError::Db("read only".to_owned()))
    }

    async fn delete(
        &self,
        _: &AuditEntry,
        _: ProviderBudgetId,
    ) -> Result<(), ProviderBudgetRepoError> {
        Err(ProviderBudgetRepoError::Db("read only".to_owned()))
    }
}

fn provider_budget(
    owner_org: Option<OrgId>,
    provider: &str,
    limit: Option<i64>,
) -> StoredProviderBudget {
    StoredProviderBudget {
        id: ProviderBudgetId::new(Ulid::new()),
        owner_org,
        provider: provider.to_owned(),
        budget_limit: limit.map(|limit| Decimal::new(limit, 0)),
        period: day(),
        created_at: Timestamp::UNIX_EPOCH,
        updated_at: Timestamp::UNIX_EPOCH,
        version: 1,
    }
}

fn own_budget(max: i64) -> DeploymentParams {
    DeploymentParams {
        budget: Some(RoutingBudget {
            max_budget: Decimal::new(max, 0),
            period: day(),
        }),
        ..DeploymentParams::default()
    }
}

fn deployment_key(id: DeploymentId) -> CounterKey {
    CounterKey {
        kind: BudgetKind::Deployment,
        id: id.to_string(),
        window_start: window_of(&day()),
    }
}

fn provider_key(owner: Option<OrgId>, provider: &str) -> CounterKey {
    CounterKey {
        kind: BudgetKind::Provider,
        id: provider_counter_id(owner, provider),
        window_start: window_of(&day()),
    }
}

fn spend(counters: &Counters, key: CounterKey, amount: i64) {
    *counters.values.lock().unwrap().entry(key).or_default() += Decimal::new(amount, 0);
}

struct Rig {
    fx: super::fixture::Fx,
    counters: std::sync::Arc<Counters>,
    windows: BudgetWindows,
}

async fn rig(mut w: World, case: &str) -> Rig {
    let clock = FixedClock::at_ms(NOW_MS);
    w.clock = clock.clone();
    let handle = w.publish().await;
    let mut fx = w.start(case).await;
    let counters = std::sync::Arc::new(Counters::default());
    let windows = BudgetWindows::new(counters.clone(), handle, clock);
    fx.router = fx.router.with_budget_windows(windows.clone());
    Rig {
        fx,
        counters,
        windows,
    }
}

#[tokio::test]
async fn deployment_at_or_over_budget_is_filtered_and_all_filtered_is_the_named_error() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let capped = w.deployment_with(g, "openai", |row| row.params = own_budget(10));
        let other = w.deployment_with(g, "openai", |row| row.params = own_budget(5));
        let r = rig(w, "router_budget_window_filter").await;

        // Below both limits both are candidates.
        r.windows.refresh(&Budgets(Vec::new())).await;
        assert!(r.fx.route(&ask(g)).await.is_ok());

        spend(&r.counters, deployment_key(capped), 10);
        r.windows.refresh(&Budgets(Vec::new())).await;
        for _ in 0..6 {
            assert_eq!(r.fx.chosen(g).await, other);
        }

        spend(&r.counters, deployment_key(other), 5);
        r.windows.refresh(&Budgets(Vec::new())).await;
        assert!(matches!(
            r.fx.route(&ask(g)).await,
            Err(RouterError::NoDeploymentsWithProviderBudgetRouting)
        ));
    })
    .await;
}

#[tokio::test]
async fn none_limit_means_unlimited_not_dropped() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let only = w.deployment(g, "openai");
        let r = rig(w, "router_budget_window_unlimited").await;
        spend(&r.counters, provider_key(None, "openai"), 1_000_000);
        r.windows
            .refresh(&Budgets(vec![provider_budget(None, "openai", None)]))
            .await;
        assert_eq!(r.fx.chosen(g).await, only);
    })
    .await;
}

#[tokio::test]
async fn provider_budget_filters_the_deployments_of_its_own_scope_only() {
    bounded(async {
        let mut w = World::new();
        let org = w.org;
        let other_org = OrgId::new(Ulid::new());
        let global_group = w.group("gpt", Default::default());
        let global = w.deployment(global_group, "openai");
        let private_group = w.private_group(Some(org), "private");
        let private = w.deployment(private_group, "openai");
        let r = rig(w, "router_budget_window_scopes").await;

        // The platform budget of openai is spent: the global deployment is out, the
        // organization's own deployment is not governed by it.
        spend(&r.counters, provider_key(None, "openai"), 50);
        // Another organization's budget is spent too: it governs nobody here.
        spend(&r.counters, provider_key(Some(other_org), "openai"), 50);
        let budgets = Budgets(vec![
            provider_budget(None, "openai", Some(50)),
            provider_budget(Some(other_org), "openai", Some(50)),
        ]);
        r.windows.refresh(&budgets).await;
        assert!(matches!(
            r.fx.route(&ask(global_group)).await,
            Err(RouterError::NoDeploymentsWithProviderBudgetRouting)
        ));
        assert_eq!(r.fx.chosen(private_group).await, private);

        // The organization's own budget is spent: its deployment is out.
        spend(&r.counters, provider_key(Some(org), "openai"), 7);
        let own = Budgets(vec![provider_budget(Some(org), "openai", Some(7))]);
        r.windows.refresh(&own).await;
        assert!(matches!(
            r.fx.route(&ask(private_group)).await,
            Err(RouterError::NoDeploymentsWithProviderBudgetRouting)
        ));
        assert_eq!(r.fx.chosen(global_group).await, global);
    })
    .await;
}

#[tokio::test]
async fn redis_unavailable_skips_the_filter_with_an_alert() {
    bounded(async {
        let mut w = World::new();
        let g = w.group("gpt", Default::default());
        let capped = w.deployment_with(g, "openai", |row| row.params = own_budget(1));
        let r = rig(w, "router_budget_window_redis_down").await;
        spend(&r.counters, deployment_key(capped), 5);
        r.windows.refresh(&Budgets(Vec::new())).await;
        assert!(matches!(
            r.fx.route(&ask(g)).await,
            Err(RouterError::NoDeploymentsWithProviderBudgetRouting)
        ));
        r.counters.down.store(true, Ordering::SeqCst);
        r.windows.refresh(&Budgets(Vec::new())).await;
        assert_eq!(r.fx.chosen(g).await, capped);
    })
    .await;
}

#[tokio::test]
async fn counters_are_added_after_settlement_success_only() {
    bounded(async {
        let mut w = World::new();
        let org = w.org;
        let global_group = w.group("gpt", Default::default());
        let global = w.deployment_with(global_group, "openai", |row| row.params = own_budget(100));
        let private_group = w.private_group(Some(org), "private");
        let private = w.deployment(private_group, "openai");
        let r = rig(w, "router_budget_window_settled").await;
        r.windows
            .refresh(&Budgets(vec![
                provider_budget(None, "openai", Some(100)),
                provider_budget(Some(org), "openai", Some(100)),
            ]))
            .await;

        // Nothing is counted before a settlement reports.
        assert!(r.counters.values.lock().unwrap().is_empty());
        r.windows.settled(vec![
            DeploymentSpend {
                deployment: global,
                amount: Decimal::new(25, 1),
            },
            DeploymentSpend {
                deployment: private,
                amount: Decimal::new(4, 0),
            },
        ]);
        for _ in 0..50 {
            if r.counters.values.lock().unwrap().len() >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let values = r.counters.values.lock().unwrap();
        assert_eq!(
            values.get(&deployment_key(global)),
            Some(&Decimal::new(25, 1))
        );
        assert_eq!(
            values.get(&provider_key(None, "openai")),
            Some(&Decimal::new(25, 1))
        );
        assert_eq!(
            values.get(&provider_key(Some(org), "openai")),
            Some(&Decimal::new(4, 0))
        );
        assert_eq!(values.len(), 3);
    })
    .await;
}

#[tokio::test]
async fn a_deployment_serving_a_tag_over_its_routing_budget_is_filtered() {
    bounded(async {
        let mut w = World::new();
        let org = w.org;
        let group = w.private_group(Some(org), "private");
        let gold = w.deployment_with(group, "openai", |row| row.tags = vec!["gold".to_owned()]);
        let plain = w.deployment(group, "openai");
        let tag_id = litellm_domain::ids::TagId::new(Ulid::new());
        w.org_tags.push(litellm_ports::config::TagRow {
            id: tag_id,
            name: "gold".to_owned(),
            limit_policy: Some(litellm_domain::limits::LimitPolicy {
                routing_budget: Some(RoutingBudget {
                    max_budget: Decimal::new(3, 0),
                    period: day(),
                }),
                ..Default::default()
            }),
            version: 1,
        });
        let r = rig(w, "router_budget_window_tag").await;
        let tag_key = CounterKey {
            kind: BudgetKind::Tag,
            id: tag_id.to_string(),
            window_start: window_of(&day()),
        };
        r.windows.refresh(&Budgets(Vec::new())).await;
        r.windows.settled(vec![DeploymentSpend {
            deployment: gold,
            amount: Decimal::new(3, 0),
        }]);
        for _ in 0..50 {
            if r.counters.values.lock().unwrap().contains_key(&tag_key) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        r.windows.refresh(&Budgets(Vec::new())).await;
        for _ in 0..6 {
            assert_eq!(r.fx.chosen(group).await, plain);
        }
    })
    .await;
}
