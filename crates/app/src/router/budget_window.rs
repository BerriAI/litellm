//! Provider budget routing (design §8.24.8): the `budget_window` filter of step ③, the spend
//! recorder that feeds the window counters after a settlement, and the sync task that reads
//! the counters and the stored budgets once per refresh period.
//!
//! This is a routing preference, never the hard budget of §8.2. When the counters cannot be read
//! the filter steps aside (fail open) and the sync task raises a warning.
//!
//! A provider budget governs the deployments of its own scope: the platform budget the global
//! deployments of the provider, an organization's budget that organization's own deployments.
//! Counters of two scopes never share a key.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use jiff::Timestamp;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::router::budget_window::{
    BudgetKind, BudgetPeriod, CounterKey, exceeded, window_start,
};
use litellm_ports::budget_window::{
    BudgetWindow, DeploymentSpend, ProviderBudgetRepo, SettledSpend, StoredProviderBudget,
};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use rust_decimal::Decimal;

use crate::config::{Snapshot, SnapshotHandle};

/// The counter id of a provider budget: the scope and the provider, so two scopes never share.
pub fn provider_counter_id(owner: Option<OrgId>, provider: &str) -> String {
    let scope = owner.map_or_else(|| "global".to_owned(), |org| org.to_string());
    format!("{scope}:{provider}")
}

#[derive(Debug, Default)]
struct WindowState {
    budgets: Vec<StoredProviderBudget>,
    spent: HashMap<CounterKey, Decimal>,
    /// The counters were read in the last refresh; when not, no deployment is filtered.
    readable: bool,
}

struct Inner {
    store: Arc<dyn BudgetWindow>,
    state: ArcSwap<WindowState>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
}

/// The window counters as the router and the settlement see them.
#[derive(Clone)]
pub struct BudgetWindows {
    inner: Arc<Inner>,
}

/// One counter a deployment's spend adds to or is judged by.
struct Applicable {
    key: CounterKey,
    limit: Option<Decimal>,
    period: BudgetPeriod,
}

impl BudgetWindows {
    pub fn new(
        store: Arc<dyn BudgetWindow>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
    ) -> BudgetWindows {
        BudgetWindows {
            inner: Arc::new(Inner {
                store,
                state: ArcSwap::from_pointee(WindowState::default()),
                snapshot,
                clock,
            }),
        }
    }

    fn now(&self) -> Timestamp {
        self.inner.clock.now()
    }

    /// The counters of `row`: its own budget and the provider budget of its scope.
    fn applicable(
        snapshot: &Snapshot,
        budgets: &[StoredProviderBudget],
        row: &DeploymentRow,
        now: Timestamp,
    ) -> Vec<Applicable> {
        let mut out = Vec::new();
        let mut push = |kind, id: String, limit, period: BudgetPeriod| match window_start(
            &period, now,
        ) {
            Ok(start) => out.push(Applicable {
                key: CounterKey {
                    kind,
                    id,
                    window_start: start.as_second(),
                },
                limit,
                period,
            }),
            Err(error) => {
                tracing::error!(%error, deployment = %row.id, "budget window cannot be computed");
            }
        };
        if let Some(budget) = &row.params.budget {
            push(
                BudgetKind::Deployment,
                row.id.to_string(),
                Some(budget.max_budget),
                budget.period,
            );
        }
        for budget in budgets
            .iter()
            .filter(|budget| budget.provider == row.provider && budget.owner_org == row.owner_org)
        {
            push(
                BudgetKind::Provider,
                provider_counter_id(budget.owner_org, &budget.provider),
                budget.budget_limit,
                budget.period,
            );
        }
        // The tags of an organization's own deployment may carry a routing budget of that
        // organization's tag of the same name; a global deployment has no tag rows.
        let tags = row
            .owner_org
            .and_then(|org| snapshot.orgs.get(&org))
            .into_iter()
            .flat_map(|config| config.tags.iter())
            .filter(|tag| row.tags.contains(&tag.name));
        for tag in tags {
            if let Some(budget) = tag
                .limit_policy
                .as_ref()
                .and_then(|policy| policy.routing_budget.as_ref())
            {
                push(
                    BudgetKind::Tag,
                    tag.id.to_string(),
                    Some(budget.max_budget),
                    budget.period,
                );
            }
        }
        out
    }

    /// Whether the window spend of `row` reached a limit. A deployment without a limit is never
    /// excluded, and nothing is excluded while the counters are unreadable.
    pub fn excludes(&self, row: &DeploymentRow) -> bool {
        let state = self.inner.state.load();
        if !state.readable {
            return false;
        }
        let snapshot = self.inner.snapshot.load();
        Self::applicable(&snapshot, &state.budgets, row, self.now())
            .iter()
            .any(|counter| {
                let spent = state.spent.get(&counter.key).copied().unwrap_or_default();
                exceeded(spent, counter.limit)
            })
    }

    /// Reads the stored budgets and every counter the current windows need, in one pass.
    pub async fn refresh<R: ProviderBudgetRepo>(&self, repo: &R) {
        let budgets = match repo.list_all().await {
            Ok(budgets) => budgets,
            Err(error) => {
                tracing::warn!(%error, "provider budgets unreadable, the budget filter keeps its last state");
                return;
            }
        };
        let snapshot = self.inner.snapshot.load();
        let now = self.now();
        let mut keys: BTreeMap<CounterKey, ()> = BTreeMap::new();
        for row in all_deployments(&snapshot) {
            for counter in Self::applicable(&snapshot, &budgets, row, now) {
                keys.insert(counter.key, ());
            }
        }
        let keys: Vec<CounterKey> = keys.into_keys().collect();
        let state = match self.inner.store.read_many(&keys).await {
            Ok(values) => WindowState {
                budgets,
                spent: keys.into_iter().zip(values).collect(),
                readable: true,
            },
            Err(error) => {
                tracing::warn!(%error, alert = "budget_window_unavailable", "window counters unreadable, the budget filter is skipped");
                WindowState {
                    budgets,
                    spent: HashMap::new(),
                    readable: false,
                }
            }
        };
        self.inner.state.store(Arc::new(state));
    }

    /// Runs [`BudgetWindows::refresh`] every `period` until the task is dropped.
    pub fn spawn_sync<R: ProviderBudgetRepo + 'static>(&self, repo: R, period: Duration) {
        let windows = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(period);
            loop {
                tick.tick().await;
                windows.refresh(&repo).await;
            }
        });
    }
}

impl SettledSpend for BudgetWindows {
    fn settled(&self, spend: Vec<DeploymentSpend>) {
        if spend.is_empty() {
            return;
        }
        let windows = self.clone();
        tokio::spawn(async move {
            let snapshot = windows.inner.snapshot.load();
            let state = windows.inner.state.load_full();
            let now = windows.now();
            for item in spend {
                let Some(row) = find_deployment(&snapshot, item.deployment) else {
                    continue;
                };
                for counter in Self::applicable(&snapshot, &state.budgets, row, now) {
                    let ttl = Duration::from_secs(
                        u64::try_from(counter.period.max_secs()).unwrap_or(u64::MAX),
                    );
                    if let Err(error) = windows
                        .inner
                        .store
                        .add(&counter.key, item.amount, ttl)
                        .await
                    {
                        tracing::warn!(%error, deployment = %item.deployment, "window counter not added");
                    }
                }
            }
        });
    }
}

fn all_deployments(snapshot: &Snapshot) -> impl Iterator<Item = &DeploymentRow> {
    snapshot.global.deployments.iter().chain(
        snapshot
            .orgs
            .values()
            .flat_map(|config| config.deployments.iter()),
    )
}

/// The deployment of `id` among those a snapshot holds, for callers that only know its id.
pub fn find_deployment(snapshot: &Snapshot, id: DeploymentId) -> Option<&DeploymentRow> {
    all_deployments(snapshot).find(|row| row.id == id)
}
