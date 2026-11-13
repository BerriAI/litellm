//! Gauges that come from the ledger and the tenancy tables (design §8.19.7): the platform-wide
//! user and team counts, which carry no tenant label, and the budget balance of the organizations
//! on the bootstrap whitelist. Both are read at scrape time through [`PlatformStats`].

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_ports::telemetry::{GaugeSample, PlatformCounts, PlatformStats, ScrapeSource};
use rust_decimal::prelude::ToPrimitive;

/// How long the platform counts are reused before the next scrape reads them again.
pub const COUNTS_TTL: Duration = Duration::from_secs(60);

/// `litellm_active_users`, `litellm_total_users`, `litellm_teams_count` and
/// `litellm_team_members_metric`, read at most once per `ttl`.
pub struct PlatformCountsSource {
    stats: Arc<dyn PlatformStats>,
    ttl: Duration,
    cached: Mutex<Option<(Instant, PlatformCounts)>>,
}

impl PlatformCountsSource {
    pub fn new(stats: Arc<dyn PlatformStats>, ttl: Duration) -> PlatformCountsSource {
        PlatformCountsSource {
            stats,
            ttl,
            cached: Mutex::new(None),
        }
    }

    fn cached(&self) -> Option<(Instant, PlatformCounts)> {
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn counts(&self) -> Option<PlatformCounts> {
        let cached = self.cached();
        if let Some((read_at, counts)) = cached
            && read_at.elapsed() < self.ttl
        {
            return Some(counts);
        }
        match self.stats.counts().await {
            Ok(counts) => {
                *self.cached.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some((Instant::now(), counts));
                Some(counts)
            }
            Err(error) => {
                tracing::warn!(%error, "platform_counts_scrape_failed");
                cached.map(|(_, counts)| counts)
            }
        }
    }
}

fn plain(name: &'static str, value: u64) -> GaugeSample {
    GaugeSample {
        name,
        labels: Vec::new(),
        value: value.to_f64().unwrap_or(f64::NAN),
    }
}

impl ScrapeSource for PlatformCountsSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let Some(counts) = self.counts().await else {
                return Vec::new();
            };
            vec![
                plain("litellm_active_users", counts.active_users),
                plain("litellm_total_users", counts.total_users),
                plain("litellm_teams_count", counts.teams),
                plain("litellm_team_members_metric", counts.team_members),
            ]
        })
    }
}

/// `litellm_org_remaining_budget`, `litellm_org_max_budget` and `litellm_org_budget_remaining_hours`
/// of the whitelisted organizations only.
pub struct OrgBudgetSource {
    stats: Arc<dyn PlatformStats>,
    whitelist: Vec<OrgId>,
}

impl OrgBudgetSource {
    pub fn new(stats: Arc<dyn PlatformStats>, whitelist: &BTreeSet<OrgId>) -> OrgBudgetSource {
        OrgBudgetSource {
            stats,
            whitelist: whitelist.iter().copied().collect(),
        }
    }
}

fn org_sample(name: &'static str, org: OrgId, value: f64) -> GaugeSample {
    GaugeSample {
        name,
        labels: vec![("org", org.to_string())],
        value,
    }
}

impl ScrapeSource for OrgBudgetSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            if self.whitelist.is_empty() {
                return Vec::new();
            }
            let balances = match self.stats.org_budgets(&self.whitelist).await {
                Ok(balances) => balances,
                Err(error) => {
                    tracing::warn!(%error, "org_budget_scrape_failed");
                    return Vec::new();
                }
            };
            balances
                .into_iter()
                .filter(|balance| self.whitelist.contains(&balance.org))
                .flat_map(|balance| {
                    let remaining = balance.remaining.to_f64().unwrap_or(f64::NAN);
                    let max = balance.max.to_f64().unwrap_or(f64::NAN);
                    [
                        Some(org_sample(
                            "litellm_org_remaining_budget",
                            balance.org,
                            remaining,
                        )),
                        Some(org_sample("litellm_org_max_budget", balance.org, max)),
                        balance.remaining_hours.map(|hours| {
                            org_sample("litellm_org_budget_remaining_hours", balance.org, hours)
                        }),
                    ]
                    .into_iter()
                    .flatten()
                })
                .collect()
        })
    }
}
