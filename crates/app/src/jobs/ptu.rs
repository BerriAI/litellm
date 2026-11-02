//! PTU fixed-cost accrual job (design §8.16, A.3.10 #8; D4, D30, D36): daily at 00:15 UTC each
//! fixed-cost deployment is charged for the previous UTC day as one `accrue` on its owner's
//! system team, idempotent on a request id derived from `(deployment, day)`. Deployments that
//! cannot be charged are reported in one `failed_tracking_spend` event and fail the run.

use std::collections::{BTreeMap, BTreeSet};

use jiff::civil::{Date, Time};
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::admission::scopes::entity_scopes;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, EventId, RequestId};
use litellm_domain::limits::account::derived_id;
use litellm_domain::limits::{LimitPolicy, LimitScope, ScopeKind};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::billing::{
    Accrual, Attribution, BillingError, BillingRepo, BudgetScope, FailedPtuAccrual, OperationKey,
    OperationSpec, PtuDeployment, PtuRepo, SettleOutcome, SystemTeam,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use rust_decimal::Decimal;
use ulid::Ulid;

use super::{Job, RunFailure, Schedule};

const PTU_FIXED_COST: JobName = JobName("ptu_fixed_cost");
/// When the previous UTC day is settled (§8.16).
const PTU_FIXED_COST_AT: Time = Time::constant(0, 15, 0, 0);
/// Namespace of the `(deployment, day)` request id (D4 `derived_id`).
const PTU_NAMESPACE: &str = "ptu";
/// A concurrent duplicate accrual is retryable (`BillingError::Conflict`); the retry reads the
/// committed result.
const ACCRUE_ATTEMPTS: usize = 3;
const LOW_80_BITS: u128 = (1 << 80) - 1;

/// Accrues the PTU fixed cost of the previous UTC day (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct PtuAccrual<B, C, G> {
    pub repo: B,
    pub clock: C,
    pub ids: G,
}

/// One UTC day: `[start, end)`.
#[derive(Debug, Clone, Copy)]
struct Day {
    date: Date,
    start: Timestamp,
    end: Timestamp,
}

impl Day {
    /// The UTC day before the one containing `now`.
    fn before(now: Timestamp) -> Result<Day, String> {
        let date = now
            .to_zoned(TimeZone::UTC)
            .date()
            .yesterday()
            .map_err(|e| e.to_string())?;
        let start = date
            .to_zoned(TimeZone::UTC)
            .map_err(|e| e.to_string())?
            .timestamp();
        let end = start
            .checked_add(SignedDuration::from_hours(24))
            .map_err(|e| e.to_string())?;
        Ok(Day { date, start, end })
    }
}

/// The hours and amount one deployment is charged for `day` (D30): its active hours are
/// `ceil((end − max(start, created_at)) / 1 h)` while it is enabled now; a disabled or not yet
/// created deployment is charged nothing (`None`).
fn charge(d: &PtuDeployment, day: &Day) -> Result<Option<(u64, Money)>, String> {
    let from = day.start.max(d.created_at);
    if !d.enabled || from >= day.end {
        return Ok(None);
    }
    let active = day.end.duration_since(from);
    let whole = u64::try_from(active.as_secs()).map_err(|e| e.to_string())?;
    let hours = whole / 3600 + u64::from(whole % 3600 != 0 || active.subsec_nanos() != 0);
    let amount = Decimal::from(d.ptu_count)
        .checked_mul(d.cost_per_ptu_per_hour)
        .and_then(|per_hour| per_hour.checked_mul(Decimal::from(hours)))
        .ok_or_else(|| "amount overflow".to_owned())?;
    Ok(Some((hours, Money::new(amount))))
}

/// `Ulid::from_parts(day start in ms, low 80 bits of derived_id("ptu", [deployment, day]))`: the
/// time part is the settled day, so the archive partition by request month is that day's (D30).
fn request_id(deployment: DeploymentId, day: &Day) -> Result<RequestId, String> {
    let ms = u64::try_from(day.start.as_millisecond()).map_err(|e| e.to_string())?;
    let (deployment, date) = (deployment.ulid().to_string(), day.date.to_string());
    let derived = derived_id(PTU_NAMESPACE, &[deployment.as_str(), date.as_str()]);
    let random = u128::from_be_bytes(derived) & LOW_80_BITS;
    Ok(RequestId::from_ulid(Ulid::from_parts(ms, random)))
}

/// The budget scopes of the system team and its organization that cover `resource`, in
/// admission order.
fn budgets(team: &SystemTeam, resource: ResourceRef) -> Vec<BudgetScope> {
    let owners: [(LimitScope, &Option<LimitPolicy>, u64); 2] = [
        (
            LimitScope::owner(ScopeKind::Team, team.team.to_string()),
            &team.team_policy,
            team.team_version,
        ),
        (
            LimitScope::owner(ScopeKind::Org, team.org.to_string()),
            &team.org_policy,
            team.org_version,
        ),
    ];
    owners
        .iter()
        .filter_map(|(scope, policy, version)| {
            policy
                .as_ref()
                .map(|p| entity_scopes(scope, p, *version, resource))
        })
        .flatten()
        .filter_map(|s| {
            s.budget.map(|budget| BudgetScope {
                scope: s.scope,
                budget,
                policy_version: s.policy_version,
            })
        })
        .collect()
}

/// The accrual of `hours` of `d` on `team` for `day`.
fn accrual(
    d: &PtuDeployment,
    team: &SystemTeam,
    day: &Day,
    hours: u64,
    amount: Money,
    price_version: PriceVersion,
) -> Result<Accrual, String> {
    let seconds = Quantity::from_u64(hours.checked_mul(3600).ok_or("hours overflow")?);
    let resource = ResourceRef::ModelGroup(d.model_group);
    let usage = Usage {
        service: BTreeMap::from([(ServiceUnit::ProvisionedSeconds, seconds)]),
        ..Usage::estimated()
    };
    Ok(Accrual {
        attribution: Attribution {
            org: team.org,
            team: team.team,
            project: None,
            key: None,
            user: None,
            membership: None,
            end_user: None,
            tags: Vec::new(),
        },
        budgets: budgets(team, resource),
        spec: OperationSpec {
            key: OperationKey {
                request_id: request_id(d.id, day)?,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::System,
            resource,
            deployment: Some(d.id),
            provider: Some(d.provider.clone()),
            contract: SettlementContract::PriceContract,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount,
                units: BTreeMap::from([(Meter::WallClockSecond, seconds)]),
                price_version,
            },
        },
        detail: UsageDetail::Service {
            family: EndpointFamily::Chat,
            target: TargetRef::ModelGroup(d.model_group),
            deployment: Some(d.id),
            provider: d.provider.clone(),
            usage,
        },
        // A contract amount, not a catalog price: no priced meter lines.
        cost: CostBreakdown {
            total: amount,
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version,
        },
    })
}

impl<B: BillingRepo + PtuRepo, C: Clock, G: IdGen> PtuAccrual<B, C, G> {
    /// Charges one deployment for `day`; `Err` is the reason it could not be charged.
    async fn settle(
        &self,
        d: &PtuDeployment,
        day: &Day,
        price_version: Option<PriceVersion>,
    ) -> Result<(), String> {
        let Some((hours, amount)) = charge(d, day)? else {
            return Ok(());
        };
        let team = d.system_team.as_ref().ok_or("system team missing")?;
        let price_version = price_version.ok_or("no active price catalog")?;
        let a = accrual(d, team, day, hours, amount, price_version)?;
        let mut attempt = 1;
        loop {
            match self.repo.accrue(a.clone()).await {
                Ok(settled) => {
                    let replayed = settled
                        .items
                        .iter()
                        .any(|i| matches!(i.outcome, SettleOutcome::Existing { .. }));
                    tracing::info!(
                        event = "ptu_fixed_cost_accrued",
                        deployment = %d.id,
                        day = %day.date,
                        hours,
                        amount = %amount.amount(),
                        replayed
                    );
                    return Ok(());
                }
                Err(BillingError::Conflict) if attempt < ACCRUE_ATTEMPTS => attempt += 1,
                Err(error) => return Err(error.to_string()),
            }
        }
    }
}

impl<B: BillingRepo + PtuRepo, C: Clock, G: IdGen> Job for PtuAccrual<B, C, G> {
    fn name(&self) -> JobName {
        PTU_FIXED_COST
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(PTU_FIXED_COST_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let event = "ptu_fixed_cost_failed";
        let day = Day::before(self.clock.now())
            .map_err(|reason| RunFailure::failed(reason).into_job_error(event))?;
        let inventory = match self.repo.ptu_inventory(day.end).await {
            Ok(inventory) => inventory,
            Err(fenced @ JobError::Fenced { .. }) => return Err(fenced),
            Err(error) => return Err(RunFailure::failed(error).into_job_error(event)),
        };
        let mut failed = Vec::new();
        for d in &inventory.deployments {
            if let Err(reason) = self.settle(d, &day, inventory.price_version).await {
                tracing::error!(event, deployment = %d.id, day = %day.date, %reason);
                failed.push(FailedPtuAccrual {
                    deployment: d.id,
                    reason,
                });
            }
        }
        if failed.is_empty() {
            return Ok(());
        }
        let id = EventId::new(self.ids.ulid());
        match self
            .repo
            .report_failed_ptu(lease, id, day.date, &failed)
            .await
        {
            Ok(()) => {}
            Err(fenced @ JobError::Fenced { .. }) => return Err(fenced),
            Err(error) => {
                tracing::error!(event, %error, "cannot record the failed_tracking_spend event");
            }
        }
        let reason = format!(
            "{} of {} deployments not accrued for {}",
            failed.len(),
            inventory.deployments.len(),
            day.date
        );
        Err(RunFailure::failed(reason).into_job_error(event))
    }
}
