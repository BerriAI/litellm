//! PTU fixed-cost accrual job (design §8.16, A.3.10 #8; D4, D30, D36; ruling E-T22-1): daily at
//! 00:15 UTC each fixed-cost deployment is charged, for each of the last `lookback_days` UTC days,
//! as one `accrue` on its owner's system team anchored at that day's start, idempotent on a
//! request id derived from `(deployment, day)`; a day that failed earlier is therefore charged by
//! a later run, and a charged day reads back `Existing`. Deployment days that cannot be charged
//! are reported in one `failed_tracking_spend` event and fail the run.
//!
//! The accruals are not fenced by the lease: a deposed leader can only replay the same
//! deterministic request ids, which the ledger answers with the existing result. Only the alert
//! write is fenced.

use std::collections::{BTreeMap, BTreeSet};

use jiff::civil::{Date, Time};
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::admission::scopes::entity_scopes;
use litellm_domain::billing::ptu::{DailyCharge, daily_charge};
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

/// The default number of UTC days a run settles (ruling E-T22-1).
pub const DEFAULT_PTU_LOOKBACK_DAYS: u32 = 7;

/// A PTU accrual lookback that cannot be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PtuConfigError {
    #[error("ptu lookback must be at least one day")]
    NoDays,
    /// The oldest request id a run may write (the start of the oldest settled day, up to
    /// `lookback_days + 1` days ago) must stay younger than the billing archive's
    /// `older_than`, or archiving and a same-key accrual race into a re-insert (ruling E-T12-1).
    #[error("ptu lookback of {lookback_days} days reaches the billing archive horizon")]
    BeyondArchive { lookback_days: u32 },
}

/// Checks a PTU lookback of `lookback_days` UTC days against the billing archive's age threshold
/// `archive_older_than` (the rule of [`PtuAccrual::new`], for configuration checks): at least
/// one day, and `lookback_days + 1` days shorter than `archive_older_than` (E-T12-1).
pub fn check_lookback(
    lookback_days: u32,
    archive_older_than: std::time::Duration,
) -> Result<(), PtuConfigError> {
    if lookback_days == 0 {
        return Err(PtuConfigError::NoDays);
    }
    let reach = u64::from(lookback_days)
        .checked_add(1)
        .and_then(|days| days.checked_mul(86_400))
        .ok_or(PtuConfigError::BeyondArchive { lookback_days })?;
    if reach >= archive_older_than.as_secs() {
        return Err(PtuConfigError::BeyondArchive { lookback_days });
    }
    Ok(())
}

/// Accrues the PTU fixed cost of the last `lookback_days` UTC days (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct PtuAccrual<B, C, G> {
    repo: B,
    clock: C,
    ids: G,
    lookback_days: u32,
}

impl<B, C, G> PtuAccrual<B, C, G> {
    /// `lookback_days` UTC days, ending with yesterday, are settled per run. It must be at least
    /// 1, `lookback_days + 1` days must be shorter than `archive_older_than` (the billing
    /// archive's age threshold, E-T12-1), and the billing repository's `accrual_lookback_days`
    /// must not be smaller.
    pub fn new(
        repo: B,
        clock: C,
        ids: G,
        lookback_days: u32,
        archive_older_than: std::time::Duration,
    ) -> Result<Self, PtuConfigError> {
        check_lookback(lookback_days, archive_older_than)?;
        Ok(PtuAccrual {
            repo,
            clock,
            ids,
            lookback_days,
        })
    }
}

/// One UTC day: `[start, end)`.
#[derive(Debug, Clone, Copy)]
struct Day {
    date: Date,
    start: Timestamp,
    end: Timestamp,
}

impl Day {
    /// The `lookback` UTC days before the one containing `now`, oldest first.
    fn before(now: Timestamp, lookback: u32) -> Result<Vec<Day>, String> {
        let today = now.to_zoned(TimeZone::UTC).date();
        (1..=i64::from(lookback))
            .rev()
            .map(|back| {
                today
                    .checked_sub(jiff::Span::new().days(back))
                    .map_err(|e| e.to_string())
                    .and_then(Day::of)
            })
            .collect()
    }

    fn of(date: Date) -> Result<Day, String> {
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
            captured_model: None,
            parent_resource: None,
            contract: SettlementContract::PriceContract,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount,
                units: BTreeMap::from([(Meter::WallClockSecond, seconds)]),
                price_version,
            },
            // The deployment's own contract amount (§8.16), not a catalog price: no cost adjustment
            // applies, the accrual is priced at the day it covers.
            priced_at: day.start,
        },
        detail: UsageDetail::Service {
            family: EndpointFamily::Provisioned,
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
        period_anchor: day.start,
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
        let charge = daily_charge(
            day.start,
            day.end,
            d.created_at,
            d.enabled,
            d.ptu_count,
            d.cost_per_ptu_per_hour,
        )
        .map_err(|e| e.to_string())?;
        let Some(DailyCharge { hours, amount }) = charge else {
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
        let days = Day::before(self.clock.now(), self.lookback_days)
            .map_err(|reason| RunFailure::failed(reason).into_job_error(event))?;
        let Some(latest) = days.last() else {
            return Ok(());
        };
        let inventory = match self.repo.ptu_inventory(latest.end).await {
            Ok(inventory) => inventory,
            Err(fenced @ JobError::Fenced { .. }) => return Err(fenced),
            Err(error) => return Err(RunFailure::failed(error).into_job_error(event)),
        };
        let mut failed = Vec::new();
        for day in &days {
            for d in &inventory.deployments {
                if let Err(reason) = self.settle(d, day, inventory.price_version).await {
                    tracing::error!(event, deployment = %d.id, day = %day.date, %reason);
                    failed.push(FailedPtuAccrual {
                        deployment: d.id,
                        provider: d.provider.clone(),
                        day: day.date,
                        reason,
                    });
                }
            }
        }
        if failed.is_empty() {
            return Ok(());
        }
        let id = EventId::new(self.ids.ulid());
        match self.repo.report_failed_ptu(lease, id, &failed).await {
            Ok(()) => {}
            Err(fenced @ JobError::Fenced { .. }) => return Err(fenced),
            Err(error) => {
                tracing::error!(event, %error, "cannot record the failed_tracking_spend event");
            }
        }
        let reason = format!(
            "{} deployment days not accrued over the last {} days",
            failed.len(),
            days.len()
        );
        Err(RunFailure::failed(reason).into_job_error(event))
    }
}
