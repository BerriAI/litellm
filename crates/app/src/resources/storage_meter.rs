//! Daily storage metering of managed resources (design §8.18.7.5, §8.16 `storage_meter`): each
//! UTC day the job charges the day that ended for every `active` vector store, as one `accrue`
//! on the ledger anchored at that day's start. The request id derives from `(resource, day)`, so
//! a rerun, a second instance or a later run of the same day reads the existing accrual back.
//! The size is what the provider reports, or the size the gateway recorded when it cannot be
//! read. An accrual is a fact that already happened: the ledger takes it without a hard-budget
//! check and counts it as settled, so a scope pushed over its hard limit refuses the next
//! admission.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures_util::future::BoxFuture;
use jiff::civil::Time;
use jiff::tz::TimeZone;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::admission::scopes::entity_scopes;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{OrgId, RequestId, TeamId, VectorStoreId};
use litellm_domain::limits::account::derived_id;
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::money::Quantity;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, StorageKind, Usage};
use litellm_ports::billing::{
    Accrual, Attribution, BillingError, BillingRepo, BudgetScope, OperationKey, OperationSpec,
    SettleOutcome,
};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::resources::{ResourceRepo, ResourceRow};
use rust_decimal::Decimal;
use ulid::Ulid;

use crate::config::SnapshotHandle;
use crate::jobs::{Job, RunFailure, Schedule};

const STORAGE_METER: JobName = JobName("storage_meter");
const STORAGE_METER_AT: Time = Time::constant(0, 30, 0, 0);
const STORAGE_NAMESPACE: &str = "storage";
const LOW_80_BITS: u128 = (1 << 80) - 1;
const BYTES_PER_GB: u64 = 1 << 30;
const ACCRUE_ATTEMPTS: usize = 3;
const PAGE: u32 = 200;

/// The kinds of managed resource that hold stored bytes, with the meter that prices them.
const METERED: [(&str, StorageKind); 1] = [("vector_store", StorageKind::VectorStore)];

/// The catalog rates a storage meter is priced under.
#[derive(Debug, Clone)]
pub struct StoragePricing {
    pub prices: Prices,
    pub adjustments: Adjustments,
    pub version: PriceVersion,
}

/// Where the price of a storage meter comes from.
pub trait StoragePrices: Send + Sync {
    fn of(&self, kind: StorageKind) -> Option<StoragePricing>;
}

/// The size the provider reports for a resource, `None` when it cannot be read.
pub trait StorageSizes: Send + Sync {
    fn reported<'a>(&'a self, row: &'a ResourceRow) -> BoxFuture<'a, Option<u64>>;
}

/// Charges the storage of the active resources of the last UTC day (leader-elected, admin only).
pub struct StorageMeter<B, C> {
    ledger: B,
    resources: Arc<dyn ResourceRepo>,
    sizes: Arc<dyn StorageSizes>,
    prices: Arc<dyn StoragePrices>,
    snapshot: SnapshotHandle,
    clock: C,
}

impl<B, C> StorageMeter<B, C> {
    pub fn new(
        ledger: B,
        resources: Arc<dyn ResourceRepo>,
        sizes: Arc<dyn StorageSizes>,
        prices: Arc<dyn StoragePrices>,
        snapshot: SnapshotHandle,
        clock: C,
    ) -> StorageMeter<B, C> {
        StorageMeter {
            ledger,
            resources,
            sizes,
            prices,
            snapshot,
            clock,
        }
    }
}

struct Day {
    date: jiff::civil::Date,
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

/// `Ulid::from_parts(day start in ms, low 80 bits of derived_id("storage", [resource, day]))`.
fn request_id(resource: &str, day: &Day) -> Result<RequestId, String> {
    let ms = u64::try_from(day.start.as_millisecond()).map_err(|e| e.to_string())?;
    let date = day.date.to_string();
    let derived = derived_id(STORAGE_NAMESPACE, &[resource, date.as_str()]);
    let random = u128::from_be_bytes(derived) & LOW_80_BITS;
    Ok(RequestId::from_ulid(Ulid::from_parts(ms, random)))
}

/// The budget scopes of the owning team and organization that cover `resource`.
fn budgets(
    snapshot: &crate::config::Snapshot,
    org: OrgId,
    team: TeamId,
    resource: ResourceRef,
) -> Vec<BudgetScope> {
    let Some(config) = snapshot.orgs.get(&org) else {
        return Vec::new();
    };
    let team_row = config.teams.iter().find(|row| row.id == team);
    let owners = [
        team_row.map(|row| {
            (
                LimitScope::owner(ScopeKind::Team, team.to_string()),
                &row.limit_policy,
                row.version,
            )
        }),
        Some((
            LimitScope::owner(ScopeKind::Org, org.to_string()),
            &config.org.limit_policy,
            config.org.version,
        )),
    ];
    owners
        .into_iter()
        .flatten()
        .filter_map(|(scope, policy, version)| {
            policy
                .as_ref()
                .map(|p| entity_scopes(&scope, p, version, resource))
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

impl<B: BillingRepo, C: Clock> StorageMeter<B, C> {
    fn accrual(
        &self,
        row: &ResourceRow,
        kind: StorageKind,
        bytes: u64,
        day: &Day,
    ) -> Result<Accrual, String> {
        let pricing = self
            .prices
            .of(kind)
            .ok_or("no price for the storage meter")?;
        let gb_days = Decimal::from(bytes)
            .checked_div(Decimal::from(BYTES_PER_GB))
            .ok_or("size overflow")?;
        let quantity = Quantity::new(gb_days).map_err(|e| e.to_string())?;
        let usage = Usage {
            service: BTreeMap::from([(ServiceUnit::StorageGbDays { kind }, quantity)]),
            ..Usage::estimated()
        };
        let ctx = PricingContext {
            at: day.start,
            explicit_cache: false,
            price_version: pricing.version,
        };
        let cost = apply(&pricing.prices, &pricing.adjustments, &usage, &ctx)
            .map_err(|e| e.to_string())?;
        if !cost.price_missing.is_empty() {
            return Err("the storage meter has no rate".to_owned());
        }
        let resource = ResourceRef::VectorStore(VectorStoreId::new(row.internal_id));
        let snapshot = self.snapshot.load();
        Ok(Accrual {
            attribution: Attribution {
                org: row.owner.org,
                team: row.owner.team,
                project: None,
                key: Some(row.key),
                user: row.owner.user,
                membership: None,
                end_user: None,
                tags: Vec::new(),
            },
            budgets: budgets(&snapshot, row.owner.org, row.owner.team, resource),
            spec: OperationSpec {
                captured_model: None,
                parent_resource: None,
                key: OperationKey {
                    request_id: request_id(row.id.as_str(), day)?,
                    attempt_index: 0,
                    part_index: 0,
                    slot: Slot::PRIMARY,
                },
                role: OperationRole::StorageAccrual,
                parent: None,
                origin: UsageOrigin::System,
                resource,
                deployment: None,
                provider: None,
                contract: SettlementContract::PriceContract,
                charge: ChargePolicy::Billable,
                bound: UpperBound {
                    amount: cost.total,
                    units: BTreeMap::from([(Meter::Storage(kind), quantity)]),
                    price_version: pricing.version,
                },
                // A fixed table price (`vector_store_cost_per_gb_per_day`, §8.18.7.5): no cost
                // adjustment applies, the accrual is priced at the day it covers.
                priced_at: day.start,
            },
            detail: UsageDetail::Service {
                family: EndpointFamily::VectorStores,
                target: TargetRef::VectorStore(VectorStoreId::new(row.internal_id)),
                deployment: None,
                provider: String::new(),
                usage,
            },
            cost,
            period_anchor: day.start,
        })
    }

    /// Charges `row` for `day`; `Err` is the reason it could not be charged.
    async fn charge(&self, row: &ResourceRow, kind: StorageKind, day: &Day) -> Result<(), String> {
        let bytes = self
            .sizes
            .reported(row)
            .await
            .or(row.bytes)
            .ok_or("the size of the resource is not known")?;
        let accrual = self.accrual(row, kind, bytes, day)?;
        let mut attempt = 1;
        loop {
            match self.ledger.accrue(accrual.clone()).await {
                Ok(settled) => {
                    let replayed = settled
                        .items
                        .iter()
                        .any(|i| matches!(i.outcome, SettleOutcome::Existing { .. }));
                    tracing::info!(event = "storage_accrued", resource = %row.id,
                        day = %day.date, bytes, replayed);
                    return Ok(());
                }
                Err(BillingError::Conflict) if attempt < ACCRUE_ATTEMPTS => attempt += 1,
                Err(error) => return Err(error.to_string()),
            }
        }
    }

    async fn kind_pass(
        &self,
        name: &str,
        kind: StorageKind,
        day: &Day,
        failed: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        let mut cursor = None;
        loop {
            let page = self
                .resources
                .active_by_kind(name, cursor.as_ref(), PAGE)
                .await
                .map_err(|e| e.to_string())?;
            let last = page.len() < usize::try_from(PAGE).unwrap_or(usize::MAX);
            cursor = page.last().map(|row| row.id.clone());
            for row in page.iter().filter(|row| row.created_at < day.end) {
                if let Err(reason) = self.charge(row, kind, day).await {
                    tracing::error!(event = "storage_accrual_failed", resource = %row.id, %reason);
                    failed.insert(row.id.to_string());
                }
            }
            if last {
                return Ok(());
            }
        }
    }
}

impl<B: BillingRepo, C: Clock> Job for StorageMeter<B, C> {
    fn name(&self) -> JobName {
        STORAGE_METER
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(STORAGE_METER_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let event = "storage_meter_failed";
        let day = Day::before(self.clock.now())
            .map_err(|reason| RunFailure::failed(reason).into_job_error(event))?;
        let mut failed = BTreeSet::new();
        for (name, kind) in METERED {
            self.kind_pass(name, kind, &day, &mut failed)
                .await
                .map_err(|reason| RunFailure::failed(reason).into_job_error(event))?;
        }
        if failed.is_empty() {
            return Ok(());
        }
        Err(RunFailure::failed(format!(
            "{} resources not charged for {}",
            failed.len(),
            day.date
        ))
        .into_job_error(event))
    }
}
