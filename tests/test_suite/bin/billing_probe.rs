#![deny(warnings)]
#![forbid(unsafe_code)]
//! Crash-point driver of the billing ledger (plan D10, §11 "faults are injected by killing the
//! process"). It admits one operation of the fixture tenant through `PgBillingRepo`, runs to
//! `--stop-after` (`reserved`, `dispatched`, or `upstream-complete`: the upstream call finished
//! and its usage is printed as a `USAGE <json>` evidence line, unsettled), prints
//! `READY <operation_id>` and sleeps until it is killed. Exit code 1 on any failure before that.

use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use litellm_app::UlidGen;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, InstanceId, ModelGroupId, OrgId, RequestId, TeamId,
};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingRepo, BudgetScope, OperationKey, OperationSpec,
    PeriodAnchor,
};
use litellm_test_suite::SupportError;
use litellm_test_suite::billing::{ProbeFixture, StopAfter};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use ulid::Ulid;

/// `application_name` of the probe's pools.
const APPLICATION_NAME: &str = "litellm-billing-probe";

#[derive(Debug, Parser)]
struct Args {
    /// The case database.
    #[arg(long)]
    db_url: String,
    /// `reserved`, `dispatched` or `upstream-complete`.
    #[arg(long)]
    stop_after: String,
    /// A `ProbeFixture` as JSON.
    #[arg(long)]
    fixture: String,
}

#[tokio::main]
async fn main() -> ExitCode {
    match run(Args::parse()).await {
        Ok(()) => {
            // Killed here by the test.
            std::future::pending::<()>().await;
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("billing_probe: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(args: Args) -> Result<(), SupportError> {
    let stop = StopAfter::from_str(&args.stop_after)?;
    let fx: ProbeFixture = serde_json::from_str(&args.fixture)?;
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(args.db_url),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: APPLICATION_NAME.to_owned(),
        close_timeout: Duration::from_secs(5),
    })
    .await
    .map_err(failed)?;
    let repo = PgBillingRepo::new(
        &pools,
        BillingConfig {
            lease_ttl: Duration::from_millis(fx.lease_ttl_ms),
            accrual_lookback_days: 7,
        },
        Arc::new(UlidGen),
    );
    let op = repo.admit(batch(&fx)?).await.map_err(failed)?;
    let id =
        op.ops.first().map(|op| op.id).ok_or_else(|| {
            SupportError::Fixture("the admission returned no operation".to_owned())
        })?;
    if stop != StopAfter::Reserved {
        repo.dispatch(&[id], InstanceId::new(Ulid::new()))
            .await
            .map_err(failed)?;
    }
    if stop == StopAfter::UpstreamComplete {
        let usage = Usage {
            input_uncached: 1000,
            output_text: 100,
            ..Usage::default()
        };
        println!("USAGE {}", serde_json::to_string(&usage)?);
    }
    println!("READY {id}");
    Ok(())
}

fn batch(fx: &ProbeFixture) -> Result<AdmissionBatch, SupportError> {
    let request = RequestId::from_ulid(Ulid::new());
    let team = TeamId::new(ulid(&fx.team)?);
    Ok(AdmissionBatch {
        effects: Vec::new(),
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: Attribution {
            org: OrgId::new(ulid(&fx.org)?),
            team,
            project: None,
            key: Some(ApiKeyId::new(ulid(&fx.key)?)),
            user: None,
            membership: None,
            end_user: None,
            tags: Vec::new(),
        },
        budgets: vec![BudgetScope {
            scope: LimitScope::owner(ScopeKind::Team, team.to_string()),
            budget: Budget {
                hard_limit: Some(money(&fx.team_budget)?),
                soft_limit: None,
                period: BudgetPeriod::Month,
            },
            policy_version: 1,
        }],
        ops: vec![OperationSpec {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(ModelGroupId::new(ulid(&fx.group)?)),
            deployment: Some(DeploymentId::new(ulid(&fx.deployment)?)),
            provider: Some("openai".to_owned()),
            captured_model: None,
            parent_resource: None,
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: money(&fx.bound)?,
                units: Default::default(),
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(ulid(&fx.catalog_version)?),
                    overrides: OverridesRevision(0),
                },
            },
        }],
    })
}

fn ulid(text: &str) -> Result<Ulid, SupportError> {
    Ulid::from_string(text).map_err(|e| SupportError::Fixture(format!("id `{text}`: {e}")))
}

fn money(text: &str) -> Result<Money, SupportError> {
    Decimal::from_str(text)
        .map(Money::new)
        .map_err(|e| SupportError::Fixture(format!("amount `{text}`: {e}")))
}

fn failed(e: impl std::fmt::Display) -> SupportError {
    SupportError::Fixture(e.to_string())
}
