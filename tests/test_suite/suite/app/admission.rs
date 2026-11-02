//! The admission guard over the real ledger (§8.7 backlog isolation, §8.2 contract pause; plan
//! D9, R8): the uncertain counts come from real `Settle { Unknown }` transitions and the pause
//! from a real contract overage.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use litellm_app::admission::backlog::{BacklogBlocked, BacklogConfig, BacklogGuard};
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::ids::{DeploymentId, InstanceId, OrgId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::{Money, Quantity};
use litellm_domain::usage::Usage;
use litellm_ports::billing::{BillingRepo, SettleItem, SettlementBatch};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::infra_postgres::billing::{Ledger, gpt4o_cost, llm_detail, monthly, settlement};
use crate::support::bounded;

/// `n` operations of `tenant` on `deployment`, admitted, dispatched and settled `Unknown` in one
/// transaction each: uncertain, counted in the backlog by the settlement engine.
async fn uncertain(l: &Ledger, tenant: FixtureIds, deployment: DeploymentId, n: u32) {
    let mut batch = l.batch(Vec::new(), "0.01");
    batch.attribution = l.attribution(tenant);
    let template = batch.ops[0].clone();
    batch.ops = (0..n)
        .map(|part| {
            let mut op = template.clone();
            op.key.part_index = part;
            op.deployment = Some(deployment);
            op
        })
        .collect();
    let ids: Vec<_> = l
        .repo
        .admit(batch)
        .await
        .unwrap()
        .ops
        .iter()
        .map(|op| op.id)
        .collect();
    let lease = l
        .repo
        .dispatch(&ids, InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let items: Vec<SettleItem> = ids
        .iter()
        .map(|op| {
            let mut item = settlement(l, *op, Money::ZERO, SettlementBasis::Unknown);
            item.usage_detail = llm_detail(l, deployment, Usage::default());
            item
        })
        .collect();
    l.repo
        .settle(SettlementBatch {
            lease: Some(lease),
            items,
        })
        .await
        .unwrap();
}

fn config(org: u64, platform: u64) -> BacklogConfig {
    BacklogConfig {
        org_deployment_threshold: org,
        platform_deployment_threshold: platform,
        refresh: Duration::from_millis(100),
    }
}

/// Polls `check` until it returns `want`, for at most 10 s (the D9 bound).
async fn eventually(
    guard: &BacklogGuard,
    org: OrgId,
    deployment: DeploymentId,
    hard_budget: bool,
    want: Result<(), BacklogBlocked>,
) {
    let start = Instant::now();
    while guard.check(org, deployment, hard_budget) != want {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "check({org}, {deployment}, {hard_budget}) is {:?}, want {want:?}",
            guard.check(org, deployment, hard_budget)
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn backlog_blocks_only_the_offending_org_on_that_deployment() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_org", 2).await;
        let (d, d2) = (l.deployment().await, l.deployment().await);
        let b = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        uncertain(&l, l.tenant, d, 101).await;
        uncertain(&l, b, d, 5).await;
        uncertain(&l, l.tenant, d2, 5).await;
        let stop = CancellationToken::new();
        let guard = BacklogGuard::spawn(l.repo.clone(), config(100, 1000), stop.clone());
        let (a, b) = (OrgId::new(l.tenant.org), OrgId::new(b.org));
        eventually(&guard, a, d, false, Err(BacklogBlocked::Org)).await;
        assert_eq!(guard.check(b, d, false), Ok(()));
        assert_eq!(guard.check(a, d2, false), Ok(()));
        stop.cancel();
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn platform_threshold_blocks_deployment_for_all() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_platform", 2).await;
        let (d, d2) = (l.deployment().await, l.deployment().await);
        let b = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        uncertain(&l, l.tenant, d, 80).await;
        uncertain(&l, b, d, 80).await;
        let stop = CancellationToken::new();
        let guard = BacklogGuard::spawn(l.repo.clone(), config(100, 150), stop.clone());
        let c = OrgId::new(Ulid::new());
        eventually(&guard, c, d, false, Err(BacklogBlocked::Platform)).await;
        assert_eq!(
            guard.check(OrgId::new(l.tenant.org), d, false),
            Err(BacklogBlocked::Platform)
        );
        assert_eq!(guard.check(c, d2, false), Ok(()));
        stop.cancel();
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn contract_pause_blocks_only_hard_budget_admissions() {
    bounded(async {
        let l = Ledger::open("app_admission_contract_pause", 2).await;
        let d = l.deployment().await;
        // A real overage: upstream usage beyond the operation's output bound pauses `d` (R8).
        let bound_usage = Usage {
            input_uncached: 1000,
            output_text: 256,
            ..Usage::default()
        };
        let output = Meter::Output(OutputUnit::Token(TokenKind::Text));
        let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0");
        batch.ops[0].deployment = Some(d);
        batch.ops[0].bound = UpperBound {
            amount: gpt4o_cost(&l, &bound_usage, Timestamp::now()).total,
            units: BTreeMap::from([
                (Meter::TEXT_INPUT, Quantity::from_u64(1000)),
                (output, Quantity::from_u64(256)),
            ]),
            price_version: l.price,
        };
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 400,
            ..Usage::default()
        };
        let mut item = settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative);
        item.event = BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        };
        item.cost = gpt4o_cost(&l, &usage, Timestamp::now());
        item.usage_detail = llm_detail(&l, d, usage);
        l.repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![item],
            })
            .await
            .unwrap();
        assert!(l.repo.contract_pauses().await.unwrap().contains(&d));
        let stop = CancellationToken::new();
        let guard = BacklogGuard::spawn(l.repo.clone(), config(100, 1000), stop.clone());
        let a = OrgId::new(l.tenant.org);
        eventually(&guard, a, d, true, Err(BacklogBlocked::ContractPaused)).await;
        assert_eq!(guard.check(a, d, false), Ok(()));
        l.repo
            .clear_contract_pause(d, UserId::new(l.tenant.user))
            .await
            .unwrap();
        eventually(&guard, a, d, true, Ok(())).await;
        stop.cancel();
        l.close().await;
    })
    .await;
}
