//! Calls served by a deployment a subscription account covers (design §8.23.20): they settle as
//! `MeteredOnly`, so the amount is recorded and reaches no budget account.

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::DeploymentId;
use litellm_domain::money::Money;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::attached::{call, key_account};
use super::rig::{Rig, STUB, chat, closed_base};
use super::success::{PRICED_MODEL, expected_cost};
use crate::app::admission::e2e::{Setup, policy};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;
use litellm_infra_postgres::ids::to_uuid;

pub(crate) async fn cover(rig: &Rig, deployment: DeploymentId) {
    let account = Ulid::new();
    sqlx::query!(
        "INSERT INTO subscription_accounts (id, name, provider, account_id, monthly_fee, billing_period_start)
         VALUES ($1, 'plan', 'chatgpt', 'acct', 20, '2026-01-01'::date)",
        to_uuid(account)
    )
    .execute(rig.pg())
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE deployments SET subscription_account_id = $2 WHERE id = $1",
        to_uuid(deployment.ulid()),
        to_uuid(account)
    )
    .execute(rig.pg())
    .await
    .unwrap();
}

/// A key budget, so a budget account exists for the settled amount to reach or to miss.
fn budgeted() -> Setup {
    Setup {
        key_policy: Some(policy(Some(monthly("100.00")), None)),
        ..Setup::default()
    }
}

async fn served(rig: &mut Rig, name: &str, covered: bool) -> litellm_domain::ids::RequestId {
    let group = rig
        .group(name, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    if covered {
        cover(rig, deployment).await;
    }
    rig.publish().await;
    let (request, outcome) = call(rig, chat(name)).await;
    outcome.unwrap();
    request
}

async fn charge_policy(rig: &Rig, request: litellm_domain::ids::RequestId) -> (String, Decimal) {
    let row = sqlx::query!(
        r#"SELECT charge_policy AS "charge_policy!", cost AS "cost!" FROM spend_events
           WHERE request_id = $1 AND role = 'primary'
           ORDER BY attempt_index DESC LIMIT 1"#,
        to_uuid(request.ulid())
    )
    .fetch_one(rig.pg())
    .await
    .unwrap();
    (row.charge_policy, row.cost)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_covered_deployment_settles_metered_only_and_stays_out_of_the_budget_account() {
    bounded(async {
        let mut rig = Rig::open("sub_covered", budgeted()).await;
        let request = served(&mut rig, "covered", true).await;
        let cost = expected_cost(&rig);
        assert!(cost > Money::ZERO);
        assert_eq!(
            charge_policy(&rig, request).await,
            ("metered_only".to_owned(), cost.amount()),
            "the amount is recorded"
        );
        assert_eq!(
            key_account(&rig).await,
            (Decimal::ZERO, Decimal::ZERO),
            "no budget account holds it"
        );
        let rolled = sqlx::query!(
            r#"SELECT coalesce(sum(cost), 0) AS "billed!", coalesce(sum(metered_only_cost), 0) AS "metered!"
               FROM spend_rollups WHERE scope_type = 'org_team' AND period_type = 'day'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(rolled.billed, Decimal::ZERO);
        assert_eq!(rolled.metered, cost.amount());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_uncovered_deployment_still_bills() {
    bounded(async {
        let mut rig = Rig::open("sub_uncovered", budgeted()).await;
        let request = served(&mut rig, "plain", false).await;
        let cost = expected_cost(&rig);
        assert_eq!(
            charge_policy(&rig, request).await,
            ("billable".to_owned(), cost.amount())
        );
        assert_eq!(key_account(&rig).await.0, cost.amount());
        rig.close().await;
    })
    .await;
}
