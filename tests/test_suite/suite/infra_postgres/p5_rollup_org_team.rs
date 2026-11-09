use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::InstanceId;
use litellm_ports::billing::{AdmissionBatch, BillingRepo};
use litellm_test_suite::tenant::{FixtureIds, FixtureOrg, FixtureTeam, TenantFixture};
use rust_decimal::Decimal;
use ulid::Ulid;

use super::billing::{Ledger, dec, money, settle_item, settlement};
use crate::support::bounded;

const POOL: u32 = 4;

/// An organization of two teams, each with a key, and the ids that attribute a call to each.
async fn organization_of_two_teams(l: &Ledger) -> [FixtureIds; 2] {
    let org = Ulid::new();
    let team = |keys: Ulid| FixtureTeam {
        id: Ulid::new(),
        name: format!("rollup-team-{keys}"),
        keys: vec![keys],
    };
    let teams = [team(Ulid::new()), team(Ulid::new())];
    let tenant = FixtureOrg {
        id: org,
        name: format!("rollup-org-{org}"),
        teams: teams.to_vec(),
    };
    let user = TenantFixture::insert_tenants(&l.pool, std::slice::from_ref(&tenant))
        .await
        .unwrap()[0];
    teams.map(|team| FixtureIds {
        org,
        team: team.id,
        user,
        key: team.keys[0],
    })
}

async fn settle_for(l: &Ledger, ids: FixtureIds, amount: &str) {
    let mut batch: AdmissionBatch = l.batch(Vec::new(), "5.00");
    batch.attribution = l.attribution(ids);
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let item = settlement(l, op, money(amount), SettlementBasis::Authoritative);
    settle_item(l, Some(lease), item).await.unwrap();
}

async fn cost_of(l: &Ledger, scope_type: &str, scope_id: &str, period: &str) -> Decimal {
    sqlx::query_scalar!(
        r#"SELECT COALESCE(sum(cost), 0) AS "cost!" FROM spend_rollups
            WHERE scope_type = $1 AND scope_id = $2 AND period_type = $3"#,
        scope_type,
        scope_id,
        period
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

async fn org_team_costs(l: &Ledger, org: Ulid, period: &str) -> Vec<(String, Decimal)> {
    sqlx::query!(
        r#"SELECT scope_id, cost FROM spend_rollups
            WHERE scope_type = 'org_team' AND scope_id LIKE $1 AND period_type = $2
            ORDER BY scope_id"#,
        format!("{org}:%"),
        period
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.scope_id, row.cost))
    .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_team_rollups_add_up_to_the_org_rollup_and_each_equals_its_team() {
    bounded(async {
        let l = Ledger::open("p5_rollup_org_team", POOL).await;
        let [first, second] = organization_of_two_teams(&l).await;
        settle_for(&l, first, "1.10").await;
        settle_for(&l, first, "2.20").await;
        settle_for(&l, second, "4.40").await;
        let org = first.org;
        for period in ["day", "month"] {
            let rows = org_team_costs(&l, org, period).await;
            assert_eq!(rows.len(), 2, "{period}: {rows:?}");
            assert_eq!(
                rows.iter().map(|(_, cost)| *cost).sum::<Decimal>(),
                cost_of(&l, "org", &org.to_string(), period).await,
                "{period}"
            );
            for ids in [first, second] {
                let scope_id = format!("{}:{}", ids.org, ids.team);
                assert_eq!(
                    cost_of(&l, "org_team", &scope_id, period).await,
                    cost_of(&l, "team", &ids.team.to_string(), period).await,
                    "{period} {scope_id}"
                );
            }
        }
        assert_eq!(
            cost_of(
                &l,
                "org_team",
                &format!("{}:{}", first.org, first.team),
                "month"
            )
            .await,
            dec("3.30")
        );
        assert_eq!(
            cost_of(
                &l,
                "org_team",
                &format!("{}:{}", second.org, second.team),
                "month"
            )
            .await,
            dec("4.40")
        );
        let requests = sqlx::query_scalar!(
            r#"SELECT COALESCE(sum(requests), 0)::bigint AS "n!" FROM spend_rollups
                WHERE scope_type = 'org_team' AND scope_id LIKE $1 AND period_type = 'month'"#,
            format!("{org}:%")
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(requests, 3, "each request is in exactly one org_team row");
        l.close().await;
    })
    .await;
}
