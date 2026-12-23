//! Applying what a batch of requests is charged: the balances, the daily spend tables, the model
//! usage and guardrail unit rollups, and the budget windows, in the order and under the locks
//! `apply_deliveries` in `litellm/accounting/application.py` takes, so a charge the gateway
//! applies and one the Python proxy applies never deadlock.

use std::time::Duration;

use chrono::{DateTime, NaiveDateTime, Timelike};
use litellm_db::Error;
use litellm_python_compat::datetime;
use litellm_spend_log_row::{Amount, ChargedTable, Contribution};
use serde_json::{Map, Value, json};

use super::SpendLogOwner;
use super::queries::{self, BalanceTable, BudgetWindowCharge, DailyTable};
use crate::Side;
use crate::database::Connections;

/// How many daily spend rows one statement upserts, as the Python writer batches them.
const DAILY_ROWS_PER_STATEMENT: usize = 100;

/// The tables charged one row at a time, in the order the Python proxy writes them.
const BALANCES: [(ChargedTable, BalanceTable); 16] = [
    (ChargedTable::Organization, BalanceTable::Organization),
    (
        ChargedTable::OrganizationMembership,
        BalanceTable::OrganizationMembership,
    ),
    (ChargedTable::Team, BalanceTable::Team),
    (ChargedTable::User, BalanceTable::User),
    (ChargedTable::Project, BalanceTable::Project),
    (ChargedTable::Tag, BalanceTable::Tag),
    (
        ChargedTable::ModelAccessGroupBudget,
        BalanceTable::ModelAccessGroupBudget,
    ),
    (ChargedTable::Agent, BalanceTable::Agent),
    (
        ChargedTable::CustomerOrganization,
        BalanceTable::CustomerOrganization,
    ),
    (ChargedTable::CustomerTeam, BalanceTable::CustomerTeam),
    (ChargedTable::CustomerMember, BalanceTable::CustomerMember),
    (ChargedTable::AppGroup, BalanceTable::AppGroup),
    (
        ChargedTable::AppGroupCustomerOrg,
        BalanceTable::AppGroupCustomerOrg,
    ),
    (ChargedTable::App, BalanceTable::App),
    (ChargedTable::AppCustomerOrg, BalanceTable::AppCustomerOrg),
    (
        ChargedTable::AppCustomerMember,
        BalanceTable::AppCustomerMember,
    ),
];

/// The daily spend tables in the order of their names, the order the Python proxy writes them.
const DAILY: [(ChargedTable, DailyTable); 7] = [
    (ChargedTable::DailyAgentSpend, DailyTable::Agent),
    (
        ChargedTable::DailyCustomerMemberSpend,
        DailyTable::CustomerMember,
    ),
    (ChargedTable::DailyEndUserSpend, DailyTable::EndUser),
    (
        ChargedTable::DailyOrganizationSpend,
        DailyTable::Organization,
    ),
    (ChargedTable::DailyTagSpend, DailyTable::Tag),
    (ChargedTable::DailyTeamSpend, DailyTable::Team),
    (ChargedTable::DailyUserSpend, DailyTable::User),
];

fn json_rows(rows: Vec<Value>) -> Value {
    Value::Array(rows)
}

fn amount(amount: Amount, money: bool) -> Value {
    if money {
        json!(amount.as_f64())
    } else {
        json!(amount.as_i64())
    }
}

/// Whether a column holds money, a `double precision`, or a count, a `bigint`.
fn is_money(column: &str) -> bool {
    column == "spend" || column == "cost" || column == "cache_cost" || column.ends_with("_spend")
}

/// The contribution as the row `jsonb_to_recordset` reads: its key, its values and its amounts,
/// each under its column's name.
fn row(contribution: &Contribution) -> Map<String, Value> {
    let key = contribution
        .key
        .iter()
        .map(|(column, value)| ((*column).to_owned(), json!(value)));
    let values = contribution
        .values
        .iter()
        .map(|(column, value)| ((*column).to_owned(), json!(value)));
    let amounts = contribution
        .increments
        .iter()
        .map(|(column, added)| ((*column).to_owned(), amount(*added, is_money(column))));
    key.chain(values).chain(amounts).collect()
}

/// A daily spend row: the customer member table is keyed on a hash of its identity, with the
/// app columns empty when the request had none, and every other table gets a fresh id.
fn daily_row(contribution: &Contribution) -> Value {
    let mut row = row(contribution);
    let id = if contribution.table == ChargedTable::DailyCustomerMemberSpend {
        for parent in ["app_id", "app_group_id"] {
            row.entry(parent).or_insert_with(|| json!(""));
        }
        contribution.hashed_row_id()
    } else {
        uuid::Uuid::new_v4().to_string()
    };
    row.insert("id".to_owned(), json!(id));
    Value::Object(row)
}

fn of(contributions: &[Contribution], table: ChargedTable) -> impl Iterator<Item = &Contribution> {
    contributions
        .iter()
        .filter(move |contribution| contribution.table == table)
}

fn spend(contribution: &Contribution) -> f64 {
    contribution.increment("spend").as_f64()
}

/// A `datetime.isoformat()` text as the naive UTC time a `timestamp` column holds.
fn naive_utc(text: &str) -> Option<NaiveDateTime> {
    let parsed = datetime::fromisoformat(&text.replace('Z', "+00:00"))?;
    DateTime::from_timestamp_micros(parsed.utc_microseconds()).map(|at| at.naive_utc())
}

/// A budget window's charge as read from its contribution, or `None` when its window start is
/// no time.
struct Window<'a> {
    entity_type: &'a str,
    entity_id: &'a str,
    window_duration: &'a str,
    window_start: NaiveDateTime,
    /// The start of the earliest request charged, floored to the second so the rounding of a
    /// stored `startTime` cannot slip under it.
    batch_started_at: Option<NaiveDateTime>,
    spend: f64,
}

impl<'a> Window<'a> {
    fn of(contribution: &'a Contribution) -> Option<Self> {
        Some(Self {
            entity_type: contribution.key("entity_type")?,
            entity_id: contribution.key("entity_id")?,
            window_duration: contribution.key("window_duration")?,
            window_start: naive_utc(contribution.value("window_start")?)?,
            batch_started_at: contribution
                .value("started_at")
                .and_then(naive_utc)
                .and_then(|at| at.with_nanosecond(0)),
            spend: spend(contribution),
        })
    }

    fn owner(&self) -> Option<SpendLogOwner> {
        match self.entity_type {
            "key" => Some(SpendLogOwner::Key),
            "team" => Some(SpendLogOwner::Team),
            "user" => Some(SpendLogOwner::User),
            _ => None,
        }
    }
}

/// `_seed_base`: what a window with no row held before this batch. The batch's own spend comes
/// off the full sum, and the sum from before the batch is the floor when its logs are not stored.
fn seed_base(total: f64, before_batch: f64, batch_spend: f64) -> f64 {
    (total - batch_spend).max(before_batch)
}

async fn add_budget_windows(
    transaction: &mut impl Connections,
    contributions: &[Contribution],
) -> Result<(), Error> {
    let mut windows: Vec<Window<'_>> = of(contributions, ChargedTable::BudgetWindowSpend)
        .filter_map(|contribution| {
            let window = Window::of(contribution);
            if window.is_none() {
                tracing::error!(
                    key = ?contribution.key,
                    "Spend tracking - a budget window with no readable window start was not charged"
                );
            }
            window
        })
        .collect();
    if windows.is_empty() {
        return Ok(());
    }
    windows.sort_by(|left, right| {
        (
            left.entity_type,
            left.entity_id,
            left.window_duration,
            left.window_start,
        )
            .cmp(&(
                right.entity_type,
                right.entity_id,
                right.window_duration,
                right.window_start,
            ))
    });
    let types: Vec<String> = windows
        .iter()
        .map(|window| window.entity_type.to_owned())
        .collect();
    let ids: Vec<String> = windows
        .iter()
        .map(|window| window.entity_id.to_owned())
        .collect();
    let durations: Vec<String> = windows
        .iter()
        .map(|window| window.window_duration.to_owned())
        .collect();
    let stored = transaction
        .with(Side::Writer, async |db| {
            queries::stored_budget_windows(db, &types, &ids, &durations).await
        })
        .await?;
    for window in &windows {
        let is_stored = stored.iter().any(|(entity_type, entity_id, duration)| {
            entity_type == window.entity_type
                && entity_id == window.entity_id
                && duration == window.window_duration
        });
        let base = match window.owner().filter(|_| !is_stored) {
            None => 0.0,
            Some(owner) => {
                let (total, before_batch) = transaction
                    .with(Side::Writer, async |db| {
                        queries::window_seed_totals(
                            db,
                            owner,
                            window.entity_id,
                            window.window_start,
                            window.batch_started_at,
                        )
                        .await
                    })
                    .await?;
                seed_base(total, before_batch, window.spend)
            }
        };
        transaction
            .with(Side::Writer, async |db| {
                queries::add_budget_window_spend(
                    db,
                    BudgetWindowCharge {
                        entity_type: window.entity_type,
                        entity_id: window.entity_id,
                        window_duration: window.window_duration,
                        window_start: window.window_start,
                        opening_spend: base + window.spend,
                        spend: window.spend,
                    },
                )
                .await
            })
            .await?;
    }
    Ok(())
}

async fn add_balances(
    transaction: &mut impl Connections,
    contributions: &[Contribution],
    charged: ChargedTable,
    table: BalanceTable,
) -> Result<(), Error> {
    for contribution in of(contributions, charged) {
        let [first, rest @ ..] = contribution.key.as_slice() else {
            continue;
        };
        let second = rest.first().map(|(_, value)| value.as_str());
        transaction
            .with(Side::Writer, async |db| {
                queries::add_spend(db, table, &first.1, second, spend(contribution)).await
            })
            .await?;
    }
    Ok(())
}

async fn add_daily_spend(
    transaction: &mut impl Connections,
    contributions: &[Contribution],
    charged: ChargedTable,
    table: DailyTable,
) -> Result<(), Error> {
    let rows: Vec<Value> = of(contributions, charged).map(daily_row).collect();
    if rows.is_empty() {
        return Ok(());
    }
    let table = if table == DailyTable::Team
        && transaction
            .with(Side::Writer, async |db| {
                queries::wide_team_spend_key(db).await
            })
            .await?
    {
        DailyTable::TeamWide
    } else {
        table
    };
    for batch in rows.chunks(DAILY_ROWS_PER_STATEMENT) {
        transaction
            .with(Side::Writer, async |db| {
                queries::add_daily_spend(db, table, json_rows(batch.to_vec())).await
            })
            .await?;
    }
    Ok(())
}

/// Applies `contributions`, one per row and in the order of the rows' keys, on `transaction`,
/// waiting at most `lock_timeout` on a row another writer holds.
/// Every team's advisory lock is taken before the first row lock, the order the team roster
/// writers use.
pub(super) async fn apply(
    transaction: &mut impl Connections,
    contributions: &[Contribution],
    lock_timeout: Duration,
) -> Result<(), Error> {
    if contributions.is_empty() {
        return Ok(());
    }
    transaction
        .with(Side::Writer, async |db| {
            queries::set_charge_lock_timeout(db, lock_timeout).await
        })
        .await?;
    let mut teams: Vec<&str> = of(contributions, ChargedTable::Team)
        .chain(of(contributions, ChargedTable::TeamMembership))
        .filter_map(|contribution| contribution.key("team_id"))
        .collect();
    teams.sort_unstable();
    teams.dedup();
    for team_id in teams {
        transaction
            .with(Side::Writer, async |db| {
                queries::lock_charged_team(db, team_id).await
            })
            .await?;
    }
    for (charged, table) in &BALANCES[..4] {
        add_balances(transaction, contributions, *charged, *table).await?;
    }
    for end_user in of(contributions, ChargedTable::EndUser) {
        if let Some(user_id) = end_user.key("user_id") {
            transaction
                .with(Side::Writer, async |db| {
                    queries::add_end_user_spend(db, user_id, spend(end_user)).await
                })
                .await?;
        }
    }
    let members: Vec<Value> = of(contributions, ChargedTable::TeamMembership)
        .map(|member| {
            json!({
                "team_id": member.key("team_id"),
                "user_id": member.key("user_id"),
                "spend": spend(member),
            })
        })
        .collect();
    if !members.is_empty() {
        transaction
            .with(Side::Writer, async |db| {
                queries::add_team_member_spend(db, json_rows(members)).await
            })
            .await?;
    }
    for key in of(contributions, ChargedTable::VerificationToken) {
        if let Some(token) = key.key("token") {
            transaction
                .with(Side::Writer, async |db| {
                    queries::add_key_spend(db, token, spend(key)).await
                })
                .await?;
        }
    }
    for (charged, table) in &BALANCES[4..] {
        add_balances(transaction, contributions, *charged, *table).await?;
    }
    for (charged, table) in DAILY {
        add_daily_spend(transaction, contributions, charged, table).await?;
    }
    let usage: Vec<Value> = of(contributions, ChargedTable::DailyModelUsage)
        .map(|usage| Value::Object(row(usage)))
        .collect();
    if !usage.is_empty() {
        transaction
            .with(Side::Writer, async |db| {
                queries::add_model_usage(db, json_rows(usage)).await
            })
            .await?;
    }
    let units: Vec<Value> = of(contributions, ChargedTable::DailyGuardrailUsageUnits)
        .map(|units| Value::Object(row(units)))
        .collect();
    if !units.is_empty() {
        transaction
            .with(Side::Writer, async |db| {
                queries::add_guardrail_usage_units(db, json_rows(units)).await
            })
            .await?;
    }
    add_budget_windows(transaction, contributions).await
}
