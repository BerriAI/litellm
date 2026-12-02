//! Subscription accounts (design §8.23.20): the operator-entered recurring fee of a provider
//! account whose requests a flat subscription covers. The fixed cost of a date range is computed
//! when it is asked for and never written to a ledger.

use jiff::civil::Date;
use rust_decimal::Decimal;

/// The providers that bill by subscription (`SUBSCRIPTION_BACKED_PROVIDERS` of the reference).
pub const SUBSCRIPTION_BACKED_PROVIDERS: [&str; 1] = ["chatgpt"];

/// The longest date range one usage query covers: ten years of monthly periods.
pub const MAX_USAGE_DAYS: i32 = 3660;

const MAX_TEXT_CHARS: usize = 256;
/// A monthly fee above this cannot be a real fee; the bound keeps `fee × periods` inside `Decimal`.
const MAX_MONTHLY_FEE: Decimal = Decimal::from_parts(3_567_587_328, 232, 0, false, 0);

/// One monthly period of an account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingPeriod {
    pub start: Date,
    pub end: Date,
}

/// The fields of an account the operator enters.
#[derive(Debug, Clone, PartialEq)]
pub struct AccountFields {
    pub name: String,
    pub provider: String,
    pub account_id: String,
    pub label: Option<String>,
    pub monthly_fee: Decimal,
    pub currency: String,
    pub billing_period_start: Date,
}

/// A rule an account's fields break: the field and the reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldIssue {
    pub path: &'static str,
    pub reason: &'static str,
}

fn blank(text: &str) -> bool {
    text.trim().is_empty()
}

fn too_long(text: &str) -> bool {
    text.chars().count() > MAX_TEXT_CHARS
}

/// Every broken rule of `fields`.
pub fn validate(fields: &AccountFields) -> Result<(), Vec<FieldIssue>> {
    let mut issues = Vec::new();
    let mut push = |path, reason| issues.push(FieldIssue { path, reason });
    if blank(&fields.name) || too_long(&fields.name) {
        push("name", "must be 1 to 256 characters");
    }
    if !SUBSCRIPTION_BACKED_PROVIDERS.contains(&fields.provider.as_str()) {
        push("provider", "is not a subscription-backed provider");
    }
    if blank(&fields.account_id) || too_long(&fields.account_id) {
        push("account_id", "must be 1 to 256 characters");
    }
    if fields
        .label
        .as_deref()
        .is_some_and(|label| blank(label) || too_long(label))
    {
        push("label", "must be 1 to 256 characters when given");
    }
    if fields.monthly_fee.is_sign_negative() || fields.monthly_fee > MAX_MONTHLY_FEE {
        push("monthly_fee", "must be between 0 and 1000000000000");
    }
    let currency = fields.currency.as_bytes();
    if currency.len() != 3 || !currency.iter().all(u8::is_ascii_uppercase) {
        push("currency", "must be a three letter upper case code");
    }
    if issues.is_empty() {
        Ok(())
    } else {
        Err(issues)
    }
}

/// The `index`th month after the anchor's month, on the anchor's day of the month or the last day
/// of a shorter month.
fn month_start(anchor: Date, index: i32) -> Option<Date> {
    let months = i32::from(anchor.year())
        .checked_mul(12)?
        .checked_add(i32::from(anchor.month()) - 1)?
        .checked_add(index)?;
    let year = i16::try_from(months.div_euclid(12)).ok()?;
    let month = i8::try_from(months.rem_euclid(12) + 1).ok()?;
    let last = Date::new(year, month, 1).ok()?.days_in_month();
    Date::new(year, month, anchor.day().min(last)).ok()
}

/// The day the period starting at `index` ends: the day before the next one starts.
fn period_end(anchor: Date, index: i32) -> Date {
    index
        .checked_add(1)
        .and_then(|next| month_start(anchor, next))
        .and_then(|next| next.yesterday().ok())
        .unwrap_or(Date::MAX)
}

/// The monthly periods anchored on `anchor`'s day of the month whose start lies inside
/// `[start, end]`, however many deployments share the account.
pub fn billing_periods(anchor: Date, start: Date, end: Date) -> Vec<BillingPeriod> {
    if end < start || end < anchor {
        return Vec::new();
    }
    let apart = (i32::from(start.year()) - i32::from(anchor.year())) * 12
        + (i32::from(start.month()) - i32::from(anchor.month()));
    let mut periods = Vec::new();
    let mut index = (apart - 1).max(0);
    while let Some(first) = month_start(anchor, index) {
        if first > end {
            break;
        }
        if first >= start {
            periods.push(BillingPeriod {
                start: first,
                end: period_end(anchor, index),
            });
        }
        index += 1;
    }
    periods
}

/// The fee of `periods` periods; a product beyond `Decimal` saturates (the fee bound keeps real
/// ranges far below it).
pub fn fixed_cost(monthly_fee: Decimal, periods: usize) -> Decimal {
    let count = Decimal::from(u64::try_from(periods).unwrap_or(u64::MAX));
    monthly_fee.checked_mul(count).unwrap_or(Decimal::MAX)
}
