//! The UTC calendar window a scope's counter covers.

use chrono::{Datelike, Days, Months, NaiveDate};

/// The days `[start, end)` one counter covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub start: NaiveDate,
    pub end: NaiveDate,
}

enum Duration {
    Days(u64),
    Week,
    Month,
    Year,
}

fn parse(duration: &str) -> Option<Duration> {
    match duration {
        "1mo" | "30d" => return Some(Duration::Month),
        "12mo" => return Some(Duration::Year),
        "7d" | "1w" => return Some(Duration::Week),
        _ => {}
    }
    let (count, per) = duration
        .strip_suffix('d')
        .map(|count| (count, 1))
        .or_else(|| duration.strip_suffix('w').map(|count| (count, 7)))?;
    let plain =
        !count.starts_with('0') && count.len() <= 3 && count.bytes().all(|b| b.is_ascii_digit());
    let count: u64 = plain.then(|| count.parse().ok()).flatten()?;
    Some(Duration::Days(count * per))
}

/// Whether `duration` is one a scope can reset on: 1 to 999 days or weeks, `1mo` or `12mo`.
pub fn valid_duration(duration: &str) -> bool {
    parse(duration).is_some()
}

/// The window of `duration` that holds `today`, or `None` for a duration no scope can have. A
/// day, a week from Monday, a calendar month (`30d` too) and a calendar year start on their
/// calendar boundary. Any other count of days is cut from 1970-01-01.
pub fn window(duration: &str, today: NaiveDate) -> Option<Window> {
    let (start, end) = match parse(duration)? {
        Duration::Week => {
            let start = today
                .checked_sub_days(Days::new(u64::from(today.weekday().num_days_from_monday())))?;
            (start, start.checked_add_days(Days::new(7))?)
        }
        Duration::Month => {
            let start = today.with_day(1)?;
            (start, start.checked_add_months(Months::new(1))?)
        }
        Duration::Year => {
            let start = NaiveDate::from_ymd_opt(today.year(), 1, 1)?;
            (start, start.checked_add_months(Months::new(12))?)
        }
        Duration::Days(days) => {
            let since_epoch = u64::try_from((today - NaiveDate::default()).num_days()).ok()?;
            let start = today.checked_sub_days(Days::new(since_epoch % days))?;
            (start, start.checked_add_days(Days::new(days))?)
        }
    };
    Some(Window { start, end })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn day(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    #[rstest]
    #[case::day("1d", "2026-12-03", "2026-12-03", "2026-12-04")]
    #[case::week_from_monday("7d", "2026-12-03", "2026-11-30", "2026-12-07")]
    #[case::week_on_sunday("1w", "2026-12-06", "2026-11-30", "2026-12-07")]
    #[case::week_on_monday("1w", "2026-12-07", "2026-12-07", "2026-12-14")]
    #[case::thirty_days_is_the_month("30d", "2027-02-28", "2027-02-01", "2027-03-01")]
    #[case::month_over_new_year("1mo", "2026-12-03", "2026-12-01", "2027-01-01")]
    #[case::leap_february("1mo", "2028-02-29", "2028-02-01", "2028-03-01")]
    #[case::year("12mo", "2028-02-29", "2028-01-01", "2029-01-01")]
    #[case::three_days_from_the_epoch("3d", "2026-12-07", "2026-12-06", "2026-12-09")]
    #[case::two_weeks_from_the_epoch("2w", "2027-02-28", "2027-02-25", "2027-03-11")]
    #[case::forty_five_days("45d", "2026-01-01", "2025-12-08", "2026-01-22")]
    fn a_window_holds_today(
        #[case] duration: &str,
        #[case] today: &str,
        #[case] start: &str,
        #[case] end: &str,
    ) {
        assert_eq!(
            window(duration, day(today)),
            Some(Window {
                start: day(start),
                end: day(end)
            })
        );
    }

    #[rstest]
    #[case::zero("0d")]
    #[case::leading_zero("07d")]
    #[case::four_digits("1000d")]
    #[case::hours("24h")]
    #[case::two_months("2mo")]
    #[case::bare("d")]
    #[case::signed("+1d")]
    #[case::empty("")]
    fn other_durations_are_refused(#[case] duration: &str) {
        assert!(!valid_duration(duration));
        assert_eq!(window(duration, day("2026-12-03")), None);
    }
}
