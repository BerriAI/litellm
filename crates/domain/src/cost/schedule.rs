//! Off-peak schedule data (spec §8.8 `off_peak_pricing`); window evaluation is Task 16.

/// Off-peak windows; `weekday_timezone` is the zone the window weekdays are read in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub windows: Vec<Window>,
    pub weekday_timezone: Option<jiff::tz::TimeZone>,
}

/// UTC hour ranges, optionally restricted to weekdays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub hours: Vec<UtcWindow>,
    pub weekdays: Option<Vec<Weekday>>,
}

/// A UTC time-of-day range in minutes since midnight; `start == end` is the whole day and
/// `start > end` wraps midnight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UtcWindow {
    pub start_minute: u16,
    pub end_minute: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Weekday {
    Monday,
    Tuesday,
    Wednesday,
    Thursday,
    Friday,
    Saturday,
    Sunday,
}

impl UtcWindow {
    /// Parses `HH:MM-HH:MM`.
    pub fn parse(window: &str) -> Option<UtcWindow> {
        let (start, end) = window.split_once('-')?;
        Some(UtcWindow {
            start_minute: minute_of_day(start)?,
            end_minute: minute_of_day(end)?,
        })
    }
}

fn minute_of_day(clock: &str) -> Option<u16> {
    let (hour, minute) = clock.split_once(':')?;
    if hour.len() != 2 || minute.len() != 2 {
        return None;
    }
    let hour: u16 = hour.parse().ok().filter(|hour| *hour < 24)?;
    let minute: u16 = minute.parse().ok().filter(|minute| *minute < 60)?;
    Some(hour * 60 + minute)
}

impl Weekday {
    /// ISO weekday number, Monday = 1.
    pub fn from_iso(number: u64) -> Option<Weekday> {
        match number {
            1 => Some(Weekday::Monday),
            2 => Some(Weekday::Tuesday),
            3 => Some(Weekday::Wednesday),
            4 => Some(Weekday::Thursday),
            5 => Some(Weekday::Friday),
            6 => Some(Weekday::Saturday),
            7 => Some(Weekday::Sunday),
            _ => None,
        }
    }

    /// English day name or abbreviation, as Python's catalog reader accepts.
    pub fn parse(name: &str) -> Option<Weekday> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mon" | "monday" => Some(Weekday::Monday),
            "tue" | "tues" | "tuesday" => Some(Weekday::Tuesday),
            "wed" | "wednesday" => Some(Weekday::Wednesday),
            "thu" | "thur" | "thurs" | "thursday" => Some(Weekday::Thursday),
            "fri" | "friday" => Some(Weekday::Friday),
            "sat" | "saturday" => Some(Weekday::Saturday),
            "sun" | "sunday" => Some(Weekday::Sunday),
            _ => None,
        }
    }
}
