//! Pure logic of the disaster-recovery drills (design §13.1, ADR-029): the policy of the
//! databases a drill may touch and the RTO measured from a probe timeline. The probe itself is the
//! test-suite binary `drill_probe`, so xtask stays free of compile-checked SQL.
//!
//! A drill only ever touches a one-off database named `litellm_drill_<suffix>` (suffix of
//! lowercase letters, digits and `_`, at most 40 characters). The caller must pass the database
//! name again as the confirmation and an attestation file that declares the database disposable.
//! Every refusal happens before a connection exists, and no message contains the URL.

use std::path::Path;
use std::time::Duration;

use serde::Deserialize;
use url::Url;

use crate::XtaskError;

const DRILL_PREFIX: &str = "litellm_drill_";
const DRILL_SUFFIX_MAX: usize = 40;

fn drill(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Drill(message.to_string())
}

/// The file that declares a drill database a disposable environment.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attestation {
    database: String,
    disposable: bool,
    attested_by: String,
    attested_at: String,
}

fn is_drill_name(name: &str) -> bool {
    name.strip_prefix(DRILL_PREFIX).is_some_and(|suffix| {
        (1..=DRILL_SUFFIX_MAX).contains(&suffix.len())
            && suffix
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
    })
}

/// Returns the database name of `url` when a drill may use it: the name matches
/// `litellm_drill_[a-z0-9_]+`, `confirm` equals the name and `attestation` declares exactly this
/// database disposable (`disposable = true`, with `attested_by` and `attested_at`).
pub fn check_target(url: &Url, attestation: &Path, confirm: &str) -> Result<String, XtaskError> {
    let name = url.path().trim_start_matches('/');
    if name.is_empty() || name.contains('/') {
        return Err(drill("the target URL must name exactly one database"));
    }
    if !is_drill_name(name) {
        return Err(XtaskError::ForeignDatabase(name.to_owned()));
    }
    if confirm != name {
        return Err(drill("the confirmation is not the database name"));
    }
    let text = std::fs::read_to_string(attestation)
        .map_err(|error| drill(format!("the attestation file cannot be read: {error}")))?;
    let parsed: Attestation =
        toml::from_str(&text).map_err(|_| drill("the attestation file is not valid"))?;
    if parsed.database != name {
        return Err(drill("the attestation names a different database"));
    }
    if !parsed.disposable {
        return Err(drill(
            "the attestation does not declare the target disposable",
        ));
    }
    if parsed.attested_by.trim().is_empty() || parsed.attested_at.trim().is_empty() {
        return Err(drill("the attestation has no attester or no date"));
    }
    Ok(name.to_owned())
}

/// One probe sample: both probes of one polling round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimelineRow {
    /// Milliseconds since the probe started.
    pub at_ms: u64,
    /// HTTP status of `/health/ready` (`0` when the connection failed).
    pub ready: u16,
    /// HTTP status of the billed canary request (`0` when the connection failed).
    pub canary: u16,
}

impl TimelineRow {
    /// Ready and the billed canary succeeded.
    pub fn healthy(&self) -> bool {
        self.ready == 200 && (200..300).contains(&self.canary)
    }

    /// `at_ms<TAB>ready<TAB>canary`, the line format of the timeline file.
    pub fn to_line(&self) -> String {
        format!("{}\t{}\t{}", self.at_ms, self.ready, self.canary)
    }

    /// Parses one line of the timeline file.
    pub fn parse(line: &str) -> Result<TimelineRow, XtaskError> {
        let bad = || drill(format!("malformed timeline line `{line}`"));
        let mut fields = line.split('\t');
        let mut next = || fields.next().ok_or_else(bad);
        let row = TimelineRow {
            at_ms: next()?.parse().map_err(|_| bad())?,
            ready: next()?.parse().map_err(|_| bad())?,
            canary: next()?.parse().map_err(|_| bad())?,
        };
        if fields.next().is_some() {
            return Err(bad());
        }
        Ok(row)
    }
}

/// Parses a timeline file; blank lines are ignored, rows must be in time order.
pub fn parse_timeline(text: &str) -> Result<Vec<TimelineRow>, XtaskError> {
    let rows = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(TimelineRow::parse)
        .collect::<Result<Vec<_>, _>>()?;
    if rows
        .iter()
        .zip(rows.iter().skip(1))
        .any(|(earlier, later)| later.at_ms < earlier.at_ms)
    {
        return Err(drill("timeline rows are not in time order"));
    }
    Ok(rows)
}

/// What a timeline says about the outage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outage {
    /// No sample failed, so no RTO exists.
    None,
    /// First failure to the last row of the first run of `stable_rows` healthy rows.
    Recovered(Duration),
    /// The probe ended before a stable run of healthy rows: the drill did not recover.
    NotRecovered {
        /// Time of the first failure, milliseconds since the probe started.
        since_ms: u64,
    },
}

/// Measures the RTO: from the first sample where `/health/ready` is not 200 or the canary failed,
/// to the last sample of the first run of `stable_rows` consecutive healthy samples after it. A
/// failure inside a run restarts the count.
pub fn rto_from_timeline(rows: &[TimelineRow], stable_rows: usize) -> Outage {
    let mut after = rows.iter().skip_while(|row| row.healthy()).peekable();
    let Some(failed) = after.peek() else {
        return Outage::None;
    };
    let started = failed.at_ms;
    let mut run = 0usize;
    for row in after {
        run = if row.healthy() { run + 1 } else { 0 };
        if run >= stable_rows.max(1) {
            return Outage::Recovered(Duration::from_millis(row.at_ms.saturating_sub(started)));
        }
    }
    Outage::NotRecovered { since_ms: started }
}
