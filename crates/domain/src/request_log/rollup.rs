//! The in-memory tally behind `request_rollups` and `tool_call_rollups` (design §8.26.3). It is
//! updated for every record before the detail queue is tried, so the counts stay exact when the
//! queue is full or details are sampled away; the writer drains it on a timer.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use super::outcome::Outcome;
use super::record::{RequestLogRecord, RollupKey};
use crate::ids::{McpServerId, OrgId, TeamId};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RollupCounts {
    pub requests: i64,
    pub errors: i64,
    pub sampled_logs: i64,
    pub duration_ms_sum: i64,
    pub ttft_ms_sum: i64,
    pub ttft_count: i64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
}

impl RollupCounts {
    fn add(&mut self, other: &RollupCounts) {
        self.requests += other.requests;
        self.errors += other.errors;
        self.sampled_logs += other.sampled_logs;
        self.duration_ms_sum += other.duration_ms_sum;
        self.ttft_ms_sum += other.ttft_ms_sum;
        self.ttft_count += other.ttft_count;
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
    }
}

fn clamp(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

impl RollupCounts {
    /// What one record adds.
    pub fn of(r: &RequestLogRecord) -> RollupCounts {
        let usage = r.usage_summary.as_ref();
        let sum = |parts: &[u64]| clamp(parts.iter().fold(0u64, |a, b| a.saturating_add(*b)));
        RollupCounts {
            requests: 1,
            errors: i64::from(r.outcome != Outcome::Success),
            sampled_logs: i64::from(r.sample_weight > 0),
            duration_ms_sum: i64::from(r.duration_ms()),
            ttft_ms_sum: r.ttft_ms.map_or(0, i64::from),
            ttft_count: i64::from(r.ttft_ms.is_some()),
            input_tokens: usage.map_or(0, |u| clamp(u.input_uncached)),
            output_tokens: usage.map_or(0, |u| sum(&[u.output_text, u.output_reasoning])),
            cache_read_tokens: usage.map_or(0, |u| clamp(u.cache_read)),
            cache_write_tokens: usage.map_or(0, |u| {
                sum(&[u.cache_write_5m, u.cache_write_1h, u.cache_write_12h])
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ToolRollupKey {
    pub day: jiff::civil::Date,
    pub mcp_server_id: McpServerId,
    pub tool_name: String,
    pub org_id: Option<OrgId>,
    pub team_id: Option<TeamId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToolCounts {
    pub calls: i64,
    pub errors: i64,
    pub duration_ms_sum: i64,
}

#[derive(Default)]
struct Tally {
    requests: HashMap<RollupKey, RollupCounts>,
    tools: HashMap<ToolRollupKey, ToolCounts>,
}

/// What a drain hands the writer.
#[derive(Debug, Default)]
pub struct Drained {
    pub requests: Vec<(RollupKey, RollupCounts)>,
    pub tools: Vec<(ToolRollupKey, ToolCounts)>,
}

impl Drained {
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty() && self.tools.is_empty()
    }
}

/// Cardinality guard: more distinct keys than this between two drains is a sign of a runaway
/// dimension; further new keys are folded into the key with every optional dimension empty.
const MAX_KEYS: usize = 100_000;

#[derive(Default)]
pub struct RollupAccumulator {
    tally: Mutex<Tally>,
}

impl RollupAccumulator {
    pub fn new() -> RollupAccumulator {
        RollupAccumulator::default()
    }

    /// Counts `r`; never fails and never waits on anything but a short lock.
    pub fn add(&self, r: &RequestLogRecord) {
        let counts = RollupCounts::of(r);
        let key = RollupKey::from_record(r);
        let mut tally = self.tally.lock().unwrap_or_else(PoisonError::into_inner);
        let key = if tally.requests.len() >= MAX_KEYS && !tally.requests.contains_key(&key) {
            RollupKey {
                org_id: None,
                team_id: None,
                project_id: None,
                key_id: None,
                user_id: None,
                end_user_id: None,
                agent_id: None,
                served_group_id: None,
                provider: None,
                deployment_id: None,
                ..key
            }
        } else {
            key
        };
        tally.requests.entry(key).or_default().add(&counts);
        if let (Some(server), Some(tool)) = (r.mcp_server_id, r.tool_name.as_ref()) {
            let tool_key = ToolRollupKey {
                day: RollupKey::from_record(r).day,
                mcp_server_id: server,
                tool_name: tool.clone(),
                org_id: r.org_id.filter(|_| r.outcome != Outcome::RejectedAuth),
                team_id: r.team_id.filter(|_| r.outcome != Outcome::RejectedAuth),
            };
            let entry = tally.tools.entry(tool_key).or_default();
            entry.calls += 1;
            entry.errors += i64::from(r.outcome != Outcome::Success);
            entry.duration_ms_sum += i64::from(r.duration_ms());
        }
    }

    /// Takes everything counted so far.
    pub fn drain(&self) -> Drained {
        let mut tally = self.tally.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::take(&mut *tally);
        Drained {
            requests: taken.requests.into_iter().collect(),
            tools: taken.tools.into_iter().collect(),
        }
    }

    /// Puts back what a failed flush could not write, so the next flush retries it.
    pub fn restore(&self, drained: Drained) {
        let mut tally = self.tally.lock().unwrap_or_else(PoisonError::into_inner);
        for (key, counts) in drained.requests {
            tally.requests.entry(key).or_default().add(&counts);
        }
        for (key, counts) in drained.tools {
            let entry = tally.tools.entry(key).or_default();
            entry.calls += counts.calls;
            entry.errors += counts.errors;
            entry.duration_ms_sum += counts.duration_ms_sum;
        }
    }
}
