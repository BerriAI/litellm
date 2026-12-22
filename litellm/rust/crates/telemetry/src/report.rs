//! One window of aggregated rows, and the JSON a collector receives for it. The JSON carries only
//! the fields of the groups the instance had on, so a sent report shows exactly what was collected.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexMap;
use serde::Serialize;

use crate::{
    histogram::{ATTEMPT_BOUNDS, BLOCK_COUNT_BOUNDS, Histogram, LATENCY_BOUNDS_MS},
    records::{
        AttemptRecord, BlockType, InstanceInfo, RequestRecord, StatusClass, TelemetryGroup, UiEvent,
    },
};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RequestKey {
    pub endpoint: String,
    pub provider: Option<String>,
    pub deployment_hash: Option<String>,
    pub litellm_status: StatusClass,
    pub provider_status: StatusClass,
    pub litellm_cache_hit: bool,
    pub handled_by_rust: bool,
    pub provider_cache_hit: bool,
    pub stream: bool,
}

impl RequestKey {
    pub fn of(record: &RequestRecord) -> Self {
        Self {
            endpoint: record.endpoint.clone(),
            provider: record.provider.clone(),
            deployment_hash: record.deployment_hash.clone(),
            litellm_status: record.litellm_status,
            provider_status: record.provider_status,
            litellm_cache_hit: record.litellm_cache_hit,
            handled_by_rust: record.handled_by_rust,
            provider_cache_hit: record.provider_cache_hit,
            stream: record.stream,
        }
    }
}

/// One request row's running totals.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestMetrics {
    pub request_count: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub block_count: Histogram,
    pub block_types: BTreeMap<BlockType, u64>,
    pub header_keys: BTreeMap<String, u64>,
    pub provider_attempts: Histogram,
    pub latency_to_headers: Histogram,
    pub latency_to_first_byte: Histogram,
}

impl Default for RequestMetrics {
    fn default() -> Self {
        Self {
            request_count: 0,
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: 0,
            block_count: Histogram::empty(BLOCK_COUNT_BOUNDS),
            block_types: BTreeMap::new(),
            header_keys: BTreeMap::new(),
            provider_attempts: Histogram::empty(ATTEMPT_BOUNDS),
            latency_to_headers: Histogram::empty(LATENCY_BOUNDS_MS),
            latency_to_first_byte: Histogram::empty(LATENCY_BOUNDS_MS),
        }
    }
}

impl RequestMetrics {
    pub fn add(&mut self, record: &RequestRecord) {
        self.request_count += 1;
        self.input_tokens += record.tokens.input;
        self.output_tokens += record.tokens.output;
        self.cache_read_tokens += record.tokens.cache_read;
        self.provider_attempts
            .add(Some(record.provider_attempts as f64));
        self.latency_to_headers.add(record.latency_to_headers_ms);
        self.latency_to_first_byte
            .add(record.latency_to_first_byte_ms);
        for key in &record.header_keys {
            *self.header_keys.entry(key.clone()).or_default() += 1;
        }
        let Some(blocks) = &record.blocks else {
            return;
        };
        self.block_count.add(Some(blocks.total as f64));
        for (block_type, count) in &blocks.by_type {
            *self.block_types.entry(*block_type).or_default() += count;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.request_count += other.request_count;
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.block_count.merge(&other.block_count);
        self.provider_attempts.merge(&other.provider_attempts);
        self.latency_to_headers.merge(&other.latency_to_headers);
        self.latency_to_first_byte
            .merge(&other.latency_to_first_byte);
        for (block_type, count) in &other.block_types {
            *self.block_types.entry(*block_type).or_default() += count;
        }
        for (key, count) in &other.header_keys {
            *self.header_keys.entry(key.clone()).or_default() += count;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttemptKey {
    pub provider: String,
    pub deployment_hash: Option<String>,
    pub provider_status: StatusClass,
    pub stream: bool,
}

impl AttemptKey {
    pub fn of(record: &AttemptRecord) -> Self {
        Self {
            provider: record.provider.clone(),
            deployment_hash: record.deployment_hash.clone(),
            provider_status: record.provider_status,
            stream: record.stream,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttemptMetrics {
    pub attempt_count: u64,
    pub latency_to_first_token: Histogram,
}

impl Default for AttemptMetrics {
    fn default() -> Self {
        Self {
            attempt_count: 0,
            latency_to_first_token: Histogram::empty(LATENCY_BOUNDS_MS),
        }
    }
}

impl AttemptMetrics {
    pub fn add(&mut self, record: &AttemptRecord) {
        self.attempt_count += 1;
        self.latency_to_first_token
            .add(record.latency_to_first_token_ms);
    }

    pub fn merge(&mut self, other: &Self) {
        self.attempt_count += other.attempt_count;
        self.latency_to_first_token
            .merge(&other.latency_to_first_token);
    }
}

/// Every row one window folded, in the order each row was first seen.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub instance: InstanceInfo,
    pub window_start: f64,
    pub window_end: f64,
    pub requests: IndexMap<RequestKey, RequestMetrics>,
    pub attempts: IndexMap<AttemptKey, AttemptMetrics>,
    pub ui_events: IndexMap<UiEvent, u64>,
    pub dropped_records: u64,
}

impl Report {
    pub fn to_json(&self) -> Vec<u8> {
        serde_json::to_vec(&WireReport::of(self))
            .expect("a report holds only finite numbers and strings")
    }
}

#[derive(Serialize)]
struct WireReport<'a> {
    schema_version: u32,
    instance: WireInstance<'a>,
    window_start: f64,
    window_end: f64,
    dropped_records: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    requests: Option<Vec<WireRequest<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    attempts: Option<Vec<WireAttempt<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ui_events: Option<Vec<WireUiEvent<'a>>>,
}

#[derive(Serialize)]
struct WireInstance<'a> {
    instance_id: &'a str,
    litellm_version: &'a str,
    groups: BTreeSet<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    config_keys: Option<&'a BTreeSet<String>>,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    endpoint: &'a str,
    litellm_status: &'static str,
    provider_status: &'static str,
    litellm_cache_hit: bool,
    handled_by_rust: bool,
    stream: bool,
    request_count: u64,
    provider_attempts: &'a Histogram,
    latency_to_headers_ms: &'a Histogram,
    latency_to_first_byte_ms: &'a Histogram,
    #[serde(flatten)]
    tokens: Option<WireTokens>,
    #[serde(flatten)]
    taxonomy: Option<WireTaxonomy<'a>>,
    #[serde(flatten)]
    details: Option<WireDetails<'a>>,
}

#[derive(Serialize)]
struct WireTokens {
    provider_cache_hit: bool,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
}

#[derive(Serialize)]
struct WireTaxonomy<'a> {
    provider: Option<&'a str>,
    deployment_hash: Option<&'a str>,
}

#[derive(Serialize)]
struct WireDetails<'a> {
    block_count: &'a Histogram,
    block_types: BTreeMap<&'static str, u64>,
    header_keys: &'a BTreeMap<String, u64>,
}

#[derive(Serialize)]
struct WireAttempt<'a> {
    provider: &'a str,
    deployment_hash: Option<&'a str>,
    provider_status: &'static str,
    stream: bool,
    attempt_count: u64,
    latency_to_first_token_ms: &'a Histogram,
}

#[derive(Serialize)]
struct WireUiEvent<'a> {
    page: &'a str,
    action: &'static str,
    target: Option<&'a str>,
    count: u64,
}

impl<'a> WireReport<'a> {
    fn of(report: &'a Report) -> Self {
        let groups = &report.instance.groups;
        let on = |group| groups.contains(&group);
        Self {
            schema_version: SCHEMA_VERSION,
            instance: WireInstance {
                instance_id: &report.instance.instance_id,
                litellm_version: &report.instance.litellm_version,
                groups: groups.iter().map(|group| (*group).into()).collect(),
                config_keys: on(TelemetryGroup::InstanceConfiguration)
                    .then_some(&report.instance.config_keys),
            },
            window_start: report.window_start,
            window_end: report.window_end,
            dropped_records: report.dropped_records,
            requests: on(TelemetryGroup::RequestSuccess).then(|| {
                report
                    .requests
                    .iter()
                    .map(|(key, metrics)| WireRequest::of(key, metrics, &on))
                    .collect()
            }),
            attempts: on(TelemetryGroup::RequestTaxonomy).then(|| {
                report
                    .attempts
                    .iter()
                    .map(|(key, metrics)| WireAttempt {
                        provider: &key.provider,
                        deployment_hash: key.deployment_hash.as_deref(),
                        provider_status: key.provider_status.into(),
                        stream: key.stream,
                        attempt_count: metrics.attempt_count,
                        latency_to_first_token_ms: &metrics.latency_to_first_token,
                    })
                    .collect()
            }),
            ui_events: on(TelemetryGroup::PageNavigation).then(|| {
                report
                    .ui_events
                    .iter()
                    .map(|(event, count)| WireUiEvent {
                        page: &event.page,
                        action: event.action.into(),
                        target: event.target.as_deref(),
                        count: *count,
                    })
                    .collect()
            }),
        }
    }
}

impl<'a> WireRequest<'a> {
    fn of(
        key: &'a RequestKey,
        metrics: &'a RequestMetrics,
        on: &impl Fn(TelemetryGroup) -> bool,
    ) -> Self {
        Self {
            endpoint: &key.endpoint,
            litellm_status: key.litellm_status.into(),
            provider_status: key.provider_status.into(),
            litellm_cache_hit: key.litellm_cache_hit,
            handled_by_rust: key.handled_by_rust,
            stream: key.stream,
            request_count: metrics.request_count,
            provider_attempts: &metrics.provider_attempts,
            latency_to_headers_ms: &metrics.latency_to_headers,
            latency_to_first_byte_ms: &metrics.latency_to_first_byte,
            tokens: on(TelemetryGroup::TokenInfo).then_some(WireTokens {
                provider_cache_hit: key.provider_cache_hit,
                input_tokens: metrics.input_tokens,
                output_tokens: metrics.output_tokens,
                cache_read_tokens: metrics.cache_read_tokens,
            }),
            taxonomy: on(TelemetryGroup::RequestTaxonomy).then_some(WireTaxonomy {
                provider: key.provider.as_deref(),
                deployment_hash: key.deployment_hash.as_deref(),
            }),
            details: on(TelemetryGroup::EventDetails).then(|| WireDetails {
                block_count: &metrics.block_count,
                block_types: metrics
                    .block_types
                    .iter()
                    .map(|(block_type, count)| ((*block_type).into(), *count))
                    .collect(),
                header_keys: &metrics.header_keys,
            }),
        }
    }
}
