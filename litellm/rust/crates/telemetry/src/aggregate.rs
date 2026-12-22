//! The rows one window folds records into, capped so a burst of distinct keys cannot grow memory
//! without bound. A record that would open a row past the cap is counted as dropped instead.

use std::hash::Hash;

use indexmap::IndexMap;

use crate::{
    records::{AttemptRecord, InstanceInfo, RequestRecord, UiEvent},
    report::{AttemptKey, AttemptMetrics, Report, RequestKey, RequestMetrics},
};

pub const DEFAULT_MAX_ROWS: usize = 2000;

#[derive(Debug)]
pub(crate) struct Window {
    max_rows: usize,
    started: f64,
    requests: IndexMap<RequestKey, RequestMetrics>,
    attempts: IndexMap<AttemptKey, AttemptMetrics>,
    ui_events: IndexMap<UiEvent, u64>,
    dropped: u64,
}

impl Window {
    pub(crate) fn new(started: f64, max_rows: usize) -> Self {
        Self {
            max_rows,
            started,
            requests: IndexMap::new(),
            attempts: IndexMap::new(),
            ui_events: IndexMap::new(),
            dropped: 0,
        }
    }

    fn rows(&self) -> usize {
        self.requests.len() + self.attempts.len() + self.ui_events.len()
    }

    fn has_room(&self) -> bool {
        self.rows() < self.max_rows
    }

    pub(crate) fn record_request(&mut self, record: &RequestRecord) {
        let has_room = self.has_room();
        match row(&mut self.requests, RequestKey::of(record), has_room) {
            Some(metrics) => metrics.add(record),
            None => self.dropped += 1,
        }
    }

    pub(crate) fn record_attempt(&mut self, record: &AttemptRecord) {
        let has_room = self.has_room();
        match row(&mut self.attempts, AttemptKey::of(record), has_room) {
            Some(metrics) => metrics.add(record),
            None => self.dropped += 1,
        }
    }

    pub(crate) fn record_ui_event(&mut self, event: UiEvent, count: u64) {
        let has_room = self.has_room();
        match row(&mut self.ui_events, event, has_room) {
            Some(total) => *total += count,
            None => self.dropped += count,
        }
    }

    /// Closes the window at `ended` and opens the next one there.
    pub(crate) fn close(&mut self, instance: &InstanceInfo, ended: f64) -> Report {
        let closed = std::mem::replace(self, Self::new(ended, self.max_rows));
        Report {
            instance: instance.clone(),
            window_start: closed.started,
            window_end: ended,
            requests: closed.requests,
            attempts: closed.attempts,
            ui_events: closed.ui_events,
            dropped_records: closed.dropped,
        }
    }

    /// Folds a report that could not be sent back in, so the next one carries it from its start.
    pub(crate) fn restore(&mut self, report: Report) {
        self.started = report.window_start;
        self.dropped += report.dropped_records;
        for (key, metrics) in report.requests {
            let has_room = self.has_room();
            match row(&mut self.requests, key, has_room) {
                Some(row) => row.merge(&metrics),
                None => self.dropped += metrics.request_count,
            }
        }
        for (key, metrics) in report.attempts {
            let has_room = self.has_room();
            match row(&mut self.attempts, key, has_room) {
                Some(row) => row.merge(&metrics),
                None => self.dropped += metrics.attempt_count,
            }
        }
        for (event, count) in report.ui_events {
            self.record_ui_event(event, count);
        }
    }
}

fn row<K: Hash + Eq, V: Default>(
    rows: &mut IndexMap<K, V>,
    key: K,
    has_room: bool,
) -> Option<&mut V> {
    match rows.contains_key(&key) || has_room {
        true => Some(rows.entry(key).or_default()),
        false => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use rstest::{fixture, rstest};

    use super::*;
    use crate::records::{StatusClass, UiAction};

    #[fixture]
    fn instance() -> InstanceInfo {
        InstanceInfo {
            instance_id: "instance".to_owned(),
            litellm_version: "1.0.0".to_owned(),
            groups: BTreeSet::new(),
            config_keys: BTreeSet::new(),
        }
    }

    fn request(endpoint: &str) -> RequestRecord {
        RequestRecord {
            endpoint: endpoint.to_owned(),
            litellm_status: StatusClass::Success,
            ..RequestRecord::default()
        }
    }

    fn counts(report: &Report) -> Vec<(String, u64)> {
        report
            .requests
            .iter()
            .map(|(key, metrics)| (key.endpoint.clone(), metrics.request_count))
            .collect()
    }

    #[rstest]
    fn records_past_the_row_cap_are_dropped_but_existing_rows_keep_counting(
        instance: InstanceInfo,
    ) {
        let mut window = Window::new(0.0, 2);
        window.record_request(&request("/a"));
        window.record_request(&request("/b"));
        window.record_request(&request("/c"));
        window.record_request(&request("/a"));
        let report = window.close(&instance, 1.0);
        assert_eq!(
            (counts(&report), report.dropped_records),
            (vec![("/a".to_owned(), 2), ("/b".to_owned(), 1)], 1)
        );
    }

    #[rstest]
    fn closing_starts_the_next_window_where_this_one_ended(instance: InstanceInfo) {
        let mut window = Window::new(0.0, 10);
        window.record_request(&request("/a"));
        let first = window.close(&instance, 300.0);
        let second = window.close(&instance, 600.0);
        assert_eq!(
            (
                first.window_start,
                first.window_end,
                second.window_start,
                counts(&second)
            ),
            (0.0, 300.0, 300.0, vec![])
        );
    }

    #[rstest]
    fn a_restored_report_merges_into_the_next_window_from_its_own_start(instance: InstanceInfo) {
        let mut window = Window::new(0.0, 10);
        window.record_request(&request("/a"));
        window.record_ui_event(
            UiEvent {
                page: "models".to_owned(),
                action: UiAction::View,
                target: None,
            },
            1,
        );
        let unsent = window.close(&instance, 300.0);
        window.record_request(&request("/a"));
        window.restore(unsent);
        let report = window.close(&instance, 600.0);
        assert_eq!(
            (
                report.window_start,
                counts(&report),
                report.ui_events.values().copied().collect::<Vec<_>>()
            ),
            (0.0, vec![("/a".to_owned(), 2)], vec![1])
        );
    }
}
