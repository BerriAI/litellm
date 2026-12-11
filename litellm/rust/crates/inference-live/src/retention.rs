//! The metered frames a session keeps, and the session time they bill

use std::{collections::HashMap, time::Duration};

use litellm_llms_types::formats::live::{MeteredEvent, SessionUsage};

/// Keeps the last word on each metered fact: the first `session.started`, the latest reported total, the
/// `session.closed`, and one finished frame per delegated response, preferring one that reports usage
#[derive(Default)]
pub(crate) struct Retention {
    sequence: u64,
    started: Option<(u64, MeteredEvent)>,
    usage: Option<(u64, MeteredEvent)>,
    closed: Option<(u64, MeteredEvent)>,
    responses: HashMap<String, (u64, MeteredEvent)>,
}

impl Retention {
    pub(crate) fn retain(&mut self, event: MeteredEvent) {
        self.sequence += 1;
        let item = (self.sequence, event);
        match &item.1 {
            MeteredEvent::SessionStarted { .. } => {
                self.started.get_or_insert(item);
            }
            MeteredEvent::UsageUpdated { usage: Some(_) } => self.usage = Some(item),
            MeteredEvent::UsageUpdated { usage: None } => {}
            MeteredEvent::SessionClosed { .. } => self.closed = Some(item),
            MeteredEvent::Response { event } => {
                let id = event.response.id.clone();
                let kept_has_usage = self
                    .responses
                    .get(&id)
                    .is_some_and(|(_, kept)| response_has_usage(kept));
                if !kept_has_usage {
                    self.responses.insert(id, item);
                }
            }
        }
    }

    pub(crate) fn events(self) -> Vec<MeteredEvent> {
        let mut items: Vec<(u64, MeteredEvent)> = [self.started, self.usage, self.closed]
            .into_iter()
            .flatten()
            .chain(self.responses.into_values())
            .collect();
        items.sort_by_key(|(sequence, _)| *sequence);
        items.into_iter().map(|(_, event)| event).collect()
    }
}

fn response_has_usage(event: &MeteredEvent) -> bool {
    matches!(event, MeteredEvent::Response { event } if event.response.usage.is_some())
}

fn last_seconds(events: &[MeteredEvent], closed: bool) -> Option<f64> {
    events
        .iter()
        .rev()
        .filter(|event| matches!(event, MeteredEvent::SessionClosed { .. }) == closed)
        .find_map(MeteredEvent::seconds)
}

fn duration(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or_default()
}

/// Session time a relay that opened the session bills: the provider's final total, else, while it never closed, the
/// longer of its last running total and the wall clock, else its last running total
pub(crate) fn session_seconds(events: &[MeteredEvent], wall_clock: Duration) -> Duration {
    if let Some(closed) = last_seconds(events, true) {
        return duration(closed);
    }
    let reported = duration(last_seconds(events, false).unwrap_or_default());
    let started = events
        .iter()
        .any(|event| matches!(event, MeteredEvent::SessionStarted { .. }));
    let closed = events
        .iter()
        .any(|event| matches!(event, MeteredEvent::SessionClosed { .. }));
    if started && !closed {
        reported.max(wall_clock)
    } else {
        reported
    }
}

/// Session time a metering join bills, and its frames restated to bill exactly that. The provider reports a running
/// total for the whole session, so the join bills that total, or its estimate when the provider sent none, less what
/// earlier joins billed
pub(crate) fn join_billing(
    events: Vec<MeteredEvent>,
    already_billed: Duration,
    wall_clock: Duration,
) -> (Duration, Vec<MeteredEvent>) {
    let closed = events
        .iter()
        .any(|event| matches!(event, MeteredEvent::SessionClosed { .. }));
    let total = last_seconds(&events, true)
        .map(duration)
        .unwrap_or_else(|| {
            duration(last_seconds(&events, false).unwrap_or_default())
                .max(already_billed + wall_clock)
        });
    let billed = total.saturating_sub(already_billed);
    let usage = Some(SessionUsage {
        seconds: billed.as_secs_f64(),
    });
    let restated = if closed {
        MeteredEvent::SessionClosed { usage }
    } else {
        MeteredEvent::UsageUpdated { usage }
    };
    let others = events.into_iter().filter(|event| {
        !matches!(
            event,
            MeteredEvent::UsageUpdated { .. } | MeteredEvent::SessionClosed { .. }
        )
    });
    (billed, others.chain([restated]).collect())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    fn event(value: Value) -> MeteredEvent {
        MeteredEvent::read(&value.to_string()).expect("a metered frame")
    }

    fn started() -> MeteredEvent {
        event(json!({"type": "session.started", "session": {"model": "gpt-live-1"}}))
    }

    fn usage(seconds: f64) -> MeteredEvent {
        event(json!({"type": "session.usage.updated", "usage": {"seconds": seconds}}))
    }

    fn closed(seconds: Option<f64>) -> MeteredEvent {
        match seconds {
            Some(seconds) => {
                event(json!({"type": "session.closed", "usage": {"seconds": seconds}}))
            }
            None => event(json!({"type": "session.closed"})),
        }
    }

    fn response(id: &str, usage: Option<Value>) -> MeteredEvent {
        event(json!({
            "type": "response.event",
            "event": {"type": "response.completed", "response": {"id": id, "model": "gpt-5", "usage": usage}},
        }))
    }

    fn retained(events: Vec<MeteredEvent>) -> Vec<MeteredEvent> {
        let mut retention = Retention::default();
        events.into_iter().for_each(|event| retention.retain(event));
        retention.events()
    }

    #[rstest]
    fn each_fact_keeps_its_last_word_in_arrival_order() {
        let kept = retained(vec![
            started(),
            usage(1.0),
            started(),
            response("r1", None),
            usage(2.0),
            event(json!({"type": "session.usage.updated", "usage": {"seconds": "x"}})),
            closed(Some(3.0)),
        ]);
        assert_eq!(
            kept,
            vec![
                started(),
                response("r1", None),
                usage(2.0),
                closed(Some(3.0))
            ]
        );
    }

    #[rstest]
    #[case::later_usage_replaces_none(
        vec![response("r1", None), response("r1", Some(json!({"input_tokens": 1})))],
        vec![response("r1", Some(json!({"input_tokens": 1})))]
    )]
    #[case::usage_is_never_replaced(
        vec![response("r1", Some(json!({"input_tokens": 1}))), response("r1", Some(json!({"input_tokens": 2})))],
        vec![response("r1", Some(json!({"input_tokens": 1})))]
    )]
    #[case::responses_are_kept_apart(
        vec![response("r1", None), response("r2", None)],
        vec![response("r1", None), response("r2", None)]
    )]
    fn a_delegated_response_keeps_the_frame_that_reports_usage(
        #[case] events: Vec<MeteredEvent>,
        #[case] kept: Vec<MeteredEvent>,
    ) {
        assert_eq!(retained(events), kept);
    }

    #[rstest]
    #[case::closed_total_wins(vec![started(), usage(9.0), closed(Some(4.0))], 30, 4.0)]
    #[case::open_session_bills_the_wall_clock(vec![started(), usage(9.0)], 30, 30.0)]
    #[case::open_session_bills_a_longer_running_total(vec![started(), usage(40.0)], 30, 40.0)]
    #[case::closed_without_total_bills_the_running_total(vec![started(), usage(9.0), closed(None)], 30, 9.0)]
    #[case::never_started(vec![usage(9.0)], 30, 9.0)]
    #[case::nothing_reported(vec![], 30, 0.0)]
    fn a_session_bills_the_providers_total_else_its_estimate(
        #[case] events: Vec<MeteredEvent>,
        #[case] wall_clock_seconds: u64,
        #[case] billed: f64,
    ) {
        assert_eq!(
            session_seconds(&events, Duration::from_secs(wall_clock_seconds)),
            Duration::from_secs_f64(billed)
        );
    }

    #[rstest]
    #[case::closed_total_less_earlier_joins(
        vec![started(), usage(50.0), closed(Some(60.0))],
        20,
        5,
        40.0,
        vec![started(), closed(Some(40.0))]
    )]
    #[case::running_total_less_earlier_joins(vec![usage(50.0)], 20, 5, 30.0, vec![usage(30.0)])]
    #[case::estimate_when_the_provider_reported_nothing(vec![], 20, 5, 5.0, vec![usage(5.0)])]
    #[case::never_below_zero(vec![closed(Some(10.0))], 20, 5, 0.0, vec![closed(Some(0.0))])]
    fn a_metering_join_bills_only_what_earlier_joins_did_not(
        #[case] events: Vec<MeteredEvent>,
        #[case] already_billed_seconds: u64,
        #[case] wall_clock_seconds: u64,
        #[case] billed: f64,
        #[case] restated: Vec<MeteredEvent>,
    ) {
        let (seconds, events) = join_billing(
            events,
            Duration::from_secs(already_billed_seconds),
            Duration::from_secs(wall_clock_seconds),
        );
        assert_eq!(seconds, Duration::from_secs_f64(billed));
        assert_eq!(events, restated);
    }
}
