//! Polling backoff, deadlines and the ledger event of a job's end (plan P4 Task 16; design
//! §8.18.6.2, §8.18.6.3, §8.18.6.6).

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::jobs::billing::terminal_to_event;
use litellm_domain::jobs::{JobKind, JobTerminal, backoff, deadline};

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

#[test]
fn backoff_caps_per_kind() {
    for kind in JobKind::ALL {
        assert_eq!(backoff::next(kind, 0), secs(30), "{kind:?} starts at 30 s");
        assert_eq!(backoff::next(kind, 1), secs(60), "{kind:?} doubles");
        let waits: Vec<Duration> = (0..40)
            .map(|attempt| backoff::next(kind, attempt))
            .collect();
        assert!(
            waits.windows(2).all(|pair| pair[0] <= pair[1]),
            "{kind:?} never shortens: {waits:?}"
        );
        assert_eq!(
            backoff::next(kind, u32::MAX),
            waits[39],
            "{kind:?} is capped"
        );
    }
    for (kind, cap) in [
        (JobKind::Batch, 600),
        (JobKind::GatewayBatch, 600),
        (JobKind::FineTune, 600),
        (JobKind::Video, 120),
        (JobKind::EvalRun, 120),
        (JobKind::AssistantsRun, 120),
        (JobKind::Interaction, 120),
    ] {
        assert_eq!(backoff::next(kind, 39), secs(cap), "{kind:?}");
    }
    assert_eq!(backoff::TIMED_OUT_INTERVAL, secs(6 * 3600));
}

#[test]
fn deadline_per_kind_table() {
    let hour = 3600;
    let accepted = Timestamp::from_second(1_800_000_000).unwrap();
    let window = secs(24 * hour);
    for (kind, expected) in [
        (JobKind::Batch, 48 * hour),
        (JobKind::GatewayBatch, 48 * hour),
        (JobKind::FineTune, 7 * 24 * hour),
        (JobKind::Video, 6 * hour),
        (JobKind::EvalRun, 24 * hour),
        (JobKind::AssistantsRun, hour),
        (JobKind::Interaction, 24 * hour),
    ] {
        let at = deadline::at(kind, accepted, window);
        assert_eq!(
            at.as_second() - accepted.as_second(),
            i64::try_from(expected).unwrap(),
            "{kind:?}"
        );
    }
    let short = deadline::at(JobKind::Batch, accepted, secs(hour));
    assert_eq!(
        short,
        accepted
            .checked_add(SignedDuration::from_hours(25))
            .unwrap(),
        "a batch's own window plus a day"
    );
    assert_eq!(
        deadline::at(JobKind::Video, accepted, secs(100 * hour)),
        deadline::at(JobKind::Video, accepted, secs(hour)),
        "only a batch has a completion window"
    );
    assert_eq!(
        deadline::at(JobKind::Batch, Timestamp::MAX, window),
        Timestamp::MAX,
        "an overflowing deadline saturates"
    );
}

#[test]
fn terminal_maps_to_operation_event() {
    let usable = [
        SettlementBasis::Authoritative,
        SettlementBasis::ProvenZero,
        SettlementBasis::PartialEvidence,
    ];
    for terminal in [
        JobTerminal::Completed,
        JobTerminal::Failed,
        JobTerminal::Cancelled,
        JobTerminal::Expired,
        JobTerminal::Stopped,
    ] {
        for basis in usable {
            let result = terminal_to_event(terminal, basis);
            if terminal == JobTerminal::Completed && basis == SettlementBasis::PartialEvidence {
                assert!(result.is_err(), "a completed job has its usage in full");
            } else {
                assert_eq!(
                    result,
                    Ok(BillingEvent::AsyncJobFinished { basis }),
                    "{terminal:?} {basis:?}"
                );
            }
        }
        for basis in [SettlementBasis::Unknown, SettlementBasis::ContractEstimated] {
            assert!(
                terminal_to_event(terminal, basis).is_err(),
                "{terminal:?} on {basis:?} does not settle"
            );
        }
    }
}

#[test]
fn job_kind_names_round_trip_and_unknown_names_are_refused() {
    for kind in JobKind::ALL {
        assert_eq!(kind.name().parse::<JobKind>(), Ok(kind));
    }
    for unknown in ["", "Batch", "batches", "fine-tune", "files"] {
        assert!(unknown.parse::<JobKind>().is_err(), "{unknown}");
    }
}
