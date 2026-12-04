//! The seven rows of the realtime settlement table (plan P4 Task 10; design §8.18.5.4).

use litellm_domain::billing::SettlementBasis;
use litellm_domain::session::limits::LimitHit;
use litellm_domain::session::settle::{Ending, Finding, Situation, WindowFacts, disposition};

fn facts(turn: bool, transcription: bool, event: bool, closed: bool) -> WindowFacts {
    WindowFacts {
        turn_in_flight: turn,
        transcription_usage: transcription,
        billing_event_seen: event,
        upstream_closed_by_gateway: closed,
        transcription_only: false,
        audio_forwarded: false,
    }
}

fn transcribing(audio: bool, event: bool) -> WindowFacts {
    WindowFacts {
        transcription_only: true,
        audio_forwarded: audio,
        ..facts(false, false, event, true)
    }
}

#[test]
fn disposition_covers_all_seven_rows() {
    use SettlementBasis::{Authoritative, PartialEvidence, ProvenZero, Unknown};
    let cases: [(&str, Situation, SettlementBasis, Finding); 14] = [
        (
            "row 1: response.done with usage",
            Situation::ResponseDone {
                usage: true,
                cancelled: false,
            },
            Authoritative,
            Finding::UsageReported,
        ),
        (
            "row 2: cancelled response.done with usage",
            Situation::ResponseDone {
                usage: true,
                cancelled: true,
            },
            Authoritative,
            Finding::UsageReported,
        ),
        (
            "response.done without usage is not authority",
            Situation::ResponseDone {
                usage: false,
                cancelled: false,
            },
            Unknown,
            Finding::ResponseDoneWithoutUsage,
        ),
        (
            "row 3: client gone mid turn",
            Situation::ClientDisconnected(facts(true, false, true, true)),
            PartialEvidence,
            Finding::TurnInFlight,
        ),
        (
            "row 4: client gone, transcription usage seen",
            Situation::ClientDisconnected(facts(false, true, true, true)),
            Authoritative,
            Finding::TranscriptionUsage,
        ),
        (
            "row 4: client gone, nothing billed, gateway closed the upstream",
            Situation::ClientDisconnected(facts(false, false, false, true)),
            ProvenZero,
            Finding::NoBillingEvent,
        ),
        (
            "row 4: client gone, nothing billed, upstream not closed by the gateway",
            Situation::ClientDisconnected(facts(false, false, false, false)),
            Unknown,
            Finding::UpstreamNotClosedByGateway,
        ),
        (
            "row 4: client gone, a billing event without usage",
            Situation::ClientDisconnected(facts(false, false, true, true)),
            Unknown,
            Finding::BillingEventWithoutUsage,
        ),
        (
            "row 5: upstream ended mid turn",
            Situation::UpstreamEnded(facts(true, false, true, false)),
            PartialEvidence,
            Finding::TurnInFlight,
        ),
        (
            "row 5: upstream ended with nothing observed never proves zero",
            Situation::UpstreamEnded(facts(false, false, false, true)),
            Unknown,
            Finding::UpstreamNotClosedByGateway,
        ),
        (
            "row 6: the holder crashed",
            Situation::InstanceCrashed,
            Unknown,
            Finding::CrashedHolder,
        ),
        (
            "row 7: limit reached mid turn",
            Situation::LimitReached {
                hit: LimitHit::MaxDuration,
                facts: facts(true, false, true, true),
            },
            PartialEvidence,
            Finding::TurnInFlight,
        ),
        (
            "row 7: limit reached with an idle armed window",
            Situation::LimitReached {
                hit: LimitHit::Idle,
                facts: facts(false, false, false, true),
            },
            ProvenZero,
            Finding::NoBillingEvent,
        ),
        (
            "row 7: turn limit with a transcription completed",
            Situation::LimitReached {
                hit: LimitHit::MaxTurns,
                facts: facts(false, true, true, true),
            },
            Authoritative,
            Finding::TranscriptionUsage,
        ),
    ];
    for (name, situation, basis, finding) in cases {
        let (got, evidence) = disposition(&situation);
        assert_eq!(got, basis, "{name}");
        assert_eq!(evidence.finding, finding, "{name}");
    }
}

#[test]
fn zero_is_never_proven_without_the_evidence() {
    for turn in [false, true] {
        for transcription in [false, true] {
            for event in [false, true] {
                for closed in [false, true] {
                    let f = facts(turn, transcription, event, closed);
                    for situation in [
                        Situation::ClientDisconnected(f),
                        Situation::UpstreamEnded(f),
                        Situation::LimitReached {
                            hit: LimitHit::Idle,
                            facts: f,
                        },
                    ] {
                        let proven = disposition(&situation).0 == SettlementBasis::ProvenZero;
                        let gateway_closed = !matches!(situation, Situation::UpstreamEnded(_));
                        let expected =
                            !turn && !transcription && !event && closed && gateway_closed;
                        assert_eq!(proven, expected, "{situation:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_evidence_names_the_ending_and_the_limit() {
    let (_, evidence) = disposition(&Situation::LimitReached {
        hit: LimitHit::MaxTurns,
        facts: facts(false, false, false, true),
    });
    assert_eq!(evidence.ending, Ending::LimitReached);
    let json = serde_json::to_value(evidence).unwrap();
    assert_eq!(json["ending"], "limit_reached");
    assert_eq!(json["limit"], "max_turns");
    let (_, plain) = disposition(&Situation::InstanceCrashed);
    assert!(serde_json::to_value(plain).unwrap().get("limit").is_none());
}

#[test]
fn transcription_window_ended_by_the_gateway_settles_on_wall_clock_seconds() {
    for f in [
        transcribing(true, false),
        transcribing(false, true),
        transcribing(true, true),
    ] {
        for situation in [
            Situation::ClientDisconnected(f),
            Situation::LimitReached {
                hit: LimitHit::MaxDuration,
                facts: f,
            },
        ] {
            let (basis, evidence) = disposition(&situation);
            assert_eq!(basis, SettlementBasis::ContractEstimated, "{situation:?}");
            assert_eq!(evidence.finding, Finding::WallClockSeconds, "{situation:?}");
        }
    }
}

#[test]
fn transcription_window_without_audio_or_event_still_proves_zero() {
    let (basis, evidence) = disposition(&Situation::ClientDisconnected(transcribing(false, false)));
    assert_eq!(basis, SettlementBasis::ProvenZero);
    assert_eq!(evidence.finding, Finding::NoBillingEvent);
}

#[test]
fn transcription_window_ended_by_the_upstream_keeps_the_reservation() {
    let (basis, evidence) = disposition(&Situation::UpstreamEnded(transcribing(true, true)));
    assert_eq!(basis, SettlementBasis::Unknown);
    assert_eq!(evidence.finding, Finding::BillingEventWithoutUsage);
}

#[test]
fn transcription_usage_and_a_turn_in_flight_outrank_wall_clock_seconds() {
    let reported = WindowFacts {
        transcription_usage: true,
        ..transcribing(true, true)
    };
    let (basis, _) = disposition(&Situation::ClientDisconnected(reported));
    assert_eq!(basis, SettlementBasis::Authoritative);
    let in_flight = WindowFacts {
        turn_in_flight: true,
        ..transcribing(true, true)
    };
    let (basis, _) = disposition(&Situation::ClientDisconnected(in_flight));
    assert_eq!(basis, SettlementBasis::PartialEvidence);
}

#[test]
fn audio_without_transcription_only_keeps_the_disconnect_rows() {
    let conversation = WindowFacts {
        audio_forwarded: true,
        ..facts(false, false, true, true)
    };
    let (basis, evidence) = disposition(&Situation::ClientDisconnected(conversation));
    assert_eq!(basis, SettlementBasis::Unknown);
    assert_eq!(evidence.finding, Finding::BillingEventWithoutUsage);
}
