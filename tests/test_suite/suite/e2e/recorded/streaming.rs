//! Streams on recordings (plan Task 42). Each case needs the recorded cells it names and skips
//! without them (E-LIVE-1). The continuation cases also need a recorded continuation exchange
//! (the same written-out text sent as the prefill) in the same cell. Every case runs the
//! recorded exchanges through the gateway process behind the replay upstream; a cut is a
//! `FaultProxy` fault on the connection, never bytes of ours (adr_010 section 3).

use std::path::PathBuf;

use litellm_domain::router::policy::Hedge;
use litellm_test_suite::faults::{Fault, Window};
use litellm_test_suite::replay::{Sample, SampleExchange};
use serde_json::Value;

use super::replay_all::{Replayed, Scenario, cell_samples, load_sample, sse_events};
use super::{
    cells_recorded, expectation_diff, last_body, matches_expectation, per_sample, recorded_chunks,
    shape_missing, streamed_text,
};

const CHAT_STREAM: &str = "openai/chat/stream";
const MSG_STREAM: &str = "anthropic/msg/stream";
const RESP_STREAM: &str = "openai/resp/stream";
const OVERLOAD_STATUSES: [u16; 5] = [429, 500, 502, 503, 529];
const DONE: &str = "[DONE]";

fn test_name(test: &str) -> String {
    format!("e2e::recorded::streaming::{test}")
}

/// The chunks a cut lets through before it resets the connection: half of the recorded ones, so
/// the client has content (the stream is past its commit point) and is cut before the end.
fn midway(sample: &Sample) -> Option<u32> {
    let chunks = recorded_chunks(sample);
    (chunks >= 3).then(|| u32::try_from(chunks / 2).unwrap_or(1).max(1))
}

fn cut_after(sample: &Sample, connections: usize) -> Option<Scenario> {
    Some(Scenario {
        fault: Some((
            Fault::CutAfterFrames(midway(sample)?),
            Window::first(connections),
        )),
        ..Scenario::default()
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_commit_overload_falls_back() {
    let test = test_name("pre_commit_overload_falls_back");
    let cell = "anthropic/msg/non_stream";
    if !cells_recorded(&test, &[cell]) {
        return;
    }
    per_sample(
        &test,
        cell,
        "no opportunistic sample (adr_010 §2): an overloaded attempt followed by a fallback attempt in anthropic/msg/non_stream",
        |sample| {
            let falls_back = sample.expect.status == 200
                && sample
                    .expect
                    .attempts
                    .first()
                    .is_some_and(|a| OVERLOAD_STATUSES.contains(&a.status))
                && sample.expect.attempts.len() >= 2;
            if falls_back {
                vec![Scenario::default()]
            } else {
                Vec::new()
            }
        },
        |replayed| {
            matches_expectation(replayed)?;
            let sent = &replayed.observed.attempts;
            if sent.len() < 2 || sent[0].deployment == sent[1].deployment {
                return Err(format!("the fallback went to another deployment: {sent:?}"));
            }
            Ok(())
        },
    )
    .await;
}

/// Everything a cut attempt and its retry change in the sample's expectation: the attempts, the
/// cost and the settlement of the whole request. The body, the stream and the usage stay.
fn retried_expectation(sample: &Sample) -> litellm_test_suite::replay::Expect {
    let mut expect = sample.expect.clone();
    expect.attempts = Vec::new();
    expect.cost = None;
    expect.settlement = None;
    expect
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_commit_cut_retries() {
    let test = test_name("pre_commit_cut_retries");
    if !cells_recorded(&test, &[CHAT_STREAM]) {
        return;
    }
    per_sample(
        &test,
        CHAT_STREAM,
        "a successful stream sample in openai/chat/stream",
        |sample| {
            if sample.expect.status != 200 || sample.exchanges.len() != 1 {
                return Vec::new();
            }
            // The first connection is cut right after the response head, before any content
            // frame; the recorded exchange is served again to the retry.
            vec![Scenario {
                fault: Some((Fault::CutAfterFrames(0), Window::first(1))),
                serve_times: 2,
                ..Scenario::default()
            }]
        },
        |replayed| {
            if replayed.observed.status != 200 {
                return Err(format!(
                    "the retry did not succeed: {}",
                    replayed.observed.status
                ));
            }
            expectation_diff(&retried_expectation(&replayed.sample), &replayed.observed)
        },
    )
    .await;
}

/// How a stream cut after its commit point ends for each client protocol: an error frame the
/// protocol defines, never a normal ending, and no second request upstream (the replay's F2
/// check fails on any request beyond the recorded exchange).
fn cut_ends(protocol: &str, replayed: &Replayed) -> Result<(), String> {
    let body = last_body(replayed)?;
    let ok = match protocol {
        "chat" => body.contains("data: {\"error\"") && !body.contains(DONE),
        "msg" => body.contains("event: error") && !body.contains("event: message_stop"),
        _ => body.contains("response.failed") && !body.contains("response.completed"),
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "the stream did not end per the {protocol} protocol: {body}"
        ))
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn post_commit_cut_ends_per_protocol() {
    let test = test_name("post_commit_cut_ends_per_protocol");
    if !cells_recorded(&test, &[CHAT_STREAM, MSG_STREAM, RESP_STREAM]) {
        return;
    }
    for (cell, protocol) in [
        (CHAT_STREAM, "chat"),
        (MSG_STREAM, "msg"),
        (RESP_STREAM, "resp"),
    ] {
        per_sample(
            &test,
            cell,
            "a stream of at least three chunks",
            |sample| {
                if sample.expect.status == 200 {
                    cut_after(sample, 1).into_iter().collect()
                } else {
                    Vec::new()
                }
            },
            |replayed| cut_ends(protocol, replayed),
        )
        .await;
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hedge_loser_settles_partial_recorded() {
    let test = test_name("hedge_loser_settles_partial_recorded");
    if !cells_recorded(&test, &[CHAT_STREAM]) {
        return;
    }
    per_sample(
        &test,
        CHAT_STREAM,
        "a hedge sample in openai/chat/stream: two exchanges of one request (D39)",
        |sample| {
            let twice = sample.exchanges.len() == 2
                && sample.exchanges[0].record.request.body
                    == sample.exchanges[1].record.request.body;
            if !twice {
                return Vec::new();
            }
            let mut scenario = Scenario::default();
            scenario.routing.fastest_response = Some(Hedge {
                max_parallel: 2,
                hedge_delay_ms: 0,
            });
            vec![scenario]
        },
        |replayed| {
            let mut bases = replayed.bases.clone();
            bases.sort();
            if bases == ["authoritative", "partial_evidence"] {
                Ok(())
            } else {
                Err(format!(
                    "the winner settles authoritative and the loser partial: {bases:?}"
                ))
            }
        },
    )
    .await;
}

/// The recorded continuation exchange of a cell and the samples that are not one: the request of
/// a continuation ends with the text already written out as an assistant message.
fn split_continuation(cell: &str) -> Result<(Vec<(PathBuf, Sample)>, Vec<Sample>), String> {
    let mut plain = Vec::new();
    let mut continuations = Vec::new();
    for dir in cell_samples(cell) {
        let sample = load_sample(&dir)?;
        let prefilled = sample
            .request
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|messages| messages.last())
            .and_then(|last| last.get("role"))
            .and_then(Value::as_str)
            == Some("assistant");
        if prefilled {
            continuations.push(sample);
        } else {
            plain.push((dir, sample));
        }
    }
    Ok((plain, continuations))
}

fn terminal_count(body: &str, terminal: &str) -> usize {
    sse_events(body)
        .iter()
        .filter(|event| event.kind == terminal)
        .count()
}

/// A stream cut after `midway` chunks of its first exchange: with continuation on, the client
/// sees one uninterrupted stream (the written-out text, then the continuation exchange, one
/// role, one terminal event) and the ledger two operations, the cut one partial and the
/// continuation authoritative; with it off, the commit-point rule ends the stream with an error.
async fn continuation(test: &str, cell: &str, terminal: &str, enabled: bool) {
    if !cells_recorded(test, &[cell]) {
        return;
    }
    let (plain, continuations) = split_continuation(cell).unwrap();
    let Some(continuation) = continuations.first() else {
        shape_missing(
            test,
            &format!(
                "a continuation exchange (the written-out text sent as an assistant prefill) in {cell}"
            ),
        );
        return;
    };
    let tail: Vec<SampleExchange> = continuation.exchanges.clone();
    let cont_text = continuation
        .expect
        .stream
        .as_ref()
        .and_then(|stream| stream.content.first().cloned())
        .unwrap_or_default();
    let mut failures = Vec::new();
    for (dir, sample) in plain {
        let Some(mut scenario) = cut_after(&sample, 1) else {
            continue;
        };
        scenario.routing.mid_stream_continuation = enabled;
        if enabled {
            scenario.also = tail.clone();
        }
        let cut = midway(&sample).unwrap_or(1);
        let written: String = streamed_text(
            &sample.exchanges[0]
                .frames
                .iter()
                .take(usize::try_from(cut).unwrap_or(1))
                .map(|frame| String::from_utf8_lossy(&frame.bytes).into_owned())
                .collect::<String>(),
        );
        let outcome = match super::replay_all::replay_scenario(test, &dir, &scenario).await {
            Err(err) => Err(err),
            Ok(replayed) => continuation_check(&replayed, terminal, enabled, &written, &cont_text),
        };
        if let Err(err) = outcome {
            failures.push(format!("{}: {err}", dir.display()));
        }
    }
    assert!(failures.is_empty(), "{test}: {failures:#?}");
}

fn continuation_check(
    replayed: &Replayed,
    terminal: &str,
    enabled: bool,
    written: &str,
    continued: &str,
) -> Result<(), String> {
    let body = last_body(replayed)?;
    if !enabled {
        let ended = body.contains("\"error\"") || body.contains("event: error");
        return if ended && terminal_count(body, terminal) == 0 && replayed.bases.len() == 1 {
            Ok(())
        } else {
            Err(format!(
                "without continuation the cut ends with an error: {body}"
            ))
        };
    }
    let text = streamed_text(body);
    let roles = body.matches("\"role\":\"assistant\"").count();
    let mut bases = replayed.bases.clone();
    bases.sort();
    if terminal_count(body, terminal) != 1 || roles > 1 {
        return Err(format!(
            "one terminal event and at most one role delta: {body}"
        ));
    }
    if !text.starts_with(written) || !text.trim_end().ends_with(continued.trim()) {
        return Err(format!(
            "the text is the written part then the continuation: {text:?}"
        ));
    }
    if bases != ["authoritative", "partial_evidence"] {
        return Err(format!(
            "the cut operation is partial, the continuation authoritative: {bases:?}"
        ));
    }
    Ok(())
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn mid_stream_continuation_chat_is_seamless() {
    continuation(
        &test_name("mid_stream_continuation_chat_is_seamless"),
        "anthropic/chat/stream",
        DONE,
        true,
    )
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn mid_stream_continuation_messages_is_seamless() {
    continuation(
        &test_name("mid_stream_continuation_messages_is_seamless"),
        MSG_STREAM,
        "message_stop",
        true,
    )
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn mid_stream_continuation_disabled_ends_with_error() {
    continuation(
        &test_name("mid_stream_continuation_disabled_ends_with_error"),
        CHAT_STREAM,
        DONE,
        false,
    )
    .await;
}

/// A chunk of the stream the client got that carries usage.
fn usage_chunks(body: &str) -> usize {
    body.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Value>(data.trim()).ok())
        .filter(|chunk| chunk.get("usage").is_some_and(|usage| !usage.is_null()))
        .count()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_usage_not_requested_is_stripped_but_billed() {
    let test = test_name("stream_usage_not_requested_is_stripped_but_billed");
    if !cells_recorded(&test, &[CHAT_STREAM]) {
        return;
    }
    per_sample(
        &test,
        CHAT_STREAM,
        "a stream sample whose client request did not ask for usage",
        |sample| {
            let asked = sample
                .request
                .pointer("/stream_options/include_usage")
                .and_then(Value::as_bool)
                == Some(true);
            if asked || sample.expect.status != 200 {
                Vec::new()
            } else {
                vec![Scenario::default()]
            }
        },
        |replayed| {
            matches_expectation(replayed)?;
            if usage_chunks(last_body(replayed)?) != 0 {
                return Err("the client got a usage chunk it did not ask for".to_owned());
            }
            let billed = replayed.observed.usage.is_some()
                && replayed.observed.cost.is_some_and(|cost| !cost.is_zero());
            if billed {
                Ok(())
            } else {
                Err("the ledger holds no usage and cost of the stream".to_owned())
            }
        },
    )
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_truncation_samples_partial_evidence() {
    let test = test_name("stream_truncation_samples_partial_evidence");
    if !cells_recorded(&test, &[CHAT_STREAM]) {
        return;
    }
    per_sample(
        &test,
        CHAT_STREAM,
        "a stream of at least three chunks",
        |sample| {
            // Both truncations of adr_010 section 2: right after the first chunk and near the end.
            let chunks = recorded_chunks(sample);
            if chunks < 3 || sample.expect.status != 200 {
                return Vec::new();
            }
            [1, chunks - 1]
                .into_iter()
                .map(|cut| Scenario {
                    fault: Some((
                        Fault::CutAfterFrames(u32::try_from(cut).unwrap_or(1)),
                        Window::first(1),
                    )),
                    ..Scenario::default()
                })
                .collect()
        },
        |replayed| {
            let settlement = replayed
                .observed
                .settlement
                .as_ref()
                .ok_or_else(|| "the truncated stream was not settled".to_owned())?;
            if settlement.basis == "partial_evidence" && settlement.evidence.is_some() {
                Ok(())
            } else {
                Err(format!(
                    "a truncated stream settles on partial evidence: {settlement:?}"
                ))
            }
        },
    )
    .await;
}
