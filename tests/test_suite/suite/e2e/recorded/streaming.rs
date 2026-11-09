//! Streams on recordings (plan Task 42). Each case needs the recorded cells it names and skips
//! without them (E-LIVE-1). The continuation cases also need a recorded continuation exchange
//! (the same written-out text sent as the prefill) in the same cell.

use super::{cells_recorded, driver_pending};

fn case(test: &str, cells: &[&str]) {
    let test = format!("e2e::recorded::streaming::{test}");
    if cells_recorded(&test, cells) {
        driver_pending(&test);
    }
}

#[test]
fn pre_commit_overload_falls_back() {
    case(
        "pre_commit_overload_falls_back",
        &["anthropic/msg/non_stream"],
    );
}

#[test]
fn pre_commit_cut_retries() {
    case("pre_commit_cut_retries", &["openai/chat/stream"]);
}

#[test]
fn post_commit_cut_ends_per_protocol() {
    case(
        "post_commit_cut_ends_per_protocol",
        &[
            "openai/chat/stream",
            "anthropic/msg/stream",
            "openai/resp/stream",
        ],
    );
}

#[test]
fn hedge_loser_settles_partial_recorded() {
    case(
        "hedge_loser_settles_partial_recorded",
        &["openai/chat/stream"],
    );
}

#[test]
fn mid_stream_continuation_chat_is_seamless() {
    case(
        "mid_stream_continuation_chat_is_seamless",
        &["anthropic/chat/stream"],
    );
}

#[test]
fn mid_stream_continuation_messages_is_seamless() {
    case(
        "mid_stream_continuation_messages_is_seamless",
        &["anthropic/msg/stream"],
    );
}

#[test]
fn mid_stream_continuation_disabled_ends_with_error() {
    case(
        "mid_stream_continuation_disabled_ends_with_error",
        &["openai/chat/stream"],
    );
}

#[test]
fn stream_usage_not_requested_is_stripped_but_billed() {
    case(
        "stream_usage_not_requested_is_stripped_but_billed",
        &["openai/chat/stream"],
    );
}

#[test]
fn stream_truncation_samples_partial_evidence() {
    case(
        "stream_truncation_samples_partial_evidence",
        &["openai/chat/stream"],
    );
}
