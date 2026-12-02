//! Routing, continuity and affinity on recordings (plan Task 41). Each case needs the recorded
//! cells it names and skips without them (E-LIVE-1). `claude_thinking_continues_on_bedrock`
//! shares its samples with the bedrock cell file and lives there. The cases run the recorded
//! exchanges through the gateway process behind the replay upstream; the sample's gateway file
//! names the group, its deployments and its fallback groups.

use std::num::NonZeroU32;

use litellm_domain::router::affinity::AffinityMode;
use litellm_domain::router::policy::AffinityPolicy;
use litellm_test_suite::replay::Sample;
use serde_json::Value;

use super::replay_all::{Replayed, Scenario};
use super::{cells_recorded, last_body, matches_expectation, per_sample, shape_missing};

/// The client request of a second turn: the outbound body the recording holds for its second
/// exchange, which for a client protocol the provider speaks natively is the client's own
/// request.
fn second_turn(sample: &Sample) -> Option<Value> {
    let second = sample.exchanges.get(1)?;
    let body = &second.record.request.body.content;
    (body.is_object() && *body != sample.request).then(|| body.clone())
}

fn both_turns(sample: &Sample, scenario: Scenario) -> Vec<Scenario> {
    match second_turn(sample) {
        Some(second) => vec![Scenario {
            requests: vec![sample.request.clone(), second],
            ..scenario
        }],
        None => Vec::new(),
    }
}

fn went_to_the_same_deployment(replayed: &Replayed) -> Result<(), String> {
    let attempts = &replayed.observed.attempts;
    let (Some(first), Some(last)) = (attempts.first(), attempts.last()) else {
        return Err("the ledger holds no attempt".to_owned());
    };
    if attempts.len() < 2 || first.deployment != last.deployment {
        return Err(format!("both turns go to one deployment: {attempts:?}"));
    }
    Ok(())
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn codex_store_false_encrypted_reasoning_returns_to_origin() {
    let test = "e2e::recorded::routing::codex_store_false_encrypted_reasoning_returns_to_origin";
    let cell = "openai/resp/non_stream";
    if !cells_recorded(test, &[cell]) {
        return;
    }
    per_sample(
        test,
        cell,
        "a store=false conversation in openai/resp/non_stream: two turns, the second sending the first one's encrypted reasoning back",
        |sample| {
            let store_false = sample.request.get("store").and_then(Value::as_bool) == Some(false);
            let sends_back = second_turn(sample)
                .is_some_and(|second| second.to_string().contains("encrypted_content"));
            if store_false && sends_back {
                both_turns(sample, Scenario::default())
            } else {
                Vec::new()
            }
        },
        |replayed| {
            // The reasoning is sealed to the deployment that made it, so the second turn
            // returns to that deployment and the provider never refuses it as foreign.
            went_to_the_same_deployment(replayed)?;
            for reply in &replayed.replies {
                if reply.status != 200 || reply.body.contains("invalid_encrypted_content") {
                    return Err(format!("a turn failed: {} {}", reply.status, reply.body));
                }
            }
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn affinity_keeps_cache_read() {
    let test = "e2e::recorded::routing::affinity_keeps_cache_read";
    let cell = "anthropic/msg/non_stream";
    if !cells_recorded(test, &[cell]) {
        return;
    }
    per_sample(
        test,
        cell,
        "a two-turn conversation in anthropic/msg/non_stream whose second turn reads the cache",
        |sample| {
            let mut scenario = Scenario::default();
            scenario.routing.affinity = Some(AffinityPolicy {
                mode: AffinityMode::Key,
                ttl_s: NonZeroU32::MIN,
                prefix_messages: std::num::NonZeroUsize::MIN,
            });
            both_turns(sample, scenario)
        },
        |replayed| {
            went_to_the_same_deployment(replayed)?;
            let read = replayed
                .observed
                .usage
                .as_ref()
                .and_then(|usage| usage.get("cache_read"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if read > 0 {
                Ok(())
            } else {
                Err("the second turn read nothing from the cache".to_owned())
            }
        },
    )
    .await;
}

/// The routing patterns of adr_010 section 2 a client protocol has recorded: retry on the same
/// deployment, the next group, `context_window_fallbacks`, `content_policy_fallbacks`, every
/// group cooling, a wildcard capture. A pattern sample has more than one recorded attempt.
const PATTERNS: usize = 6;

async fn fallback_cell(test: &str, cell: &str) {
    per_sample(
        test,
        cell,
        &format!("{PATTERNS} routing-pattern samples in {cell}"),
        |sample| {
            if sample.expect.attempts.len() >= 2 {
                vec![Scenario::default()]
            } else {
                Vec::new()
            }
        },
        |replayed| {
            // The attempt sequence, the routing headers and the final outcome are the sample's
            // approved expectation; a fallback that went elsewhere or a retry that was not made
            // is a mismatch of F1 or F3.
            matches_expectation(replayed)?;
            last_body(replayed).map(drop)
        },
    )
    .await;
    let pattern_samples = super::replay_all::cell_samples(cell)
        .iter()
        .filter_map(|dir| super::replay_all::load_sample(dir).ok())
        .filter(|sample| sample.expect.attempts.len() >= 2)
        .count();
    if pattern_samples < PATTERNS {
        shape_missing(
            test,
            &format!("{PATTERNS} routing-pattern samples in {cell}, found {pattern_samples}"),
        );
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fallback_patterns_per_adr_010() {
    let test = "e2e::recorded::routing::fallback_patterns_per_adr_010";
    let cells = ["openai/chat/non_stream", "anthropic/msg/non_stream"];
    if !cells_recorded(test, &cells) {
        return;
    }
    for cell in cells {
        fallback_cell(test, cell).await;
    }
}
