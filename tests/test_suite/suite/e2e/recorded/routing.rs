//! Routing, continuity and affinity on recordings (plan Task 41). Each case needs the recorded
//! cells it names and skips without them (E-LIVE-1). `claude_thinking_continues_on_bedrock`
//! shares its samples with the bedrock cell file and lives there.

use super::{cells_recorded, driver_pending};

#[test]
fn codex_store_false_encrypted_reasoning_returns_to_origin() {
    let test = "e2e::recorded::routing::codex_store_false_encrypted_reasoning_returns_to_origin";
    if cells_recorded(test, &["openai/resp/non_stream"]) {
        driver_pending(test);
    }
}

#[test]
fn affinity_keeps_cache_read() {
    let test = "e2e::recorded::routing::affinity_keeps_cache_read";
    if cells_recorded(test, &["anthropic/msg/non_stream"]) {
        driver_pending(test);
    }
}

#[test]
fn fallback_patterns_per_adr_010() {
    let test = "e2e::recorded::routing::fallback_patterns_per_adr_010";
    if cells_recorded(
        test,
        &["openai/chat/non_stream", "anthropic/msg/non_stream"],
    ) {
        driver_pending(test);
    }
}
