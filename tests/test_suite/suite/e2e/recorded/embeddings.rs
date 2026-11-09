//! Embeddings batching on recordings (plan Task 42). Each case needs three distinct recorded
//! sub-batches of the `emb` cell and skips without them (E-LIVE-1).

use super::{cells_recorded, driver_pending};

#[test]
fn embeddings_max_batch_1_is_2_plus_1_txns() {
    let test = "e2e::recorded::embeddings_cases::embeddings_max_batch_1_is_2_plus_1_txns";
    if cells_recorded(test, &["openai/emb/non_stream"]) {
        driver_pending(test);
    }
}

#[test]
fn embeddings_sub_batch_failure_fails_whole_and_bills_successes() {
    let test = "e2e::recorded::embeddings_cases::embeddings_sub_batch_failure_fails_whole_and_bills_successes";
    if cells_recorded(test, &["openai/emb/non_stream"]) {
        driver_pending(test);
    }
}
