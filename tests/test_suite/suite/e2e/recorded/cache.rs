//! Response cache on recordings (plan Task 42). Skips without the recorded cell (E-LIVE-1).

use super::{cells_recorded, driver_pending};

#[test]
fn two_requests_same_cache_entry_settle_zero() {
    let test = "e2e::recorded::cache::two_requests_same_cache_entry_settle_zero";
    if cells_recorded(test, &["openai/chat/non_stream"]) {
        driver_pending(test);
    }
}
