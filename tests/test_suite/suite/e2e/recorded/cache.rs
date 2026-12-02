//! Response cache on recordings (plan Task 42). Skips without the recorded cell (E-LIVE-1).

use litellm_domain::cache::CachePolicy;

use super::replay_all::Scenario;
use super::{cells_recorded, last_body, matches_expectation, per_sample};

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_requests_same_cache_entry_settle_zero() {
    let test = "e2e::recorded::cache::two_requests_same_cache_entry_settle_zero";
    let cell = "openai/chat/non_stream";
    if !cells_recorded(test, &[cell]) {
        return;
    }
    per_sample(
        test,
        cell,
        "a successful non-stream sample in openai/chat/non_stream",
        |sample| {
            if sample.expect.status != 200 {
                return Vec::new();
            }
            vec![Scenario {
                cache: CachePolicy {
                    enabled: true,
                    ..CachePolicy::default()
                },
                requests: vec![sample.request.clone(), sample.request.clone()],
                ..Scenario::default()
            }]
        },
        |replayed| {
            // The one recorded exchange is the only upstream call (a second one is unmatched
            // and fails the replay's F2 check), and the ledger holds the cost of that call
            // once: the expectation's cost is compared against the sum over both requests.
            matches_expectation(replayed)?;
            let first = replayed.replies.first().ok_or("no first reply")?;
            if first.body != last_body(replayed)? {
                return Err("the second request did not get the cached answer".to_owned());
            }
            Ok(())
        },
    )
    .await;
}
