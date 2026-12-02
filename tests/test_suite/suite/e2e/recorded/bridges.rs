//! The 18 bridges on recordings (plan Task 40, adr_010 section 2): two successes per bridge and
//! stream mode, each sent as a request of the bridge's source protocol and answered through its
//! target protocol. Skips without the recorded cells (E-LIVE-1).

use super::{cells_recorded, matches_expectation, per_sample};

const BRIDGES: [&str; 18] = [
    "b1", "b2", "b3", "b4", "b5", "b6", "b7a", "b7b", "b7c", "b8a", "b8b", "b8c", "b9a", "b9b",
    "b9c", "b10a", "b10b", "b10c",
];

/// The bridges whose source protocol the replay driver cannot speak as a client, with why.
const UNSPOKEN: [(&str, &str); 6] = [
    (
        "b8a",
        "generateContent carries the model in the request path",
    ),
    (
        "b8b",
        "generateContent carries the model in the request path",
    ),
    (
        "b8c",
        "generateContent carries the model in the request path",
    ),
    ("b10a", "an a2a call is JSON-RPC to an agent card"),
    ("b10b", "an a2a call is JSON-RPC to an agent card"),
    ("b10c", "an a2a call is JSON-RPC to an agent card"),
];

const MODES: [&str; 2] = ["non_stream", "stream"];
const SUCCESSES: usize = 2;

fn cells() -> Vec<String> {
    BRIDGES
        .iter()
        .flat_map(|bridge| MODES.map(|mode| format!("bridges/{bridge}/{mode}")))
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_successes_per_bridge_and_mode() {
    let test = "e2e::recorded::bridges::two_successes_per_bridge_and_mode";
    let cells = cells();
    let names: Vec<&str> = cells.iter().map(String::as_str).collect();
    if !cells_recorded(test, &names) {
        return;
    }
    for cell in &cells {
        if let Some((bridge, why)) = UNSPOKEN
            .iter()
            .find(|(bridge, _)| cell.contains(&format!("/{bridge}/")))
        {
            super::shape_missing(
                test,
                &format!("a client path for {bridge} in the replay driver: {why}"),
            );
            continue;
        }
        let passed;
        per_sample(
            test,
            cell,
            "a successful sample",
            |sample| {
                if sample.expect.status == 200 {
                    vec![super::replay_all::Scenario::default()]
                } else {
                    Vec::new()
                }
            },
            |replayed| {
                matches_expectation(replayed)?;
                Ok(())
            },
        )
        .await;
        passed = super::replay_all::cell_samples(cell)
            .iter()
            .filter_map(|dir| super::replay_all::load_sample(dir).ok())
            .filter(|sample| sample.expect.status == 200)
            .count();
        assert!(
            passed >= SUCCESSES,
            "{test}: {cell} has {passed} successful samples, {SUCCESSES} are required"
        );
    }
}
