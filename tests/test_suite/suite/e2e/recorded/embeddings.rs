//! Embeddings batching on recordings (plan Task 42). Each case needs three distinct recorded
//! sub-batches of the `emb` cell and skips without them (E-LIVE-1).

use std::num::NonZeroU32;
use std::path::PathBuf;

use litellm_domain::router::policy::DeploymentParams;
use litellm_test_suite::faults::{Fault, Window};
use litellm_test_suite::replay::Sample;
use serde_json::{Value, json};

use super::replay_all::{Replayed, Scenario, cell_samples, load_sample, replay_scenario};
use super::{cells_recorded, last_body, shape_missing};

const CELL: &str = "openai/emb/non_stream";
const SUB_BATCHES: usize = 3;

fn inputs(sample: &Sample) -> Option<Vec<Value>> {
    match sample.request.get("input")? {
        Value::Array(items) => Some(items.clone()),
        text @ Value::String(_) => Some(vec![text.clone()]),
        _ => None,
    }
}

/// The sample the gateway is asked through, the samples served beside it and the request.
type SubBatches = (PathBuf, Sample, Vec<Sample>, Value);

/// Three distinct successful sub-batches: the first one is the sample the gateway is asked
/// through, the others are served beside it. One client request carries all their inputs and
/// the deployment is limited to a batch of one input, so the gateway sends three upstream calls.
fn sub_batches() -> Result<Option<SubBatches>, String> {
    let mut found: Vec<(PathBuf, Sample)> = Vec::new();
    for dir in cell_samples(CELL) {
        let sample = load_sample(&dir)?;
        let one = inputs(&sample).is_some_and(|items| items.len() == 1);
        let distinct = found
            .iter()
            .all(|(_, other)| other.request != sample.request);
        if sample.expect.status == 200 && one && distinct {
            found.push((dir, sample));
        }
        if found.len() == SUB_BATCHES {
            break;
        }
    }
    if found.len() < SUB_BATCHES {
        return Ok(None);
    }
    let all: Vec<Value> = found
        .iter()
        .filter_map(|(_, s)| inputs(s))
        .flatten()
        .collect();
    let model = found[0]
        .1
        .request
        .get("model")
        .cloned()
        .unwrap_or(Value::Null);
    let request = json!({ "model": model, "input": all });
    let (first_dir, first) = found.remove(0);
    let rest = found.into_iter().map(|(_, sample)| sample).collect();
    Ok(Some((first_dir, first, rest, request)))
}

fn limited_to_one() -> DeploymentParams {
    DeploymentParams {
        embeddings_max_batch: NonZeroU32::new(1),
        ..DeploymentParams::default()
    }
}

/// The embeddings the recorded sub-batches answered, in input order.
fn recorded_vectors(samples: &[&Sample]) -> Option<Vec<Value>> {
    let mut vectors = Vec::new();
    for sample in samples {
        let data = sample.expect.body.as_ref()?.get("data")?.as_array()?;
        vectors.extend(
            data.iter()
                .filter_map(|item| item.get("embedding").cloned()),
        );
    }
    Some(vectors)
}

async fn run(test: &str, fault: Option<(Fault, Window)>) -> Option<(Vec<Sample>, Replayed)> {
    if !cells_recorded(test, &[CELL]) {
        return None;
    }
    let Some((dir, first, rest, request)) = sub_batches().unwrap() else {
        shape_missing(
            test,
            &format!("{SUB_BATCHES} distinct one-input sub-batches in {CELL}"),
        );
        return None;
    };
    let scenario = Scenario {
        params: limited_to_one(),
        tolerate_unused: fault.is_some(),
        fault,
        also: rest.iter().flat_map(|s| s.exchanges.clone()).collect(),
        requests: vec![request],
        ..Scenario::default()
    };
    let replayed = replay_scenario(test, &dir, &scenario).await.unwrap();
    let mut samples = vec![first];
    samples.extend(rest);
    Some((samples, replayed))
}

#[tokio::test]
async fn embeddings_max_batch_1_is_2_plus_1_txns() {
    let test = "e2e::recorded::embeddings_cases::embeddings_max_batch_1_is_2_plus_1_txns";
    let Some((samples, replayed)) = run(test, None).await else {
        return;
    };
    // Three recorded exchanges were all used (F2 at the end of the run) and the answer holds the
    // three vectors in input order, one ledger row per sub-batch.
    assert_eq!(replayed.observed.status, 200, "{test}");
    let body: Value = serde_json::from_str(last_body(&replayed).unwrap()).unwrap();
    let got: Vec<Value> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["embedding"].clone())
        .collect();
    let refs: Vec<&Sample> = samples.iter().collect();
    let want = recorded_vectors(&refs).expect("the recorded sub-batches carry their answers");
    assert_eq!(got, want, "{test}: the results follow the input order");
    assert_eq!(
        replayed.bases.len(),
        SUB_BATCHES,
        "{test}: {:?}",
        replayed.bases
    );
}

#[tokio::test]
async fn embeddings_sub_batch_failure_fails_whole_and_bills_successes() {
    let test = "e2e::recorded::embeddings_cases::embeddings_sub_batch_failure_fails_whole_and_bills_successes";
    // The second upstream connection is reset; the first is served and billed.
    let Some((_, replayed)) = run(test, Some((Fault::ResetOnConnect, Window::nth(1)))).await else {
        return;
    };
    assert!(
        replayed.observed.status >= 400,
        "{test}: the whole request fails, got {}",
        replayed.observed.status
    );
    assert!(
        replayed.bases.iter().any(|basis| basis == "authoritative"),
        "{test}: the sub-batches that succeeded are billed: {:?}",
        replayed.bases
    );
}
