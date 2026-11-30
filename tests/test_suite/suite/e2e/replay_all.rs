//! The generic replay driver of gate 4 (adr_010 section 6). It enumerates every sample under
//! `fixtures/replay/<provider>/<family>/<mode>/<sample_id>/`, loads and validates it, and writes
//! `dist/test_suite/replay_results.json`, one `{id, cell, pass, mismatches}` entry per sample,
//! which `xtask replay-gate` reads.
//!
//! Replaying a sample through the gateway needs a gateway configuration for the sample (the
//! deployment, its credential and the pinned `Clock` and `IdGen`, adr_010 section 4). adr_010 and
//! adr_036 fix the sample layout without such a file, so a sample that loads is reported as not
//! replayed and fails, never as passed: the gate stays closed until the configuration fixture is
//! specified. With no sample on disk the run passes and writes an empty list, which
//! `replay-gate` reads as every cell missing.

use std::path::{Path, PathBuf};

use litellm_test_suite::replay::Sample;
use litellm_test_suite::workspace_root;
use serde::Serialize;

const BATCHES_DIR: &str = "batches";
const NOT_WIRED: &str = "gateway replay is not wired: the sample layout has no gateway configuration fixture (adr_010 section 4)";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct SampleResult {
    id: String,
    cell: String,
    pass: bool,
    mismatches: Vec<String>,
}

fn subdirs(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn run_over(root: &Path) -> std::io::Result<Vec<SampleResult>> {
    let mut results = Vec::new();
    for provider in subdirs(root)? {
        for family in subdirs(&provider)? {
            if name(&family) == BATCHES_DIR {
                continue;
            }
            for mode in subdirs(&family)? {
                let cell = format!("{}/{}/{}", name(&provider), name(&family), name(&mode));
                for sample in subdirs(&mode)? {
                    let id = format!("{cell}/{}", name(&sample));
                    let mismatches = match Sample::load(&sample) {
                        Ok(_) => vec![NOT_WIRED.to_owned()],
                        Err(err) => vec![format!("sample does not load: {err}")],
                    };
                    results.push(SampleResult {
                        id,
                        cell: cell.clone(),
                        pass: false,
                        mismatches,
                    });
                }
            }
        }
    }
    Ok(results)
}

fn write_results(results: &[SampleResult]) -> std::io::Result<()> {
    let dir = workspace_root().join("dist/test_suite");
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("replay_results.json"),
        serde_json::to_vec_pretty(results)?,
    )
}

#[test]
fn every_sample_replays_against_its_expectation() {
    let root = workspace_root().join("tests/test_suite/fixtures/replay");
    let results = run_over(&root).unwrap();
    write_results(&results).unwrap();
    let failed: Vec<String> = results
        .iter()
        .filter(|result| !result.pass)
        .map(|result| format!("{}: {}", result.id, result.mismatches.join("; ")))
        .collect();
    assert!(failed.is_empty(), "failing samples: {failed:#?}");
}

#[test]
fn results_json_has_one_entry_per_sample_and_a_sample_that_does_not_load_fails_by_name() {
    let root = litellm_test_suite::dist_dir("replay_all_layout")
        .unwrap()
        .join("replay");
    for sample in ["openai/chat/non_stream/s1", "openai/chat/stream/s2"] {
        let dir = root.join(sample);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("request.json"), "{}").unwrap();
    }
    std::fs::create_dir_all(root.join("openai/batches/b1")).unwrap();
    let results = run_over(&root).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, "openai/chat/non_stream/s1");
    assert_eq!(results[0].cell, "openai/chat/non_stream");
    assert_eq!(results[1].cell, "openai/chat/stream");
    assert!(results.iter().all(|r| !r.pass));
    assert!(results[0].mismatches[0].starts_with("sample does not load"));
}

#[test]
fn an_empty_replay_directory_yields_an_empty_result_list() {
    let root = litellm_test_suite::dist_dir("replay_all_empty").unwrap();
    assert!(run_over(&root).unwrap().is_empty());
    assert!(run_over(&root.join("missing")).unwrap().is_empty());
}
