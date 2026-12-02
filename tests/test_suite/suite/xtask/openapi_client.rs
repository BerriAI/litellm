use std::collections::BTreeSet;

use ::xtask::openapi_client::{DEFAULT_SPEC, OPS_FILE, render, run};
use litellm_test_suite::{dist_dir, workspace_root};
use serde_json::json;

fn spec(extra_operation: bool) -> serde_json::Value {
    let mut spec = json!({
        "openapi": "3.1.0",
        "paths": {
            "/admin/v1/things": {
                "parameters": [],
                "get": {"operationId": "things_list"},
                "post": {"operationId": "things_create"}
            }
        }
    });
    if extra_operation {
        spec["paths"]["/admin/v1/things"]["delete"] = json!({"operationId": "things_delete"});
    }
    spec
}

fn scratch_root(case: &str, spec: &serde_json::Value) -> std::path::PathBuf {
    let root = dist_dir(case).unwrap();
    let spec_path = root.join(DEFAULT_SPEC);
    std::fs::create_dir_all(spec_path.parent().unwrap()).unwrap();
    std::fs::write(&spec_path, serde_json::to_vec(spec).unwrap()).unwrap();
    root
}

#[test]
fn check_fails_when_generated_files_differ_from_spec() {
    let root = scratch_root("openapi_client_check", &spec(false));
    run(&root, None, false).unwrap();
    run(&root, None, true).unwrap();
    std::fs::write(
        root.join(DEFAULT_SPEC),
        serde_json::to_vec(&spec(true)).unwrap(),
    )
    .unwrap();
    let error = run(&root, None, true).unwrap_err().to_string();
    assert!(error.contains(OPS_FILE), "{error}");
}

#[test]
fn generation_is_deterministic_and_ordered_by_path_then_method() {
    let first = render(&spec(true)).unwrap();
    assert_eq!(first, render(&spec(true)).unwrap());
    let delete = first.find("things_delete").unwrap();
    let get = first.find("things_list").unwrap();
    let post = first.find("things_create").unwrap();
    assert!(delete < get && get < post);
    assert!(!first.contains("parameters"));
}

#[test]
fn an_operation_without_an_id_or_a_repeated_id_is_refused() {
    let mut missing = spec(false);
    missing["paths"]["/admin/v1/things"]["get"] = json!({});
    assert!(render(&missing).is_err());
    let mut repeated = spec(false);
    repeated["paths"]["/admin/v1/things"]["post"] = json!({"operationId": "things_list"});
    assert!(render(&repeated).is_err());
}

#[test]
fn committed_operation_table_matches_the_console_document() {
    run(&workspace_root(), None, true).unwrap();
}

#[test]
fn every_operation_id_has_a_client_operation() {
    let text = std::fs::read_to_string(workspace_root().join(DEFAULT_SPEC)).unwrap();
    let document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut in_document = BTreeSet::new();
    for item in document["paths"].as_object().unwrap().values() {
        for operation in item.as_object().unwrap().values() {
            if let Some(id) = operation.get("operationId").and_then(|v| v.as_str()) {
                in_document.insert(id.to_owned());
            }
        }
    }
    let in_client: BTreeSet<String> = litellm_client::admin::ops::OPS
        .iter()
        .map(|op| op.id.to_owned())
        .collect();
    assert_eq!(in_client, in_document);
}
