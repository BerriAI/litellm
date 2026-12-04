//! The legacy route parity fixtures of the operations resources (appendix A.2 g28, g38, g42,
//! g49; plan P10 Tasks 14, 21, 22, 23): every row is a row of the design's appendix, every
//! `route` row names a route the management document has, every other row says why not.

use std::collections::BTreeSet;

use litellm_test_suite::workspace_root;
use serde_json::Value;

fn fixture(name: &str) -> Vec<[String; 4]> {
    let path = workspace_root().join(format!(
        "tests/test_suite/fixtures/admin/parity/{name}.toml"
    ));
    let table: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let cells: Vec<String> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|cell| cell.as_str().unwrap().to_owned())
                .collect();
            <[String; 4]>::try_from(cells).unwrap()
        })
        .collect()
}

fn design() -> String {
    std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap()
}

/// `METHOD /path` pairs of the management document and of the data-plane document (the console's
/// public and plugin routes are documented there).
fn documented() -> BTreeSet<(String, String)> {
    [
        litellm_api_http::admin::openapi::admin_document().unwrap(),
        litellm_api_http::data_plane_openapi::data_plane_document().unwrap(),
    ]
    .iter()
    .flat_map(|text| {
        let doc: Value = serde_json::from_str(text).unwrap();
        doc["paths"]
            .as_object()
            .unwrap()
            .iter()
            .flat_map(|(path, item)| {
                item.as_object()
                    .unwrap()
                    .keys()
                    .map(|method| (method.to_uppercase(), path.clone()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    })
    .collect()
}

pub(super) fn check(names: &[&str]) {
    let design = design();
    let documented = documented();
    for name in names {
        let rows = fixture(name);
        assert!(!rows.is_empty(), "{name} has no rows");
        for [method, path, disposition, target] in rows {
            assert!(
                design.contains(&format!("| {method} | `{path}` |")),
                "{name}: `{method} {path}` is not a row of appendix A.2"
            );
            match disposition.as_str() {
                "route" => {
                    let (m, p) = target
                        .split_once(' ')
                        .unwrap_or_else(|| panic!("{name}: `{target}` is not `METHOD /path`"));
                    assert!(
                        documented.contains(&(m.to_owned(), p.to_owned())),
                        "{name}: `{target}` is not in the management document"
                    );
                }
                "not_applicable" | "other_phase" => {
                    assert!(target.len() > 10, "{name}: `{path}` carries no reason");
                }
                other => panic!("{name}: unknown disposition `{other}`"),
            }
        }
    }
}

#[test]
fn legacy_user_connection_route_parity() {
    check(&["g28-me"]);
}

#[test]
fn legacy_cache_route_parity() {
    check(&["g38-cache"]);
}

#[test]
fn legacy_ops_and_secret_override_route_parity() {
    check(&["g42-secret-backends", "g49-warnings"]);
}

#[test]
fn legacy_health_route_parity() {
    check(&["g49-health"]);
}

#[test]
fn legacy_ui_plugin_route_parity() {
    check(&["ui-plugins"]);
}
