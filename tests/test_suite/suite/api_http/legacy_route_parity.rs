//! Where the legacy routes of the tenancy groups went (appendix A.2 g27, g28, g34; plan P10 Tasks
//! 11 and 12): each parity fixture lists every legacy `(method, path)` of its group once, with a
//! disposition, and every `route` row names an operation of the management document.

use std::collections::BTreeSet;

use litellm_api_http::admin::openapi::admin_document;
use litellm_test_suite::workspace_root;
use serde_json::Value;

struct Row {
    method: String,
    legacy: String,
    disposition: String,
    detail: String,
}

fn rows(fixture: &str) -> Vec<Row> {
    let path = workspace_root()
        .join("tests/test_suite/fixtures/admin/parity")
        .join(fixture);
    let table: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let cells: Vec<&str> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|cell| cell.as_str().unwrap())
                .collect();
            let [method, legacy, disposition, detail] = cells[..] else {
                panic!("a parity row has four cells: {cells:?}");
            };
            Row {
                method: method.to_owned(),
                legacy: legacy.to_owned(),
                disposition: disposition.to_owned(),
                detail: detail.to_owned(),
            }
        })
        .collect()
}

fn operations() -> BTreeSet<(String, String)> {
    let doc: Value = serde_json::from_str(&admin_document().unwrap()).unwrap();
    let mut operations = BTreeSet::new();
    for (path, item) in doc["paths"].as_object().unwrap() {
        for method in item.as_object().unwrap().keys() {
            operations.insert((method.to_uppercase(), path.clone()));
        }
    }
    operations
}

/// The fixture lists `count` legacy routes, each once, every row has a known disposition and a
/// detail, and every `route` row names a documented operation (`METHOD /path`, a query string or
/// trailing words aside).
fn assert_parity(fixture: &str, count: usize) {
    let rows = rows(fixture);
    assert_eq!(rows.len(), count, "{fixture}");
    let mut seen = BTreeSet::new();
    let documented = operations();
    for row in &rows {
        let key = (row.method.as_str(), row.legacy.as_str());
        assert!(seen.insert(key), "{fixture}: {key:?} is listed twice");
        assert!(!row.detail.is_empty(), "{fixture}: {key:?} has no detail");
        match row.disposition.as_str() {
            "route" => {
                let mut words = row.detail.split_whitespace();
                let (Some(method), Some(target)) = (words.next(), words.next()) else {
                    panic!("{fixture}: {key:?} names no route: {}", row.detail);
                };
                let path = target.split('?').next().unwrap();
                assert!(
                    documented.contains(&(method.to_owned(), path.to_owned())),
                    "{fixture}: {key:?} points at {method} {path}, which the document lacks"
                );
            }
            "not_applicable" | "other_phase" | "replaced_by_bootstrap_config" => {}
            other => panic!("{fixture}: {key:?} has the unknown disposition `{other}`"),
        }
    }
}

#[test]
fn legacy_org_team_project_route_parity() {
    assert_parity("g27-orgs-teams-projects.toml", 41);
}

#[test]
fn legacy_user_enduser_route_parity() {
    assert_parity("g27-users-endusers.toml", 27);
}

#[test]
fn legacy_access_group_route_parity() {
    assert_parity("g28-access-groups.toml", 18);
}

#[test]
fn legacy_budget_tag_route_parity() {
    assert_parity("g34-budgets-tags.toml", 13);
}

#[test]
fn legacy_beta_header_route_parity() {
    assert_parity("g30-beta-headers.toml", 4);
}

/// The groups mapped for the P12 ledger: each fixture row is a row of appendix A.2 and each
/// `route` row names an operation of the management or the data-plane document. The Claude Code
/// marketplace fixture (`g13-claude-code-plugins.toml`) is not listed: its targets exist on
/// `feature/memory-skills` only and join this list when that branch merges.
#[test]
fn legacy_route_mappings_of_the_ledger_groups_name_served_operations() {
    use litellm_api_http::data_plane_openapi::data_plane_document;

    let design = std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap();
    let mut served = operations();
    let doc: Value = serde_json::from_str(&data_plane_document().unwrap()).unwrap();
    for (path, item) in doc["paths"].as_object().unwrap() {
        for method in item.as_object().unwrap().keys() {
            served.insert((method.to_uppercase(), path.clone()));
        }
    }
    for fixture in [
        "g14-mcp.toml",
        "g20-guardrails.toml",
        "g21-policies.toml",
        "g22-prompts.toml",
        "g23-tools.toml",
        "g36-finops-exports.toml",
        "g39-callbacks.toml",
    ] {
        let rows = rows(fixture);
        assert!(!rows.is_empty(), "{fixture} has no rows");
        let mut seen = BTreeSet::new();
        for row in &rows {
            assert!(
                seen.insert((row.method.as_str(), row.legacy.as_str())),
                "{fixture}: `{} {}` is listed twice",
                row.method,
                row.legacy
            );
            assert!(
                design.contains(&format!("| {} | `{}` |", row.method, row.legacy)),
                "{fixture}: `{} {}` is not a row of appendix A.2",
                row.method,
                row.legacy
            );
            assert_eq!(row.disposition, "route", "{fixture}: {}", row.legacy);
            let mut words = row.detail.split_whitespace();
            let (Some(method), Some(path)) = (words.next(), words.next()) else {
                panic!("{fixture}: `{}` names no route: {}", row.legacy, row.detail);
            };
            assert!(
                served.contains(&(method.to_owned(), path.to_owned())),
                "{fixture}: `{}` points at `{method} {path}`, which no document lists",
                row.legacy
            );
        }
    }
}

#[test]
fn legacy_search_tool_and_agent_route_parity() {
    assert_parity("g07-g15-search-tools-agents.toml", 15);
}

/// DEPENDENCY: the identity operations come with feature/routing-subscriptions.
#[test]
fn legacy_agent_identity_route_parity() {
    assert_parity("g15-agent-identity.toml", 3);
}

#[test]
fn legacy_callback_route_parity() {
    assert_parity("g39-callbacks.toml", 11);
}

#[test]
fn legacy_external_connector_route_parity() {
    assert_parity("g40-connectors.toml", 2);
}

#[test]
fn legacy_alerting_and_email_route_parity() {
    assert_parity("g41-alerting.toml", 4);
}
