//! Features the design marks "not applicable" (§16.1 #2 to #4; plan P9 Task 53): Telemetry, Lens
//! and Moyai have no routes, tables or jobs, and the cursor routes of the legacy API are not
//! registered as gateway routes. The scan reads the sources, so a route, table or job that
//! appears later fails here.

use std::path::{Path, PathBuf};

use litellm_test_suite::workspace_root;

fn rust_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
}

/// The non-comment lines of every source file under `crates/*/src`, with the file they are in.
fn source_lines() -> Vec<(String, String)> {
    let crates = workspace_root().join("crates");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates).unwrap() {
        let src = entry.unwrap().path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    assert!(files.len() > 500, "the scan found {} files", files.len());
    let mut lines = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        for line in text.lines() {
            if !line.trim_start().starts_with("//") {
                lines.push((file.display().to_string(), line.to_owned()));
            }
        }
    }
    lines
}

/// The paths of every `.route("<path>"` call whose path is a literal.
fn route_literals() -> Vec<(String, String)> {
    let mut routes = Vec::new();
    for (file, line) in source_lines() {
        let mut rest = line.as_str();
        while let Some(at) = rest.find(".route(\"") {
            rest = &rest[at + ".route(\"".len()..];
            if let Some(end) = rest.find('"') {
                routes.push((file.clone(), rest[..end].to_owned()));
            }
        }
    }
    assert!(routes.len() > 100, "the scan found {} routes", routes.len());
    routes
}

#[test]
fn telemetry_lens_and_moyai_have_no_routes_tables_or_jobs() {
    let routes = route_literals();
    for prefix in ["/telemetry", "/lens", "/moyai"] {
        let found: Vec<_> = routes
            .iter()
            .filter(|(_, path)| path == prefix || path.starts_with(&format!("{prefix}/")))
            .collect();
        assert!(found.is_empty(), "{prefix} is not applicable: {found:?}");
    }

    let schema = std::fs::read_to_string(workspace_root().join("scripts/schema.sql")).unwrap();
    let tables: Vec<&str> = schema
        .lines()
        .filter(|line| line.to_ascii_uppercase().contains("CREATE TABLE"))
        .collect();
    assert!(tables.len() > 50, "the scan found {} tables", tables.len());
    for table in [
        "telemetry_reports",
        "connected_apps",
        "connected_app_nonces",
    ] {
        assert!(
            !schema.contains(table),
            "{table} is not applicable and has no table"
        );
    }

    let lines = source_lines();
    for name in [
        "telemetry_reports",
        "connected_apps",
        "connected_app_nonces",
        "moyai",
    ] {
        let found: Vec<_> = lines
            .iter()
            .filter(|(file, line)| {
                line.to_ascii_lowercase().contains(name) && !file.ends_with("ui_config.rs")
            })
            .collect();
        assert!(
            found.is_empty(),
            "{name} is not applicable and has no job, query or route: {found:?}"
        );
    }
}

#[test]
fn ui_config_reports_telemetry_and_moyai_as_off() {
    let (_, line) = source_lines()
        .into_iter()
        .find(|(file, line)| file.ends_with("ui_config.rs") && line.contains("\"moyai\""))
        .expect("the console configuration names the two features");
    assert!(
        line.contains("\"telemetry\": false") && line.contains("\"moyai\": false"),
        "{line}"
    );
}

#[test]
fn cursor_routes_are_not_registered() {
    let found: Vec<_> = route_literals()
        .into_iter()
        .filter(|(_, path)| path == "/cursor" || path.starts_with("/cursor/"))
        .collect();
    assert!(
        found.is_empty(),
        "no gateway route serves /cursor/chat/completions, /cursor/models or /cursor/v1/models \
         (the cursor passthrough is a provider handler, not a route of its own): {found:?}"
    );
}
