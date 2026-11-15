use serde_yaml::Value;

use super::{
    at, check_config_passes, parse_duration_seconds, read_text, read_yaml,
    worst_case_shutdown_seconds,
};

const CHART: &str = "deploy/helm/litellm";

fn values() -> Value {
    read_yaml(&format!("{CHART}/values.yaml"))
}

fn is_true(value: &Value, path: &str) -> bool {
    at(value, path).as_bool() == Some(true)
}

#[test]
fn defaults_meet_the_security_baseline() {
    let values = values();
    assert!(is_true(&values, "containerSecurityContext.runAsNonRoot"));
    assert!(is_true(
        &values,
        "containerSecurityContext.readOnlyRootFilesystem"
    ));
    assert_eq!(
        at(&values, "containerSecurityContext.allowPrivilegeEscalation").as_bool(),
        Some(false)
    );
    let dropped = at(&values, "containerSecurityContext.capabilities.drop")
        .as_sequence()
        .expect("capabilities.drop is a list");
    assert!(dropped.iter().any(|cap| cap.as_str() == Some("ALL")));
    assert_eq!(
        at(&values, "containerSecurityContext.seccompProfile.type").as_str(),
        Some("RuntimeDefault")
    );
    assert!(is_true(&values, "podSecurityContext.runAsNonRoot"));
    assert_eq!(
        at(&values, "podSecurityContext.seccompProfile.type").as_str(),
        Some("RuntimeDefault")
    );
    for kind in ["requests", "limits"] {
        for resource in ["cpu", "memory"] {
            let path = format!("resources.{kind}.{resource}");
            assert!(!at(&values, &path).is_null(), "{path} is not set");
        }
    }
}

fn assert_secret_references(table: &toml::Table, path: &str) {
    const SECRET_KEYS: [&str; 9] = [
        "url",
        "listen_url",
        "source",
        "master_key",
        "drain_token",
        "import_secret_ref",
        "password",
        "token",
        "api_key",
    ];
    for (key, value) in table {
        let here = format!("{path}.{key}");
        match value {
            toml::Value::String(text) if SECRET_KEYS.contains(&key.as_str()) => assert!(
                text.starts_with("secret://env/"),
                "{here} is `{text}`, not a secret://env reference"
            ),
            toml::Value::Table(inner) => assert_secret_references(inner, &here),
            toml::Value::Array(items) => {
                for item in items {
                    if let toml::Value::Table(inner) = item {
                        assert_secret_references(inner, &here);
                    }
                }
            }
            _ => {}
        }
    }
}

#[test]
fn no_plaintext_secret_in_values_or_templates() {
    let values = values();
    let secrets = at(&values, "secrets")
        .as_mapping()
        .expect("secrets is a mapping");
    assert!(!secrets.is_empty());
    for (name, reference) in secrets {
        let mut keys: Vec<&str> = reference
            .as_mapping()
            .expect("a secret is a mapping")
            .keys()
            .filter_map(Value::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["existingSecret", "key"], "secrets.{name:?}");
    }

    let bootstrap = at(&values, "config.bootstrap").as_str().unwrap();
    let table: toml::Table = toml::from_str(bootstrap).unwrap();
    assert_secret_references(&table, "config.bootstrap");

    let mut env_wiring_seen = false;
    for name in super::file_names(&format!("{CHART}/templates")) {
        let text = read_text(&format!("{CHART}/templates/{name}"));
        for line in text.lines().map(str::trim_start) {
            for literal_key in ["password:", "token:", "value:"] {
                assert!(
                    !line.starts_with(literal_key),
                    "{name} sets a literal `{literal_key}`: {line}"
                );
            }
        }
        env_wiring_seen |= text.contains("secretKeyRef");
    }
    assert!(env_wiring_seen, "no template wires a secret through secretKeyRef");
}

#[test]
fn default_termination_grace_covers_the_documented_worst_case() {
    let values = values();
    let grace = parse_duration_seconds(at(&values, "server.shutdownGrace").as_str().unwrap());
    let drain = parse_duration_seconds(at(&values, "server.drainTimeout").as_str().unwrap());
    let close = parse_duration_seconds(at(&values, "postgres.closeTimeout").as_str().unwrap());
    let default = at(&values, "terminationGracePeriodSeconds")
        .as_u64()
        .expect("terminationGracePeriodSeconds is an integer");
    assert!(default >= worst_case_shutdown_seconds(grace, close, None));
    assert!(default >= worst_case_shutdown_seconds(grace, close, Some(drain)));
    let helpers = read_text(&format!("{CHART}/templates/_helpers.tpl"));
    assert!(
        helpers.contains("add $drain (mul 2 $grace) 5 $close 5"),
        "the helper formula no longer matches the recomputation in this test"
    );
}

fn probe_path(deployment: &str, probe: &str) -> String {
    let after = deployment
        .split_once(probe)
        .unwrap_or_else(|| panic!("deployment has no {probe}"))
        .1;
    let line = after
        .lines()
        .map(str::trim_start)
        .find(|line| line.starts_with("path:"))
        .unwrap_or_else(|| panic!("{probe} has no path"));
    line.trim_start_matches("path:").trim().to_owned()
}

#[test]
fn probes_use_the_server_health_endpoints_and_startup_window_is_long_enough() {
    let deployment = read_text(&format!("{CHART}/templates/deployment.yaml"));
    assert_eq!(probe_path(&deployment, "startupProbe:"), "/health/ready");
    assert_eq!(probe_path(&deployment, "readinessProbe:"), "/health/ready");
    assert_eq!(probe_path(&deployment, "livenessProbe:"), "/health/live");
    let values = values();
    let period = at(&values, "probes.startup.periodSeconds").as_u64().unwrap();
    let failures = at(&values, "probes.startup.failureThreshold")
        .as_u64()
        .unwrap();
    assert!(
        period * failures >= 120,
        "startup window is {} seconds",
        period * failures
    );
}

#[test]
fn config_example_subset_passes_check_config() {
    let values = values();
    let bootstrap = at(&values, "config.bootstrap").as_str().unwrap();
    check_config_passes("deploy_helm_bootstrap", bootstrap);
}

#[test]
fn chart_name_version_and_appversion_are_consistent_with_workspace_version() {
    let chart = read_yaml(&format!("{CHART}/Chart.yaml"));
    let workspace: toml::Table = toml::from_str(&read_text("Cargo.toml")).unwrap();
    let version = workspace["workspace"]["package"]["version"]
        .as_str()
        .expect("workspace.package.version");
    assert_eq!(at(&chart, "name").as_str(), Some("litellm"));
    assert_eq!(at(&chart, "version").as_str(), Some(version));
    assert_eq!(at(&chart, "appVersion").as_str(), Some(version));
}
