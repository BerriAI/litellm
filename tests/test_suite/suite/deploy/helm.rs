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
        let lines: Vec<&str> = text.lines().map(str::trim_start).collect();
        for line in &lines {
            for literal_key in ["password:", "token:"] {
                assert!(
                    !line.starts_with(literal_key),
                    "{name} sets a literal `{literal_key}`: {line}"
                );
            }
        }
        for pair in lines.windows(2) {
            assert!(
                !(pair[0].starts_with("- name:") && pair[1].starts_with("value:")),
                "{name} sets an environment variable to a literal: {} {}",
                pair[0],
                pair[1]
            );
        }
        env_wiring_seen |= text.contains("secretKeyRef");
    }
    assert!(
        env_wiring_seen,
        "no template wires a secret through secretKeyRef"
    );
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
    let period = at(&values, "probes.startup.periodSeconds")
        .as_u64()
        .unwrap();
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

fn template(name: &str) -> String {
    read_text(&format!("{CHART}/templates/{name}"))
}

fn schema() -> serde_json::Value {
    super::read_json(&format!("{CHART}/values.schema.json"))
}

fn hook_values(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("helm.sh/hook:"))
        .map(|value| value.trim().to_owned())
        .collect()
}

#[test]
fn db_init_job_runs_only_on_pre_install() {
    let job = template("db-init-job.yaml");
    let hooks = hook_values(&job);
    assert!(!hooks.is_empty(), "db-init-job.yaml declares no hook");
    for hook in &hooks {
        assert_eq!(hook, "pre-install", "db-init runs on `{hook}`");
    }
    for forbidden in ["pre-upgrade", "post-upgrade", "post-install"] {
        assert!(
            !job.contains(forbidden),
            "db-init-job.yaml mentions {forbidden}"
        );
    }
    for arg in ["- db", "- init", "- --config"] {
        assert!(
            job.lines().any(|line| line.trim() == arg),
            "missing `{arg}`"
        );
    }
}

#[test]
fn no_liteadmin_or_migrations_job_templates_exist() {
    for name in super::file_names(&format!("{CHART}/templates")) {
        let lower = name.to_lowercase();
        assert!(
            !lower.starts_with("liteadmin") && !lower.starts_with("migrations"),
            "{name} is a removed legacy template"
        );
        assert!(
            !template(&name).to_lowercase().contains("migrations"),
            "{name} mentions migrations"
        );
    }
}

fn gated_metadata_block(policy: &str) -> (usize, usize) {
    let address = policy
        .find("169.254.169.254/32")
        .expect("the policy has a metadata rule");
    assert_eq!(
        policy.matches("169.254.").count(),
        1,
        "more than one link-local address appears in the policy"
    );
    let start = policy[..address]
        .rfind("{{- if")
        .expect("the metadata rule is inside an if");
    let condition = &policy[start..start + policy[start..].find("}}").unwrap()];
    assert!(
        condition.contains("networkPolicy.egress.cloudMetadata.enabled"),
        "the metadata rule is gated by `{condition}`"
    );
    assert!(
        !policy[start..address].contains("{{- end"),
        "the metadata rule is outside its gate"
    );
    let end = address + policy[address..].find("{{- end").unwrap();
    (start, end)
}

#[test]
fn network_policy_is_on_by_default_and_has_no_metadata_rule_until_enabled() {
    let values = values();
    assert!(is_true(&values, "networkPolicy.enabled"));
    assert_eq!(
        at(&values, "networkPolicy.egress.cloudMetadata.enabled").as_bool(),
        Some(false)
    );
    let policy = template("networkpolicy.yaml");
    assert!(
        policy
            .trim_start()
            .starts_with("{{- if .Values.networkPolicy.enabled }}")
    );
    gated_metadata_block(&policy);
}

#[test]
fn cloud_metadata_switch_adds_exactly_the_169_254_169_254_port_80_rule() {
    let policy = template("networkpolicy.yaml");
    let (start, end) = gated_metadata_block(&policy);
    let block = &policy[start..end];
    assert_eq!(block.matches("ipBlock:").count(), 1);
    assert_eq!(block.matches("port:").count(), 1);
    assert!(block.lines().any(|line| line.trim() == "port: 80"));
    assert!(block.lines().any(|line| line.trim() == "- protocol: TCP"));
    let rest = format!("{}{}", &policy[..start], &policy[end..]);
    assert!(
        rest.lines().all(|line| line.trim() != "port: 80"),
        "port 80 is open outside the metadata switch"
    );
    assert!(rest.lines().any(|line| line.trim() == "port: 443"));
}

#[test]
fn network_policy_egress_requires_postgres_and_redis_targets() {
    let schema = schema();
    let egress = &schema["properties"]["networkPolicy"]["properties"]["egress"];
    let required: Vec<&str> = egress["required"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|name| name.as_str())
        .collect();
    for target in ["postgres", "redis"] {
        assert!(
            required.contains(&target),
            "egress does not require {target}"
        );
        let min_items = &schema["properties"]["networkPolicy"]["then"]["properties"]["egress"]["properties"]
            [target]["properties"]["cidrs"]["minItems"];
        assert!(
            min_items.as_u64().is_some_and(|n| n >= 1),
            "an enabled policy accepts an empty {target} target list"
        );
    }
    let values = values();
    for target in ["postgres", "redis"] {
        let cidrs = at(&values, &format!("networkPolicy.egress.{target}.cidrs"));
        assert!(
            cidrs.as_sequence().is_some_and(Vec::is_empty),
            "{target} has a default destination"
        );
    }
}

#[test]
fn service_account_does_not_automount_token_and_has_no_rbac_templates() {
    for name in ["serviceaccount.yaml", "deployment.yaml", "db-init-job.yaml"] {
        assert!(
            template(name).contains("automountServiceAccountToken: false"),
            "{name} lets pods mount the service account token"
        );
    }
    for name in super::file_names(&format!("{CHART}/templates")) {
        let lower = name.to_lowercase();
        assert!(
            !lower.contains("role"),
            "{name} looks like an RBAC template"
        );
        let text = template(&name);
        for kind in ["Role", "ClusterRole", "RoleBinding", "ClusterRoleBinding"] {
            assert!(
                !text
                    .lines()
                    .any(|line| line.trim() == format!("kind: {kind}")),
                "{name} defines kind {kind}"
            );
        }
    }
}

#[test]
fn pdb_only_when_more_than_one_replica() {
    let pdb = template("pdb.yaml");
    assert!(
        pdb.trim_start()
            .starts_with("{{- if gt (int .Values.replicaCount) 1 }}")
    );
    assert!(pdb.contains("kind: PodDisruptionBudget"));
    let values = values();
    assert!(at(&values, "podDisruptionBudget.minAvailable").as_u64() >= Some(1));
}

#[test]
fn split_role_renders_two_deployments() {
    let enumeration = &schema()["properties"]["role"]["enum"];
    assert!(
        enumeration
            .as_array()
            .unwrap()
            .iter()
            .any(|role| role == "split")
    );
    let helpers = template("_helpers.tpl");
    let roles = helpers
        .split_once("define \"litellm.roles\"")
        .expect("roles helper")
        .1;
    let roles = roles.split_once("{{- end -}}\n{{- end -}}").unwrap().0;
    assert!(roles.contains("\"data-plane\"") && roles.contains("\"admin\""));
    let deployment = template("deployment.yaml");
    assert!(deployment.contains("range $role := (include \"litellm.roles\""));
    assert!(
        deployment
            .lines()
            .any(|line| line.trim() == "- {{ $role | quote }}")
    );
    assert!(template("service.yaml").contains("range $role := (include \"litellm.roles\""));
}

fn chart_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .flat_map(|entry| {
            let path = entry.unwrap().path();
            if std::fs::symlink_metadata(&path).unwrap().is_dir() {
                chart_files(&path)
            } else {
                vec![path]
            }
        })
        .collect()
}

#[test]
fn prometheus_rule_embeds_the_p8_slo_file_instead_of_copying_it() {
    const SLO: &str = "deploy/prometheus/rules/litellm-slo.yaml";
    let rule = template("prometheusrule.yaml");
    assert!(rule.contains(".Files.Get \"files/litellm-slo.yaml\""));
    assert!(
        rule.trim_start()
            .starts_with("{{- if .Values.prometheusRule.enabled }}")
    );
    assert_eq!(
        at(&values(), "prometheusRule.enabled").as_bool(),
        Some(false),
        "the CRD may not exist, so the rule is opt-in"
    );
    let embedded = super::repo_path(&format!("{CHART}/files/litellm-slo.yaml"));
    assert!(
        std::fs::symlink_metadata(&embedded).unwrap().is_symlink(),
        "the chart holds a second copy of the SLO rules"
    );
    assert_eq!(
        std::fs::canonicalize(&embedded).unwrap(),
        std::fs::canonicalize(super::repo_path(SLO)).unwrap()
    );
    let copies: Vec<_> = chart_files(&super::repo_path(CHART))
        .into_iter()
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name == "litellm-slo.yaml")
                && !std::fs::symlink_metadata(path).unwrap().is_symlink()
        })
        .collect();
    assert!(
        copies.is_empty(),
        "regular copies of the SLO rules: {copies:?}"
    );
}
