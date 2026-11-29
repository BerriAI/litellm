use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde::Deserialize;
use serde_yaml::Value;

use super::{at, read_yaml, repo_path, require_live, worst_case_shutdown_seconds};

const CHART: &str = "deploy/helm/litellm";
const TEST_VALUES: &str = "deploy/helm/litellm/ci/test-values.yaml";
const CRD_KINDS: [&str; 4] = [
    "ServiceMonitor",
    "PrometheusRule",
    "ScaledObject",
    "HTTPRoute",
];
const SLO_RULES: &str = "deploy/prometheus/rules/litellm-slo.yaml";
const KEDA_TRIGGERS: &str =
    r#"keda.triggers=[{"type":"cpu","metricType":"Utilization","metadata":{"value":"70"}}]"#;

fn helm_template(extra: &[&str], extra_values: Option<&std::path::Path>) -> Output {
    let mut command = Command::new("helm");
    command
        .args(["template", "litellm", CHART, "--values", TEST_VALUES])
        .current_dir(repo_path("."))
        .stdin(Stdio::null());
    if let Some(path) = extra_values {
        command.arg("--values").arg(path);
    }
    command.args(extra).output().unwrap()
}

fn rendered(out: &Output) -> String {
    assert!(
        out.status.success(),
        "helm template failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn documents(manifest: &str) -> Vec<Value> {
    serde_yaml::Deserializer::from_str(manifest)
        .map(|doc| Value::deserialize(doc).unwrap())
        .filter(|doc| !doc.is_null())
        .collect()
}

fn drain_values_file() -> std::path::PathBuf {
    let chart = read_yaml(&format!("{CHART}/values.yaml"));
    let bootstrap = at(&chart, "config.bootstrap").as_str().unwrap();
    let with_token = bootstrap.replace(
        "drain_timeout = \"30s\"\n",
        "drain_timeout = \"30s\"\ndrain_token = \"secret://env/LITELLM_DRAIN_TOKEN\"\n",
    );
    assert_ne!(
        with_token, bootstrap,
        "the bootstrap has no drain_timeout line to extend"
    );
    let overlay = format!(
        "config:\n  bootstrap: |\n{}\nsecrets:\n  drainToken:\n    existingSecret: litellm-test\n",
        with_token
            .lines()
            .map(|line| format!("    {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let path = litellm_test_suite::dist_dir("deploy_helm_drain_values")
        .unwrap()
        .join("drain.yaml");
    std::fs::write(&path, overlay).unwrap();
    path
}

fn kubeconform(manifest: &str) -> Output {
    let mut child = Command::new("kubeconform")
        .args(["-strict", "-summary", "-skip", &CRD_KINDS.join(",")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(manifest.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn render_default_and_every_mode_validates_with_kubeconform() {
    if !require_live(
        "deploy::helm::render_default_and_every_mode_validates_with_kubeconform",
        &["helm", "kubeconform"],
        false,
    ) {
        return;
    }
    let drain = drain_values_file();
    let modes: Vec<(&str, Vec<&str>, Option<&std::path::Path>)> = vec![
        ("default", vec![], None),
        ("split", vec!["--set", "role=split"], None),
        (
            "serviceMonitor",
            vec!["--set", "serviceMonitor.enabled=true"],
            None,
        ),
        (
            "prometheusRule",
            vec!["--set", "prometheusRule.enabled=true"],
            None,
        ),
        (
            "keda",
            vec!["--set", "keda.enabled=true", "--set-json", KEDA_TRIGGERS],
            None,
        ),
        ("hpa", vec!["--set", "autoscaling.enabled=true"], None),
        (
            "ingress",
            vec![
                "--set",
                "ingress.enabled=true",
                "--set",
                "ingress.host=gateway.example.test",
            ],
            None,
        ),
        ("httproute", vec!["--set", "httpRoute.enabled=true"], None),
        (
            "drain",
            vec!["--set", "drain.enabled=true"],
            Some(drain.as_path()),
        ),
    ];
    for (name, args, values) in modes {
        let manifest = rendered(&helm_template(&args, values));
        let out = kubeconform(&manifest);
        assert!(
            out.status.success(),
            "mode `{name}` does not validate\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn assert_pod_spec_meets_baseline(owner: &str, pod: &Value) {
    assert_eq!(
        at(pod, "securityContext.runAsNonRoot").as_bool(),
        Some(true),
        "{owner}"
    );
    assert_eq!(
        at(pod, "securityContext.seccompProfile.type").as_str(),
        Some("RuntimeDefault"),
        "{owner}"
    );
    assert_eq!(
        at(pod, "automountServiceAccountToken").as_bool(),
        Some(false),
        "{owner}"
    );
    for container in at(pod, "containers").as_sequence().unwrap() {
        let name = at(container, "name").as_str().unwrap();
        let context = at(container, "securityContext");
        assert_eq!(
            at(context, "runAsNonRoot").as_bool(),
            Some(true),
            "{owner}/{name}"
        );
        assert_eq!(
            at(context, "readOnlyRootFilesystem").as_bool(),
            Some(true),
            "{owner}/{name}"
        );
        assert_eq!(
            at(context, "allowPrivilegeEscalation").as_bool(),
            Some(false),
            "{owner}/{name}"
        );
        assert!(
            at(context, "capabilities.drop")
                .as_sequence()
                .unwrap()
                .iter()
                .any(|cap| cap.as_str() == Some("ALL")),
            "{owner}/{name}"
        );
        for kind in ["requests", "limits"] {
            for resource in ["cpu", "memory"] {
                assert!(
                    !at(container, &format!("resources.{kind}.{resource}")).is_null(),
                    "{owner}/{name} has no {kind} {resource}"
                );
            }
        }
    }
    assert!(
        at(pod, "volumes")
            .as_sequence()
            .unwrap()
            .iter()
            .any(|volume| at(volume, "name").as_str() == Some("tmp")
                && !at(volume, "emptyDir").is_null()),
        "{owner} has no emptyDir for /tmp"
    );
}

#[test]
fn rendered_pod_spec_meets_the_baseline() {
    if !require_live(
        "deploy::helm::rendered_pod_spec_meets_the_baseline",
        &["helm"],
        false,
    ) {
        return;
    }
    let docs = documents(&rendered(&helm_template(&["--set", "role=split"], None)));
    let mut deployments = 0;
    let mut jobs = 0;
    for doc in &docs {
        match at(doc, "kind").as_str() {
            Some("Deployment") => {
                deployments += 1;
                assert_pod_spec_meets_baseline("Deployment", at(doc, "spec.template.spec"));
            }
            Some("Job") => {
                jobs += 1;
                assert_pod_spec_meets_baseline("Job", at(doc, "spec.template.spec"));
            }
            _ => {}
        }
    }
    assert_eq!(
        deployments, 2,
        "role=split renders {deployments} Deployments"
    );
    assert_eq!(jobs, 1);
}

#[test]
fn template_fails_when_termination_grace_is_below_worst_case() {
    if !require_live(
        "deploy::helm::template_fails_when_termination_grace_is_below_worst_case",
        &["helm"],
        false,
    ) {
        return;
    }
    let out = helm_template(&["--set", "terminationGracePeriodSeconds=90"], None);
    assert!(
        !out.status.success(),
        "helm accepted a 90 second grace period"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let worst = worst_case_shutdown_seconds(30, 30, None);
    assert!(
        stderr.contains("terminationGracePeriodSeconds 90"),
        "{stderr}"
    );
    assert!(stderr.contains(&worst.to_string()), "{stderr}");
}

#[test]
fn template_fails_without_image_digest() {
    if !require_live(
        "deploy::helm::template_fails_without_image_digest",
        &["helm"],
        false,
    ) {
        return;
    }
    let out = helm_template(&["--set", "image.digest="], None);
    assert!(
        !out.status.success(),
        "helm rendered without an image digest"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("digest"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn rendered_prometheus_rule_carries_the_slo_groups_and_is_off_by_default() {
    if !require_live(
        "deploy::helm::rendered_prometheus_rule_carries_the_slo_groups_and_is_off_by_default",
        &["helm"],
        false,
    ) {
        return;
    }
    let kinds = |args: &[&str]| -> Vec<Value> {
        documents(&rendered(&helm_template(args, None)))
            .into_iter()
            .filter(|doc| at(doc, "kind").as_str() == Some("PrometheusRule"))
            .collect()
    };
    assert!(
        kinds(&[]).is_empty(),
        "the default render creates a PrometheusRule"
    );
    let rules = kinds(&["--set", "prometheusRule.enabled=true"]);
    assert_eq!(rules.len(), 1);
    let expected = at(&read_yaml(SLO_RULES), "groups").clone();
    assert_eq!(at(&rules[0], "spec.groups"), &expected);
}
