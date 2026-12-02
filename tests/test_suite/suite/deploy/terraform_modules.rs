use std::process::{Command, Stdio};

use super::{file_names, read_text, repo_path, require_live, worst_case_shutdown_seconds};

const AWS: &str = "deploy/terraform/aws";
const GCP: &str = "deploy/terraform/gcp";
const LITERAL_SECRET_KEYS: [&str; 9] = [
    "password",
    "master_password",
    "secret",
    "secret_string",
    "token",
    "api_key",
    "auth_token",
    "kek",
    "master_key",
];

fn tf_text(dir: &str) -> String {
    file_names(dir)
        .into_iter()
        .filter(|name| name.ends_with(".tf"))
        .map(|name| read_text(&format!("{dir}/{name}")))
        .collect::<Vec<_>>()
        .join("\n")
}

fn variable_block(text: &str, name: &str) -> String {
    let header = format!("variable \"{name}\" {{");
    let start = text
        .find(&header)
        .unwrap_or_else(|| panic!("no variable `{name}`"));
    let mut depth = 0usize;
    for (offset, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return text[start..start + offset + 1].to_owned();
                }
            }
            _ => {}
        }
    }
    panic!("variable `{name}` is not closed");
}

fn default_number(block: &str) -> u64 {
    block
        .lines()
        .map(str::trim)
        .find_map(|line| {
            let (key, value) = line.split_once('=')?;
            if key.trim() != "default" {
                return None;
            }
            value.trim().parse().ok()
        })
        .unwrap_or_else(|| panic!("no numeric default in\n{block}"))
}

fn assert_no_literal_secrets(dir: &str) {
    for name in file_names(dir).into_iter().filter(|n| n.ends_with(".tf")) {
        for line in read_text(&format!("{dir}/{name}")).lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let value = value.trim();
            let literal = value.starts_with('"') && !value.starts_with("\"${");
            assert!(
                !(LITERAL_SECRET_KEYS.contains(&key.trim()) && literal),
                "{dir}/{name} assigns a literal to `{}`: {line}",
                key.trim()
            );
        }
    }
}

fn assert_secret_variables_are_sensitive_or_references(text: &str) {
    let mut cursor = text;
    while let Some(at) = cursor.find("variable \"") {
        let rest = &cursor[at + "variable \"".len()..];
        let name = rest.split('"').next().unwrap();
        let sensitive_name = ["password", "token", "api_key", "secret_value"]
            .iter()
            .any(|word| name.contains(word));
        let is_reference =
            name.ends_with("_arn") || name.ends_with("_id") || name.ends_with("_name");
        if sensitive_name && !is_reference {
            let block = variable_block(text, name);
            assert!(
                block.contains("sensitive   = true") || block.contains("sensitive = true"),
                "variable `{name}` carries a secret value and is not sensitive"
            );
        }
        cursor = rest;
    }
}

fn has_checked_date(text: &str) -> bool {
    text.match_indices("checked ").any(|(at, marker)| {
        text.get(at + marker.len()..at + marker.len() + 10)
            .is_some_and(|date| {
                date.char_indices().all(|(i, c)| match i {
                    4 | 7 => c == '-',
                    _ => c.is_ascii_digit(),
                })
            })
    })
}

fn upper_bound(block: &str, variable: &str) -> u64 {
    let marker = format!("var.{variable} <= ");
    let rest = block
        .split_once(&marker)
        .unwrap_or_else(|| panic!("`{variable}` has no upper bound validation"))
        .1;
    rest.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}

#[test]
fn aws_has_no_migration_task_and_has_db_init_task() {
    let text = tf_text(AWS).to_lowercase();
    assert!(
        !text.contains("migrat"),
        "the aws module mentions a migration"
    );
    assert!(text.contains("aws_ecs_task_definition\" \"db_init\""));
    assert!(text.contains("command = [\"db\", \"init\""));
}

#[test]
fn aws_deploys_a_single_server_image_variable() {
    let text = tf_text(AWS);
    let image_values: Vec<&str> = text
        .lines()
        .filter_map(|line| line.split_once('='))
        .filter(|(key, _)| key.trim() == "image")
        .map(|(_, value)| value.trim())
        .collect();
    assert!(image_values.contains(&"var.image"));
    for value in &image_values {
        assert!(
            ["var.image", "var.config_writer_image"].contains(value),
            "unexpected container image source `{value}`"
        );
    }
    let block = variable_block(&text, "image");
    assert!(
        block.contains("@sha256:"),
        "image is not required to be a digest"
    );
    assert!(block.contains("validation"));
}

#[test]
fn aws_secrets_are_references_not_literals() {
    assert_no_literal_secrets(AWS);
    assert_secret_variables_are_sensitive_or_references(&tf_text(AWS));
    let variables = tf_text(AWS);
    for name in [
        "pg_url_secret_arn",
        "pg_listen_url_secret_arn",
        "redis_url_secret_arn",
        "kek_k1_secret_arn",
    ] {
        variable_block(&variables, name);
    }
}

#[test]
fn aws_rejects_stop_timeout_above_ecs_limit() {
    let text = tf_text(AWS);
    let block = variable_block(&text, "stop_timeout_seconds");
    assert!(block.matches("validation {").count() >= 2);
    for name in [
        "shutdown_grace_seconds",
        "postgres_close_timeout_seconds",
        "drain_timeout_seconds",
    ] {
        assert!(
            block.contains(name),
            "the stop timeout check ignores {name}"
        );
    }
    let limit = upper_bound(&block, "stop_timeout_seconds");
    let readme = read_text(&format!("{AWS}/README.md"));
    assert!(
        readme.contains(&format!("{limit} seconds")),
        "README does not state the {limit} second limit the validation enforces"
    );
    assert!(readme.contains("https://docs.aws.amazon.com/"));
    assert!(has_checked_date(&readme), "README has no check date");
    let default = default_number(&block);
    let grace = default_number(&variable_block(&text, "shutdown_grace_seconds"));
    let close = default_number(&variable_block(&text, "postgres_close_timeout_seconds"));
    assert!(default <= limit);
    assert!(default >= worst_case_shutdown_seconds(grace, close, None));
}

#[test]
fn aws_grants_pg_monitor_documentation_exists() {
    assert!(read_text(&format!("{AWS}/README.md")).contains("pg_monitor"));
}

#[test]
fn gcp_has_no_migration_task() {
    let text = tf_text(GCP).to_lowercase();
    assert!(
        !text.contains("migrat"),
        "the gcp module mentions a migration"
    );
}

#[test]
fn gcp_deploys_a_single_server_image_variable() {
    let text = tf_text(GCP);
    assert_eq!(text.matches("resource \"helm_release\"").count(), 1);
    assert!(text.contains("../../helm/litellm"));
    let digest = variable_block(&text, "image_digest");
    assert!(digest.contains("sha256:") && digest.contains("validation"));
    variable_block(&text, "image_repository");
    let image_variables = text
        .match_indices("variable \"")
        .filter(|(at, _)| {
            text[at + "variable \"".len()..]
                .split('"')
                .next()
                .is_some_and(|name| name.starts_with("image"))
        })
        .count();
    assert_eq!(
        image_variables, 2,
        "more than one server image is configurable"
    );
}

#[test]
fn gcp_secrets_are_references_not_literals() {
    assert_no_literal_secrets(GCP);
    let text = tf_text(GCP);
    assert_secret_variables_are_sensitive_or_references(&text);
    variable_block(&text, "k8s_secret_name");
}

#[test]
fn gcp_grants_pg_monitor_documentation_exists() {
    assert!(read_text(&format!("{GCP}/README.md")).contains("pg_monitor"));
}

#[test]
fn gcp_termination_limit_is_cited_and_variable_validation_rejects_uncoverable_combinations() {
    let text = tf_text(GCP);
    let block = variable_block(&text, "termination_grace_period_seconds");
    assert!(block.contains("validation"));
    for name in [
        "shutdown_grace_seconds",
        "postgres_close_timeout_seconds",
        "drain_timeout_seconds",
    ] {
        assert!(block.contains(name), "the termination check ignores {name}");
    }
    let readme = read_text(&format!("{GCP}/README.md"));
    assert!(readme.contains("https://docs.cloud.google.com/run/docs/"));
    assert!(has_checked_date(&readme), "README has no check date");
    let default = default_number(&block);
    let grace = default_number(&variable_block(&text, "shutdown_grace_seconds"));
    let close = default_number(&variable_block(&text, "postgres_close_timeout_seconds"));
    assert!(default >= worst_case_shutdown_seconds(grace, close, None));
}

#[test]
fn terraform_validate_passes() {
    if !require_live(
        "deploy::terraform_modules::terraform_validate_passes",
        &["terraform"],
        true,
    ) {
        return;
    }
    for (case, dir) in [("deploy_tf_aws", AWS), ("deploy_tf_gcp", GCP)] {
        let work = litellm_test_suite::dist_dir(case).unwrap();
        for name in file_names(dir).into_iter().filter(|n| n.ends_with(".tf")) {
            std::fs::copy(repo_path(&format!("{dir}/{name}")), work.join(&name)).unwrap();
        }
        for args in [
            ["init", "-backend=false", "-input=false", "-no-color"].as_slice(),
            ["validate", "-no-color"].as_slice(),
        ] {
            let out = Command::new("terraform")
                .args(args)
                .current_dir(&work)
                .stdin(Stdio::null())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{dir}: terraform {args:?}\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
