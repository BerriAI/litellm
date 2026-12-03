//! The sample requests of the P10 closure checks (plan Task 48) over a real gateway rig: every
//! write of `fixtures/admin/samples/*.toml` writes exactly the audit rows it states, a read
//! writes none, and a secret planted in a credential reaches no response, no audit row and no
//! request log row. `p10_closure::every_sample_route_exists_in_the_management_document` ties the
//! same fixture to the management document.

use std::collections::BTreeMap;

use http::Method;
use litellm_test_suite::workspace_root;
use serde_json::{Value, json};

use super::admin_identity::AdminRig;
use super::admin_models::ensure_kek;
use super::body_json_or_null;

const CANARY: &str = "sk-closure-canary-5d7c13a9e2";

struct Step {
    method: Method,
    path: String,
    body: Value,
    if_match: Option<String>,
    status: u16,
    audit_rows: i64,
    capture: BTreeMap<String, String>,
}

fn steps() -> Vec<Step> {
    let dir = workspace_root().join("tests/test_suite/fixtures/admin/samples");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    files.sort();
    files
        .iter()
        .flat_map(|file| steps_of(&std::fs::read_to_string(file).unwrap()))
        .collect()
}

fn steps_of(text: &str) -> Vec<Step> {
    let table: toml::Table = text.parse().unwrap();
    table["step"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| Step {
            method: Method::from_bytes(step["method"].as_str().unwrap().as_bytes()).unwrap(),
            path: step["path"].as_str().unwrap().to_owned(),
            body: step
                .get("body")
                .map_or_else(|| json!({}), |body| serde_json::to_value(body).unwrap()),
            if_match: step
                .get("if_match")
                .map(|value| value.as_str().unwrap().to_owned()),
            status: u16::try_from(step["status"].as_integer().unwrap()).unwrap(),
            audit_rows: step["audit_rows"].as_integer().unwrap(),
            capture: step
                .get("capture")
                .and_then(|capture| capture.as_table())
                .map(|capture| {
                    capture
                        .iter()
                        .map(|(name, member)| (name.clone(), member.as_str().unwrap().to_owned()))
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect()
}

/// `${name}` replaced everywhere it occurs; a name no step defined is a fixture error.
fn fill(text: &str, vars: &BTreeMap<String, String>) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after.find('}').expect("an unclosed `${`");
        let name = &after[..end];
        out.push_str(
            vars.get(name)
                .unwrap_or_else(|| panic!("the fixture uses `${{{name}}}` before it is captured")),
        );
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

fn fill_json(value: &Value, vars: &BTreeMap<String, String>) -> Value {
    match value {
        Value::String(text) => Value::String(fill(text, vars)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| fill_json(item, vars)).collect())
        }
        Value::Object(members) => Value::Object(
            members
                .iter()
                .map(|(name, member)| (name.clone(), fill_json(member, vars)))
                .collect(),
        ),
        other => other.clone(),
    }
}

async fn audit_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

/// Runs the scenario and returns every response body, in order.
async fn run(case: &str) -> (AdminRig, Vec<String>) {
    let rig = AdminRig::new(case).await;
    ensure_kek(&rig).await;
    let boss = rig
        .browser_with("closure-oa@example.test", None, true)
        .await;
    let mut vars = BTreeMap::from([
        ("org".to_owned(), rig.base.org.to_string()),
        ("canary".to_owned(), CANARY.to_owned()),
    ]);
    let mut responses = Vec::new();
    for step in steps() {
        let path = fill(&step.path, &vars);
        let before = audit_rows(&rig).await;
        let mut request = if step.method == Method::GET {
            boss.get(&path)
        } else {
            boss.write(step.method.clone(), &path)
        };
        if let Some(version) = &step.if_match {
            request = request.header("if-match", &fill(version, &vars));
        }
        if step.method != Method::GET {
            request = request.json(&fill_json(&step.body, &vars));
        }
        let response = request.send(&rig.app).await;
        let status = response.status().as_u16();
        let body = body_json_or_null(response).await;
        assert_eq!(
            status, step.status,
            "{} {path} answered {status}: {body}",
            step.method
        );
        let after = audit_rows(&rig).await;
        assert_eq!(
            after - before,
            step.audit_rows,
            "{} {path} wrote {} audit rows, the sample states {}",
            step.method,
            after - before,
            step.audit_rows
        );
        for (name, member) in &step.capture {
            let value = match &body[member.as_str()] {
                Value::String(text) => text.clone(),
                Value::Number(number) => number.to_string(),
                other => panic!("{} {path}: `{member}` is {other} in {body}", step.method),
            };
            vars.insert(name.clone(), value);
        }
        responses.push(body.to_string());
    }
    (rig, responses)
}

#[tokio::test]
async fn every_sample_write_writes_its_audit_rows_and_a_read_writes_none() {
    let (_rig, responses) = run("p10_samples_audit").await;
    assert_eq!(responses.len(), steps().len());
}

#[tokio::test]
async fn secret_canary_never_appears_in_any_response_audit_log_or_request_log() {
    let (rig, responses) = run("p10_samples_canary").await;
    let planted = responses
        .iter()
        .filter(|text| text.contains("closure-credential"))
        .count();
    assert!(planted >= 1, "the credential was created and listed");
    for (index, text) in responses.iter().enumerate() {
        assert!(
            !text.contains(CANARY),
            "response {index} shows the secret: {text}"
        );
    }
    let audit: Vec<String> =
        sqlx::query_scalar!(r#"SELECT to_jsonb(a)::text AS "row!" FROM audit_log a"#)
            .fetch_all(&rig.base.pool)
            .await
            .unwrap();
    assert!(audit.len() >= 8, "the audit rows are read: {}", audit.len());
    assert!(
        audit.iter().all(|row| !row.contains(CANARY)),
        "an audit row shows the secret"
    );
    let logs: Vec<String> =
        sqlx::query_scalar!(r#"SELECT to_jsonb(r)::text AS "row!" FROM request_logs r"#)
            .fetch_all(&rig.base.pool)
            .await
            .unwrap();
    assert!(
        logs.iter().all(|row| !row.contains(CANARY)),
        "a request log row shows the secret"
    );
}
