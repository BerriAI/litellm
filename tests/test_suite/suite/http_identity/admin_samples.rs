//! The sample requests of the P10 closure checks (plan Task 48) over a real gateway rig: every
//! write of `fixtures/admin/samples/*.toml` writes exactly the audit rows it states, a read
//! writes none, and a secret planted in a credential reaches no response, no audit row and no
//! request log row. `p10_closure::every_sample_route_exists_in_the_management_document` ties the
//! same fixture to the management document.

use std::collections::BTreeMap;

use http::Method;
use jiff::SignedDuration;
use litellm_domain::ids::LicenseId;
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::workspace_root;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, MASTER};
use super::admin_models::ensure_kek;
use super::{Req, body_bytes, body_json_or_null};

const CANARY: &str = "sk-closure-canary-5d7c13a9e2";

/// Who sends a step: the administrator of the fixture organization (the default), the master key
/// (the bootstrap), or the first administrator the bootstrap step created (the platform scope).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Caller {
    OrgAdmin,
    Master,
    Platform,
}

struct Step {
    method: Method,
    path: String,
    caller: Caller,
    body: Value,
    headers: BTreeMap<String, String>,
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

fn string_table(step: &toml::Value, key: &str) -> BTreeMap<String, String> {
    step.get(key)
        .and_then(|table| table.as_table())
        .map(|table| {
            table
                .iter()
                .map(|(name, value)| (name.clone(), value.as_str().unwrap().to_owned()))
                .collect()
        })
        .unwrap_or_default()
}

fn steps_of(text: &str) -> Vec<Step> {
    let table: toml::Table = text.parse().unwrap();
    table["step"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| {
            let mut headers = string_table(step, "headers");
            if let Some(version) = step.get("if_match") {
                headers.insert("if-match".to_owned(), version.as_str().unwrap().to_owned());
            }
            Step {
                method: Method::from_bytes(step["method"].as_str().unwrap().as_bytes()).unwrap(),
                path: step["path"].as_str().unwrap().to_owned(),
                caller: match step.get("caller").map(|caller| caller.as_str().unwrap()) {
                    None | Some("org_admin") => Caller::OrgAdmin,
                    Some("master") => Caller::Master,
                    Some("platform") => Caller::Platform,
                    Some(other) => panic!("a step names the unknown caller `{other}`"),
                },
                body: step
                    .get("body")
                    .map_or_else(|| json!({}), |body| serde_json::to_value(body).unwrap()),
                headers,
                status: u16::try_from(step["status"].as_integer().unwrap()).unwrap(),
                audit_rows: step["audit_rows"].as_integer().unwrap(),
                capture: string_table(step, "capture"),
            }
        })
        .collect()
}

/// `${name}` replaced everywhere it occurs; the name of a variable no step captured is the error.
fn fill(text: &str, vars: &BTreeMap<String, String>) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after.find('}').expect("an unclosed `${`");
        let name = &after[..end];
        out.push_str(vars.get(name).ok_or_else(|| name.to_owned())?);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn fill_json(value: &Value, vars: &BTreeMap<String, String>) -> Result<Value, String> {
    Ok(match value {
        Value::String(text) => Value::String(fill(text, vars)?),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| fill_json(item, vars))
                .collect::<Result<_, _>>()?,
        ),
        Value::Object(members) => Value::Object(
            members
                .iter()
                .map(|(name, member)| Ok((name.clone(), fill_json(member, vars)?)))
                .collect::<Result<_, String>>()?,
        ),
        other => other.clone(),
    })
}

/// The member a capture names: a dotted path through objects and array indexes of the body,
/// `@name` for a response header, or `=text` for the text itself (a path segment the management
/// document spells as a template, named by a variable of its own).
fn captured(body: &Value, headers: &http::HeaderMap, member: &str) -> Option<String> {
    if let Some(literal) = member.strip_prefix('=') {
        return Some(literal.to_owned());
    }
    if let Some(name) = member.strip_prefix('@') {
        return headers.get(name)?.to_str().ok().map(str::to_owned);
    }
    let found = member
        .split('.')
        .try_fold(body, |value, segment| match value {
            Value::Array(items) => items.get(segment.parse::<usize>().ok()?),
            other => other.get(segment),
        })?;
    match found {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

async fn audit_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

/// Runs the scenario and returns every response body, in order. A step that fails (a status or an
/// audit count other than the stated one, a capture that is missing, a variable no earlier step
/// captured) is recorded and the run goes on, so that one run lists every broken sample; the run
/// fails at the end when any step did.
async fn run(case: &str) -> (AdminRig, Vec<String>) {
    let rig = AdminRig::new(case).await;
    ensure_kek(&rig).await;
    let boss = rig
        .browser_with("closure-oa@example.test", None, true)
        .await;
    let mut platform: Option<Browser> = None;
    let mut vars = BTreeMap::from([
        ("org".to_owned(), rig.base.org.to_string()),
        ("team".to_owned(), rig.base.team.to_string()),
        ("canary".to_owned(), CANARY.to_owned()),
    ]);
    vars.insert(
        "srl_envelope".to_owned(),
        String::from_utf8(rig.base.srl_envelope(3, LicenseId::new(Ulid::new()))).unwrap(),
    );
    vars.insert(
        "in_one_hour".to_owned(),
        (rig.base.pg_now().await + SignedDuration::from_hours(1)).to_string(),
    );
    vars.insert(
        "in_one_day".to_owned(),
        (rig.base.pg_now().await + SignedDuration::from_hours(24)).to_string(),
    );
    vars.insert("kind_team".to_owned(), "team".to_owned());
    // Path segments the management document spells as a template: a sample names them by variable.
    vars.insert("kind_integration".to_owned(), "integration".to_owned());
    vars.insert("detector_budget".to_owned(), "budget_alerts".to_owned());
    vars.insert("detector_outage".to_owned(), "outage".to_owned());
    vars.insert(
        "catalog_first".to_owned(),
        super::admin_pricing::seed_catalog(&rig).await,
    );
    vars.insert(
        "catalog_second".to_owned(),
        super::admin_pricing::seed_changed_catalog(&rig).await,
    );
    super::admin_budgets::account(&rig).await;
    super::admin_routing_subscriptions::smart_router(&rig, None, "closure-shadow-auto").await;
    vars.insert("webhook".to_owned(), rig.webhook.endpoint());
    rig.base.grant(&["scoped_policies"]).await;
    // One license is effective at a time and features are never merged (design §8.17.6), the
    // newest `issued_at` winning: the license of the identity samples is made after the one
    // above and holds its feature too, so the policy samples that follow it still run licensed
    // once it is deleted and the first one is effective again.
    vars.insert(
        "license_envelope".to_owned(),
        String::from_utf8(
            rig.base
                .license_envelope(&["scim", "jwt_auth", "jwt_key_mapping", "scoped_policies"])
                .await,
        )
        .unwrap(),
    );
    // A listener that answers a connection check; it lives as long as the run.
    let upstream = HttpFixture::start(None).await.unwrap();
    vars.insert(
        "upstream".to_owned(),
        format!("http://127.0.0.1:{}/", upstream.port()),
    );
    let mut responses = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for (index, step) in steps().into_iter().enumerate() {
        let label = format!("#{index} {} {}", step.method, step.path);
        let filled = fill(&step.path, &vars).and_then(|path| {
            let body = fill_json(&step.body, &vars)?;
            let headers = step
                .headers
                .iter()
                .map(|(name, value)| Ok((name.clone(), fill(value, &vars)?)))
                .collect::<Result<Vec<_>, String>>()?;
            Ok((path, body, headers))
        });
        let (path, body, headers) = match filled {
            Ok(filled) => filled,
            Err(name) => {
                failures.push(format!(
                    "{label}: skipped, `${{{name}}}` was never captured"
                ));
                responses.push(String::new());
                continue;
            }
        };
        if step.caller == Caller::Platform && platform.is_none() {
            platform = Some(rig.admin_browser().await);
        }
        let mut request = match (step.caller, &platform) {
            (Caller::Master, _) => Req::new(step.method.clone(), &path)
                .header("authorization", &format!("Bearer {MASTER}")),
            (Caller::Platform, Some(browser)) if step.method == Method::GET => browser.get(&path),
            (Caller::Platform, Some(browser)) => browser.write(step.method.clone(), &path),
            _ if step.method == Method::GET => boss.get(&path),
            _ => boss.write(step.method.clone(), &path),
        };
        for (name, value) in &headers {
            request = request.header(name, value);
        }
        if step.method != Method::GET {
            request = request.json(&body);
        }
        let before = audit_rows(&rig).await;
        let response = request.send(&rig.app).await;
        let status = response.status().as_u16();
        let response_headers = response.headers().clone();
        let bytes = body_bytes(response).await;
        let reply = if bytes.is_empty() {
            Value::Null
        } else {
            let streamed = response_headers
                .get(http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("text/event-stream"));
            serde_json::from_slice(&bytes).unwrap_or_else(|_| {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                if !streamed {
                    failures.push(format!(
                        "{label}: answered {status} with a body that is not JSON: {text}"
                    ));
                }
                Value::String(text)
            })
        };
        let after = audit_rows(&rig).await;
        if path.starts_with("/admin/v1/licenses")
            || path.starts_with("/admin/v1/license-revocations")
        {
            // An import does not publish the evaluation: the entitlements apply from here on.
            rig.base.evaluate().await;
        }
        responses.push(reply.to_string());
        if status != step.status {
            failures.push(format!(
                "{label}: answered {status}, the sample states {}: {reply}",
                step.status
            ));
        }
        if after - before != step.audit_rows {
            failures.push(format!(
                "{label}: wrote {} audit rows, the sample states {}",
                after - before,
                step.audit_rows
            ));
        }
        for (name, member) in &step.capture {
            match captured(&reply, &response_headers, member) {
                Some(value) => {
                    vars.insert(name.clone(), value);
                }
                None => failures.push(format!("{label}: `{member}` is not a scalar of {reply}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of the sample steps failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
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

#[tokio::test]
async fn revoking_a_session_writes_one_audit_row_naming_the_actor_the_action_and_the_session() {
    let rig = AdminRig::new("p10_session_revoke_audit").await;
    let admin = rig.bootstrap().await;
    let browser = rig.admin_browser().await;
    let listed = body_json_or_null(browser.get("/admin/v1/sessions").send(&rig.app).await).await;
    let session = listed["items"][0]["id"].as_str().unwrap().to_owned();
    let revoked = browser
        .write(Method::DELETE, &format!("/admin/v1/sessions/{session}"))
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(revoked.status().as_u16(), 204);
    let rows = sqlx::query!(
        r#"SELECT actor_kind AS "actor_kind!", actor_id AS "actor_id!", target_kind AS "target_kind!",
                  target_id AS "target_id!", details AS "details!"
             FROM audit_log WHERE action = 'session.revoke'"#
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].actor_kind, "user");
    assert_eq!(rows[0].actor_id, admin.to_string());
    assert_eq!(rows[0].target_kind, "session");
    assert_eq!(rows[0].target_id, session);
    assert_eq!(rows[0].details["user"], admin.to_string());
}
