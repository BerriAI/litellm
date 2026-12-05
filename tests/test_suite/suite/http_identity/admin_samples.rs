//! The sample requests of the P10 closure checks (plan Task 48) over a real gateway rig: every
//! write of `fixtures/admin/samples/*.toml` writes exactly the audit rows it states, a read
//! writes none, and a secret planted in a credential reaches no response, no audit row and no
//! request log row. `p10_closure::every_sample_route_exists_in_the_management_document` ties the
//! same fixture to the management document.

use std::collections::BTreeMap;

use http::Method;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, EventId, IdentityProviderId, IntegrationId, LicenseId, UserId, UserIdentityId,
};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgIntegrations;
use litellm_ports::integration::{DlqEntry, DlqRepo};
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::workspace_root;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, MASTER};
use super::admin_models::ensure_kek;
use super::admin_passthrough::{pin_specs, stored_spec};
use super::admin_settings::PNG;
use super::{PASSWORD, Req, body_bytes, body_json_or_null};
use crate::app::admin::billing_import::{contract_record, ensure_current_partition};

const CANARY: &str = "sk-closure-canary-5d7c13a9e2";
/// The account of the `spare` caller.
const SPARE_EMAIL: &str = "closure-spare@example.test";

/// Who sends a step: the administrator of the fixture organization (the default), the master key
/// (the bootstrap), the first administrator the bootstrap step created (the platform scope), or a
/// user without a membership that the runner makes on first use (`spare`: the caller of a route
/// that changes what the browser holds, such as the password of the account).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Caller {
    OrgAdmin,
    Master,
    Platform,
    Spare,
}

struct Step {
    method: Method,
    path: String,
    caller: Caller,
    body: Value,
    /// A variable that holds the JSON body a seed made (a body a TOML table cannot spell).
    body_from: Option<String>,
    /// A named payload that is sent as the raw body instead of JSON (`png`).
    raw: Option<String>,
    headers: BTreeMap<String, String>,
    /// The state the runner puts in place before the step, by name (`seed`), if any.
    seed: Option<String>,
    status: u16,
    audit_rows: i64,
    /// What a row the step wrote must show: any of `action`, `target_kind`, `target_id`,
    /// `actor_kind` and `actor_id` (values may name variables). Empty states the count only.
    audit: BTreeMap<String, String>,
    capture: BTreeMap<String, String>,
}

/// The members of `audit` a step may state, one per column of `audit_log` that identifies the
/// actor, the action and the target.
const AUDIT_COLUMNS: [&str; 5] = [
    "action",
    "target_kind",
    "target_id",
    "actor_kind",
    "actor_id",
];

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
                    Some("spare") => Caller::Spare,
                    Some(other) => panic!("a step names the unknown caller `{other}`"),
                },
                body: step
                    .get("body")
                    .map_or_else(|| json!({}), |body| serde_json::to_value(body).unwrap()),
                body_from: step
                    .get("body_from")
                    .map(|name| name.as_str().unwrap().to_owned()),
                raw: step.get("raw").map(|raw| raw.as_str().unwrap().to_owned()),
                headers,
                seed: step
                    .get("seed")
                    .map(|seed| seed.as_str().unwrap().to_owned()),
                status: u16::try_from(step["status"].as_integer().unwrap()).unwrap(),
                audit_rows: step["audit_rows"].as_integer().unwrap(),
                audit: {
                    let audit = string_table(step, "audit");
                    if let Some(unknown) = audit
                        .keys()
                        .find(|name| !AUDIT_COLUMNS.contains(&name.as_str()))
                    {
                        panic!("a step states the unknown audit column `{unknown}`");
                    }
                    audit
                },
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

/// The id a step captured, as the type the seed needs it as.
fn captured_id<T: std::str::FromStr>(
    vars: &BTreeMap<String, String>,
    name: &str,
) -> Result<T, String> {
    vars.get(name)
        .ok_or_else(|| format!("`${{{name}}}` was never captured"))?
        .parse()
        .map_err(|_| format!("`${{{name}}}` is not an id of the kind the seed needs"))
}

/// The state a step names with `seed`, put in place before it runs: rows that no management route
/// creates (a link of a completed login, a pending claim, a parked event, a tool a server
/// listed, a spec pinned by a catalog, a ledger record of a restore). A seed reads the variables
/// earlier steps captured and defines the ones its step names.
async fn seed(
    rig: &AdminRig,
    name: &str,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let pool = &rig.base.pool;
    let failed = |error: sqlx::Error| error.to_string();
    match name {
        "user_identity" => {
            let user: UserId = captured_id(vars, "idn_link_user")?;
            let provider: IdentityProviderId = captured_id(vars, "idn_oidc")?;
            let link = UserIdentityId::new(Ulid::new());
            sqlx::query!(
                "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
                 VALUES ($1, $2, $3, 'closure-subject', 'platform_oidc', 'closure-samples')",
                to_uuid(link.ulid()),
                to_uuid(user.ulid()),
                to_uuid(provider.ulid())
            )
            .execute(pool)
            .await
            .map_err(failed)?;
            vars.insert("idn_link".to_owned(), link.to_string());
        }
        "pending_claim" => {
            let predecessor: ApiKeyId = captured_id(vars, "keys_claim_pred")?;
            let pending = ApiKeyId::new(Ulid::new());
            let inserted = sqlx::query!(
                "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id,
                                       owner_service_account_id, bound_role, name, lineage_root_id,
                                       predecessor_key_id, claim_expires_at)
                 SELECT $1, org_id, team_id, 'pending_claim', owner_user_id,
                        owner_service_account_id, bound_role, name, lineage_root_id, id,
                        now() + interval '1 hour'
                   FROM api_keys WHERE id = $2",
                to_uuid(pending.ulid()),
                to_uuid(predecessor.ulid())
            )
            .execute(pool)
            .await
            .map_err(failed)?;
            if inserted.rows_affected() != 1 {
                return Err(format!("the key {predecessor} does not exist"));
            }
            vars.insert("keys_pending".to_owned(), pending.to_string());
        }
        "dead_letter" => {
            let integration: IntegrationId = captured_id(vars, "integrations_hook")?;
            let entry = DlqEntry {
                event: IntegrationEvent {
                    schema_version: 1,
                    seq: 7,
                    event_id: EventId::new(Ulid::new()),
                    kind: EventKind::Ops,
                    org: Some(rig.base.org),
                    team: None,
                    key: None,
                    body: EventBody::Other(json!({})),
                    content: None,
                },
                reason: "destination_rejected".to_owned(),
                attempts: 3,
                parked_at: Timestamp::now(),
                had_content: false,
            };
            DlqRepo::push(&PgIntegrations::new(&rig.base.pools), integration, &entry)
                .await
                .map_err(|error| format!("{error:?}"))?;
        }
        "provider_spec" => {
            let spec = stored_spec("acme_ai", "attested");
            pin_specs(rig, std::slice::from_ref(&spec)).await;
            vars.insert("spec_hash".to_owned(), hex::encode(spec.spec_hash));
        }
        "mcp_tool" => {
            let server: Ulid = captured_id(vars, "mcpcat_server")?;
            sqlx::query!(
                "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, $3)",
                to_uuid(Ulid::new()),
                to_uuid(server),
                "echo"
            )
            .execute(pool)
            .await
            .map_err(failed)?;
        }
        "billing_import" => {
            let price = PriceVersion {
                catalog: captured_id(vars, "catalog_first")?,
                overrides: OverridesRevision(0),
            };
            ensure_current_partition(pool).await;
            let record = serde_json::to_value(contract_record(rig.base.org, rig.base.team, price))
                .map_err(|error| error.to_string())?;
            vars.insert(
                "billing_import_body".to_owned(),
                json!({ "items": [record] }).to_string(),
            );
        }
        other => {
            if let Some(done) = super::admin_collab_mcp::seed(rig, other, vars).await {
                return done;
            }
            if let Some(done) = super::admin_collab_resources::seed(rig, other, vars).await {
                return done;
            }
            if let Some(done) = super::admin_collab_accounts::seed(rig, other, vars).await {
                return done;
            }
            return Err(format!("no seed is named `{other}`"));
        }
    }
    Ok(())
}

async fn audit_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

/// Every audit row by id, as the JSON of the row.
async fn audit_snapshot(rig: &AdminRig) -> BTreeMap<String, Value> {
    sqlx::query_scalar!(r#"SELECT to_jsonb(a)::text AS "row!" FROM audit_log a"#)
        .fetch_all(&rig.base.pool)
        .await
        .unwrap()
        .iter()
        .map(|row| {
            let row: Value = serde_json::from_str(row).unwrap();
            (row["id"].as_str().unwrap().to_owned(), row)
        })
        .collect()
}

/// The failure of a step whose new audit rows (those of `after` that `before` lacks) include no
/// row that shows every member of `wanted`.
fn audit_mismatch(
    before: &BTreeMap<String, Value>,
    after: &BTreeMap<String, Value>,
    wanted: &BTreeMap<String, String>,
) -> Option<String> {
    let written: Vec<&Value> = after
        .iter()
        .filter(|(id, _)| !before.contains_key(*id))
        .map(|(_, row)| row)
        .collect();
    let shown = written.iter().any(|row| {
        wanted
            .iter()
            .all(|(column, value)| row[column.as_str()].as_str() == Some(value.as_str()))
    });
    (!shown).then(|| format!("no new audit row shows {wanted:?}, the new rows are {written:?}"))
}

/// Runs the scenario and returns every response body, in order. A step that fails (a status or an
/// audit count other than the stated one, a capture that is missing, a variable no earlier step
/// captured) is recorded and the run goes on, so that one run lists every broken sample; the run
/// fails at the end when any step did.
async fn run(case: &str) -> (AdminRig, Vec<String>) {
    let rig = AdminRig::for_samples(case).await;
    ensure_kek(&rig).await;
    super::admin_collab::prepare(&rig).await;
    let boss = rig
        .browser_with("closure-oa@example.test", None, true)
        .await;
    let mut platform: Option<Browser> = None;
    let mut spare: Option<Browser> = None;
    let mut vars = BTreeMap::from([
        ("org".to_owned(), rig.base.org.to_string()),
        ("team".to_owned(), rig.base.team.to_string()),
        ("canary".to_owned(), CANARY.to_owned()),
    ]);
    // The administrator of the fixture organization, the actor of the audit rows it writes.
    let me = body_json_or_null(boss.get("/admin/v1/me").send(&rig.app).await).await;
    vars.insert(
        "oa_user".to_owned(),
        me["user_id"]
            .as_str()
            .expect("the administrator's profile names its user")
            .to_owned(),
    );
    // Its home organization is the fixture organization, as an invited administrator's is: the
    // per-user MCP credential routes serve only a user with a home organization.
    let boss_id: Ulid = vars["oa_user"].parse().unwrap();
    sqlx::query!(
        "UPDATE users SET home_org_id = $2 WHERE id = $1",
        to_uuid(boss_id),
        to_uuid(rig.base.org.ulid())
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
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
    // The two signing keys of the JWT signer rotation samples, stored by the rig (no management
    // route makes an `oauth_private_key` credential).
    for (name, kid) in [
        ("mcpsrv_signing_a", "samples-signing-a"),
        ("mcpsrv_signing_b", "samples-signing-b"),
    ] {
        let id = rig.signing.platform_key(&rig.base, kid).await;
        vars.insert(name.to_owned(), id.to_string());
    }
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
    let instance =
        super::admin_mcp_stdio::insert_instance(&rig.base.pool, rig.base.org.ulid(), Ulid::new())
            .await;
    rig.sandbox_runner.push_live(instance, rig.base.org);
    vars.insert("sandbox_instance".to_owned(), instance.to_string());
    rig.base
        .grant(&["admin_mcp", "scoped_policies", "ui_customization"])
        .await;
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
        if step.caller == Caller::Spare && spare.is_none() {
            let user = rig.base.user_with_password(SPARE_EMAIL, PASSWORD).await;
            spare = Some(rig.login(SPARE_EMAIL, PASSWORD).await);
            vars.insert("spare_user".to_owned(), user.to_string());
            vars.insert("spare_password".to_owned(), PASSWORD.to_owned());
        }
        if let Some(name) = &step.seed
            && let Err(reason) = seed(&rig, name, &mut vars).await
        {
            failures.push(format!(
                "{label}: skipped, the seed `{name}` failed: {reason}"
            ));
            responses.push(String::new());
            continue;
        }
        let filled = fill(&step.path, &vars).and_then(|path| {
            let body = match &step.body_from {
                Some(name) => {
                    let text = vars.get(name).ok_or_else(|| name.clone())?;
                    serde_json::from_str(text).expect("a seed stores its body as JSON")
                }
                None => fill_json(&step.body, &vars)?,
            };
            let headers = step
                .headers
                .iter()
                .map(|(name, value)| Ok((name.clone(), fill(value, &vars)?)))
                .collect::<Result<Vec<_>, String>>()?;
            let wanted = step
                .audit
                .iter()
                .map(|(column, value)| Ok((column.clone(), fill(value, &vars)?)))
                .collect::<Result<BTreeMap<_, _>, String>>()?;
            Ok((path, body, headers, wanted))
        });
        let (path, body, headers, wanted) = match filled {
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
        let acting = match step.caller {
            Caller::Platform => platform.as_ref(),
            Caller::Spare => spare.as_ref(),
            Caller::OrgAdmin | Caller::Master => None,
        };
        let mut request = match (step.caller, acting) {
            (Caller::Master, _) => Req::new(step.method.clone(), &path)
                .header("authorization", &format!("Bearer {MASTER}")),
            (Caller::Platform | Caller::Spare, Some(browser)) if step.method == Method::GET => {
                browser.get(&path)
            }
            (Caller::Platform | Caller::Spare, Some(browser)) => {
                browser.write(step.method.clone(), &path)
            }
            _ if step.method == Method::GET => boss.get(&path),
            _ => boss.write(step.method.clone(), &path),
        };
        for (name, value) in &headers {
            request = request.header(name, value);
        }
        if step.method != Method::GET {
            request = match step.raw.as_deref() {
                Some("png") => request.raw("image/png", PNG.to_vec()),
                Some(other) => panic!("a step names the unknown raw body `{other}`"),
                None => request.json(&body),
            };
        }
        let before = audit_rows(&rig).await;
        let rows_before = if wanted.is_empty() {
            BTreeMap::new()
        } else {
            audit_snapshot(&rig).await
        };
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
        if !wanted.is_empty() {
            let rows_after = audit_snapshot(&rig).await;
            if let Some(mismatch) = audit_mismatch(&rows_before, &rows_after, &wanted) {
                failures.push(format!("{label}: {mismatch}"));
            }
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
