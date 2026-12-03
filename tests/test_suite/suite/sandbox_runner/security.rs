//! Who may reach the runner and what an accepted request must prove (plan P7 Task 33): mutual TLS
//! with a SAN allowlist, the one-use request token and its claims, quotas, the one-time envelope.

use std::collections::BTreeMap;

use litellm_domain::ids::OrgId;
use litellm_domain::mcp::stdio::{EnvItem, Isolation};
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_domain::sandbox::token::AUDIENCE;
use litellm_sandbox_runner::config::{ConfigError, RunnerConfig};
use litellm_test_suite::runner_harness::{
    RigOptions, RunnerRig, config_text, fixture_spec, instance_key, json_of, user_isolation,
};
use litellm_util::jws::sign_compact;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use ulid::Ulid;

async fn rig(case: &str) -> RunnerRig {
    RunnerRig::start(case, RigOptions::default()).await.unwrap()
}

async fn live_instances(rig: &RunnerRig) -> usize {
    rig.handle
        .as_ref()
        .unwrap()
        .manager()
        .registry()
        .list(None)
        .await
        .unwrap()
        .len()
}

fn shared_spec() -> litellm_domain::mcp::stdio::StdioSpec {
    fixture_spec(Isolation::Shared, &[], Vec::new())
}

#[tokio::test(flavor = "multi_thread")]
async fn mtls_without_client_certificate_is_refused() {
    let rig = rig("sbx_mtls_none").await;
    let ok = rig.http.get(format!("{}/healthz", rig.base)).send().await;
    assert_eq!(ok.unwrap().status(), 200);
    let anonymous = rig.pki.client(None);
    assert!(
        anonymous
            .get(format!("{}/healthz", rig.base))
            .send()
            .await
            .is_err()
    );
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn valid_certificate_without_request_token_is_refused() {
    let rig = rig("sbx_cert_only").await;
    let key = instance_key("shared", 1, 1);
    let body = rig.ensure_body(&shared_spec(), &key, &[]);
    for token in [None, Some("not-a-token")] {
        let response = rig.ensure_with(&rig.http, token, &body).await.unwrap();
        assert_eq!(response.status(), 401);
    }
    assert_eq!(live_instances(&rig).await, 0, "nothing may be created");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn valid_token_over_wrong_certificate_is_refused() {
    let rig = rig("sbx_token_only").await;
    let key = instance_key("shared", 1, 1);
    let body = rig.ensure_body(&shared_spec(), &key, &[]);
    for identity in [&rig.pki.wrong_san, &rig.pki.foreign_ca] {
        let client = rig.pki.client(Some(identity));
        let token = rig.fresh_token(rig.org, &key);
        let outcome = rig.ensure_with(&client, Some(&token), &body).await;
        assert!(
            outcome.is_err_and(|e| !e.is_status()),
            "a token over a certificate that is not allowed must not reach a handler"
        );
    }
    assert_eq!(live_instances(&rig).await, 0);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn request_token_expired_replayed_wrong_audience_and_over_60s_lifetime_are_refused() {
    let rig = rig("sbx_token_rules").await;
    let key = instance_key("shared", 1, 2);
    let body = rig.ensure_body(&shared_spec(), &key, &[]);
    let now = jiff::Timestamp::now().as_second();

    let mut expired = rig.claims(rig.org, &key, "tool_call");
    expired.issued_at = now - 100;
    expired.expires_at = now - 50;
    let long = {
        let mut claims = rig.claims(rig.org, &key, "tool_call");
        claims.expires_at = claims.issued_at + 61;
        claims
    };
    let mut other_audience = rig.claims(rig.org, &key, "tool_call").to_map();
    other_audience.insert("aud".into(), Value::String("somebody-else".into()));
    assert_ne!(other_audience["aud"], AUDIENCE);
    let wrong_audience = sign_compact(&rig.signing, Some("gw1"), &other_audience).unwrap();

    for (label, token) in [
        ("expired", rig.token(&expired)),
        ("over 60s", rig.token(&long)),
        ("wrong audience", wrong_audience),
    ] {
        let response = rig
            .ensure_with(&rig.http, Some(&token), &body)
            .await
            .unwrap();
        assert_eq!(response.status(), 401, "{label}");
    }
    assert_eq!(live_instances(&rig).await, 0);

    let token = rig.fresh_token(rig.org, &key);
    let first = rig
        .ensure_with(&rig.http, Some(&token), &body)
        .await
        .unwrap();
    assert_eq!(first.status(), 200);
    let second_body = rig.ensure_body(&shared_spec(), &key, &[]);
    let replay = rig
        .ensure_with(&rig.http, Some(&token), &second_body)
        .await
        .unwrap();
    assert_eq!(replay.status(), 401);
    assert_eq!(json_of(replay).await["error"], "token_replayed");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn token_claims_must_match_the_ensure_request() {
    let rig = rig("sbx_claims").await;
    let key = instance_key("shared", 1, 3);
    let body = rig.ensure_body(&shared_spec(), &key, &[]);
    let other_key = |change: &dyn Fn(&mut InstanceKey)| {
        let mut other = key.clone();
        change(&mut other);
        other
    };
    let mismatched = [
        (
            "server_id",
            other_key(&|k| k.server = instance_key("x", 1, 3).server),
        ),
        ("spec_version", other_key(&|k| k.spec_version = 2)),
        ("instance_key", other_key(&|k| k.env_fingerprint = [9; 32])),
    ];
    for (label, claimed) in mismatched {
        let token = rig.fresh_token(rig.org, &claimed);
        let response = rig
            .ensure_with(&rig.http, Some(&token), &body)
            .await
            .unwrap();
        assert_eq!(response.status(), 403, "{label}");
    }
    let foreign_org = rig.fresh_token(OrgId::new(Ulid::new()), &key);
    let response = rig
        .ensure_with(&rig.http, Some(&foreign_org), &body)
        .await
        .unwrap();
    assert_eq!(response.status(), 403, "org");
    let mut purpose = rig.claims(rig.org, &key, "health_probe");
    purpose.jti = Ulid::new().to_string();
    let response = rig
        .ensure_with(&rig.http, Some(&rig.token(&purpose)), &body)
        .await
        .unwrap();
    assert_eq!(response.status(), 403, "purpose");
    assert_eq!(live_instances(&rig).await, 0);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn ensure_is_idempotent_by_instance_key_under_concurrency() {
    let rig = std::sync::Arc::new(rig("sbx_idempotent").await);
    let key = instance_key("shared", 1, 4);
    let spec = shared_spec();
    let calls = (0..32).map(|_| {
        let rig = std::sync::Arc::clone(&rig);
        let (spec, key) = (spec.clone(), key.clone());
        tokio::spawn(async move {
            let response = rig.ensure(&spec, &key).await;
            assert_eq!(response.status(), 200);
            json_of(response).await["instance_id"]
                .as_str()
                .unwrap()
                .to_owned()
        })
    });
    let mut ids = Vec::new();
    for call in calls {
        ids.push(call.await.unwrap());
    }
    ids.dedup();
    assert_eq!(
        ids.len(),
        1,
        "32 concurrent ensures must yield one instance"
    );
    assert_eq!(live_instances(&rig).await, 1);
    std::sync::Arc::into_inner(rig).unwrap().stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn quota_exceeded_is_429_with_retry_after_per_org_and_per_user() {
    let org_rig = RunnerRig::start(
        "sbx_quota_org",
        RigOptions {
            per_org: 1,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let first = org_rig
        .ensure(&shared_spec(), &instance_key("shared", 1, 5))
        .await;
    assert_eq!(first.status(), 200);
    let second = org_rig
        .ensure(&shared_spec(), &instance_key("shared", 1, 6))
        .await;
    assert_eq!(second.status(), 429);
    assert_eq!(second.headers()["retry-after"], "7");
    org_rig.stop().await;

    let user_rig = RunnerRig::start(
        "sbx_quota_user",
        RigOptions {
            per_user: 1,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let isolation = user_isolation();
    let per_user = fixture_spec(Isolation::PerUser, &[], Vec::new());
    let first = user_rig
        .ensure(&per_user, &instance_key(&isolation, 1, 7))
        .await;
    assert_eq!(first.status(), 200);
    let second = user_rig
        .ensure(&per_user, &instance_key(&isolation, 1, 8))
        .await;
    assert_eq!(second.status(), 429);
    let other_user = user_rig
        .ensure(&per_user, &instance_key(&user_isolation(), 1, 9))
        .await;
    assert_eq!(
        other_user.status(),
        200,
        "another user has its own allowance"
    );
    user_rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn platform_quota_is_429_with_retry_after_whatever_the_org_and_user_allowances_are() {
    let rig = RunnerRig::start(
        "sbx_quota_platform",
        RigOptions {
            platform: 1,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let first = rig
        .ensure(&shared_spec(), &instance_key("shared", 1, 11))
        .await;
    assert_eq!(first.status(), 200);
    let second = rig
        .ensure(&shared_spec(), &instance_key("shared", 1, 12))
        .await;
    assert_eq!(
        second.status(),
        429,
        "the organization allowance of 50 does not lift the platform's"
    );
    assert_eq!(second.headers()["retry-after"], "7");
    assert_eq!(live_instances(&rig).await, 1);
    let again = rig
        .ensure(&shared_spec(), &instance_key("shared", 1, 11))
        .await;
    assert_eq!(
        again.status(),
        200,
        "an instance that exists is not a new one against the quota"
    );
    rig.stop().await;
}

fn secret_spec() -> litellm_domain::mcp::stdio::StdioSpec {
    let mut spec = fixture_spec(Isolation::PerUser, &[], Vec::new());
    spec.env = vec![EnvItem::Variable {
        name: "USER_SECRET".to_owned(),
        variable: "tok".to_owned(),
    }];
    spec
}

fn with_variable(
    mut body: litellm_domain::sandbox::wire::EnsureBody,
) -> litellm_domain::sandbox::wire::EnsureBody {
    body.spec.variables = BTreeMap::from([("tok".to_owned(), "user".to_owned())]);
    body
}

fn secrets(value: &str) -> Vec<(String, SecretValue)> {
    vec![("USER_SECRET".to_owned(), SecretValue::new(value))]
}

#[tokio::test(flavor = "multi_thread")]
async fn one_time_envelope_is_decrypted_only_for_the_process_env_and_never_persisted() {
    let rig = rig("sbx_envelope").await;
    let isolation = user_isolation();
    let key = instance_key(&isolation, 1, 10);
    let spec = secret_spec();
    let plaintext = "s3cret-value-for-user-one";
    let body = with_variable(rig.ensure_body(&spec, &key, &secrets(plaintext)));
    let response = rig
        .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &body)
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let id = json_of(response).await["instance_id"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();

    let init = rig.initialize(id, &key).await;
    let session = init.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let env = rig
        .call_tool(id, &key, &session, 2, "dump_env", Value::Null)
        .await;
    let dumped = env["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        dumped.contains(plaintext),
        "the process env must receive the secret"
    );

    let pool = rig.db.pool().await.unwrap();
    let hits = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM sandbox.instances i WHERE i::text LIKE '%' || $1 || '%'"#,
        plaintext
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(hits, 0, "the registry never holds the plaintext");
    let leaked = std::fs::read_dir(&rig.work_root)
        .unwrap()
        .flatten()
        .flat_map(|dir| {
            std::fs::read_dir(dir.path())
                .into_iter()
                .flatten()
                .flatten()
        })
        .any(|file| {
            std::fs::read_to_string(file.path()).is_ok_and(|text| text.contains(plaintext))
        });
    assert!(!leaked, "the working directory never holds the plaintext");

    let replay = rig
        .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &body)
        .await
        .unwrap();
    assert_eq!(replay.status(), 400);
    assert_eq!(json_of(replay).await["error"], "envelope_replayed");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn envelope_must_carry_exactly_the_spec_names_and_be_sealed_for_this_instance() {
    let rig = rig("sbx_envelope_names").await;
    let key = instance_key(&user_isolation(), 1, 11);
    let spec = secret_spec();
    let extra = [
        secrets("a"),
        vec![
            ("USER_SECRET".to_owned(), SecretValue::new("a")),
            ("EXTRA".to_owned(), SecretValue::new("b")),
        ],
        Vec::new(),
    ];
    for entries in extra {
        let body = with_variable(rig.ensure_body(&spec, &key, &entries));
        let response = rig
            .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &body)
            .await
            .unwrap();
        let expected = if entries.len() == 1 { 200 } else { 400 };
        assert_eq!(response.status(), expected, "{} entries", entries.len());
    }
    let other_key = instance_key(&user_isolation(), 1, 12);
    let mut foreign = with_variable(rig.ensure_body(&spec, &other_key, &secrets("a")));
    foreign.key = litellm_domain::sandbox::wire::WireKey::from_key(&key);
    let response = rig
        .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &foreign)
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        400,
        "an envelope sealed for another instance key must not open"
    );
    assert_eq!(json_of(response).await["error"], "envelope_rejected");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn per_user_instances_are_isolated_processes_and_secrets_never_cross() {
    let rig = rig("sbx_per_user").await;
    let spec = secret_spec();
    let mut seen = Vec::new();
    for (n, value) in [(13u8, "alpha-secret"), (14u8, "bravo-secret")] {
        let key = instance_key(&user_isolation(), 1, n);
        let body = with_variable(rig.ensure_body(&spec, &key, &secrets(value)));
        let response = rig
            .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &body)
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let id = json_of(response).await["instance_id"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let init = rig.initialize(id, &key).await;
        let session = init.headers()["mcp-session-id"]
            .to_str()
            .unwrap()
            .to_owned();
        let env = rig
            .call_tool(id, &key, &session, 2, "dump_env", Value::Null)
            .await;
        seen.push((
            value,
            env["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned(),
        ));
    }
    assert!(seen[0].1.contains("alpha-secret") && !seen[0].1.contains("bravo-secret"));
    assert!(seen[1].1.contains("bravo-secret") && !seen[1].1.contains("alpha-secret"));
    rig.stop().await;
}

#[test]
fn production_config_rejects_local_backend() {
    let dir = std::path::Path::new("/nonexistent");
    let production = RigOptions {
        environment: "production",
        ..RigOptions::default()
    };
    let text = config_text(&production, dir, "postgres://x", "127.0.0.1:0");
    assert_eq!(
        RunnerConfig::parse(&text).unwrap_err(),
        ConfigError::LocalInProduction
    );
    let development = config_text(&RigOptions::default(), dir, "postgres://x", "127.0.0.1:0");
    assert!(RunnerConfig::parse(&development).is_ok());
    let unknown = format!("{development}\nsurprise = 1\n");
    assert!(
        RunnerConfig::parse(&unknown).is_err(),
        "unknown keys are refused"
    );
}

fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn runner_source_references_only_ports_sandbox_among_ports_and_never_app_or_api() {
    let root = litellm_test_suite::workspace_root().join("crates/sandbox-runner");
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    assert!(!files.is_empty());
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        for (n, line) in text.lines().enumerate() {
            if let Some(rest) = line.split("litellm_ports::").nth(1) {
                assert!(rest.starts_with("sandbox"), "{}:{}", file.display(), n + 1);
            }
            for forbidden in ["litellm_app", "litellm_api_http", "litellm_infra_postgres"] {
                assert!(!line.contains(forbidden), "{}:{}", file.display(), n + 1);
            }
        }
    }
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    for forbidden in ["litellm-app", "litellm-api-http", "litellm-infra-postgres"] {
        assert!(!manifest.contains(forbidden));
    }
}

#[test]
fn gateway_crates_have_no_spawn_or_docker_socket_path() {
    let root = litellm_test_suite::workspace_root().join("crates");
    for krate in [
        "app",
        "api-http",
        "infra-mcp",
        "infra-sandbox-client",
        "server",
    ] {
        let mut files = Vec::new();
        rust_files(&root.join(krate).join("src"), &mut files);
        for file in files {
            let text = std::fs::read_to_string(&file).unwrap();
            for needle in ["Command::new", "tokio::process", "/var/run/docker.sock"] {
                assert!(
                    !text.contains(needle),
                    "{} contains {needle}",
                    file.display()
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn list_is_scoped_to_the_org_of_the_token() {
    let rig = rig("sbx_list_scope").await;
    let key = instance_key("shared", 1, 15);
    rig.ensure_ok(&shared_spec(), &key).await;
    let mine = rig
        .http
        .get(format!("{}/v1/instances", rig.base))
        .bearer_auth(rig.fresh_token(rig.org, &key))
        .send()
        .await
        .unwrap();
    assert_eq!(json_of(mine).await.as_array().unwrap().len(), 1);
    let theirs = rig
        .http
        .get(format!("{}/v1/instances", rig.base))
        .bearer_auth(rig.fresh_token(OrgId::new(Ulid::new()), &key))
        .send()
        .await
        .unwrap();
    assert!(json_of(theirs).await.as_array().unwrap().is_empty());
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn envelope_with_a_duplicated_name_is_refused() {
    let rig = rig("sbx_envelope_duplicate").await;
    let key = instance_key(&user_isolation(), 1, 16);
    let duplicated = vec![
        ("USER_SECRET".to_owned(), SecretValue::new("first")),
        ("USER_SECRET".to_owned(), SecretValue::new("second")),
    ];
    let body = with_variable(rig.ensure_body(&secret_spec(), &key, &duplicated));
    let response = rig
        .ensure_with(&rig.http, Some(&rig.fresh_token(rig.org, &key)), &body)
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(json_of(response).await["error"], "envelope_names_mismatch");
    assert_eq!(live_instances(&rig).await, 0);
    rig.stop().await;
}

#[test]
fn runner_dependency_closure_holds_only_util_domain_ports_and_protocol_among_workspace_crates() {
    let output = std::process::Command::new("cargo")
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
        ])
        .current_dir(litellm_test_suite::workspace_root())
        .output()
        .unwrap();
    assert!(output.status.success());
    let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
    let packages = metadata["packages"].as_array().unwrap();
    let direct = |name: &str| -> Vec<String> {
        packages
            .iter()
            .find(|p| p["name"] == name)
            .map(|p| {
                p["dependencies"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|d| d["name"].as_str())
                    .filter(|d| packages.iter().any(|p| p["name"] == *d))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut pending = vec!["litellm-sandbox-runner".to_owned()];
    while let Some(name) = pending.pop() {
        if seen.insert(name.clone()) {
            pending.extend(direct(&name));
        }
    }
    let allowed: std::collections::BTreeSet<String> = [
        "litellm-sandbox-runner",
        "litellm-util",
        "litellm-domain",
        "litellm-ports",
        "litellm-protocol",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(seen, allowed);
}
