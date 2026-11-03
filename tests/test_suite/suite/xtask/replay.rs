use ::xtask::replay::{ImportArgs, Rule, exit_code, import, replace_ids, scan, scan_bytes};
use bytes::Bytes;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_infra_http::record::{AttemptTag, ExchangeRecord, ExchangeRecorder, RecordConfig};
use litellm_test_suite::dist_dir;
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::replay::{loopback_client, record_call};
use ulid::Ulid;

fn tag() -> AttemptTag {
    AttemptTag {
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        deployment: DeploymentId::new(Ulid::new()),
    }
}

#[test]
fn scan_flags_planted_key() {
    let dir = dist_dir("replay_scan_planted").unwrap();
    let planted = format!("{}{}", "sk-ant-", "api03-Zq7LmN2xV9cB4tR8wK1yP6sD");
    let text = format!("{{\"padding\": \"x\", \"auth\": \"{planted}\"}}");
    std::fs::write(dir.join("sample.json"), &text).unwrap();

    let findings = scan(&dir).unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].rule, Rule::SkAnt);
    assert_eq!(findings[0].offset, text.find(&planted).unwrap());
    assert_eq!(findings[0].path, dir.join("sample.json"));
    assert_eq!(exit_code(&findings), 1);

    let reported = findings[0].to_string();
    assert!(reported.contains("sk-ant-"));
    assert!(!reported.contains("Zq7LmN2xV9cB4tR8wK1yP6sD"));
}

#[test]
fn scan_of_clean_directory_exits_zero() {
    let dir = dist_dir("replay_scan_clean").unwrap();
    std::fs::write(dir.join("sample.json"), "{\"model\": \"m1\"}").unwrap();
    let findings = scan(&dir).unwrap();
    assert!(findings.is_empty());
    assert_eq!(exit_code(&findings), 0);
}

#[rstest::rstest]
#[case::sk(format!("sk-{}", "proj-AbCdEfGhIjKlMnOpQrSt1234"), Rule::Sk)]
#[case::akia(format!("AKIA{}", "IOSFODNN7EXAMPLE"), Rule::Akia)]
#[case::aiza(format!("AIza{}", "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"), Rule::Aiza)]
#[case::jwt(
    format!(
        "{}.{}.{}",
        "eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0NTY3ODkwIn0", "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    ),
    Rule::Jwt
)]
#[case::entropy("Zq7LmN2xV9cB4tR8wK1yP6sD3fG".to_owned(), Rule::HighEntropy)]
fn scan_flags_each_secret_pattern(#[case] token: String, #[case] rule: Rule) {
    let text = format!("{{\"value\": \"{token}\"}}");
    assert_eq!(
        scan_bytes(text.as_bytes()),
        vec![(text.find(&token).unwrap(), rule)]
    );
}

#[rstest::rstest]
#[case::typed_id("chatcmpl-9aBcDeFgHiJkLmNoPqRsTuVw")]
#[case::underscore_id("call_9aBcDeFgHiJkLmNoPqRsTuVw")]
#[case::ulid("req_01JABCDEFGHJKMNPQRSTVWXYZ0")]
#[case::sha256_hex("3b7f2c9d4e1a5b6c8d0e9f1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e")]
#[case::placeholder("org-REDACTED_ORG proj_REDACTED_PROJECT projects/REDACTED_PROJECT")]
#[case::uuid("123e4567-e89b-12d3-a456-426614174000")]
#[case::word_ending_in_sk("task-abcdefghijklmnopqrstuvwxyz")]
fn scan_ignores_ordinary_identifiers(#[case] text: &str) {
    assert_eq!(scan_bytes(text.as_bytes()), vec![]);
}

#[tokio::test]
async fn recorded_exchange_scans_clean() {
    let dir = dist_dir("replay_scan_recorded").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let req = http::Request::get(format!(
        "http://127.0.0.1:{}/?key=query-key-secret-ddd444",
        fixture.port()
    ))
    .header("authorization", "Bearer bearer-secret-aaa111")
    .body(Bytes::new())
    .unwrap();
    record_call(&loopback_client().unwrap(), &recorder, tag(), req)
        .await
        .unwrap();
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    assert_eq!(scan(&dir).unwrap(), vec![]);
}

#[rstest::rstest]
#[case("org-AbCdEf123456", "org-REDACTED_ORG")]
#[case("proj_Abc123Def456", "proj_REDACTED_PROJECT")]
#[case("arn:aws:iam::123456789012:role/r", "arn:aws:iam::000000000000:role/r")]
#[case(
    "projects/my-gcp-proj/locations/l",
    "projects/REDACTED_PROJECT/locations/l"
)]
#[case("organizations/acme-corp/keys", "organizations/REDACTED_ORG/keys")]
#[case(
    "subscriptions/6f1c2d3e-aaaa-bbbb-cccc-0123456789ab/rg",
    "subscriptions/00000000-0000-0000-0000-000000000000/rg"
)]
fn ids_are_replaced_by_placeholders(#[case] input: &str, #[case] expected: &str) {
    assert_eq!(replace_ids(input.as_bytes()), expected.as_bytes());
    assert_eq!(replace_ids(expected.as_bytes()), expected.as_bytes());
}

#[rstest::rstest]
#[case("org-ab")]
#[case("organization chart 123456789012")]
#[case("model gpt-4 at 12:34:56")]
#[case("task-org-abcdef")]
fn text_without_ids_is_unchanged(#[case] input: &str) {
    assert_eq!(replace_ids(input.as_bytes()), input.as_bytes());
}

#[tokio::test]
async fn import_replaces_account_ids() {
    let batch = dist_dir("replay_import_batch").unwrap();
    let out = dist_dir("replay_import_out").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: batch.clone() });
    let body = r#"{"org":"org-AbCdEf123456","arn":"arn:aws:iam::123456789012:role/r","parent":"projects/my-gcp-proj/locations/l"}"#;
    let req = http::Request::post(format!(
        "http://127.0.0.1:{}/echo?project=proj_Abc123Def456",
        fixture.port()
    ))
    .header("content-type", "application/json")
    .header("x-tenant", "org-AbCdEf123456")
    .body(Bytes::from(body))
    .unwrap();
    let tag = tag();
    let request_id = tag.request_id.to_string();
    record_call(&loopback_client().unwrap(), &recorder, tag, req)
        .await
        .unwrap();

    let args = ImportArgs {
        batch: batch.clone(),
        provider: "openai".to_owned(),
        family: "chat".to_owned(),
        mode: "non_stream".to_owned(),
        out: out.clone(),
    };
    let report = import(&args).unwrap();
    assert_eq!((report.samples, report.exchanges), (1, 1));

    let sample = out.join("openai/chat/non_stream").join(&request_id);
    let json = std::fs::read_to_string(sample.join("exchange-0.json")).unwrap();
    let frames = std::fs::read_to_string(sample.join("exchange-0.frames")).unwrap();
    for original in [
        "org-AbCdEf123456",
        "123456789012",
        "my-gcp-proj",
        "proj_Abc123Def456",
    ] {
        assert!(!json.contains(original), "{original} survived in json");
        assert!(!frames.contains(original), "{original} survived in frames");
    }
    for placeholder in [
        "org-REDACTED_ORG",
        ":000000000000:",
        "projects/REDACTED_PROJECT",
        "proj_REDACTED_PROJECT",
    ] {
        assert!(json.contains(placeholder), "{placeholder} missing in json");
    }
    assert!(frames.contains("org-REDACTED_ORG"));
    let record: ExchangeRecord = serde_json::from_str(&json).unwrap();
    assert_eq!(record.request.path, "/echo");
    assert_eq!(record.request_id, request_id);

    let manifest =
        std::fs::read_to_string(out.join("openai/batches/replay_import_batch/manifest.toml"))
            .unwrap();
    assert!(manifest.contains("batch_id = \"replay_import_batch\""));
    assert!(manifest.contains(&request_id));
    assert!(
        import(&args).is_err(),
        "a second import must not overwrite reviewed samples"
    );
}

#[test]
fn import_refuses_names_that_escape_the_layout() {
    let batch = dist_dir("replay_import_escape").unwrap();
    for provider in ["..", "a/b", ""] {
        let args = ImportArgs {
            batch: batch.clone(),
            provider: provider.to_owned(),
            family: "chat".to_owned(),
            mode: "stream".to_owned(),
            out: batch.join("out"),
        };
        assert!(import(&args).is_err(), "{provider:?}");
    }
}
