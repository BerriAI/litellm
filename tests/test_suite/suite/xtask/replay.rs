use ::xtask::replay::{ImportArgs, Rule, View, exit_code, import, replace_ids, scan, scan_bytes};
use bytes::Bytes;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_infra_http::record::{
    AttemptTag, BodyEncoding, ExchangeRecord, ExchangeRecorder, Frame, RecordConfig, RecordedBody,
    RecordedRequest, decode_frames, encode_frames,
};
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
    // A query value is redacted by the recorder's allowlist; the project id of the id rules is
    // looked for where a value is recorded as it was sent, in the body.
    let body = r#"{"org":"org-AbCdEf123456","arn":"arn:aws:iam::123456789012:role/r","parent":"projects/my-gcp-proj/locations/l","project":"proj_Abc123Def456"}"#;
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
    // The frames file is binary (arrival offsets and lengths between the chunks), so the chunks
    // are read through its decoder.
    let frames: String = decode_frames(&std::fs::read(sample.join("exchange-0.frames")).unwrap())
        .unwrap()
        .iter()
        .map(|frame| String::from_utf8_lossy(&frame.bytes).into_owned())
        .collect();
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

async fn record_echo(batch: &std::path::Path, body: &'static str) -> String {
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig {
        dir: batch.to_owned(),
    });
    let tag = tag();
    let request_id = tag.request_id.to_string();
    let req = http::Request::post(format!("http://127.0.0.1:{}/echo", fixture.port()))
        .body(Bytes::from(body))
        .unwrap();
    record_call(&loopback_client().unwrap(), &recorder, tag, req)
        .await
        .unwrap();
    request_id
}

fn import_args(batch: &std::path::Path, out: &std::path::Path) -> ImportArgs {
    ImportArgs {
        batch: batch.to_owned(),
        provider: "openai".to_owned(),
        family: "chat".to_owned(),
        mode: "stream".to_owned(),
        out: out.to_owned(),
    }
}

fn frame_file(request_id: &str, ext: &str, batch: &std::path::Path) -> std::path::PathBuf {
    batch.join(format!("exchange-{request_id}-0-000000.{ext}"))
}

#[tokio::test]
async fn import_keeps_frames_decodable_when_an_id_changes_length() {
    let batch = dist_dir("replay_import_len_batch").unwrap();
    let out = dist_dir("replay_import_len_out").unwrap();
    let request_id = record_echo(&batch, r#"{"parent":"projects/my-gcp-proj/locations/l"}"#).await;
    import(&import_args(&batch, &out)).unwrap();

    let imported = out
        .join("openai/chat/stream")
        .join(&request_id)
        .join("exchange-0.frames");
    let frames = decode_frames(&std::fs::read(imported).unwrap()).unwrap();
    let body: Vec<u8> = frames.iter().flat_map(|f| f.bytes.to_vec()).collect();
    assert_eq!(
        body,
        br#"{"parent":"projects/REDACTED_PROJECT/locations/l"}"#
    );
}

#[tokio::test]
async fn import_fails_when_an_id_is_split_across_frames() {
    let batch = dist_dir("replay_import_split_batch").unwrap();
    let out = dist_dir("replay_import_split_out").unwrap();
    let request_id = record_echo(&batch, r#"{"a":1}"#).await;
    let frames = [
        Frame {
            offset_us: 0,
            bytes: Bytes::from_static(b"proj_Abc12"),
        },
        Frame {
            offset_us: 5,
            bytes: Bytes::from_static(b"3Def456"),
        },
    ];
    std::fs::write(
        frame_file(&request_id, "frames", &batch),
        encode_frames(&frames).unwrap(),
    )
    .unwrap();
    let err = import(&import_args(&batch, &out)).unwrap_err().to_string();
    assert!(err.contains("split across frames"), "{err}");
    assert!(err.contains(&request_id), "{err}");
    assert!(!err.contains("Abc12"));
}

#[tokio::test]
async fn import_never_rewrites_a_non_utf8_frame() {
    let batch = dist_dir("replay_import_binary_batch").unwrap();
    let out = dist_dir("replay_import_binary_out").unwrap();
    let request_id = record_echo(&batch, r#"{"a":1}"#).await;
    let write = |bytes: &'static [u8]| {
        let frames = [
            Frame {
                offset_us: 0,
                bytes: Bytes::from_static(b"plain"),
            },
            Frame {
                offset_us: 5,
                bytes: Bytes::from_static(bytes),
            },
        ];
        std::fs::write(
            frame_file(&request_id, "frames", &batch),
            encode_frames(&frames).unwrap(),
        )
        .unwrap();
    };

    write(b"\xff org-AbCdEf123456");
    let err = import(&import_args(&batch, &out)).unwrap_err().to_string();
    assert!(
        err.contains(&request_id) && err.contains("frame 1"),
        "{err}"
    );
    assert!(!err.contains("AbCdEf"));

    write(b"\xff\xfe no ids here");
    import(&import_args(&batch, &out)).unwrap();
    let imported = out
        .join("openai/chat/stream")
        .join(&request_id)
        .join("exchange-0.frames");
    let frames = decode_frames(&std::fs::read(imported).unwrap()).unwrap();
    assert_eq!(frames[1].bytes.as_ref(), b"\xff\xfe no ids here");
}

fn planted_sk_ant() -> String {
    format!("{}{}", "sk-ant-", "api03-Zq7LmN2xV9cB4tR8wK1yP6sD")
}

#[test]
fn scan_decodes_hex_bodies() {
    let dir = dist_dir("replay_scan_hex").unwrap();
    let mut body = vec![0xff];
    body.extend_from_slice(planted_sk_ant().as_bytes());
    let record = ExchangeRecord {
        request_id: "req_x".to_owned(),
        attempt_index: 0,
        sequence: 0,
        deployment: "dep_x".to_owned(),
        request: RecordedRequest {
            method: "POST".to_owned(),
            path: "/upload".to_owned(),
            query: vec![],
            headers: vec![],
            body: RecordedBody::canonical(&body),
        },
        response: None,
    };
    assert_eq!(record.request.body.encoding, BodyEncoding::Hex);
    std::fs::write(
        dir.join("exchange-req_x-0.json"),
        serde_json::to_vec(&record).unwrap(),
    )
    .unwrap();

    let findings = scan(&dir).unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(
        (findings[0].rule, findings[0].view),
        (Rule::SkAnt, View::HexBody)
    );
    assert_eq!(findings[0].offset, 1);
    assert!(!findings[0].to_string().contains("api03"));
}

#[test]
fn scan_decodes_json_escapes_in_frames() {
    let dir = dist_dir("replay_scan_unescape").unwrap();
    let escaped = br#"{"k":"sk\u002dant-api03-Zq7LmN2xV9cB4tR8wK1yP6sD"}"#;
    let frames = [Frame {
        offset_us: 0,
        bytes: Bytes::from_static(escaped),
    }];
    std::fs::write(
        dir.join("exchange-0.frames"),
        encode_frames(&frames).unwrap(),
    )
    .unwrap();

    let findings = scan(&dir).unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(
        (findings[0].rule, findings[0].view),
        (Rule::SkAnt, View::Unescaped)
    );
}

const OPAQUE: &str = "Zq7LmN2xV9cB4tR8wK1yP6sD3fG";

#[rstest::rstest]
#[case::signature(format!("{{\"signature\": \"{OPAQUE}\"}}"), vec![])]
#[case::encrypted_content(format!("{{\"encrypted_content\":\"{OPAQUE}\"}}"), vec![])]
#[case::thought_signature(format!("{{\"thoughtSignature\":\"{OPAQUE}\"}}"), vec![])]
#[case::data(format!("{{\"data\":\"{OPAQUE}+{OPAQUE}/{OPAQUE}==\"}}"), vec![])]
#[case::b64_json(format!("{{\"b64_json\":\"{OPAQUE}\"}}"), vec![])]
#[case::data_uri(format!("{{\"url\":\"data:image/png;base64,{OPAQUE}+{OPAQUE}\"}}"), vec![])]
#[case::other_key(format!("{{\"auth\": \"{OPAQUE}\"}}"), vec![Rule::HighEntropy])]
#[case::prefix_rule_survives(
    format!("{{\"signature\": \"{}\"}}", planted_sk_ant()),
    vec![Rule::SkAnt]
)]
#[case::prefix_rule_in_data_uri(
    format!("{{\"url\":\"data:text/plain;base64,{}\"}}", planted_sk_ant()),
    vec![Rule::SkAnt]
)]
fn high_entropy_exemption_is_limited_to_opaque_values(
    #[case] text: String,
    #[case] rules: Vec<Rule>,
) {
    let found: Vec<Rule> = scan_bytes(text.as_bytes())
        .into_iter()
        .map(|(_, r)| r)
        .collect();
    assert_eq!(found, rules);
}

fn xtask_binary() -> std::path::PathBuf {
    let exe = std::env::current_exe().unwrap();
    let profile_dir = exe.parent().unwrap().parent().unwrap();
    let binary = profile_dir.join("xtask");
    // Built with the profile and into the target directory of this test executable, so the
    // binary returned below is the one this command produced.
    let profile = profile_dir.file_name().unwrap().to_str().unwrap();
    let target_dir = profile_dir.parent().unwrap();
    let built = std::process::Command::new("cargo")
        .args(["build", "--profile", profile, "-p", "xtask", "--target-dir"])
        .arg(target_dir)
        .status()
        .unwrap();
    assert!(built.success());
    binary
}

#[test]
fn replay_scan_binary_exits_nonzero_on_a_hit_without_echoing_it() {
    let binary = xtask_binary();
    let dir = dist_dir("replay_scan_spawn").unwrap();
    let clean = std::process::Command::new(&binary)
        .args(["replay-scan", "--path"])
        .arg(&dir)
        .output()
        .unwrap();
    assert_eq!(clean.status.code(), Some(0));

    let planted = planted_sk_ant();
    std::fs::write(
        dir.join("sample.json"),
        format!("{{\"auth\":\"{planted}\"}}"),
    )
    .unwrap();
    let hit = std::process::Command::new(&binary)
        .args(["replay-scan", "--path"])
        .arg(&dir)
        .output()
        .unwrap();
    assert_eq!(hit.status.code(), Some(1));
    let stdout = String::from_utf8(hit.stdout).unwrap();
    assert!(stdout.contains("sample.json:9: sk-ant-"), "{stdout}");
    assert!(!stdout.contains("api03"));
    assert!(!String::from_utf8(hit.stderr).unwrap().contains("api03"));

    let missing = std::process::Command::new(&binary)
        .args(["replay-scan", "--path"])
        .arg(dir.join("absent"))
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(2));
}

#[test]
fn scan_decodes_surrogate_pairs_in_frames() {
    let dir = dist_dir("replay_scan_surrogate").unwrap();
    let escaped = br#"{"k":"\ud83d\ude00 sk\u002dant-api03-Zq7LmN2xV9cB4tR8wK1yP6sD"}"#;
    let frames = [Frame {
        offset_us: 0,
        bytes: Bytes::from_static(escaped),
    }];
    std::fs::write(
        dir.join("exchange-0.frames"),
        encode_frames(&frames).unwrap(),
    )
    .unwrap();

    let findings = scan(&dir).unwrap();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].view, View::Unescaped);
    let header = encode_frames(&[Frame {
        offset_us: 0,
        bytes: Bytes::new(),
    }])
    .unwrap()
    .len();
    assert_eq!(findings[0].offset, header + "{\"k\":\"😀 ".len());
}
