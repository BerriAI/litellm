//! The hosted code sandboxes of the runner (plan P9 Task 24): e2b and opensandbox against fakes
//! that have the shape of their APIs. What real services send is covered by the live cases.

use std::time::{Duration, Instant};

use hyper::Method;
use litellm_domain::mcp::stdio::Resources;
use litellm_domain::sandbox::harness_wire::CodeExecBody;
use litellm_sandbox_runner::api::ApiError;
use litellm_sandbox_runner::backend::code_sandbox::{
    CodeRun, CodeSandbox, CodeSandboxError, CodeSandboxSpec, MAX_OUTPUT_BYTES, TRUNCATION_MARKER,
    cap_output,
};
use litellm_sandbox_runner::backend::e2b::{E2bBackend, E2bConfig};
use litellm_sandbox_runner::backend::hosted_http::HostedHttp;
use litellm_sandbox_runner::backend::opensandbox::{OpenSandboxBackend, OpenSandboxConfig};
use litellm_sandbox_runner::code_exec::{CodeExecConfig, CodeExecRuntime};
use litellm_test_suite::fake_e2b::FakeE2b;
use litellm_test_suite::fake_opensandbox::FakeOpenSandbox;
use litellm_test_suite::runner_harness::capture_logs;
use litellm_util::secret::SecretValue;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use ulid::Ulid;
use url::Url;

const KEY: &str = "hosted-api-key-4f2a9c";

fn e2b(fake: &FakeE2b, timeout_secs: u64) -> E2bBackend {
    E2bBackend::new(E2bConfig {
        api_key: SecretValue::new(KEY),
        api_base: fake.api_base(),
        template: "code-interpreter-v1".to_owned(),
        domain: "e2b.app".to_owned(),
        sandbox_url_template: Some(fake.sandbox_url_template()),
        allow_plain_http: true,
        request_timeout_secs: timeout_secs,
    })
}

fn opensandbox(fake: &FakeOpenSandbox, timeout_secs: u64) -> OpenSandboxBackend {
    OpenSandboxBackend::new(OpenSandboxConfig {
        api_base: fake.api_base(),
        api_key: Some(SecretValue::new(KEY)),
        template: "opensandbox/code-interpreter:v1.1.0".to_owned(),
        entrypoint: vec!["/opt/code-interpreter/code-interpreter.sh".to_owned()],
        cpu: "1".to_owned(),
        memory: "2Gi".to_owned(),
        ready_timeout_secs: 10,
        poll_interval_ms: 20,
        allow_plain_http: true,
        request_timeout_secs: timeout_secs,
    })
}

fn spec(allow_network: bool) -> CodeSandboxSpec {
    CodeSandboxSpec {
        template: None,
        timeout: Duration::from_secs(60),
        allow_network,
        files: Vec::new(),
    }
}

fn run(code: &str) -> CodeRun {
    CodeRun {
        language: "python".to_owned(),
        code: code.to_owned(),
        timeout: Duration::from_secs(60),
    }
}

async fn conformance(backend: &dyn CodeSandbox) {
    let handle = backend.create(&spec(false)).await.unwrap();
    assert!(!handle.id.is_empty());
    let printed = backend.run(&handle, &run("print:hello")).await.unwrap();
    assert_eq!(printed.stdout, "hello");
    assert_eq!(printed.stderr, "");
    assert_eq!(printed.error, None);
    assert!(!printed.truncated);
    let stderr = backend.run(&handle, &run("stderr:oops")).await.unwrap();
    assert_eq!(stderr.stderr, "oops");
    assert_eq!(stderr.stdout, "");
    let failed = backend.run(&handle, &run("error")).await.unwrap();
    assert_eq!(
        failed.error,
        Some(("ValueError".to_owned(), "boom".to_owned()))
    );
    let mounted = CodeSandboxSpec {
        files: vec![("skill/SKILL.md".to_owned(), b"x".to_vec())],
        ..spec(false)
    };
    assert!(matches!(
        backend.create(&mounted).await,
        Err(CodeSandboxError::Unsupported(_))
    ));
    assert!(backend.delete(&handle).await.unwrap());
    assert!(!backend.delete(&handle).await.unwrap());
}

#[tokio::test]
async fn e2b_and_opensandbox_pass_the_backend_conformance_suite_against_their_fakes() {
    let fake_e2b = FakeE2b::start(KEY).await.unwrap();
    conformance(&e2b(&fake_e2b, 30)).await;
    assert_eq!(fake_e2b.deleted(), vec!["sbx1".to_owned(); 1]);
    let fake_os = FakeOpenSandbox::start(KEY).await.unwrap();
    conformance(&opensandbox(&fake_os, 30)).await;
    assert_eq!(fake_os.deleted(), vec!["os1".to_owned(); 1]);
}

async fn assert_truncated(backend: &dyn CodeSandbox) {
    let handle = backend.create(&spec(false)).await.unwrap();
    let out = backend.run(&handle, &run("big")).await.unwrap();
    assert!(out.truncated);
    assert!(out.stdout.ends_with(TRUNCATION_MARKER));
    let kept = &out.stdout[..out.stdout.len() - TRUNCATION_MARKER.len()];
    assert!(kept.len() <= MAX_OUTPUT_BYTES);
    assert!(kept.len() >= MAX_OUTPUT_BYTES - 1024 * 1024);
    assert!(kept.bytes().all(|b| b == b'x'));
    let small = backend.run(&handle, &run("print:fits")).await.unwrap();
    assert!(!small.truncated);
    assert!(!small.stdout.contains("truncated"));
}

#[tokio::test]
async fn hosted_backend_output_over_10mib_is_truncated_with_an_explicit_marker_not_silently() {
    let fake_e2b = FakeE2b::start(KEY).await.unwrap();
    assert_truncated(&e2b(&fake_e2b, 60)).await;
    let fake_os = FakeOpenSandbox::start(KEY).await.unwrap();
    assert_truncated(&opensandbox(&fake_os, 60)).await;
}

#[tokio::test]
async fn hosted_backend_api_key_never_reaches_the_sandboxed_process_env_or_logs() {
    let (logs, _guard) = capture_logs();
    let fake_e2b = FakeE2b::start(KEY).await.unwrap();
    let backend = e2b(&fake_e2b, 5);
    let handle = backend.create(&spec(true)).await.unwrap();
    backend.run(&handle, &run("print:ok")).await.unwrap();
    assert!(backend.run(&handle, &run("http500")).await.is_err());
    assert!(backend.delete(&handle).await.unwrap());
    let create = &fake_e2b.creates()[0];
    assert!(!create.body.to_string().contains(KEY));
    assert!(create.body.get("envVars").is_none() && create.body.get("env_vars").is_none());
    for run in fake_e2b.executes() {
        assert!(!run.body.to_string().contains(KEY));
        assert!(!run.headers.values().any(|v| v.contains(KEY)));
        assert_eq!(run.body["env_vars"], serde_json::Value::Null);
    }
    assert!(!format!("{backend:?}").contains(KEY));
    let failing = FakeE2b::start(KEY).await.unwrap();
    failing.fail_creates_with(500);
    let error = e2b(&failing, 5).create(&spec(false)).await.unwrap_err();
    assert!(!format!("{error} {error:?}").contains(KEY));

    let fake_os = FakeOpenSandbox::start(KEY).await.unwrap();
    let backend = opensandbox(&fake_os, 5);
    let handle = backend.create(&spec(true)).await.unwrap();
    backend.run(&handle, &run("print:ok")).await.unwrap();
    assert!(backend.run(&handle, &run("http500")).await.is_err());
    let create = &fake_os.creates()[0];
    assert!(!create.body.to_string().contains(KEY));
    assert!(create.body.get("env").is_none());
    for run in fake_os.runs() {
        assert!(!run.body.to_string().contains(KEY));
        assert!(!run.headers.values().any(|v| v.contains(KEY)));
    }
    assert!(!format!("{backend:?}").contains(KEY));
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        port
    };
    let unreachable = E2bBackend::new(E2bConfig {
        api_key: SecretValue::new(KEY),
        api_base: format!("http://127.0.0.1:{closed_port}"),
        template: "t".to_owned(),
        domain: "e2b.app".to_owned(),
        sandbox_url_template: None,
        allow_plain_http: true,
        request_timeout_secs: 5,
    });
    assert!(unreachable.create(&spec(false)).await.is_err());
    assert!(logs.text().contains("e2b call failed"), "{}", logs.text());
    assert!(!logs.text().contains(KEY), "{}", logs.text());
}

#[tokio::test]
async fn hosted_backend_failure_maps_to_runner_error_unavailable_not_a_hang() {
    let fake = FakeE2b::start(KEY).await.unwrap();
    let backend = e2b(&fake, 1);
    let handle = backend.create(&spec(false)).await.unwrap();
    assert_eq!(
        backend.run(&handle, &run("http500")).await.unwrap_err(),
        CodeSandboxError::Unavailable
    );
    let started = Instant::now();
    assert_eq!(
        backend.run(&handle, &run("hang")).await.unwrap_err(),
        CodeSandboxError::Unavailable
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    let wrong_key = E2bBackend::new(E2bConfig {
        api_key: SecretValue::new("not-the-key"),
        api_base: fake.api_base(),
        template: "t".to_owned(),
        domain: "e2b.app".to_owned(),
        sandbox_url_template: None,
        allow_plain_http: true,
        request_timeout_secs: 5,
    });
    assert!(matches!(
        wrong_key.create(&spec(false)).await,
        Err(CodeSandboxError::Rejected(_))
    ));
    let gone = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        E2bBackend::new(E2bConfig {
            api_key: SecretValue::new(KEY),
            api_base: format!("http://127.0.0.1:{port}"),
            template: "t".to_owned(),
            domain: "e2b.app".to_owned(),
            sandbox_url_template: None,
            allow_plain_http: true,
            request_timeout_secs: 5,
        })
    };
    assert_eq!(
        gone.create(&spec(false)).await.unwrap_err(),
        CodeSandboxError::Unavailable
    );
    let plain_refused = E2bBackend::new(E2bConfig {
        api_key: SecretValue::new(KEY),
        api_base: fake.api_base(),
        template: "t".to_owned(),
        domain: "e2b.app".to_owned(),
        sandbox_url_template: None,
        allow_plain_http: false,
        request_timeout_secs: 5,
    });
    assert_eq!(
        plain_refused.create(&spec(false)).await.unwrap_err(),
        CodeSandboxError::Unavailable
    );
    assert!(fake.creates().len() == 1);

    let runtime = CodeExecRuntime::new(
        CodeExecConfig {
            max_files: 4,
            max_file_bytes: 1024,
            max_timeout_secs: 30,
            max_concurrent: 2,
            local: None,
            e2b: Some(E2bConfig {
                api_key: SecretValue::new(KEY),
                api_base: fake.api_base(),
                template: "t".to_owned(),
                domain: "e2b.app".to_owned(),
                sandbox_url_template: Some(fake.sandbox_url_template()),
                allow_plain_http: true,
                request_timeout_secs: 1,
            }),
            opensandbox: None,
        },
        Resources {
            cpu_millis: 1000,
            memory_mib: 512,
            pids: 64,
            tmp_disk_mib: 64,
            max_lifetime: Duration::from_secs(60),
            idle_ttl: Duration::from_secs(60),
        },
    )
    .unwrap();
    let body = |code: &str| CodeExecBody {
        execution_id: Ulid::new().to_string(),
        org: litellm_domain::ids::OrgId::new(Ulid::new()),
        backend: "e2b".to_owned(),
        language: "python".to_owned(),
        code: code.to_owned(),
        files: Vec::new(),
        timeout_secs: 5,
        allow_network: false,
    };
    let started = Instant::now();
    let error = runtime.execute(&body("hang")).await.unwrap_err();
    assert!(matches!(error, ApiError::Unavailable(_)));
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(runtime.execute(&body("print:x")).await.unwrap().stdout, "x");
    let mut unknown = body("print:x");
    unknown.backend = "nope".to_owned();
    assert!(matches!(
        runtime.execute(&unknown).await.unwrap_err(),
        ApiError::BadRequest("backend_unavailable")
    ));
}

#[tokio::test]
async fn opensandbox_default_has_no_network_egress() {
    let fake = FakeOpenSandbox::start(KEY).await.unwrap();
    let backend = opensandbox(&fake, 10);
    let handle = backend.create(&spec(false)).await.unwrap();
    backend.delete(&handle).await.unwrap();
    let open = backend.create(&spec(true)).await.unwrap();
    backend.delete(&open).await.unwrap();
    let creates = fake.creates();
    let denied = &creates[0].body;
    assert_eq!(
        denied["networkPolicy"],
        serde_json::json!({"defaultAction": "deny", "egress": []})
    );
    assert_eq!(
        denied["resourceLimits"],
        serde_json::json!({"cpu": "1", "memory": "2Gi"})
    );
    assert!(creates[1].body.get("networkPolicy").is_none());

    let e2b_fake = FakeE2b::start(KEY).await.unwrap();
    let hosted = e2b(&e2b_fake, 10);
    hosted.create(&spec(false)).await.unwrap();
    hosted.create(&spec(true)).await.unwrap();
    let creates = e2b_fake.creates();
    assert_eq!(creates[0].body["allow_internet_access"], false);
    assert_eq!(creates[1].body["allow_internet_access"], true);
}

#[test]
fn output_cap_keeps_stdout_first_and_marks_every_cut_stream() {
    let (out, err, cut) = cap_output("a".repeat(100), "b".repeat(100));
    assert_eq!((out.len(), err.len(), cut), (100, 100, false));

    let (out, err, cut) = cap_output("a".repeat(MAX_OUTPUT_BYTES + 1), String::new());
    assert!(cut);
    assert_eq!(out.len(), MAX_OUTPUT_BYTES + TRUNCATION_MARKER.len());
    assert!(out.ends_with(TRUNCATION_MARKER));
    assert_eq!(err, TRUNCATION_MARKER);

    let (out, err, cut) = cap_output("a".repeat(MAX_OUTPUT_BYTES - 10), "b".repeat(100));
    assert!(cut);
    assert_eq!(out.len(), MAX_OUTPUT_BYTES - 10);
    assert_eq!(err, format!("{}{TRUNCATION_MARKER}", "b".repeat(10)));

    let (out, _, cut) = cap_output("é".repeat(MAX_OUTPUT_BYTES), String::new());
    assert!(cut);
    assert!(out.len() <= MAX_OUTPUT_BYTES + TRUNCATION_MARKER.len());
    assert!(out.ends_with(TRUNCATION_MARKER));
}

async fn serve_body_once(length: usize) -> Url {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let read = stream.read(&mut request).await.unwrap();
        assert!(read > 0);
        let head =
            format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n");
        stream.write_all(head.as_bytes()).await.ok();
        stream.write_all(&vec![b'z'; length]).await.ok();
    });
    url
}

#[tokio::test]
async fn hosted_http_reads_at_most_the_body_cap_and_says_so() {
    let http = HostedHttp::new(Duration::from_secs(20), true);
    let cap = 1024 * 1024;

    let url = serve_body_once(3 * cap).await;
    let reply = http
        .request(Method::GET, &url, &[], None, cap)
        .await
        .unwrap();
    assert!(reply.truncated);
    assert_eq!(reply.body.len(), cap);

    let url = serve_body_once(cap).await;
    let reply = http
        .request(Method::GET, &url, &[], None, cap)
        .await
        .unwrap();
    assert!(!reply.truncated);
    assert_eq!(reply.body.len(), cap);
}

mod local {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Duration;

    use litellm_domain::mcp::stdio::Resources;
    use litellm_sandbox_runner::backend::code_sandbox::{
        CodeRun, CodeSandbox, CodeSandboxError, CodeSandboxSpec, MAX_OUTPUT_BYTES,
        TRUNCATION_MARKER,
    };
    use litellm_sandbox_runner::code_exec::{
        LocalCodeConfig, LocalCodeSandbox, read_regular_capped,
    };
    use litellm_test_suite::dist_dir;
    use litellm_test_suite::runner_harness::fixture;

    fn sandbox(case: &str, allow_unenforced_egress: bool) -> (LocalCodeSandbox, PathBuf) {
        let root = dist_dir(case).unwrap();
        let backend = LocalCodeSandbox::new(
            LocalCodeConfig {
                work_root: root.join("code"),
                bin_dirs: vec![PathBuf::from("/bin"), PathBuf::from("/usr/bin")],
                helper_path: Some(PathBuf::from(fixture())),
                interpreters: BTreeMap::from([(
                    "sh".to_owned(),
                    vec!["sh".to_owned(), "-s".to_owned()],
                )]),
                allow_unenforced_egress,
            },
            Resources {
                cpu_millis: 1000,
                memory_mib: 512,
                pids: 256,
                tmp_disk_mib: 64,
                max_lifetime: Duration::from_secs(60),
                idle_ttl: Duration::from_secs(60),
            },
            8,
            1024 * 1024,
        )
        .unwrap();
        (backend, root.join("code"))
    }

    fn spec(files: Vec<(String, Vec<u8>)>) -> CodeSandboxSpec {
        CodeSandboxSpec {
            template: None,
            timeout: Duration::from_secs(30),
            allow_network: false,
            files,
        }
    }

    fn sh(code: &str) -> CodeRun {
        CodeRun {
            language: "sh".to_owned(),
            code: code.to_owned(),
            timeout: Duration::from_secs(30),
        }
    }

    #[tokio::test]
    async fn local_code_sandbox_refuses_to_run_unless_the_operator_accepted_the_missing_network_isolation()
     {
        let (backend, _) = sandbox("code_local_refusal", false);
        assert!(matches!(
            backend.create(&spec(Vec::new())).await,
            Err(CodeSandboxError::Unsupported(_))
        ));
    }

    #[tokio::test]
    async fn local_code_sandbox_mounts_skills_read_only_caps_output_and_cleans_up() {
        let (backend, root) = sandbox("code_local_run", true);
        let handle = backend
            .create(&spec(vec![(
                "tool/run.sh".to_owned(),
                b"echo from-skill".to_vec(),
            )]))
            .await
            .unwrap();
        let out = backend
            .run(
                &handle,
                &sh("sh ../skills/tool/run.sh; (echo x > ../skills/tool/run.sh) 2>/dev/null || echo read-only; \
                     (echo y > ../skills/new.txt) 2>/dev/null || echo no-new-skill-files; env | sort"),
            )
            .await
            .unwrap();
        assert!(
            out.stdout
                .starts_with("from-skill\nread-only\nno-new-skill-files\n"),
            "{}",
            out.stdout
        );
        let env_lines: Vec<&str> = out.stdout.lines().skip(3).collect();
        assert!(
            env_lines.iter().all(|l| {
                [
                    "PATH=",
                    "HOME=",
                    "TMPDIR=",
                    "LITELLM_SKILLS_DIR=",
                    "PWD=",
                    "SHLVL=",
                    "_=",
                    "OLDPWD=",
                    "__CF_USER_TEXT_ENCODING=",
                ]
                .iter()
                .any(|p| l.starts_with(p))
            }),
            "{env_lines:?}"
        );
        assert_eq!(out.error, None);
        let big = backend
            .run(&handle, &sh("head -c 11534336 /dev/zero | tr '\\0' x"))
            .await
            .unwrap();
        assert!(big.truncated);
        assert!(big.stdout.ends_with(TRUNCATION_MARKER));
        assert_eq!(big.stdout.len(), MAX_OUTPUT_BYTES + TRUNCATION_MARKER.len());
        let failing = backend.run(&handle, &sh("exit 7")).await.unwrap();
        assert_eq!(
            failing.error,
            Some(("ExitCode".to_owned(), "exit code 7".to_owned()))
        );
        let unknown = CodeRun {
            language: "ruby".to_owned(),
            ..sh("puts 1")
        };
        assert!(matches!(
            backend.run(&handle, &unknown).await,
            Err(CodeSandboxError::Unsupported(_))
        ));
        assert!(backend.delete(&handle).await.unwrap());
        assert!(!backend.delete(&handle).await.unwrap());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
        let traversal = backend
            .create(&spec(vec![("../escape.txt".to_owned(), b"x".to_vec())]))
            .await;
        assert!(matches!(traversal, Err(CodeSandboxError::Rejected(_))));
    }

    #[tokio::test]
    async fn local_code_sandbox_returns_only_regular_files_within_the_size_cap() {
        let (backend, _) = sandbox("code_local_files", true);
        let handle = backend.create(&spec(Vec::new())).await.unwrap();
        let out = backend
            .run(
                &handle,
                &sh(
                    "head -c 1048576 /dev/zero > exact; head -c 1048577 /dev/zero > over; \
                     echo hi > small; ln -s /etc/hosts link; ln -s small alias",
                ),
            )
            .await
            .unwrap();
        let mut names: Vec<&str> = out.files.iter().map(|(n, _)| n.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["exact", "small"]);
        assert_eq!(out.files_refused, ["over"]);
    }

    #[tokio::test]
    async fn local_code_sandbox_returns_at_most_the_configured_number_of_files() {
        let (backend, _) = sandbox("code_local_file_count", true);
        let handle = backend.create(&spec(Vec::new())).await.unwrap();
        let out = backend
            .run(
                &handle,
                &sh("for n in 1 2 3 4 5 6 7 8 9 10; do echo $n > f$n; done"),
            )
            .await
            .unwrap();
        assert_eq!(out.files.len(), 8);
        assert_eq!(out.files_refused.len(), 2);
    }

    #[test]
    fn read_regular_capped_refuses_symlinks_directories_and_files_over_the_cap() {
        let dir = dist_dir("code_local_read_capped").unwrap();
        let exact = dir.join("exact");
        let over = dir.join("over");
        std::fs::write(&exact, [b'x'; 10]).unwrap();
        std::fs::write(&over, [b'x'; 11]).unwrap();
        std::os::unix::fs::symlink(&exact, dir.join("link")).unwrap();
        std::fs::create_dir(dir.join("sub")).unwrap();
        assert_eq!(read_regular_capped(&exact, 10), Some(vec![b'x'; 10]));
        assert_eq!(read_regular_capped(&over, 10), None);
        assert_eq!(read_regular_capped(&dir.join("link"), 10), None);
        assert_eq!(read_regular_capped(&dir.join("sub"), 10), None);
        assert_eq!(read_regular_capped(&dir.join("missing"), 10), None);
    }
}
