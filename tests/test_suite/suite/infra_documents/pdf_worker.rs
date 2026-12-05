//! The PDF worker child (plan P9 Task 16, design §8.23.8): the real worker program parses real
//! PDFs, and stand-in programs under `/bin/sh` show what the wrapper and the parent do with a child
//! that hangs, burns CPU, crashes, answers garbage or starts processes of its own. The sandbox the
//! worker applies to itself (landlock, Linux only) is checked through `--check-sandbox`.
//!
//! The real worker binary must be built first: `cargo build --profile release-fast -p
//! litellm-infra-documents --bin litellm-pdf-worker`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::ids::OrgId;
use litellm_infra_documents::{
    Enforcement, PdfTextExtractor, PdfWorker, SANDBOX_REFUSED_EXIT, SandboxMode,
};
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};
use tokio::sync::Semaphore;
use ulid::Ulid;

use super::body;
use super::pdf::pdf;
use crate::support::bounded;

fn limits(owner: Option<OrgId>, timeout: Duration) -> PdfLimits {
    PdfLimits {
        owner,
        max_bytes: 64 * 1024 * 1024,
        max_pages: 100,
        max_chars: 100_000,
        timeout,
    }
}

fn real_worker() -> PdfWorker {
    // Next to this test executable (`<target>/release-fast/deps/test_suite-<hash>`), where the build
    // of the workspace put it whatever the target directory is.
    let exe = std::env::current_exe().unwrap();
    let program = exe
        .parent()
        .and_then(std::path::Path::parent)
        .unwrap()
        .join("litellm-pdf-worker");
    assert!(
        program.exists(),
        "build the worker first: cargo build --profile release-fast -p litellm-infra-documents --bin litellm-pdf-worker"
    );
    PdfWorker {
        program,
        args: Vec::new(),
        memory_limit_kib: 2 * 1024 * 1024,
        cpu_seconds: 20,
        sandbox: SandboxMode::Required,
    }
}

fn shell(script: &str) -> PdfWorker {
    PdfWorker {
        program: PathBuf::from("/bin/sh"),
        args: vec!["-c".to_owned(), script.to_owned()],
        memory_limit_kib: 2 * 1024 * 1024,
        cpu_seconds: 7,
        sandbox: SandboxMode::Required,
    }
}

async fn run(
    extractor: &PdfTextExtractor,
    bytes: Vec<u8>,
    limits: PdfLimits,
) -> Result<String, DocError> {
    extractor.extract_text(body(bytes), limits).await
}

#[tokio::test]
async fn the_real_worker_parses_pdfs_and_reports_the_same_errors_as_in_process() {
    bounded(async {
        let extractor = PdfTextExtractor::new(2, 2).with_worker(real_worker());
        let slow = Duration::from_secs(30);
        let text = run(
            &extractor,
            pdf(&["First page", "Second page"]),
            limits(None, slow),
        )
        .await
        .unwrap();
        assert!(text.find("First page").unwrap() < text.find("Second page").unwrap());
        assert_eq!(
            run(&extractor, b"not a pdf".to_vec(), limits(None, slow)).await,
            Err(DocError::Malformed)
        );
        let two_pages = PdfLimits {
            max_pages: 2,
            ..limits(None, slow)
        };
        assert_eq!(
            run(&extractor, pdf(&["a", "b", "c"]), two_pages).await,
            Err(DocError::TooManyPages)
        );
        let short = PdfLimits {
            max_chars: 5,
            ..limits(None, slow)
        };
        assert_eq!(
            run(&extractor, pdf(&["a long line of text"]), short).await,
            Err(DocError::TextTooLong)
        );
    })
    .await;
}

#[tokio::test]
async fn the_child_is_killed_when_the_time_is_up() {
    bounded(async {
        let dir = litellm_test_suite::workspace_root()
            .join("dist")
            .join(format!("pdf_worker_{}", Ulid::new()));
        std::fs::create_dir_all(&dir).unwrap();
        let pid_file = dir.join("pid");
        let script = format!("echo $$ > {}; exec sleep 30", pid_file.display());
        let extractor = PdfTextExtractor::new(2, 2).with_worker(shell(&script));
        let started = Instant::now();
        let result = run(
            &extractor,
            pdf(&["Hello"]),
            limits(None, Duration::from_millis(900)),
        )
        .await;
        assert_eq!(result, Err(DocError::Timeout));
        assert!(started.elapsed() < Duration::from_secs(10));
        let pid = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .to_owned();
        let mut alive = true;
        for _ in 0..30 {
            alive = std::process::Command::new("kill")
                .args(["-0", &pid])
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|status| status.success());
            if !alive {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(!alive, "the child {pid} is gone after the timeout");
        std::fs::remove_dir_all(&dir).unwrap();
    })
    .await;
}

#[tokio::test]
async fn the_child_gets_the_cpu_limit_an_empty_environment_and_the_root_directory() {
    bounded(async {
        let report =
            shell("printf '{\"ok\":\"%s|%s|%s\"}' \"$(ulimit -t)\" \"${HOME:-none}\" \"$(pwd)\"");
        let extractor = PdfTextExtractor::new(2, 2).with_worker(report);
        let out = run(
            &extractor,
            pdf(&["Hello"]),
            limits(None, Duration::from_secs(20)),
        )
        .await
        .unwrap();
        assert_eq!(out, "7|none|/");
    })
    .await;
}

#[tokio::test]
async fn a_child_that_burns_cpu_is_stopped_by_the_cpu_limit_before_the_timeout() {
    bounded(async {
        let mut spinner = shell("while :; do :; done");
        spinner.cpu_seconds = 1;
        let extractor = PdfTextExtractor::new(2, 2).with_worker(spinner);
        let started = Instant::now();
        let result = run(
            &extractor,
            pdf(&["Hello"]),
            limits(None, Duration::from_secs(60)),
        )
        .await;
        assert_eq!(
            result,
            Err(DocError::Failed),
            "killed by the limit, not by the clock"
        );
        assert!(started.elapsed() < Duration::from_secs(50));
    })
    .await;
}

#[tokio::test]
async fn a_child_that_crashes_or_answers_garbage_is_a_failure() {
    bounded(async {
        for script in ["echo garbage", "exit 3", "printf '{\"ok\":'", "kill -9 $$"] {
            let extractor = PdfTextExtractor::new(2, 2).with_worker(shell(script));
            let result = run(
                &extractor,
                pdf(&["Hello"]),
                limits(None, Duration::from_secs(20)),
            )
            .await;
            assert_eq!(result, Err(DocError::Failed), "{script}");
        }
        let missing = PdfWorker {
            program: PathBuf::from("/nonexistent/worker"),
            args: Vec::new(),
            memory_limit_kib: 1024 * 1024,
            cpu_seconds: 5,
            sandbox: SandboxMode::Required,
        };
        let extractor = PdfTextExtractor::new(2, 2).with_worker(missing);
        assert_eq!(
            run(
                &extractor,
                pdf(&["Hello"]),
                limits(None, Duration::from_secs(20))
            )
            .await,
            Err(DocError::Failed)
        );
    })
    .await;
}

#[tokio::test]
async fn one_organization_cannot_take_every_slot() {
    bounded(async {
        let org_a = Some(OrgId::new(Ulid::new()));
        let org_b = Some(OrgId::new(Ulid::new()));
        let slow = "sleep 3; printf '{\"ok\":\"done\"}'";
        let extractor = Arc::new(PdfTextExtractor::new(4, 1).with_worker(shell(slow)));
        let first = {
            let extractor = Arc::clone(&extractor);
            tokio::spawn(async move {
                run(
                    &extractor,
                    pdf(&["x"]),
                    limits(org_a, Duration::from_secs(20)),
                )
                .await
            })
        };
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(
            run(
                &extractor,
                pdf(&["x"]),
                limits(org_a, Duration::from_millis(900))
            )
            .await,
            Err(DocError::Busy),
            "the same organization has used its slot"
        );
        assert_eq!(
            run(
                &extractor,
                pdf(&["x"]),
                limits(org_b, Duration::from_secs(4))
            )
            .await,
            Ok("done".to_owned()),
            "another organization still has one"
        );
        assert_eq!(first.await.unwrap(), Ok("done".to_owned()));
    })
    .await;
}

#[tokio::test]
async fn the_global_limit_holds_across_organizations() {
    bounded(async {
        let slow = "sleep 3; printf '{\"ok\":\"done\"}'";
        let extractor = Arc::new(PdfTextExtractor::new(1, 4).with_worker(shell(slow)));
        let first = {
            let extractor = Arc::clone(&extractor);
            tokio::spawn(async move {
                run(
                    &extractor,
                    pdf(&["x"]),
                    limits(Some(OrgId::new(Ulid::new())), Duration::from_secs(20)),
                )
                .await
            })
        };
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(
            run(
                &extractor,
                pdf(&["x"]),
                limits(Some(OrgId::new(Ulid::new())), Duration::from_millis(900))
            )
            .await,
            Err(DocError::Busy)
        );
        assert_eq!(first.await.unwrap(), Ok("done".to_owned()));
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_the_parse_kills_the_child_and_returns_the_permits_only_after_it_is_gone() {
    bounded(async {
        let dir = litellm_test_suite::workspace_root()
            .join("dist")
            .join(format!("pdf_worker_drop_{}", Ulid::new()));
        std::fs::create_dir_all(&dir).unwrap();
        let pid_file = dir.join("pid");
        let marker = dir.join("started");
        let script = format!(
            "if [ -e {m} ]; then printf '{{\"ok\":\"done\"}}'; else echo $$ > {p}; : > {m}; exec sleep 30; fi",
            m = marker.display(),
            p = pid_file.display()
        );
        let global = Arc::new(Semaphore::new(1));
        let extractor = Arc::new(
            PdfTextExtractor::with_permits(Arc::clone(&global), 1).with_worker(shell(&script)),
        );
        let org = Some(OrgId::new(Ulid::new()));
        let first = {
            let extractor = Arc::clone(&extractor);
            tokio::spawn(async move {
                run(&extractor, pdf(&["x"]), limits(org, Duration::from_secs(60))).await
            })
        };
        for _ in 0..100 {
            if marker.exists() && global.available_permits() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let pid = std::fs::read_to_string(&pid_file).unwrap().trim().to_owned();
        assert!(child_alive(&pid), "the child runs while the parse is awaited");
        first.abort();
        let mut returned = false;
        for _ in 0..10_000 {
            if global.available_permits() == 1 {
                returned = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(returned, "the permits come back after the parse is dropped");
        assert!(!child_alive(&pid), "the child {pid} is gone when its permits are back");
        assert!(first.await.unwrap_err().is_cancelled());
        assert_eq!(
            run(&extractor, pdf(&["x"]), limits(org, Duration::from_secs(20))).await,
            Ok("done".to_owned()),
            "the organization has its slot again"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    })
    .await;
}

fn child_alive(pid: &str) -> bool {
    std::process::Command::new("kill")
        .args(["-0", pid])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

#[tokio::test]
async fn a_timed_out_child_is_killed_with_every_process_it_started() {
    bounded(async {
        let dir = litellm_test_suite::workspace_root()
            .join("dist")
            .join(format!("pdf_worker_group_{}", Ulid::new()));
        std::fs::create_dir_all(&dir).unwrap();
        let pid_file = dir.join("pid");
        let grandchild_file = dir.join("grandchild");
        let script = format!(
            "sleep 30 & echo $! > {g}; echo $$ > {p}; wait",
            g = grandchild_file.display(),
            p = pid_file.display()
        );
        let extractor = PdfTextExtractor::new(2, 2).with_worker(shell(&script));
        let result = run(
            &extractor,
            pdf(&["Hello"]),
            limits(None, Duration::from_millis(900)),
        )
        .await;
        assert_eq!(result, Err(DocError::Timeout));
        for file in [&pid_file, &grandchild_file] {
            let pid = std::fs::read_to_string(file).unwrap().trim().to_owned();
            let mut alive = true;
            for _ in 0..30 {
                alive = child_alive(&pid);
                if !alive {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            assert!(
                !alive,
                "{} ({pid}) is gone after the timeout",
                file.display()
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    })
    .await;
}

#[tokio::test]
async fn the_worker_is_told_the_sandbox_mode_of_the_configuration() {
    bounded(async {
        for (mode, flag) in [
            (SandboxMode::Required, "required"),
            (SandboxMode::BestEffort, "best_effort"),
        ] {
            let mut echo = shell("printf '{\"ok\":\"%s\"}' \"$*\"");
            echo.sandbox = mode;
            let extractor = PdfTextExtractor::new(2, 2).with_worker(echo);
            let out = run(
                &extractor,
                pdf(&["Hello"]),
                limits(None, Duration::from_secs(20)),
            )
            .await
            .unwrap();
            assert!(out.ends_with(&format!("--sandbox {flag}")), "{out}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_worker_that_refuses_to_run_without_its_sandbox_is_a_failure() {
    bounded(async {
        let refusing = shell(&format!("exit {SANDBOX_REFUSED_EXIT}"));
        let extractor = PdfTextExtractor::new(2, 2).with_worker(refusing);
        assert_eq!(
            run(
                &extractor,
                pdf(&["Hello"]),
                limits(None, Duration::from_secs(20))
            )
            .await,
            Err(DocError::Failed)
        );
    })
    .await;
}

#[test]
fn a_required_sandbox_refuses_only_when_nothing_is_enforced() {
    assert!(!SandboxMode::Required.admits(Enforcement::None));
    assert!(SandboxMode::Required.admits(Enforcement::Partial));
    assert!(SandboxMode::Required.admits(Enforcement::Full));
    for enforcement in [Enforcement::None, Enforcement::Partial, Enforcement::Full] {
        assert!(SandboxMode::BestEffort.admits(enforcement));
    }
    for mode in [SandboxMode::Required, SandboxMode::BestEffort] {
        assert_eq!(SandboxMode::from_flag(mode.flag()), Some(mode));
    }
    assert_eq!(SandboxMode::from_flag("off"), None);
    assert_eq!(SandboxMode::from_flag(""), None);
}

/// Runs the real worker program the way the parent does (empty environment, `/` as the working
/// directory) with `args` and nothing on stdin.
fn worker_output(args: &[&str]) -> std::process::Output {
    std::process::Command::new(real_worker().program)
        .args(args)
        .env_clear()
        .current_dir("/")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap()
}

#[test]
fn the_worker_program_refuses_a_repeated_value_flag_before_reading_anything() {
    for args in [
        [
            "--max-pages",
            "1000",
            "--max-pages",
            "1",
            "--max-chars",
            "1",
        ],
        [
            "--max-chars",
            "1000",
            "--max-pages",
            "1",
            "--max-chars",
            "1",
        ],
        [
            "--sandbox",
            "best_effort",
            "--max-pages",
            "1",
            "--sandbox",
            "required",
        ],
    ] {
        let out = worker_output(&args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
    }
    let out = worker_output(&[
        "--check-sandbox",
        "--sandbox",
        "best_effort",
        "--sandbox",
        "required",
    ]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
}

/// `PdfWorker::args` go ahead of the flags the parent derives from the call's limits and the
/// sandbox mode; an argument that names a limit or the sandbox again fails the parse instead of
/// loosening it.
#[tokio::test]
async fn worker_args_that_repeat_a_fixed_flag_fail_the_parse_instead_of_loosening_it() {
    bounded(async {
        let tight = PdfLimits {
            max_pages: 2,
            max_chars: 5,
            ..limits(None, Duration::from_secs(30))
        };
        for args in [
            ["--max-pages", "1000"],
            ["--max-chars", "100000000"],
            ["--sandbox", "best_effort"],
        ] {
            let mut worker = real_worker();
            worker.args = args.map(str::to_owned).to_vec();
            let extractor = PdfTextExtractor::new(2, 2).with_worker(worker);
            assert_eq!(
                run(&extractor, pdf(&["a long line", "b", "c"]), tight).await,
                Err(DocError::Failed),
                "{args:?}"
            );
        }
    })
    .await;
}

#[test]
fn the_worker_program_refuses_an_unknown_sandbox_flag_before_reading_anything() {
    let out = worker_output(&["--max-pages", "1", "--max-chars", "1", "--sandbox", "off"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
}

#[cfg(target_os = "macos")]
#[test]
fn on_macos_the_worker_runs_without_a_sandbox_even_when_one_is_required() {
    let out = worker_output(&["--check-sandbox", "--sandbox", "required"]);
    assert!(out.status.success(), "{:?}", out.status);
    let report: litellm_infra_documents::SandboxReport =
        serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report.enforcement, Enforcement::None);
    assert!(!report.read_denied);
    assert!(!report.write_denied);
    assert!(!report.connect_denied);
}

#[cfg(target_os = "linux")]
#[test]
fn on_linux_the_sandboxed_worker_cannot_read_write_or_connect_and_refuses_without_landlock() {
    let out = worker_output(&["--check-sandbox", "--sandbox", "best_effort"]);
    assert!(out.status.success(), "{:?}", out.status);
    let report: litellm_infra_documents::SandboxReport =
        serde_json::from_slice(&out.stdout).unwrap();
    if report.enforcement == Enforcement::None {
        // A kernel without landlock: the default mode refuses before doing anything.
        let required = worker_output(&["--check-sandbox"]);
        assert_eq!(
            required.status.code(),
            Some(i32::from(SANDBOX_REFUSED_EXIT))
        );
        assert!(required.stdout.is_empty());
        let parse = worker_output(&["--max-pages", "1", "--max-chars", "1"]);
        assert_eq!(parse.status.code(), Some(i32::from(SANDBOX_REFUSED_EXIT)));
        assert!(parse.stdout.is_empty());
        return;
    }
    assert!(report.read_denied, "{report:?}");
    assert!(report.write_denied, "{report:?}");
    if report.enforcement == Enforcement::Full {
        assert!(report.connect_denied, "{report:?}");
    }
    let required = worker_output(&["--check-sandbox"]);
    assert!(required.status.success(), "{:?}", required.status);
}
