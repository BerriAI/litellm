use std::path::{Path, PathBuf};

use ::xtask::repo::{FileSet, list_files};
use ::xtask::zero_python::{HitRule, classify_path, is_script_like, scan, scan_content};

#[rstest::rstest]
#[case("litellm/main.py", "py")]
#[case("notebooks/a.IPYNB", "ipynb")]
#[case("stubs/x.pyi", "pyi")]
fn python_extensions_are_detected(#[case] p: &str, #[case] ext: &str) {
    assert_eq!(
        classify_path(Path::new(p)),
        Some(HitRule::Extension(ext.into()))
    );
}

#[rstest::rstest]
#[case("pyproject.toml")]
#[case("a/b/poetry.lock")]
#[case("Pipfile")]
#[case("tox.ini")]
#[case("deep/dir/.python-version")]
#[case("uv.lock")]
#[case("setup.cfg")]
fn python_tool_files_are_detected(#[case] p: &str) {
    assert!(matches!(
        classify_path(Path::new(p)),
        Some(HitRule::FileName(_))
    ));
}

#[rstest::rstest]
#[case("requirements.txt")]
#[case("requirements-dev.txt")]
#[case("docs/x/REQUIREMENTS.TXT")]
fn name_variants_are_detected(#[case] p: &str) {
    assert_eq!(classify_path(Path::new(p)), Some(HitRule::RequirementsTxt));
}

#[test]
fn rust_and_docs_files_are_clean() {
    for p in [
        "Cargo.toml",
        "crates/domain/src/lib.rs",
        "docs/adrs/adr_001_x.md",
        "LICENSE",
    ] {
        assert_eq!(classify_path(Path::new(p)), None, "{p}");
    }
}

#[test]
fn script_invocations_are_detected() {
    let hits = scan_content(
        Path::new(".githooks/pre-commit"),
        "#!/bin/sh\nset -e\npython3 tools/sync.py\n",
    );
    assert_eq!(hits, vec![HitRule::ScriptInvokesPython { line: 3 }]);
    assert!(scan_content(Path::new("ci/build.sh"), "cargo build\n").is_empty());
}

#[rstest::rstest]
#[case("pip install x")]
#[case("  uv sync")]
#[case("uvx ruff check")]
#[case("cd x && python -m venv .venv")]
#[case("cargo build | python3 filter")]
#[case("FOO=1 exec python3.11 run")]
#[case("if pip3 --version; then")]
#[case("out=$(python3 -c 1)")]
#[case("./.venv/bin/python run")]
fn python_in_command_position_is_detected(#[case] line: &str) {
    let hits = scan_content(Path::new("ci/run.sh"), &format!("{line}\n"));
    assert_eq!(
        hits,
        vec![HitRule::ScriptInvokesPython { line: 1 }],
        "{line}"
    );
}

#[rstest::rstest]
#[case("# python3 is not used here")]
#[case("echo \"call python3 later; pip too\"")]
#[case("To use python or uv, see the docs")]
#[case("printf '%s' \"$subject\" | grep -Eq \"$PATTERN\"")]
#[case("cargo run -p xtask -- zero-python")]
#[case("pythonic_helper --flag")]
fn prose_and_quoted_words_are_not_hits(#[case] line: &str) {
    let hits = scan_content(Path::new("ci/run.sh"), &format!("{line}\n"));
    assert!(hits.is_empty(), "{line}: {hits:?}");
}

#[test]
fn yaml_run_steps_are_checked() {
    let yaml = "jobs:\n  a:\n    steps:\n      - name: Install uv\n      - run: pip install x\n";
    let hits = scan_content(Path::new(".github/workflows/ci.yml"), yaml);
    assert_eq!(hits, vec![HitRule::ScriptInvokesPython { line: 5 }]);
}

#[test]
fn script_like_files_are_recognised() {
    let p = |s: &str, head: &[u8]| is_script_like(Path::new(s), head);
    assert!(p(".githooks/commit-msg", b""));
    assert!(p("ci/build.sh", b""));
    assert!(p("crates/x/build.rs", b""));
    assert!(p("Makefile", b""));
    assert!(p("docker/Dockerfile.prod", b""));
    assert!(p("a/b.YAML", b""));
    assert!(p("bin/sync", b"#!/usr/bin/env bash\n"));
    assert!(!p("bin/sync", b"plain text"));
    assert!(!p("src/lib.rs", b"#!/not/a/script/here"));
    assert!(!p("docs/readme.md", b"#!/bin/sh"));
}

#[test]
fn shebang_scripts_are_detected() {
    let dir = litellm_test_suite::dist_dir("zero_python_shebang").unwrap();
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    std::fs::write(dir.join("bin/sync"), "#!/usr/bin/env python3\nprint(1)\n").unwrap();
    let hits = scan(&dir, &[PathBuf::from("bin/sync")]).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].reasons, vec![HitRule::Shebang]);
}

#[test]
fn one_finding_per_file_even_with_several_reasons() {
    let dir = litellm_test_suite::dist_dir("zero_python_one_per_file").unwrap();
    std::fs::create_dir_all(dir.join(".githooks")).unwrap();
    std::fs::write(
        dir.join("run.sh"),
        "#!/usr/bin/env python3\npip install x\n",
    )
    .unwrap();
    std::fs::write(dir.join("a.py"), "# python\n").unwrap();
    std::fs::write(dir.join(".githooks/b.py"), "#!/bin/sh\npython3 x\n").unwrap();
    let files = [
        PathBuf::from("run.sh"),
        PathBuf::from("a.py"),
        PathBuf::from(".githooks/b.py"),
    ];
    let hits = scan(&dir, &files).unwrap();
    assert_eq!(hits.len(), 3);
    assert_eq!(
        hits[0].reasons,
        vec![HitRule::Shebang, HitRule::ScriptInvokesPython { line: 2 }]
    );
    assert_eq!(hits[1].reasons, vec![HitRule::Extension("py".into())]);
    assert_eq!(
        hits[2].reasons,
        vec![
            HitRule::Extension("py".into()),
            HitRule::ScriptInvokesPython { line: 2 }
        ]
    );
}

#[test]
fn dockerfile_run_and_exec_forms_are_detected() {
    let dir = litellm_test_suite::dist_dir("zero_python_dockerfile").unwrap();
    std::fs::write(
        dir.join("Dockerfile"),
        "FROM scratch\nRUN pip install x\nCMD [\"python\", \"app.py\"]\nENTRYPOINT [\"python3\"]\nrun cargo build\n",
    )
    .unwrap();
    let hits = scan(&dir, &[PathBuf::from("Dockerfile")]).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].reasons,
        vec![
            HitRule::ScriptInvokesPython { line: 2 },
            HitRule::ScriptInvokesPython { line: 3 },
            HitRule::ScriptInvokesPython { line: 4 },
        ]
    );
}

#[rstest::rstest]
#[case("elif python3 -c 1; then")]
#[case("while pip3 --version; do")]
#[case("until python x; do")]
#[case("ls | xargs python x")]
#[case("@python x")]
#[case("-pip install x")]
#[case("+uv sync")]
#[case("sudo -E python x")]
#[case("env -i python x")]
#[case("env -i FOO=1 python x")]
fn extended_command_position_forms_are_detected(#[case] line: &str) {
    let hits = scan_content(Path::new("Makefile"), &format!("{line}\n"));
    assert_eq!(
        hits,
        vec![HitRule::ScriptInvokesPython { line: 1 }],
        "{line}"
    );
}

#[test]
fn unreadable_files_are_errors_not_skips() {
    let dir = litellm_test_suite::dist_dir("zero_python_missing").unwrap();
    let err = scan(&dir, &[PathBuf::from("gone.txt")]).unwrap_err();
    assert!(matches!(err, ::xtask::XtaskError::Io(_)), "{err:?}");
}

#[test]
fn clean_script_files_produce_no_hits() {
    let dir = litellm_test_suite::dist_dir("zero_python_clean").unwrap();
    std::fs::write(dir.join("ok.sh"), "#!/bin/sh\ncargo build\n").unwrap();
    std::fs::write(dir.join("data.bin"), [0u8, 159, 146, 150]).unwrap();
    let files = [PathBuf::from("ok.sh"), PathBuf::from("data.bin")];
    assert!(scan(&dir, &files).unwrap().is_empty());
}

fn git(dir: &Path, args: &[&str]) {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn staged_and_tracked_file_sets_come_from_git() {
    let dir = litellm_test_suite::dist_dir("zero_python_git").unwrap();
    git(&dir, &["init", "--quiet"]);
    std::fs::write(dir.join("staged.rs"), "fn main() {}\n").unwrap();
    std::fs::write(dir.join("untracked.sh"), "#!/bin/sh\n").unwrap();
    git(&dir, &["add", "staged.rs"]);

    let staged = list_files(&dir, FileSet::Staged).unwrap();
    assert_eq!(staged, vec![PathBuf::from("staged.rs")]);

    let mut tracked = list_files(&dir, FileSet::Tracked).unwrap();
    tracked.sort();
    assert_eq!(
        tracked,
        vec![PathBuf::from("staged.rs"), PathBuf::from("untracked.sh")]
    );
}

#[test]
fn tracked_files_deleted_from_the_worktree_are_skipped() {
    let dir = litellm_test_suite::dist_dir("zero_python_deleted").unwrap();
    git(&dir, &["init", "--quiet"]);
    std::fs::write(dir.join("kept.sh"), "#!/bin/sh\ncargo build\n").unwrap();
    std::fs::write(dir.join("removed.sh"), "#!/bin/sh\n").unwrap();
    git(&dir, &["add", "kept.sh", "removed.sh"]);
    std::fs::remove_file(dir.join("removed.sh")).unwrap();

    let tracked = list_files(&dir, FileSet::Tracked).unwrap();
    assert_eq!(tracked, vec![PathBuf::from("kept.sh")]);
    assert!(scan(&dir, &tracked).unwrap().is_empty());
}

#[rstest::rstest]
#[case("tools/run.bash")]
#[case("tools/run.zsh")]
#[case("tests/hooks.bats")]
#[case("TOOLS/RUN.BASH")]
fn shell_dialect_files_are_script_like(#[case] p: &str) {
    assert!(is_script_like(Path::new(p), b""));
    let hits = scan_content(Path::new(p), "set -e\npython3 x\n");
    assert_eq!(hits, vec![HitRule::ScriptInvokesPython { line: 2 }]);
}

#[test]
fn git_failure_is_reported_with_status() {
    let dir = litellm_test_suite::dist_dir("zero_python_not_a_repo").unwrap();
    let err = list_files(&dir.join("missing"), FileSet::Tracked).unwrap_err();
    assert!(matches!(err, ::xtask::XtaskError::Git { .. }), "{err:?}");
}

#[test]
fn workspace_root_is_resolved_via_cargo_metadata() {
    let root = ::xtask::repo::workspace_root().unwrap();
    assert_eq!(
        root.canonicalize().unwrap(),
        litellm_test_suite::workspace_root().canonicalize().unwrap()
    );
}

#[test]
fn repository_has_no_python() {
    let root = litellm_test_suite::workspace_root();
    let files = list_files(&root, FileSet::Tracked).unwrap();
    assert!(!files.is_empty());
    assert_eq!(scan(&root, &files).unwrap(), vec![]);
}
