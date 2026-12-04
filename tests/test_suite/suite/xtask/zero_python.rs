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

mod image_scan {
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use ::xtask::zero_python::{HitRule, scan_image};
    use litellm_test_suite::dist_dir;
    use serde_json::json;

    const FILE: u8 = b'0';
    const DIR: u8 = b'5';
    const SYMLINK: u8 = b'2';
    const PAX: u8 = b'x';

    /// One ustar header (POSIX.1-1988 field layout, checksum over the header with the checksum
    /// field read as spaces).
    fn header(name: &str, typeflag: u8, size: usize, mode: u32) -> [u8; 512] {
        let mut block = [0u8; 512];
        block[..name.len()].copy_from_slice(name.as_bytes());
        block[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
        block[108..116].copy_from_slice(b"0000000\0");
        block[116..124].copy_from_slice(b"0000000\0");
        block[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
        block[136..148].copy_from_slice(b"00000000000\0");
        block[148..156].copy_from_slice(b"        ");
        block[156] = typeflag;
        block[257..263].copy_from_slice(b"ustar\0");
        block[263..265].copy_from_slice(b"00");
        let sum: u32 = block.iter().map(|b| u32::from(*b)).sum();
        block[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        block
    }

    fn tar(entries: &[(&str, u8, u32, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, typeflag, mode, data) in entries {
            out.extend_from_slice(&header(name, *typeflag, data.len(), *mode));
            out.extend_from_slice(data);
            out.resize(out.len().div_ceil(512) * 512, 0);
        }
        out.extend_from_slice(&[0u8; 1024]);
        out
    }

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    /// A `docker save` archive: layers named `l<N>/layer.tar`, `manifest.json` last.
    fn docker_image(case: &str, layers: &[Vec<u8>]) -> PathBuf {
        let names: Vec<String> = (0..layers.len())
            .map(|i| format!("l{i}/layer.tar"))
            .collect();
        let manifest = json!([{"Config": "c.json", "Layers": names}]).to_string();
        let mut entries: Vec<(&str, u8, u32, &[u8])> = names
            .iter()
            .zip(layers)
            .map(|(name, bytes)| (name.as_str(), FILE, 0o644, bytes.as_slice()))
            .collect();
        entries.push(("manifest.json", FILE, 0o644, manifest.as_bytes()));
        let path = dist_dir(case).unwrap().join("image.tar");
        std::fs::write(&path, tar(&entries)).unwrap();
        path
    }

    fn reasons(path: &Path) -> Vec<(String, HitRule)> {
        scan_image(path)
            .unwrap()
            .into_iter()
            .map(|hit| (hit.path, hit.reason))
            .collect()
    }

    const ELF: &[u8] = b"\x7fELF\x02\x01\x01 not python";

    #[test]
    fn image_with_python_is_rejected() {
        let layer = tar(&[
            ("usr/bin/litellm-server", FILE, 0o755, ELF),
            ("./usr/bin/python3.12", FILE, 0o755, ELF),
            ("usr/bin/pip", SYMLINK, 0o777, b""),
            ("app/tool.py", FILE, 0o644, b"print()"),
        ]);
        let found = reasons(&docker_image("zero_python_image_python", &[layer]));
        assert_eq!(
            found,
            [
                (
                    "app/tool.py".to_owned(),
                    HitRule::Extension("py".to_owned())
                ),
                (
                    "usr/bin/pip".to_owned(),
                    HitRule::Interpreter("pip".to_owned())
                ),
                (
                    "usr/bin/python3.12".to_owned(),
                    HitRule::Interpreter("python3.12".to_owned())
                ),
            ]
        );
    }

    #[test]
    fn image_with_python_shebang_script_is_rejected() {
        let layer = tar(&[
            (
                "usr/local/bin/tool",
                FILE,
                0o755,
                b"#!/usr/bin/env python3\nprint()\n",
            ),
            (
                "usr/local/bin/not-executable",
                FILE,
                0o644,
                b"#!/usr/bin/env python3\n",
            ),
            (
                "usr/local/bin/shell",
                FILE,
                0o755,
                b"#!/bin/sh\necho python\n",
            ),
        ]);
        let found = reasons(&docker_image("zero_python_image_shebang", &[layer]));
        assert_eq!(found, [("usr/local/bin/tool".to_owned(), HitRule::Shebang)]);
    }

    #[test]
    fn image_with_site_packages_dir_is_rejected() {
        let layer = tar(&[("opt/venv/lib/site-packages/", DIR, 0o755, b"")]);
        let found = reasons(&docker_image("zero_python_image_site_packages", &[layer]));
        assert_eq!(
            found,
            [(
                "opt/venv/lib/site-packages".to_owned(),
                HitRule::PackageDir("site-packages".to_owned())
            )]
        );
    }

    #[test]
    fn clean_distroless_like_image_passes() {
        let base = gzip(&tar(&[
            ("etc/ssl/certs/ca-certificates.crt", FILE, 0o644, b"certs"),
            ("usr/lib/", DIR, 0o755, b""),
        ]));
        let app = tar(&[("app/litellm-server", FILE, 0o755, ELF)]);
        let path = docker_image("zero_python_image_clean", &[base, app]);
        assert!(scan_image(&path).unwrap().is_empty());
    }

    #[test]
    fn whiteout_files_remove_earlier_layer_hits() {
        let first = tar(&[
            ("usr/bin/python3", FILE, 0o755, ELF),
            ("opt/venv/site-packages/x.py", FILE, 0o644, b""),
            ("srv/keep/a.py", FILE, 0o644, b""),
            ("srv/drop/b.py", FILE, 0o644, b""),
        ]);
        let second = tar(&[
            ("usr/bin/.wh.python3", FILE, 0o644, b""),
            ("opt/.wh.venv", FILE, 0o644, b""),
            ("srv/drop/.wh..wh..opq", FILE, 0o644, b""),
        ]);
        let found = reasons(&docker_image(
            "zero_python_image_whiteout",
            &[first, second],
        ));
        assert_eq!(
            found,
            [(
                "srv/keep/a.py".to_owned(),
                HitRule::Extension("py".to_owned())
            )]
        );
        let readded = tar(&[("usr/bin/python3", FILE, 0o755, ELF)]);
        let first = tar(&[("usr/bin/python3", FILE, 0o755, ELF)]);
        let second = tar(&[("usr/bin/.wh.python3", FILE, 0o644, b"")]);
        let found = reasons(&docker_image(
            "zero_python_image_whiteout_readded",
            &[first, second, readded],
        ));
        assert_eq!(
            found.len(),
            1,
            "a file added again after the whiteout counts"
        );
    }

    #[test]
    fn a_pax_path_names_the_entry() {
        let record = "27 path=app/secret/long.py\n";
        let layer = tar(&[
            ("PaxHeaders/x", PAX, 0o644, record.as_bytes()),
            ("short", FILE, 0o644, b""),
        ]);
        let found = reasons(&docker_image("zero_python_image_pax", &[layer]));
        assert_eq!(found[0].0, "app/secret/long.py");
    }

    #[test]
    fn an_oci_layout_archive_is_followed_from_index_to_layers() {
        let layer = gzip(&tar(&[("usr/bin/python3", FILE, 0o755, ELF)]));
        let manifest = json!({"layers": [{"digest": "sha256:aaaa"}]}).to_string();
        let index = json!({"manifests": [{"digest": "sha256:bbbb"}]}).to_string();
        let archive = tar(&[
            ("index.json", FILE, 0o644, index.as_bytes()),
            ("blobs/sha256/bbbb", FILE, 0o644, manifest.as_bytes()),
            ("blobs/sha256/aaaa", FILE, 0o644, &layer),
        ]);
        let path = dist_dir("zero_python_image_oci").unwrap().join("image.tar");
        std::fs::write(&path, archive).unwrap();
        let found = scan_image(&path).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].layer, "blobs/sha256/aaaa");
    }

    fn corrupt(case: &str, mutate: impl FnOnce(&mut Vec<u8>)) -> PathBuf {
        let mut layer = tar(&[("app/a", FILE, 0o644, b"data")]);
        mutate(&mut layer);
        docker_image(case, &[layer])
    }

    #[test]
    fn malformed_tar_is_an_error_not_a_pass() {
        let cases: Vec<(&str, PathBuf)> = vec![
            (
                "checksum",
                corrupt("zero_python_bad_checksum", |l| l[0] ^= 0xff),
            ),
            (
                "truncated",
                corrupt("zero_python_truncated", |l| l.truncate(600)),
            ),
            (
                "no end blocks",
                corrupt("zero_python_no_end", |l| {
                    l.truncate(1024);
                }),
            ),
            (
                "size beyond the layer",
                corrupt("zero_python_huge_size", |l| {
                    let mut forged = header("app/a", FILE, 1 << 30, 0o644);
                    forged[..].swap_with_slice(&mut l[..512]);
                }),
            ),
            (
                "parent path",
                docker_image(
                    "zero_python_parent_path",
                    &[tar(&[("../etc/passwd", FILE, 0o644, b"x")])],
                ),
            ),
            (
                "absolute path",
                docker_image(
                    "zero_python_absolute_path",
                    &[tar(&[("/etc/passwd", FILE, 0o644, b"x")])],
                ),
            ),
            (
                "not a tar",
                docker_image("zero_python_not_a_tar", &[b"just text".to_vec()]),
            ),
        ];
        for (label, path) in cases {
            assert!(scan_image(&path).is_err(), "{label} was accepted");
        }
        let missing = dist_dir("zero_python_missing_layer")
            .unwrap()
            .join("image.tar");
        let manifest = json!([{"Layers": ["gone/layer.tar"]}]).to_string();
        std::fs::write(
            &missing,
            tar(&[("manifest.json", FILE, 0o644, manifest.as_bytes())]),
        )
        .unwrap();
        assert!(
            scan_image(&missing).is_err(),
            "a missing layer was accepted"
        );
        let neither = dist_dir("zero_python_no_manifest")
            .unwrap()
            .join("image.tar");
        std::fs::write(&neither, tar(&[("a", FILE, 0o644, b"x")])).unwrap();
        assert!(scan_image(&neither).is_err());
    }
}
