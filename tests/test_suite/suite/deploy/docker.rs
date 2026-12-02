use std::process::{Command, Stdio};

use super::{read_text, repo_path, require_live};

const SERVER: &str = "deploy/docker/Dockerfile";
const CLI: &str = "deploy/docker/Dockerfile.cli";
const SERVER_RUNTIME: &str = "gcr.io/distroless/cc-debian12:nonroot@";
const CLI_RUNTIME: &str = "gcr.io/distroless/static-debian12:nonroot@";

#[derive(Debug, Clone)]
struct Instruction {
    keyword: String,
    args: String,
}

fn instructions(rel: &str) -> Vec<Instruction> {
    let mut joined: Vec<String> = Vec::new();
    let mut open = false;
    for line in read_text(rel).lines() {
        let trimmed = line.trim();
        if !open && (trimmed.is_empty() || trimmed.starts_with('#')) {
            continue;
        }
        let continues = trimmed.ends_with('\\');
        let piece = trimmed.trim_end_matches('\\').trim();
        if open {
            if let Some(last) = joined.last_mut() {
                last.push(' ');
                last.push_str(piece);
            }
        } else {
            joined.push(piece.to_owned());
        }
        open = continues;
    }
    joined
        .into_iter()
        .map(|line| {
            let (keyword, args) = line
                .split_once(char::is_whitespace)
                .unwrap_or((line.as_str(), ""));
            Instruction {
                keyword: keyword.to_uppercase(),
                args: args.trim().to_owned(),
            }
        })
        .collect()
}

fn final_stage(all: &[Instruction]) -> &[Instruction] {
    let last_from = all
        .iter()
        .rposition(|i| i.keyword == "FROM")
        .expect("Dockerfile has a FROM");
    &all[last_from..]
}

fn exec_form(args: &str) -> Vec<String> {
    serde_json::from_str(args).unwrap_or_else(|e| panic!("`{args}` is not exec form: {e}"))
}

fn assert_final_user_is_nonroot(stage: &[Instruction]) {
    let user = stage
        .iter()
        .rfind(|i| i.keyword == "USER")
        .expect("final stage sets USER");
    let uid = user.args.split(':').next().unwrap();
    let uid: u32 = uid
        .parse()
        .unwrap_or_else(|_| panic!("USER `{}` is not numeric", user.args));
    assert_ne!(uid, 0, "final stage runs as root");
}

#[test]
fn final_stage_is_nonroot_distroless_without_shell() {
    let all = instructions(SERVER);
    let stage = final_stage(&all);
    assert!(
        stage[0].args.starts_with(SERVER_RUNTIME),
        "final stage is `{}`",
        stage[0].args
    );
    assert!(
        stage
            .iter()
            .all(|i| i.keyword != "RUN" && i.keyword != "SHELL"),
        "the final stage runs a command or sets a shell"
    );
    assert_final_user_is_nonroot(stage);
}

fn declared_args_without_default(all: &[Instruction]) -> Vec<String> {
    all.iter()
        .take_while(|i| i.keyword != "FROM")
        .filter(|i| i.keyword == "ARG" && !i.args.contains('='))
        .map(|i| i.args.clone())
        .collect()
}

fn is_sha256(reference: &str) -> bool {
    reference.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64 && hex.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
    })
}

#[test]
fn every_base_image_is_pinned_by_digest_or_required_arg() {
    for file in [SERVER, CLI] {
        let all = instructions(file);
        let required = declared_args_without_default(&all);
        let froms: Vec<&Instruction> = all.iter().filter(|i| i.keyword == "FROM").collect();
        assert!(froms.len() >= 2, "{file} is not multi-stage");
        for from in froms {
            let image = from.args.split_whitespace().next().unwrap();
            let (_, pin) = image
                .split_once('@')
                .unwrap_or_else(|| panic!("{file}: `{image}` has no digest"));
            let by_arg = pin
                .strip_prefix("${")
                .and_then(|rest| rest.strip_suffix('}'))
                .is_some_and(|arg| required.iter().any(|name| name == arg));
            assert!(
                by_arg || is_sha256(pin),
                "{file}: `{image}` is not pinned by a digest or a required ARG"
            );
        }
    }
}

#[test]
fn entrypoint_and_healthcheck_use_exec_form() {
    let all = instructions(SERVER);
    let entrypoint = all.iter().find(|i| i.keyword == "ENTRYPOINT").unwrap();
    assert_eq!(exec_form(&entrypoint.args), ["/litellm-server"]);
    let cmd = all.iter().find(|i| i.keyword == "CMD").unwrap();
    exec_form(&cmd.args);
    let health = all.iter().find(|i| i.keyword == "HEALTHCHECK").unwrap();
    let command = health
        .args
        .split_once(" CMD ")
        .unwrap_or_else(|| panic!("HEALTHCHECK `{}` has no CMD", health.args))
        .1;
    let argv = exec_form(command);
    assert_eq!(argv.first().map(String::as_str), Some("/litellm-server"));
    assert!(argv.iter().any(|a| a == "healthcheck"));
    assert!(argv.iter().any(|a| a == "--config"));
}

#[test]
fn final_stage_copies_only_the_server_binary() {
    let all = instructions(SERVER);
    let stage = final_stage(&all);
    assert!(stage.iter().all(|i| i.keyword != "ADD"));
    let copies: Vec<&Instruction> = stage.iter().filter(|i| i.keyword == "COPY").collect();
    assert_eq!(copies.len(), 1, "final stage copies more than one thing");
    let words: Vec<&str> = copies[0].args.split_whitespace().collect();
    assert!(words.contains(&"--from=builder"));
    assert_eq!(words.last(), Some(&"/litellm-server"));
}

fn cargo_build_lines(file: &str) -> Vec<String> {
    instructions(file)
        .into_iter()
        .filter(|i| i.keyword == "RUN" && i.args.contains("cargo build"))
        .map(|i| i.args)
        .collect()
}

#[test]
fn build_uses_locked_and_the_release_profile() {
    for file in [SERVER, CLI] {
        let builds = cargo_build_lines(file);
        assert_eq!(builds.len(), 1, "{file} has {} cargo builds", builds.len());
        let build = &builds[0];
        assert!(build.contains("--locked"), "{file} builds without --locked");
        assert!(
            build.split_whitespace().any(|word| word == "--release"),
            "{file} builds without --release"
        );
        assert!(!build.contains("--profile"), "{file} overrides the profile");
    }
    assert!(cargo_build_lines(SERVER)[0].contains("-p litellm-server"));
}

#[test]
fn cli_image_is_nonroot_and_static() {
    let all = instructions(CLI);
    let stage = final_stage(&all);
    assert!(
        stage[0].args.starts_with(CLI_RUNTIME),
        "CLI image is `{}`",
        stage[0].args
    );
    assert!(stage.iter().all(|i| i.keyword != "RUN"));
    assert_final_user_is_nonroot(stage);
    let entrypoint = stage.iter().find(|i| i.keyword == "ENTRYPOINT").unwrap();
    assert_eq!(exec_form(&entrypoint.args), ["/litellm"]);
    let build = &cargo_build_lines(CLI)[0];
    assert!(
        build.contains("-unknown-linux-musl"),
        "CLI is not built for musl"
    );
    assert!(build.contains("-p litellm-cli"));
}

fn run_docker(args: &[&str]) -> std::process::Output {
    Command::new("docker")
        .args(args)
        .current_dir(repo_path("."))
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[test]
fn real_image_build_and_run_is_skipped_without_docker() {
    let test = "deploy::docker::real_image_build_and_run_is_skipped_without_docker";
    if !require_live(test, &["docker"], false) {
        return;
    }
    let Some(vars) = litellm_test_suite::live::require(
        test,
        &["LITELLM_TEST_BASE_DIGEST", "LITELLM_TEST_RUNTIME_DIGEST"],
    )
    .unwrap() else {
        return;
    };
    let tag = "litellm-server-test:deploy-docker";
    let base = format!("BASE_DIGEST={}", vars["LITELLM_TEST_BASE_DIGEST"]);
    let runtime = format!("RUNTIME_DIGEST={}", vars["LITELLM_TEST_RUNTIME_DIGEST"]);
    let build = run_docker(&[
        "build",
        "--file",
        SERVER,
        "--build-arg",
        &base,
        "--build-arg",
        &runtime,
        "--tag",
        tag,
        ".",
    ]);
    assert!(
        build.status.success(),
        "docker build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let user = run_docker(&["image", "inspect", "--format", "{{.Config.User}}", tag]);
    let shell = run_docker(&["run", "--rm", "--entrypoint", "/bin/sh", tag, "-c", "true"]);
    run_docker(&["image", "rm", "--force", tag]);
    assert_eq!(String::from_utf8_lossy(&user.stdout).trim(), "65532:65532");
    assert!(!shell.status.success(), "the image contains a shell");
}

#[test]
fn hadolint_passes() {
    if !require_live("deploy::docker::hadolint_passes", &["hadolint"], false) {
        return;
    }
    for file in [SERVER, CLI] {
        let out = Command::new("hadolint")
            .arg(repo_path(file))
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "hadolint {file}\n{}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}
