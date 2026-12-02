use std::collections::BTreeSet;

use clap::{Command, CommandFactory as _};
use litellm_cli::cmd::Cli;

fn all_args(command: &Command, out: &mut Vec<(String, String, bool)>) {
    for arg in command.get_arguments() {
        out.push((
            arg.get_id().to_string(),
            arg.get_long().unwrap_or_default().to_owned(),
            arg.get_action().takes_values(),
        ));
    }
    for sub in command.get_subcommands() {
        all_args(sub, out);
    }
}

#[test]
fn no_option_accepts_a_secret_value_on_the_command_line() {
    let mut args = Vec::new();
    all_args(&Cli::command(), &mut args);
    for (id, long, takes_value) in &args {
        let name = format!("{id} {long}");
        let secretish = ["token", "password", "api_key", "api-key", "secret"]
            .iter()
            .any(|word| name.contains(word));
        if secretish {
            assert!(!takes_value, "`{name}` takes a value from the command line");
        }
    }
    let stdin_switch = args
        .iter()
        .find(|(id, _, _)| id == "api_key_stdin")
        .expect("--api-key-stdin exists");
    assert!(!stdin_switch.2, "--api-key-stdin is a switch");
}

#[test]
fn no_insecure_option_exists() {
    let mut args = Vec::new();
    all_args(&Cli::command(), &mut args);
    for (id, long, _) in &args {
        let name = format!("{id} {long}");
        for word in [
            "insecure",
            "no-verify",
            "no_verify",
            "skip-verify",
            "skip_verify",
        ] {
            assert!(
                !name.contains(word),
                "`{name}` looks like a way to turn TLS off"
            );
        }
    }
}

#[test]
fn argv0_lite_behaves_like_litellm() {
    use clap::Parser as _;
    let parse = |program: &str| {
        format!(
            "{:?}",
            Cli::try_parse_from([program, "whoami"]).unwrap().command
        )
    };
    let as_lite = parse("lite");
    let as_litellm = parse("litellm");
    assert_eq!(as_lite, as_litellm);
    assert_eq!(Cli::command().get_name(), "litellm");
}

// The design's command tree (8.27.1) minus the commands that wait on something the gateway or the
// dependency lock does not have yet. Changing either list fails this test.
const DESIGN_COMMANDS: [&str; 27] = [
    "login",
    "logout",
    "whoami",
    "auth",
    "config",
    "keys",
    "models",
    "model-groups",
    "teams",
    "users",
    "orgs",
    "credentials",
    "http",
    "chat",
    "claude",
    "codex",
    "opencode",
    "pi",
    "configure",
    "reconfigure",
    "unconfigure",
    "up",
    "down",
    "statusline",
    "debug",
    "admin",
    "autoroute",
];
// Design 8.27.1 lists these commands but gives no configuration contract for them (where the tool
// reads its provider settings, in what shape). They stay out until the design says, recorded as
// DESIGN-GAP P11-DG1 in the P11 plan.
const EXCLUDED_WITH_REASON: [(&str, &str); 2] = [
    (
        "opencode",
        "DESIGN-GAP P11-DG1: no provider configuration contract for OpenCode",
    ),
    (
        "pi",
        "DESIGN-GAP P11-DG1: no models.json location or shape contract for pi",
    ),
];

#[test]
fn command_tree_matches_design_8_27_1() {
    let implemented: BTreeSet<String> = Cli::command()
        .get_subcommands()
        .map(|c| c.get_name().to_owned())
        .filter(|name| name != "help")
        .collect();
    let design: BTreeSet<String> = DESIGN_COMMANDS
        .iter()
        .chain(&["completion"])
        .map(|s| (*s).to_owned())
        .collect();
    let missing: BTreeSet<String> = design.difference(&implemented).cloned().collect();
    let expected_missing: BTreeSet<String> = EXCLUDED_WITH_REASON
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect();
    assert_eq!(missing, expected_missing);
    assert!(
        implemented.is_subset(&design),
        "a command is not in the design tree"
    );
}

#[test]
fn cli_dependency_graph_has_no_aws_lc() {
    let out = std::process::Command::new("cargo")
        .args(["tree", "--offline", "-p", "litellm-cli", "-i", "aws-lc-sys"])
        .current_dir(litellm_test_suite::workspace_root())
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&out.stdout).trim().is_empty(),
        "litellm-cli pulls in aws-lc-sys:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn scripts_are_generated_for_every_supported_shell_and_contain_registered_commands() {
    use clap_complete::Shell;
    for shell in [
        Shell::Bash,
        Shell::Zsh,
        Shell::Fish,
        Shell::PowerShell,
        Shell::Elvish,
    ] {
        let mut out = Vec::new();
        litellm_cli::cmd::completion::write(shell, &mut out);
        let script = String::from_utf8(out).unwrap();
        for command in [
            "login",
            "keys",
            "model-groups",
            "statusline",
            "autoroute",
            "completion",
            "chat",
        ] {
            assert!(script.contains(command), "{shell} script lacks `{command}`");
        }
    }
}
