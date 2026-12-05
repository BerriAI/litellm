//! The program a PDF parse child runs: `litellm-pdf-worker --max-pages N --max-chars N
//! [--sandbox required|best_effort]`, PDF on stdin, one JSON answer on stdout. Without
//! `--sandbox` the sandbox is required. `--check-sandbox` enters the sandbox and reports what it
//! denies instead of parsing. A value flag given more than once makes the worker fail before
//! reading anything, so no argument ahead of the gateway's own flags can loosen them.

use std::process::ExitCode;

use litellm_infra_documents::SandboxMode;

/// The flags that carry a value; each may appear at most once.
const VALUE_FLAGS: [&str; 3] = ["--max-pages", "--max-chars", "--sandbox"];

fn value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let at = args.iter().position(|arg| arg == flag)?;
    args.get(at + 1).map(String::as_str)
}

fn number(args: &[String], flag: &str) -> Option<usize> {
    value(args, flag)?.parse().ok()
}

fn repeats_a_value_flag(args: &[String]) -> bool {
    VALUE_FLAGS
        .iter()
        .any(|flag| args.iter().filter(|arg| arg == flag).count() > 1)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if repeats_a_value_flag(&args) {
        return ExitCode::FAILURE;
    }
    let mode = match value(&args, "--sandbox") {
        None => Some(SandboxMode::Required),
        Some(flag) => SandboxMode::from_flag(flag),
    };
    let Some(mode) = mode else {
        return ExitCode::FAILURE;
    };
    if args.iter().any(|arg| arg == "--check-sandbox") {
        return litellm_infra_documents::check_sandbox(mode);
    }
    match (number(&args, "--max-pages"), number(&args, "--max-chars")) {
        (Some(pages), Some(chars)) => litellm_infra_documents::run_worker(pages, chars, mode),
        _ => ExitCode::FAILURE,
    }
}
