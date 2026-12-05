//! The program a PDF parse child runs: `litellm-pdf-worker --max-pages N --max-chars N
//! [--sandbox required|best_effort]`, PDF on stdin, one JSON answer on stdout. Without
//! `--sandbox` the sandbox is required. `--check-sandbox` enters the sandbox and reports what it
//! denies instead of parsing.

use std::process::ExitCode;

use litellm_infra_documents::SandboxMode;

fn value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let at = args.iter().position(|arg| arg == flag)?;
    args.get(at + 1).map(String::as_str)
}

fn number(args: &[String], flag: &str) -> Option<usize> {
    value(args, flag)?.parse().ok()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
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
