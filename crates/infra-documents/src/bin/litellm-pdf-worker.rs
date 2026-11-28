//! The program a PDF parse child runs: `litellm-pdf-worker --max-pages N --max-chars N`, PDF on
//! stdin, one JSON answer on stdout.

use std::process::ExitCode;

fn number(args: &[String], flag: &str) -> Option<usize> {
    let at = args.iter().position(|arg| arg == flag)?;
    args.get(at + 1)?.parse().ok()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match (number(&args, "--max-pages"), number(&args, "--max-chars")) {
        (Some(pages), Some(chars)) => litellm_infra_documents::run_worker(pages, chars),
        _ => ExitCode::FAILURE,
    }
}
