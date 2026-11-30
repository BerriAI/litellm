#![deny(warnings)]
#![forbid(unsafe_code)]
//! `cargo xtask <subcommand>` entry point.

use std::process::ExitCode;

use litellm_domain::license::document::KeyPurpose;
use litellm_infra_catalog::remote::DEFAULT_CATALOG_URL;
use xtask::XtaskError;
use xtask::bench_upstream::serve as serve_bench_upstream;
use xtask::catalog_sync::{SyncOptions, SyncOutcome, run as run_catalog_sync};
use xtask::db::{DbKind, reset, sqlx_prepare, target_from_env};
use xtask::deps::{CrateGraph, cargo_metadata, check};
use xtask::gen_integrations::run as run_gen_integrations;
use xtask::k6_quantiles::compute as compute_k6_quantiles;
use xtask::p8_guards::{exit_code as p8_guards_exit_code, run as run_p8_guards};
use xtask::license_keys::{
    LicenseKeysError, SIGN_USAGE, SignArgs, VERIFY_USAGE, VerifyArgs, check as check_license_keys,
    pin_from_env, sign as sign_license_file, verify as verify_license_file,
};
use xtask::release_check::{fill_formula, parse_checksums, verify_formula};
use xtask::replay::{
    DEFAULT_FIXTURES, ImportArgs, exit_code as scan_exit_code, import as replay_import,
    parse_flags, scan as replay_scan,
};
use xtask::repo::{FileSet, list_files, workspace_root};
use xtask::ttfb_probe::{
    ProbeArgs, ProbeConfig, USAGE as TTFB_USAGE, run as run_ttfb_probe, write_report,
};
use xtask::zero_python::{PythonHit, scan};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("replay-import") => replay_import_command(args.get(1..).unwrap_or_default()),
        Some("replay-scan") => replay_scan_command(args.get(1..).unwrap_or_default()),
        Some("zero-python") => zero_python_command(args.get(1..).unwrap_or_default()),
        Some("deps") => deps_command(args.get(1..).unwrap_or_default()),
        Some("gen-integrations") => gen_integrations_command(args.get(1..).unwrap_or_default()),
        Some("p8-guards") => p8_guards_command(args.get(1..).unwrap_or_default()),
        Some("db-reset") => db_reset_command(args.get(1..).unwrap_or_default()),
        Some("sqlx-prepare") => sqlx_prepare_command(args.get(1..).unwrap_or_default()),
        Some("catalog-sync") => catalog_sync_command(args.get(1..).unwrap_or_default()),
        Some("bench-upstream") => bench_upstream_command(args.get(1..).unwrap_or_default()),
        Some("ttfb-probe") => ttfb_probe_command(args.get(1..).unwrap_or_default()),
        Some("k6-quantiles") => k6_quantiles_command(args.get(1..).unwrap_or_default()),
        Some("license") => license_command(args.get(1..).unwrap_or_default()),
        Some("license-keys") => license_keys_command(args.get(1..).unwrap_or_default()),
        Some("release-check") => release_check_command(args.get(1..).unwrap_or_default()),
        Some(name) => {
            eprintln!("xtask: unknown subcommand `{name}`");
            ExitCode::from(2)
        }
        None => {
            eprintln!("xtask: missing subcommand");
            ExitCode::from(2)
        }
    }
}

fn zero_python_command(flags: &[String]) -> ExitCode {
    let set = match flags {
        [] => FileSet::Tracked,
        [flag] if flag == "--staged" => FileSet::Staged,
        _ => {
            eprintln!("usage: xtask zero-python [--staged]");
            return ExitCode::from(2);
        }
    };
    match run_zero_python(set) {
        Ok(hits) if hits.is_empty() => ExitCode::SUCCESS,
        Ok(hits) => {
            for hit in &hits {
                let reasons: Vec<String> = hit.reasons.iter().map(ToString::to_string).collect();
                println!("{}: {}", hit.path.display(), reasons.join("; "));
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask zero-python: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_zero_python(set: FileSet) -> Result<Vec<PythonHit>, XtaskError> {
    let root = workspace_root()?;
    let files = list_files(&root, set)?;
    scan(&root, &files)
}

fn deps_command(flags: &[String]) -> ExitCode {
    if !flags.is_empty() {
        eprintln!("usage: xtask deps");
        return ExitCode::from(2);
    }
    match run_deps() {
        Ok(violations) if violations.is_empty() => ExitCode::SUCCESS,
        Ok(violations) => {
            for violation in &violations {
                println!("{violation}");
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask deps: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_deps() -> Result<Vec<xtask::deps::Violation>, XtaskError> {
    let root = workspace_root()?;
    let graph = CrateGraph::from_metadata(&cargo_metadata(&root)?)?;
    Ok(check(&graph))
}

fn gen_integrations_command(flags: &[String]) -> ExitCode {
    let check = match flags {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => {
            eprintln!("usage: xtask gen-integrations [--check]");
            return ExitCode::from(2);
        }
    };
    match workspace_root().and_then(|root| run_gen_integrations(&root, check)) {
        Ok(stale) if stale.is_empty() => ExitCode::SUCCESS,
        Ok(stale) => {
            for path in &stale {
                println!("{path}");
            }
            ExitCode::from(u8::from(check))
        }
        Err(err) => {
            eprintln!("xtask gen-integrations: {err}");
            ExitCode::from(2)
        }
    }
}

fn p8_guards_command(flags: &[String]) -> ExitCode {
    if !flags.is_empty() {
        eprintln!("usage: xtask p8-guards");
        return ExitCode::from(2);
    }
    match workspace_root().and_then(|root| run_p8_guards(&root)) {
        Ok(violations) => {
            for violation in &violations {
                println!(
                    "{} {}: {}",
                    violation.rule, violation.path, violation.message
                );
            }
            ExitCode::from(p8_guards_exit_code(&violations))
        }
        Err(err) => {
            eprintln!("xtask p8-guards: {err}");
            ExitCode::from(2)
        }
    }
}

fn db_reset_command(flags: &[String]) -> ExitCode {
    let kind = match flags {
        [kind] if kind == "dev" => DbKind::Dev,
        [kind] if kind == "tpl" => DbKind::Template,
        _ => {
            eprintln!("usage: xtask db-reset <dev|tpl>");
            return ExitCode::from(2);
        }
    };
    finish("db-reset", run_db_reset(&kind))
}

fn run_db_reset(kind: &DbKind) -> Result<(), XtaskError> {
    let root = workspace_root()?;
    reset(&root, &target_from_env(&root, kind)?)
}

fn sqlx_prepare_command(flags: &[String]) -> ExitCode {
    let check = match flags {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => {
            eprintln!("usage: xtask sqlx-prepare [--check]");
            return ExitCode::from(2);
        }
    };
    finish(
        "sqlx-prepare",
        workspace_root().and_then(|root| sqlx_prepare(&root, check)),
    )
}

const CATALOG_TARGET: &str = "crates/infra-catalog/data/model_prices_and_context_window.json";
const CATALOG_USAGE: &str = "usage: xtask catalog-sync [--url URL] [--sha256 HEX] [--check]";

struct CatalogFlags {
    url: Option<String>,
    sha256: Option<String>,
    check: bool,
}

fn parse_catalog_flags(flags: &[String]) -> Option<CatalogFlags> {
    let mut parsed = CatalogFlags {
        url: None,
        sha256: None,
        check: false,
    };
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--check" if !parsed.check => parsed.check = true,
            "--url" if parsed.url.is_none() => parsed.url = Some(iter.next()?.clone()),
            "--sha256" if parsed.sha256.is_none() => parsed.sha256 = Some(iter.next()?.clone()),
            _ => return None,
        }
    }
    Some(parsed)
}

fn catalog_sync_command(flags: &[String]) -> ExitCode {
    let Some(flags) = parse_catalog_flags(flags) else {
        eprintln!("{CATALOG_USAGE}");
        return ExitCode::from(2);
    };
    match run_catalog_sync_flags(flags) {
        Ok(SyncOutcome::Unchanged) => {
            println!("catalog is up to date");
            ExitCode::SUCCESS
        }
        Ok(SyncOutcome::Updated {
            old_sha256,
            new_sha256,
            ..
        }) => {
            println!("catalog updated: {old_sha256} -> {new_sha256}");
            ExitCode::SUCCESS
        }
        Ok(SyncOutcome::WouldUpdate {
            old_sha256,
            new_sha256,
            ..
        }) => {
            println!("catalog differs: {old_sha256} -> {new_sha256}");
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask catalog-sync: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_catalog_sync_flags(flags: CatalogFlags) -> Result<SyncOutcome, XtaskError> {
    let root = workspace_root()?;
    let url = url::Url::parse(flags.url.as_deref().unwrap_or(DEFAULT_CATALOG_URL))?;
    run_catalog_sync(&SyncOptions {
        url,
        expected_sha256: flags.sha256,
        allow_private: Vec::new(),
        target: root.join(CATALOG_TARGET),
        check_only: flags.check,
    })
}

fn bench_upstream_command(flags: &[String]) -> ExitCode {
    let addr = match flags {
        [flag, addr] if flag == "--addr" => addr.parse::<std::net::SocketAddr>(),
        _ => {
            eprintln!("usage: xtask bench-upstream --addr <host:port>");
            return ExitCode::from(2);
        }
    };
    let Ok(addr) = addr else {
        eprintln!("xtask bench-upstream: `--addr` is not a socket address");
        return ExitCode::from(2);
    };
    finish("bench-upstream", run_bench_upstream(addr))
}

fn run_bench_upstream(addr: std::net::SocketAddr) -> Result<(), XtaskError> {
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        println!("bench-upstream listening on {}", listener.local_addr()?);
        serve_bench_upstream(listener).await
    })
}

fn ttfb_probe_command(flags: &[String]) -> ExitCode {
    let args = match ProbeArgs::parse(flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("xtask ttfb-probe: {err}\n{TTFB_USAGE}");
            return ExitCode::from(2);
        }
    };
    finish("ttfb-probe", run_ttfb_probe_args(args))
}

fn run_ttfb_probe_args(args: ProbeArgs) -> Result<(), XtaskError> {
    let api_key = args
        .api_key_env
        .as_deref()
        .map(|name| {
            std::env::var(name)
                .map_err(|_| XtaskError::Bench(format!("environment variable `{name}` is not set")))
        })
        .transpose()?;
    let config = ProbeConfig {
        api_key,
        ..args.config
    };
    let report = tokio::runtime::Runtime::new()?.block_on(run_ttfb_probe(&config))?;
    write_report(&args.out, &config, &report)
}

fn k6_quantiles_command(flags: &[String]) -> ExitCode {
    match flags {
        [flag, raw] if flag == "--raw" => finish("k6-quantiles", print_k6_quantiles(raw)),
        _ => {
            eprintln!("usage: xtask k6-quantiles --raw <k6 --out json file>");
            ExitCode::from(2)
        }
    }
}

fn print_k6_quantiles(raw: &str) -> Result<(), XtaskError> {
    let file = std::io::BufReader::new(std::fs::File::open(raw)?);
    println!("{:#}", compute_k6_quantiles(file)?.to_json());
    Ok(())
}

fn license_command(args: &[String]) -> ExitCode {
    let (sub, rest) = args
        .split_first()
        .map_or(("", args), |(sub, rest)| (sub.as_str(), rest));
    let result = match sub {
        "sign" => license_sign(rest, KeyPurpose::License),
        "srl-sign" => license_sign(rest, KeyPurpose::Srl),
        "verify" => license_verify(rest),
        _ => Err(LicenseKeysError::Usage(format!(
            "{SIGN_USAGE}\n{VERIFY_USAGE}"
        ))),
    };
    license_finish("license", result)
}

fn license_sign(args: &[String], document: KeyPurpose) -> Result<(), LicenseKeysError> {
    let args = SignArgs::parse(args)?;
    let pin = pin_from_env()?;
    sign_license_file(&workspace_root()?, &args, document, pin)?;
    println!("wrote {}", args.out.display());
    Ok(())
}

fn license_verify(args: &[String]) -> Result<(), LicenseKeysError> {
    let args = VerifyArgs::parse(args)?;
    let verified = verify_license_file(&args.envelope, &args.keys)?;
    println!(
        "verified {:?} envelope signed by `{}`",
        verified.purpose, verified.key_id
    );
    Ok(())
}

const FORMULA_TEMPLATE: &str = "deploy/homebrew/litellm.rb";
const RELEASE_FORMULA_USAGE: &str = "usage: xtask release-check formula --version <v> --checksums <file> (--out <file> [--template <file>] | --verify <file>)";

fn release_check_command(args: &[String]) -> ExitCode {
    let Some((_, flags)) = args.split_first().filter(|(sub, _)| *sub == "formula") else {
        eprintln!("{RELEASE_FORMULA_USAGE}");
        return ExitCode::from(2);
    };
    let Ok(mut parsed) = parse_flags(
        flags,
        &["version", "checksums", "template", "out", "verify"],
    ) else {
        eprintln!("{RELEASE_FORMULA_USAGE}");
        return ExitCode::from(2);
    };
    let (Some(version), Some(checksums)) = (parsed.remove("version"), parsed.remove("checksums"))
    else {
        eprintln!("{RELEASE_FORMULA_USAGE}");
        return ExitCode::from(2);
    };
    match (
        parsed.remove("out"),
        parsed.remove("verify"),
        parsed.remove("template"),
    ) {
        (Some(out), None, template) => finish(
            "release-check",
            run_formula_fill(&version, &checksums, template, &out),
        ),
        (None, Some(formula), None) => finish(
            "release-check",
            run_formula_verify(&version, &checksums, &formula),
        ),
        _ => {
            eprintln!("{RELEASE_FORMULA_USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run_formula_fill(
    version: &str,
    checksums: &str,
    template: Option<String>,
    out: &str,
) -> Result<(), XtaskError> {
    let template = match template {
        Some(path) => path.into(),
        None => workspace_root()?.join(FORMULA_TEMPLATE),
    };
    let checksums = parse_checksums(&std::fs::read_to_string(checksums)?)?;
    let filled = fill_formula(&std::fs::read_to_string(template)?, version, &checksums)?;
    std::fs::write(out, filled)?;
    Ok(())
}

fn run_formula_verify(version: &str, checksums: &str, formula: &str) -> Result<(), XtaskError> {
    let checksums = parse_checksums(&std::fs::read_to_string(checksums)?)?;
    verify_formula(&std::fs::read_to_string(formula)?, version, &checksums)
}

fn license_keys_command(flags: &[String]) -> ExitCode {
    if !matches!(flags, [flag] if flag == "--check") {
        eprintln!("usage: xtask license-keys --check");
        return ExitCode::from(2);
    }
    let result = workspace_root()
        .map_err(LicenseKeysError::from)
        .and_then(|root| check_license_keys(&root));
    license_finish("license-keys", result)
}

fn license_finish(command: &str, result: Result<(), LicenseKeysError>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(LicenseKeysError::Usage(text)) => {
            eprintln!("xtask {command}: {text}");
            ExitCode::from(2)
        }
        Err(err) => {
            eprintln!("xtask {command}: {err}");
            ExitCode::from(1)
        }
    }
}

fn finish(command: &str, result: Result<(), XtaskError>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask {command}: {err}");
            ExitCode::from(1)
        }
    }
}

const REPLAY_IMPORT_USAGE: &str =
    "usage: xtask replay-import --batch <dir> --provider <p> --family <f> --mode <m> [--out <dir>]";
const REPLAY_SCAN_USAGE: &str = "usage: xtask replay-scan [--path <dir>]";

fn replay_import_command(flags: &[String]) -> ExitCode {
    let parsed = parse_flags(flags, &["batch", "provider", "family", "mode", "out"]);
    let Ok(mut parsed) = parsed else {
        eprintln!("{REPLAY_IMPORT_USAGE}");
        return ExitCode::from(2);
    };
    let (Some(batch), Some(provider), Some(family), Some(mode)) = (
        parsed.remove("batch"),
        parsed.remove("provider"),
        parsed.remove("family"),
        parsed.remove("mode"),
    ) else {
        eprintln!("{REPLAY_IMPORT_USAGE}");
        return ExitCode::from(2);
    };
    let out = parsed.remove("out");
    finish(
        "replay-import",
        run_replay_import(batch, provider, family, mode, out),
    )
}

fn run_replay_import(
    batch: String,
    provider: String,
    family: String,
    mode: String,
    out: Option<String>,
) -> Result<(), XtaskError> {
    let out = match out {
        Some(out) => out.into(),
        None => workspace_root()?.join(DEFAULT_FIXTURES),
    };
    let report = replay_import(&ImportArgs {
        batch: batch.into(),
        provider,
        family,
        mode,
        out,
    })?;
    println!(
        "imported {} exchanges into {} samples",
        report.exchanges, report.samples
    );
    Ok(())
}

fn replay_scan_command(flags: &[String]) -> ExitCode {
    let Ok(mut parsed) = parse_flags(flags, &["path"]) else {
        eprintln!("{REPLAY_SCAN_USAGE}");
        return ExitCode::from(2);
    };
    match run_replay_scan(parsed.remove("path")) {
        Ok(findings) => {
            for finding in &findings {
                println!("{finding}");
            }
            ExitCode::from(scan_exit_code(&findings))
        }
        Err(err) => {
            eprintln!("xtask replay-scan: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_replay_scan(path: Option<String>) -> Result<Vec<xtask::replay::Finding>, XtaskError> {
    let explicit = path.is_some();
    let path = match path {
        Some(path) => path.into(),
        None => workspace_root()?.join(DEFAULT_FIXTURES),
    };
    if !explicit && !path.exists() {
        return Ok(Vec::new());
    }
    replay_scan(&path)
}
