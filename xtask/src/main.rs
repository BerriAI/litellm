#![deny(warnings)]
#![forbid(unsafe_code)]
//! `cargo xtask <subcommand>` entry point.

use std::process::ExitCode;

use litellm_domain::license::document::KeyPurpose;
use litellm_infra_catalog::remote::DEFAULT_CATALOG_URL;
use xtask::XtaskError;
use xtask::bench_upstream::serve as serve_bench_upstream;
use xtask::catalog_sync::{SyncOptions, SyncOutcome, run as run_catalog_sync};
use xtask::console;
use xtask::coverage_gate::{
    Thresholds, check as check_coverage, parse_exceptions as parse_coverage_exceptions,
};
use xtask::db::{DbKind, reset, sqlx_prepare, target_from_env};
use xtask::deps::{CrateGraph, cargo_metadata, check};
use xtask::gates::compare::{
    DEFAULT_WARN_MARGIN_SHRINK, diff as diff_verdicts, warnings as margin_warnings,
};
use xtask::gates::verdict::{
    Verdict, evaluate as evaluate_verdict, load_inputs as load_verdict_inputs,
};
use xtask::gen_integrations::run as run_gen_integrations;
use xtask::host_probe::{rss_samples, startup_runs};
use xtask::k6_quantiles::{compute as compute_k6_quantiles, compute_shapes as compute_k6_shapes};
use xtask::license_keys::{
    LicenseKeysError, SIGN_USAGE, SignArgs, VERIFY_USAGE, VerifyArgs, check as check_license_keys,
    pin_from_env, sign as sign_license_file, verify as verify_license_file,
};
use xtask::p8_guards::{exit_code as p8_guards_exit_code, run as run_p8_guards};
use xtask::parity::cli::{
    parse_args as parse_parity_args, print_report as print_parity_report,
    report_json as parity_report_json, run as run_parity,
};
use xtask::parity::gate::Profile;
use xtask::release::{Context as ReleaseContext, load_live_debts, post_cutover_check, run_gate};
use xtask::release_check::{
    ClientMajor, api_path_major, check_changelog, check_client_major, check_release_tag,
    check_versions, collect_versions, fill_formula, parse_checksums, verify_formula,
};
use xtask::replay::{
    DEFAULT_FIXTURES, ImportArgs, exit_code as scan_exit_code, import as replay_import,
    parse_flags, scan as replay_scan,
};
use xtask::replay_gate::{RunArgs as ReplayGateArgs, run as run_replay_gate};
use xtask::repo::{FileSet, list_files, workspace_root};
use xtask::span_quantiles::compute as compute_span_quantiles;
use xtask::strict_scan::scan as strict_scan;
use xtask::ttfb_probe::{
    ProbeArgs, ProbeConfig, USAGE as TTFB_USAGE, run as run_ttfb_probe, write_report,
};
use xtask::zero_python::{PythonHit, scan, scan_image};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("replay-import") => replay_import_command(args.get(1..).unwrap_or_default()),
        Some("replay-scan") => replay_scan_command(args.get(1..).unwrap_or_default()),
        Some("zero-python") => zero_python_command(args.get(1..).unwrap_or_default()),
        Some("console-check") => console_command(false),
        Some("openapi") => openapi_command(args.get(1..).unwrap_or_default()),
        Some("openapi-client") => openapi_client_command(args.get(1..).unwrap_or_default()),
        Some("console-build") => console_command(true),
        Some("deps") => deps_command(args.get(1..).unwrap_or_default()),
        Some("gen-integrations") => gen_integrations_command(args.get(1..).unwrap_or_default()),
        Some("p8-guards") => p8_guards_command(args.get(1..).unwrap_or_default()),
        Some("db-reset") => db_reset_command(args.get(1..).unwrap_or_default()),
        Some("sqlx-prepare") => sqlx_prepare_command(args.get(1..).unwrap_or_default()),
        Some("catalog-sync") => catalog_sync_command(args.get(1..).unwrap_or_default()),
        Some("bench-upstream") => bench_upstream_command(args.get(1..).unwrap_or_default()),
        Some("ttfb-probe") => ttfb_probe_command(args.get(1..).unwrap_or_default()),
        Some("k6-quantiles") => k6_quantiles_command(args.get(1..).unwrap_or_default()),
        Some("bench-compare") => bench_compare_command(args.get(1..).unwrap_or_default()),
        Some("bench-verdict") => bench_verdict_command(args.get(1..).unwrap_or_default()),
        Some("replay-gate") => replay_gate_command(args.get(1..).unwrap_or_default()),
        Some("parity") => parity_command(args.get(1..).unwrap_or_default()),
        Some("rss-sampler") => rss_sampler_command(args.get(1..).unwrap_or_default()),
        Some("startup-probe") => startup_probe_command(args.get(1..).unwrap_or_default()),
        Some("span-quantiles") => span_quantiles_command(args.get(1..).unwrap_or_default()),
        Some("strict-scan") => strict_scan_command(args.get(1..).unwrap_or_default()),
        Some("release-gate") => release_gate_command(args.get(1..).unwrap_or_default()),
        Some("live-debts") => live_debts_command(args.get(1..).unwrap_or_default()),
        Some("post-cutover-check") => post_cutover_check_command(args.get(1..).unwrap_or_default()),
        Some("coverage-gate") => coverage_gate_command(args.get(1..).unwrap_or_default()),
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

/// `openapi [--check] [--server PATH]`: the management API document for the console, from the
/// built `litellm-server` (default `target/release-fast/litellm-server`).
fn openapi_command(flags: &[String]) -> ExitCode {
    let mut check = false;
    let mut server = None;
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--check" => check = true,
            "--server" => server = iter.next().map(std::path::PathBuf::from),
            _ => {
                eprintln!("usage: xtask openapi [--check] [--server PATH]");
                return ExitCode::from(2);
            }
        }
    }
    let root = match workspace_root() {
        Ok(root) => root,
        Err(err) => {
            eprintln!("xtask openapi: {err}");
            return ExitCode::from(2);
        }
    };
    let server = server.unwrap_or_else(|| root.join("target/release-fast/litellm-server"));
    match console::openapi(&root.join("console"), &server, check) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask openapi: {err}");
            ExitCode::from(1)
        }
    }
}

/// `console-check` (the console's repository gates) and `console-build` (install from the lock file
/// without scripts, then build `console/dist`).
fn console_command(build: bool) -> ExitCode {
    let dir = match workspace_root() {
        Ok(root) => root.join("console"),
        Err(err) => {
            eprintln!("xtask console: {err}");
            return ExitCode::from(2);
        }
    };
    if build {
        return match console::build(&dir) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("xtask console-build: {err}");
                ExitCode::from(2)
            }
        };
    }
    match console::check(&dir) {
        Ok(findings) if findings.is_empty() => ExitCode::SUCCESS,
        Ok(findings) => {
            for finding in &findings {
                println!("{finding}");
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask console-check: {err}");
            ExitCode::from(2)
        }
    }
}

fn zero_python_command(flags: &[String]) -> ExitCode {
    if let [flag, image] = flags
        && flag == "--image"
    {
        return zero_python_image_command(image);
    }
    let set = match flags {
        [] => FileSet::Tracked,
        [flag] if flag == "--staged" => FileSet::Staged,
        _ => {
            eprintln!("usage: xtask zero-python [--staged | --image <oci-or-docker-save-tar>]");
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

fn zero_python_image_command(image: &str) -> ExitCode {
    match scan_image(std::path::Path::new(image)) {
        Ok(hits) if hits.is_empty() => ExitCode::SUCCESS,
        Ok(hits) => {
            for hit in &hits {
                println!("{} ({}): {}", hit.path, hit.layer, hit.reason);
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
        [shapes, flag, raw] if shapes == "--shapes" && flag == "--raw" => {
            finish("k6-quantiles", print_k6_shape_quantiles(raw))
        }
        _ => {
            eprintln!("usage: xtask k6-quantiles [--shapes] --raw <k6 --out json file>");
            ExitCode::from(2)
        }
    }
}

fn print_k6_quantiles(raw: &str) -> Result<(), XtaskError> {
    let file = std::io::BufReader::new(std::fs::File::open(raw)?);
    println!("{:#}", compute_k6_quantiles(file)?.to_json());
    Ok(())
}

const BENCH_COMPARE_USAGE: &str = "usage: xtask bench-compare --base <verdict.toml> --head <verdict.toml> [--warn-margin-shrink <fraction>]";

fn bench_compare_command(flags: &[String]) -> ExitCode {
    let parsed = match flags {
        [b, base, h, head] if b == "--base" && h == "--head" => {
            Some((base, head, DEFAULT_WARN_MARGIN_SHRINK))
        }
        [b, base, h, head, w, value]
            if b == "--base" && h == "--head" && w == "--warn-margin-shrink" =>
        {
            value
                .parse::<f64>()
                .ok()
                .map(|threshold| (base, head, threshold))
        }
        _ => None,
    };
    let Some((base, head, threshold)) = parsed else {
        eprintln!("{BENCH_COMPARE_USAGE}");
        return ExitCode::from(2);
    };
    finish("bench-compare", print_bench_compare(base, head, threshold))
}

fn print_bench_compare(base: &str, head: &str, threshold: f64) -> Result<(), XtaskError> {
    let base = Verdict::from_toml(&std::fs::read_to_string(base)?)?;
    let head = Verdict::from_toml(&std::fs::read_to_string(head)?)?;
    let deltas = diff_verdicts(&base, &head)?;
    for delta in &deltas {
        println!(
            "{} {} base={} head={} margin_shrink={:.4}",
            delta.gate, delta.metric, delta.base, delta.head, delta.margin_shrink
        );
    }
    for delta in margin_warnings(&deltas, threshold) {
        println!(
            "WARN {} {} margin shrank by {:.4}",
            delta.gate, delta.metric, delta.margin_shrink
        );
    }
    Ok(())
}

const BENCH_VERDICT_USAGE: &str =
    "usage: xtask bench-verdict --dir <results dir> --out <verdict.toml>";

fn bench_verdict_command(flags: &[String]) -> ExitCode {
    let [d, dir, o, out] = flags else {
        eprintln!("{BENCH_VERDICT_USAGE}");
        return ExitCode::from(2);
    };
    if d != "--dir" || o != "--out" {
        eprintln!("{BENCH_VERDICT_USAGE}");
        return ExitCode::from(2);
    }
    match write_bench_verdict(dir, out) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("xtask bench-verdict: {err}");
            ExitCode::from(1)
        }
    }
}

/// Evaluates the runs of `dir`, writes the verdict to `out`, and reports whether every gate
/// passed (a gate without a verdict is not a pass).
fn write_bench_verdict(dir: &str, out: &str) -> Result<bool, XtaskError> {
    let verdict = evaluate_verdict(&load_verdict_inputs(std::path::Path::new(dir))?)?;
    std::fs::write(out, verdict.to_toml()?)?;
    for line in verdict.summary_lines() {
        println!("{line}");
    }
    Ok(verdict.all_pass())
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
const RELEASE_CHANGELOG_USAGE: &str =
    "usage: xtask release-check changelog --version <v> --file <generated changelog>";
const RELEASE_FORMULA_USAGE: &str = "usage: xtask release-check formula --version <v> --checksums <file> (--out <file> [--template <file>] | --verify <file>)";
const RELEASE_VERSIONS_USAGE: &str = "usage: xtask release-check versions [--tag <release tag>]";

fn versions_command(flags: &[String]) -> ExitCode {
    let Ok(mut parsed) = parse_flags(flags, &["tag"]) else {
        eprintln!("{RELEASE_VERSIONS_USAGE}");
        return ExitCode::from(2);
    };
    let tag = parsed.remove("tag");
    match workspace_root().and_then(|root| print_versions(&root, tag.as_deref())) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask release-check versions: {err}");
            ExitCode::from(1)
        }
    }
}

/// Fails unless the workspace, chart, extension, provider and client versions agree, the client
/// major matches the API path major and, when a release tag is given, the tag is `v<workspace>`
/// (the provider version comes from that tag).
fn print_versions(root: &std::path::Path, tag: Option<&str>) -> Result<(), XtaskError> {
    let versions = collect_versions(root)?;
    check_versions(&versions)?;
    if let Some(tag) = tag {
        check_release_tag(tag, &versions.workspace)?;
    }
    if let Some(client) = &versions.client {
        let api = api_path_major(&std::fs::read_to_string(
            root.join(xtask::openapi_client::DEFAULT_SPEC),
        )?)?;
        if check_client_major(client, api)? == ClientMajor::PreRelease {
            println!(
                "note: litellm-client {client} is a 0.y.z pre-release, its major is bound to /admin/v{api} from 1.0.0 on"
            );
        }
    }
    println!("versions agree at {}", versions.workspace);
    Ok(())
}

fn release_check_command(args: &[String]) -> ExitCode {
    if args.first().map(String::as_str) == Some("client") {
        return finish("release-check", run_client_check());
    }
    if let Some((_, flags)) = args.split_first().filter(|(sub, _)| *sub == "versions") {
        return versions_command(flags);
    }
    if let Some((_, flags)) = args.split_first().filter(|(sub, _)| *sub == "changelog") {
        return changelog_command(flags);
    }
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

/// `release-check changelog`: `cliff.toml` is sound and the changelog git-cliff generated has a
/// section with entries for the release version. git-cliff is not run here.
fn changelog_command(flags: &[String]) -> ExitCode {
    let Ok(mut parsed) = parse_flags(flags, &["version", "file"]) else {
        eprintln!("{RELEASE_CHANGELOG_USAGE}");
        return ExitCode::from(2);
    };
    let (Some(version), Some(file)) = (parsed.remove("version"), parsed.remove("file")) else {
        eprintln!("{RELEASE_CHANGELOG_USAGE}");
        return ExitCode::from(2);
    };
    let result = workspace_root().and_then(|root| {
        let text = std::fs::read_to_string(file)?;
        check_changelog(&root, &text, &version)
    });
    finish("release-check", result)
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

fn parity_command(flags: &[String]) -> ExitCode {
    let args = match parse_parity_args(flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("xtask parity: {err}");
            return ExitCode::from(2);
        }
    };
    let result = workspace_root().and_then(|root| {
        let report = run_parity(&root, &args, jiff::Timestamp::now())?;
        print_parity_report(&report);
        if let Some(out) = &args.out {
            std::fs::write(
                out,
                serde_json::to_vec_pretty(&parity_report_json(&report))?,
            )?;
        }
        Ok(report)
    });
    match result {
        Ok(report) if report.blocking() => ExitCode::from(1),
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask parity: {err}");
            ExitCode::from(1)
        }
    }
}

fn strict_scan_command(flags: &[String]) -> ExitCode {
    if !flags.is_empty() {
        eprintln!("usage: xtask strict-scan");
        return ExitCode::from(2);
    }
    match workspace_root().and_then(|root| strict_scan(&root)) {
        Ok(violations) if violations.is_empty() => ExitCode::SUCCESS,
        Ok(violations) => {
            for violation in &violations {
                println!(
                    "{}:{} {:?}",
                    violation.path.display(),
                    violation.line,
                    violation.rule
                );
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask strict-scan: {err}");
            ExitCode::from(2)
        }
    }
}

const RELEASE_GATE_USAGE: &str = "usage: xtask release-gate --profile rc|cutover --out <dir> [--runs <dir>...] [--rc-report <file>] [--images <tar>...]";

fn parse_release_gate(flags: &[String], root: std::path::PathBuf) -> Option<ReleaseContext> {
    let mut profile = None;
    let mut out = None;
    let mut runs = Vec::new();
    let mut rc_report = None;
    let mut images = Vec::new();
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        let value = iter.next()?;
        match flag.as_str() {
            "--profile" => {
                profile = Some(match value.as_str() {
                    "rc" => Profile::Rc,
                    "cutover" => Profile::Cutover,
                    _ => return None,
                });
            }
            "--out" => out = Some(root.join(value)),
            "--runs" => runs.push(root.join(value)),
            "--rc-report" => rc_report = Some(root.join(value)),
            "--images" => images.push(root.join(value)),
            _ => return None,
        }
    }
    Some(ReleaseContext {
        root,
        profile: profile?,
        out: out?,
        runs,
        rc_report,
        images,
    })
}

fn release_gate_command(flags: &[String]) -> ExitCode {
    let root = match workspace_root() {
        Ok(root) => root,
        Err(err) => {
            eprintln!("xtask release-gate: {err}");
            return ExitCode::from(2);
        }
    };
    let Some(ctx) = parse_release_gate(flags, root) else {
        eprintln!("{RELEASE_GATE_USAGE}");
        return ExitCode::from(2);
    };
    match run_gate(&ctx) {
        Ok(stages) => {
            for stage in &stages {
                println!(
                    "{} {} {}",
                    stage.stage.name(),
                    if stage.ok { "ok" } else { "FAILED" },
                    stage.detail
                );
            }
            ExitCode::from(u8::from(stages.iter().any(|stage| !stage.ok)))
        }
        Err(err) => {
            eprintln!("xtask release-gate: {err}");
            ExitCode::from(1)
        }
    }
}

const POST_CUTOVER_CHECK_USAGE: &str = "usage: xtask post-cutover-check";

/// `post-cutover-check`: run after T-0; fails until the cleanup attestation is complete, which blocks
/// the "launch closed" step of the cutover runbook (design section 13, ruling 90).
fn post_cutover_check_command(flags: &[String]) -> ExitCode {
    if !flags.is_empty() {
        eprintln!("{POST_CUTOVER_CHECK_USAGE}");
        return ExitCode::from(2);
    }
    match workspace_root().and_then(|root| post_cutover_check(&root)) {
        Ok(()) => {
            println!("cleanup attestation complete");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("xtask post-cutover-check: {err}");
            ExitCode::from(1)
        }
    }
}

const LIVE_DEBTS_USAGE: &str = "usage: xtask live-debts --list";

/// `live-debts --list`: one line per live debt of `docs/parity/live_debts.toml`, `group<TAB>test<TAB>waived_by`.
fn live_debts_command(flags: &[String]) -> ExitCode {
    if flags != ["--list"] {
        eprintln!("{LIVE_DEBTS_USAGE}");
        return ExitCode::from(2);
    }
    match workspace_root().and_then(|root| load_live_debts(&root)) {
        Ok(debts) => {
            for debt in &debts {
                println!("{}\t{}\t{}", debt.group, debt.test, debt.waived_by);
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("xtask live-debts: {err}");
            ExitCode::from(1)
        }
    }
}

const COVERAGE_GATE_USAGE: &str =
    "usage: xtask coverage-gate --summary <llvm-cov json> [--exceptions <toml>]";

fn coverage_gate_command(flags: &[String]) -> ExitCode {
    let (summary, exceptions) = match flags {
        [s, summary] if s == "--summary" => (summary, None),
        [s, summary, e, exceptions] if s == "--summary" && e == "--exceptions" => {
            (summary, Some(exceptions))
        }
        _ => {
            eprintln!("{COVERAGE_GATE_USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = (|| -> Result<Vec<xtask::parity::gate::ParityFinding>, XtaskError> {
        let value = serde_json::from_slice(&std::fs::read(summary)?)?;
        let exceptions = match exceptions {
            Some(path) => parse_coverage_exceptions(&std::fs::read_to_string(path)?)?,
            None => Vec::new(),
        };
        check_coverage(&value, &Thresholds::design_section_11(), &exceptions)
    })();
    match result {
        Ok(findings) if findings.is_empty() => ExitCode::SUCCESS,
        Ok(findings) => {
            for finding in &findings {
                println!("{}", finding.detail);
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask coverage-gate: {err}");
            ExitCode::from(2)
        }
    }
}

fn print_k6_shape_quantiles(raw: &str) -> Result<(), XtaskError> {
    let file = std::io::BufReader::new(std::fs::File::open(raw)?);
    println!("{:#}", compute_k6_shapes(file)?.to_json());
    Ok(())
}

const SPAN_QUANTILES_USAGE: &str = "usage: xtask span-quantiles --file <jsonl> --span billing.session_turn_txn|outbox.sequencer_batch";
const KNOWN_SPANS: [&str; 2] = ["billing.session_turn_txn", "outbox.sequencer_batch"];

fn span_quantiles_command(flags: &[String]) -> ExitCode {
    let [f, file, s, span] = flags else {
        eprintln!("{SPAN_QUANTILES_USAGE}");
        return ExitCode::from(2);
    };
    if f != "--file" || s != "--span" || !KNOWN_SPANS.contains(&span.as_str()) {
        eprintln!("{SPAN_QUANTILES_USAGE}");
        return ExitCode::from(2);
    }
    let result = std::fs::File::open(file)
        .map_err(XtaskError::from)
        .and_then(|handle| compute_span_quantiles(std::io::BufReader::new(handle), span));
    match result {
        Ok(quantiles) => {
            println!(
                "{}",
                serde_json::json!({
                    "span": span,
                    "count": quantiles.count,
                    "p50_ms": quantiles.p50_ms,
                    "p99_ms": quantiles.p99_ms,
                })
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("xtask span-quantiles: {err}");
            ExitCode::from(1)
        }
    }
}

fn rss_sampler_command(flags: &[String]) -> ExitCode {
    let [flag, pid] = flags else {
        eprintln!("usage: xtask rss-sampler --pid <n>");
        return ExitCode::from(2);
    };
    let Some(pid) = (flag == "--pid").then(|| pid.parse::<u32>().ok()).flatten() else {
        eprintln!("usage: xtask rss-sampler --pid <n>");
        return ExitCode::from(2);
    };
    match rss_samples(
        pid,
        std::time::Duration::from_secs(60),
        std::time::Duration::from_secs(300),
        std::time::Duration::from_secs(1),
    ) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::json!({"samples": report.samples, "max_rss_bytes": report.max_rss_bytes})
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("xtask rss-sampler: {err}");
            ExitCode::from(1)
        }
    }
}

const STARTUP_PROBE_USAGE: &str =
    "usage: xtask startup-probe --bin <path> --config <file> --ready-url <url> --runs 20";

fn startup_probe_command(flags: &[String]) -> ExitCode {
    let [b, bin, c, config, r, ready_url, n, runs] = flags else {
        eprintln!("{STARTUP_PROBE_USAGE}");
        return ExitCode::from(2);
    };
    let Some(runs) = (b == "--bin" && c == "--config" && r == "--ready-url" && n == "--runs")
        .then(|| runs.parse::<u32>().ok())
        .flatten()
    else {
        eprintln!("{STARTUP_PROBE_USAGE}");
        return ExitCode::from(2);
    };
    let args = vec!["--config".to_owned(), config.clone()];
    match startup_runs(std::path::Path::new(bin), &args, ready_url, runs) {
        Ok(report) => {
            println!(
                "{}",
                serde_json::json!({"runs": report.seconds, "max_startup_s": report.max_s})
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("xtask startup-probe: {err}");
            ExitCode::from(1)
        }
    }
}

const REPLAY_GATE_USAGE: &str = "usage: xtask replay-gate --fixtures <dir> --results <json> --as-of <timestamp> --root <repo> --rehearsal <file> [--record-run <dir>]";

fn replay_gate_args(flags: &[String]) -> Option<ReplayGateArgs> {
    let mut parsed = parse_flags(
        flags,
        &["fixtures", "results", "as-of", "root", "rehearsal"],
    )
    .ok()?;
    Some(ReplayGateArgs {
        record_run: parsed.remove("record-run").map(Into::into),
        fixtures: parsed.remove("fixtures")?.into(),
        results: parsed.remove("results")?.into(),
        as_of: parsed.remove("as-of")?.parse().ok()?,
        root: parsed.remove("root")?.into(),
        rehearsal: parsed.remove("rehearsal")?.into(),
    })
}

fn replay_gate_command(flags: &[String]) -> ExitCode {
    let Some(args) = replay_gate_args(flags) else {
        eprintln!("{REPLAY_GATE_USAGE}");
        return ExitCode::from(2);
    };
    match run_replay_gate(&args) {
        Ok((floor, findings)) => {
            println!("N_min terms: {:?}, floor: {:?}", floor.terms, floor.floor());
            for finding in &findings {
                println!("{:?} {}: {}", finding.rule, finding.subject, finding.detail);
            }
            ExitCode::from(u8::from(!findings.is_empty()))
        }
        Err(err) => {
            eprintln!("xtask replay-gate: {err}");
            ExitCode::from(2)
        }
    }
}

const OPENAPI_CLIENT_USAGE: &str = "usage: xtask openapi-client [--check] [--spec <path>]";

/// `openapi-client [--check] [--spec <path>]`: the operation table of `litellm-client`.
fn openapi_client_command(flags: &[String]) -> ExitCode {
    let mut check = false;
    let mut spec = None;
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--check" => check = true,
            "--spec" => spec = iter.next().map(std::path::PathBuf::from),
            _ => {
                eprintln!("{OPENAPI_CLIENT_USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    match workspace_root() {
        Ok(root) => finish(
            "openapi-client",
            xtask::openapi_client::run(&root, spec, check),
        ),
        Err(err) => {
            eprintln!("xtask openapi-client: {err}");
            ExitCode::from(2)
        }
    }
}

/// `release-check client`: the client's major version follows the API major, and its workspace
/// dependency closure is protocol and util only (design 8.27.1; publishing itself is deferred).
fn run_client_check() -> Result<(), XtaskError> {
    let root = workspace_root()?;
    let metadata = cargo_metadata(&root)?;
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(
        root.join(xtask::openapi_client::DEFAULT_SPEC),
    )?)?;
    println!(
        "{}",
        xtask::release_check::check_client_release(&metadata, &spec)?
    );
    xtask::release_check::check_client_closure(&metadata)
}
