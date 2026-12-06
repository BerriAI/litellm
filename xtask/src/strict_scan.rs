use std::path::{Path, PathBuf};

use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanRule {
    IgnoreAttribute,
    DirectEnvRead,
    DirectSkipFileWrite,
    LiveTestWithoutGate,
    SelectStar,
    RetypedRefusalReason,
    /// `.min(`/`.clamp(` on a line that names a client-derived limit, outside `CLAMP_ALLOWLIST`:
    /// a cap refuses, never clamps (ruling 125).
    ClampedClientValue,
    /// An `_actor` parameter inside an `impl ... *Flows for ...`: an admin service method that
    /// ignores its caller has no authorization check (I76).
    UnusedActorInFlows,
    /// Another copy of `fn actor_orgs`/`fn actor_teams` outside `ACTOR_SCOPE_HELPER_ALLOWLIST`:
    /// the admin reach comes from one helper (visible-scope SSOT).
    ActorScopeHelperCopy,
    /// An `AdminResource` variant that no authz matrix row names, outside
    /// `MATRIX_ROW_PENDING`.
    AdminResourceWithoutMatrixRow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub path: PathBuf,
    pub line: usize,
    pub rule: ScanRule,
}

const SCAN_ROOTS: [&str; 2] = ["tests/test_suite", "xtask"];
/// Production roots: scanned for star projections in SQL, direct environment reads, retyped
/// refusal reasons, clamped client limits, unused actors in admin flows and copies of the actor
/// scope helpers; `SCAN_ROOTS` get the test rules.
const SQL_ONLY_ROOTS: [&str; 1] = ["crates"];
/// Macros whose first string literal is SQL checked at compile time; spelled in two halves so
/// this file does not match itself. `true` marks the macros whose first argument is a type.
const SQL_MACROS: [(&str, bool); 3] = [
    (concat!("query", "!("), false),
    (concat!("query_as", "!("), true),
    (concat!("query_scalar", "!("), false),
];
const STAR_PRECEDERS: [&str; 4] = ["SELECT", "DISTINCT", "RETURNING", ","];
const SKIPPED_DIRS: [&str; 3] = ["target", "dist", ".git"];
const IGNORE_NEEDLE: &str = concat!("#[", "ignore");
const ENV_NEEDLES: [&str; 4] = [
    concat!("env::", "var("),
    concat!("env::", "var_os("),
    concat!("env::", "vars("),
    concat!("env::", "vars_os("),
];
const SKIP_FILE_NEEDLE: &str = concat!("skipped", ".tsv");
const LIVE_CALLS: [&str; 2] = ["live::", "live_"];
const LIVE_SUFFIX: &str = "_live";
const SKIP_FILE_ALLOWED: [&str; 4] = [
    "tests/test_suite/src/live.rs",
    "tests/test_suite/suite/harness.rs",
    "xtask/src/parity/cli.rs",
    "xtask/src/release.rs",
];
/// The refusal reasons `Unboundable::refused_under_every_scope` compares as strings (ruling 71).
/// A retyped literal that drifts would admit an unpriced call on a zero bound, so production code
/// names the domain constants. Spelled in two halves so this file does not match itself.
const REFUSAL_REASON_NEEDLES: [&str; 3] = [
    concat!("\"price", "_missing\""),
    concat!("\"price", "_required\""),
    concat!("\"bound", "_required\""),
];

/// Files under `crates` that may spell a refusal reason as a literal: the definitions, and names
/// that share the text but are not a refusal reason.
pub const REFUSAL_REASON_ALLOWLIST: [(&str, &str); 3] = [
    (
        "crates/domain/src/cost/bound.rs",
        "defines the refusal reason constants",
    ),
    (
        "crates/app/src/alerting/detectors_spend.rs",
        "alert kind for settlements that reported unpriced meters",
    ),
    (
        "crates/infra-postgres/src/billing/settle.rs",
        "evidence key of the meters a settlement reported unpriced",
    ),
];

const CLAMP_CALLS: [&str; 2] = [".min(", ".clamp("];
/// Words that mark a line as handling a limit the client may have set (reaudit 2026-12-06c
/// appendix A); `max_turn` also covers `max_turn_secs`.
const CLIENT_LIMIT_NEEDLES: [&str; 15] = [
    "asked",
    "body.",
    "request.",
    "req.",
    "input.",
    "budget",
    "timeout_secs",
    "max_turn",
    "top_k",
    "top_n",
    "limit",
    "count",
    "max_results",
    "maxOutputTokens",
    "max_tokens",
];

/// Clamps under `crates` that the scan accepts: `(file, text on the line, reason)`. The text
/// keeps an entry on its line when other lines of the file move. Each reason says why the value
/// is not a client limit lowered in silence (reaudit 2026-12-06c appendix A, OK rows).
pub const CLAMP_ALLOWLIST: [(&str, &str, &str); 27] = [
    (
        "crates/api-http/src/inbound.rs",
        "limit.max_bytes.min(length)",
        "a declared Content-Length above the maximum is refused first; this only picks the read bound",
    ),
    (
        "crates/app/src/bridge/b1.rs",
        "budget.min(max_tokens - 1)",
        "the effort-table budget of a reasoning_effort tier is a server value; a budget the client states at or above max_tokens is refused (ruling 125)",
    ),
    (
        "crates/app/src/identity/scim.rs",
        "query.count.unwrap_or(DEFAULT_PAGE).clamp(0, MAX_PAGE)",
        "SCIM `count` is truncated by the server (RFC 7644 3.4.2.4), the pagination exception of design 5227",
    ),
    (
        "crates/app/src/inference/audio.rs",
        "body.saturating_add(size).min(data.len())",
        "index arithmetic inside an audio container",
    ),
    (
        "crates/app/src/inference/controls.rs",
        "(*count).min(max_retries)",
        "operator retry counts narrowed to the accepted num_retries; a wider num_retries is refused in domain controls",
    ),
    (
        "crates/app/src/inference/rag/query.rs",
        "self.limits.rerank_timeout",
        "deadline: the earlier of the parent deadline and the operator rerank timeout",
    ),
    (
        "crates/app/src/integrations/payloads.rs",
        "let messages_budget = ",
        "logging payload cut to the policy max_content_bytes (stored log content, not a request)",
    ),
    (
        "crates/app/src/integrations/payloads.rs",
        "let response_budget = ",
        "logging payload cut to the policy max_content_bytes (stored log content, not a request)",
    ),
    (
        "crates/app/src/mcp/call.rs",
        "asked.max(Money::ZERO).min(reserved)",
        "a guardrail cost override settles at no more than the reservation; the excess is logged",
    ),
    (
        "crates/app/src/passthrough/mod.rs",
        "target.body_limit.min(MAX_BODY_BYTES)",
        "internal memory bound for reading a batch-create response; a larger one fails, it is not cut",
    ),
    (
        "crates/app/src/platform/decisions/mod.rs",
        "self.limits.max_image_bytes.min(remaining)",
        "fetch budget from two operator limits; an image over it is refused",
    ),
    (
        "crates/app/src/resources/files.rs",
        "declared.min(limit.file_bytes)",
        "upload reservation size; bytes past the limit are refused with 413, not cut",
    ),
    (
        "crates/app/src/router/queue.rs",
        "self.limits.poll.min(left)",
        "poll pause bounded by the remaining deadline",
    ),
    (
        "crates/app/src/sandbox/session.rs",
        "profile.max_turn_seconds.min(lifetime_secs)",
        "the operator's turn cap held within the session lifetime the client narrowed (ruling 134); no client value is lowered",
    ),
    (
        "crates/app/src/session/engine.rs",
        "self.cfg.limits.max_turn_window",
        "billing observation bounded by the operator turn window, which closes there",
    ),
    (
        "crates/app/src/session/realtime.rs",
        "asked.min(cap)",
        "fixed by lane realtime-frames (ruling 123: Gemini Live maxOutputTokens above the cap is refused); remove after merge",
    ),
    (
        "crates/client/src/request.rs",
        "w.min(MAX_RETRY_AFTER)",
        "the SDK bounds the server's Retry-After",
    ),
    (
        "crates/domain/src/guardrails/cel_cost.rs",
        "list_len)",
        "static CEL cost estimate bounded by the configured list length",
    ),
    (
        "crates/domain/src/identity/session.rs",
        "left.min(limit)",
        "session lifetime: the earlier of the idle and the absolute expiry",
    ),
    (
        "crates/domain/src/mcp/semantic.rs",
        "k.min(self.top_k)",
        "the MCP semantic-filter top_k override narrows the platform setting (design 5227 exception)",
    ),
    (
        "crates/domain/src/smart_routing/complexity/post.rs",
        "asked.min(ceiling)",
        "ruling 10: the smaller of the caller's cap and the tier cap",
    ),
    (
        "crates/infra-providers-anthropic/src/chat.rs",
        "budget.min(max_tokens.saturating_sub(1))",
        "the thinking budget comes from the server's reasoning_effort table; below the minimum it is refused",
    ),
    (
        "crates/infra-providers-anthropic/src/lib.rs",
        "counted.min(window)",
        "input bound held to the context window (a bound, it limits nothing sent)",
    ),
    (
        "crates/infra-providers-aws/src/nova_sonic.rs",
        "cap.min(DEFAULT_MAX_TOKENS)",
        "server default when the client sent none; a client value above the cap is refused by RealtimeEndpoint::refuse_client",
    ),
    (
        "crates/infra-providers-core/src/deadline.rs",
        "end.min(request_budget)",
        "connect deadline bounded by the total deadline",
    ),
    (
        "crates/infra-redis/src/mcp.rs",
        "limit.min(MAX_INDEX_READ)",
        "internal owner-index read bound; callers pass internal limits",
    ),
    (
        "crates/infra-redis/src/mcp.rs",
        "limit.min(MAX_PAGE)",
        "an mcp-sessions limit outside 1..=200 is refused earlier (app mcp/sessions.rs LimitOutOfRange); defensive",
    ),
];

/// `_actor` parameters inside an `impl ... *Flows for ...` that the scan accepts:
/// `(file, text on the line, reason)`.
pub const UNUSED_ACTOR_ALLOWLIST: [(&str, &str, &str); 1] = [(
    "crates/app/src/admin/system.rs",
    "fn egress_ips(",
    "fixed by lane visible-scope-sweep (I76: egress ips take the system read check); remove after merge",
)];

const ACTOR_SCOPE_HELPERS: [&str; 2] = ["fn actor_orgs(", "fn actor_teams("];

/// Files under `crates` that may define `fn actor_orgs`/`fn actor_teams`.
pub const ACTOR_SCOPE_HELPER_ALLOWLIST: [(&str, &str); 5] = [
    (
        "crates/app/src/platform/mod.rs",
        "the one admin reach helper of the platform resources",
    ),
    (
        "crates/app/src/agents/service.rs",
        "fixed by lane visible-scope-sweep (agent lists read the visible scope); remove after merge",
    ),
    (
        "crates/app/src/policy/admin.rs",
        "fixed by lane visible-scope-sweep (policy lists reach organizations through admin_reach); remove after merge",
    ),
    (
        "crates/app/src/policy/preview.rs",
        "fixed by lane visible-scope-sweep; remove after merge",
    ),
    (
        "crates/app/src/policy/templates.rs",
        "fixed by lane visible-scope-sweep; remove after merge",
    ),
];

const ADMIN_RESOURCE_FILE: &str = "crates/domain/src/authz.rs";
const ADMIN_RESOURCE_ENUM: &str = "pub enum AdminResource {";
const AUTHZ_MATRIX_FILE: &str = "tests/test_suite/fixtures/admin/authz_matrix.toml";

/// `AdminResource` variants that no authz matrix row names yet, each with the reason. A new
/// variant needs rows; an entry leaves this list when its rows are written.
pub const MATRIX_ROW_PENDING: [(&str, &str); 42] = [
    ("Users", MATRIX_ROWS_NOT_WRITTEN),
    ("Memberships", MATRIX_ROWS_NOT_WRITTEN),
    ("Tags", MATRIX_ROWS_NOT_WRITTEN),
    ("ModelGroups", MATRIX_ROWS_NOT_WRITTEN),
    ("Deployments", MATRIX_ROWS_NOT_WRITTEN),
    ("Plugins", MATRIX_ROWS_NOT_WRITTEN),
    ("AuditLogs", MATRIX_ROWS_NOT_WRITTEN),
    ("IdentityProviders", MATRIX_ROWS_NOT_WRITTEN),
    ("RoleMappings", MATRIX_ROWS_NOT_WRITTEN),
    ("ScimTokens", MATRIX_ROWS_NOT_WRITTEN),
    ("ScimGuard", MATRIX_ROWS_NOT_WRITTEN),
    ("EmailDomains", MATRIX_ROWS_NOT_WRITTEN),
    ("JwtKeyMappings", MATRIX_ROWS_NOT_WRITTEN),
    ("UserIdentities", MATRIX_ROWS_NOT_WRITTEN),
    ("AuthSettings", MATRIX_ROWS_NOT_WRITTEN),
    ("AuthPolicy", MATRIX_ROWS_NOT_WRITTEN),
    ("Sessions", MATRIX_ROWS_NOT_WRITTEN),
    ("Invitations", MATRIX_ROWS_NOT_WRITTEN),
    ("License", MATRIX_ROWS_NOT_WRITTEN),
    ("DeploymentIdentity", MATRIX_ROWS_NOT_WRITTEN),
    ("GatedConfigs", MATRIX_ROWS_NOT_WRITTEN),
    ("McpOpenapiSpecs", MATRIX_ROWS_NOT_WRITTEN),
    ("McpStdioSpecs", MATRIX_ROWS_NOT_WRITTEN),
    ("McpToolsets", MATRIX_ROWS_NOT_WRITTEN),
    ("McpGrants", MATRIX_ROWS_NOT_WRITTEN),
    ("McpSubmissions", MATRIX_ROWS_NOT_WRITTEN),
    ("McpSessions", MATRIX_ROWS_NOT_WRITTEN),
    ("McpUserCredentials", MATRIX_ROWS_NOT_WRITTEN),
    ("McpPermissions", MATRIX_ROWS_NOT_WRITTEN),
    (
        "McpToolPrices",
        "fixed by lane visible-scope-sweep (I75 matrix rows); remove after merge",
    ),
    ("McpSettings", MATRIX_ROWS_NOT_WRITTEN),
    ("McpCatalog", MATRIX_ROWS_NOT_WRITTEN),
    ("Tools", MATRIX_ROWS_NOT_WRITTEN),
    ("OauthClients", MATRIX_ROWS_NOT_WRITTEN),
    (
        "System",
        "fixed by lane visible-scope-sweep (I76 matrix rows); remove after merge",
    ),
    ("EndUsers", MATRIX_ROWS_NOT_WRITTEN),
    ("AccessGroups", MATRIX_ROWS_NOT_WRITTEN),
    ("Grants", MATRIX_ROWS_NOT_WRITTEN),
    ("TenantDefaults", MATRIX_ROWS_NOT_WRITTEN),
    ("ProviderSpecs", MATRIX_ROWS_NOT_WRITTEN),
    ("Cache", MATRIX_ROWS_NOT_WRITTEN),
    ("JobRuns", MATRIX_ROWS_NOT_WRITTEN),
];
const MATRIX_ROWS_NOT_WRITTEN: &str =
    "gap found when the check was added: no matrix row written yet (reaudit 2026-12-06c)";

pub const ENV_ALLOWLIST: [(&str, &str); 24] = [
    (
        "tests/test_suite/src/live.rs",
        "the live gate reads the mode and the required variables",
    ),
    (
        "tests/test_suite/src/env.rs",
        "local service variables of the test harness",
    ),
    (
        "tests/test_suite/src/sdk.rs",
        "SDK harness settings gated through the live module",
    ),
    (
        "tests/test_suite/bin/bench_hot_account.rs",
        "benchmark driver reads the admin database variable",
    ),
    (
        "xtask/src/db.rs",
        "database helper reads the admin database variable",
    ),
    (
        "xtask/src/license_keys.rs",
        "signing key pin handed to the signer process",
    ),
    (
        "xtask/src/main.rs",
        "ttfb-probe names the variable that holds the probe key",
    ),
    (
        "xtask/src/release.rs",
        "PATH inspection for the python-free precondition",
    ),
    ("xtask/src/repo.rs", "cargo-provided manifest directory"),
    (
        "tests/test_suite/suite/infra_cloud_auth/gcp.rs",
        "asserts the ambient credentials variable is absent",
    ),
    (
        "tests/test_suite/suite/infra_http/client.rs",
        "child process role selector",
    ),
    (
        "tests/test_suite/suite/infra_integrations/generic_api.rs",
        "home directory of the test user",
    ),
    (
        "tests/test_suite/suite/infra_integrations/otlp.rs",
        "home directory of the test user",
    ),
    (
        "tests/test_suite/suite/infra_secrets/envelope.rs",
        "child process role, variables set only in the child",
    ),
    (
        "tests/test_suite/suite/infra_secrets/resolver.rs",
        "child process role, variables set only in the child",
    ),
    (
        "tests/test_suite/bin/fake_harness_cli.rs",
        "stand-in CLI child process reads the variables its turn script names",
    ),
    (
        "tests/test_suite/suite/client/vscode.rs",
        "PATH handed to the extension test runner after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/agents.rs",
        "PATH handed to the agent stand-in launcher",
    ),
    (
        "tests/test_suite/suite/cli/chat.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/mod.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/updown.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/deploy/mod.rs",
        "PATH inspection for required tools and the network opt-in gate",
    ),
    (
        "tests/test_suite/src/console.rs",
        "the frontend harness reads the network and browser opt-in switches and hands PATH and HOME to node and playwright",
    ),
    (
        "tests/test_suite/bin/stdio_mcp_fixture.rs",
        "stdio MCP stand-in dumps the environment it was launched with so tests see what the runner passed",
    ),
];

/// Production files under `crates` that read the process environment, each with the number of
/// lines that do and the design rule that allows it (the configuration itself never comes from
/// the environment). A further read in a listed file fails the scan like one in any other file.
pub const CRATE_ENV_READS: [(&str, usize, &str); 6] = [
    (
        "crates/infra-secrets/src/backends/env.rs",
        1,
        "the `secret://env/<VAR>` secret backend (design §8.13 bootstrap credentials of the cloud secret backends, appendix A.3.5 local row)",
    ),
    (
        "crates/infra-cloud-auth/src/azure.rs",
        1,
        "Azure host credential chain: environment service principal, workload identity, managed identity (appendix A.3.5 Azure AD row, design §8.13 host identity rule)",
    ),
    (
        "crates/infra-cloud-auth/src/gcp.rs",
        1,
        "GCP application default credentials take only the file the environment names and the metadata server (design §8.14 cloud SDK boundary)",
    ),
    (
        "crates/cli/src/store/mod.rs",
        1,
        "`ProcessEnv`, the one `EnvSource` of the client CLI: `LITELLM_API_KEY`, `LITELLM_CONFIG_DIR`, `HOME`, `CODEX_HOME` (P11 plan S2 and Task 14, design §8.27.1)",
    ),
    (
        "crates/server/src/startup.rs",
        1,
        "names of legacy `OTEL_*` variables reported as ignored; values are never read (design §8.19.7)",
    ),
    (
        "crates/infra-postgres/build.rs",
        2,
        "cargo-provided `CARGO_MANIFEST_DIR` and `OUT_DIR` of the build script",
    ),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), XtaskError> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        if entry.file_type()?.is_dir() {
            if !SKIPPED_DIRS.iter().any(|skipped| name == *skipped) {
                rust_files(&path, out)?;
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn skips_string_or_comment(bytes: &[u8], at: usize) -> Option<usize> {
    match *bytes.get(at)? {
        b'"' => {
            let mut index = at + 1;
            while let Some(byte) = bytes.get(index) {
                match byte {
                    b'\\' => index += 2,
                    b'"' => return Some(index + 1),
                    _ => index += 1,
                }
            }
            Some(bytes.len())
        }
        b'/' if bytes.get(at + 1) == Some(&b'/') => Some(
            bytes
                .get(at..)?
                .iter()
                .position(|b| *b == b'\n')
                .map_or(bytes.len(), |end| at + end),
        ),
        b'\'' => match (bytes.get(at + 1), bytes.get(at + 2), bytes.get(at + 3)) {
            (Some(b'\\'), _, Some(b'\'')) => Some(at + 4),
            (Some(b'\\'), _, _) => Some(at + 2),
            (Some(_), Some(b'\''), _) => Some(at + 3),
            _ => None,
        },
        _ => None,
    }
}

fn matching_brace(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut index = open;
    while let Some(byte) = bytes.get(index) {
        if let Some(next) = skips_string_or_comment(bytes, index) {
            index = next;
            continue;
        }
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
        index += 1;
    }
    None
}

fn line_of(text: &str, offset: usize) -> usize {
    text.as_bytes()
        .iter()
        .take(offset)
        .filter(|b| **b == b'\n')
        .count()
        + 1
}

fn next_open_brace(text: &str, from: usize) -> Option<usize> {
    text.get(from..)?.find('{').map(|at| from + at)
}

fn is_pure_comment(line: &str) -> bool {
    line.trim_start().starts_with("//")
}

fn line_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    let env_allowed = ENV_ALLOWLIST.iter().any(|(allowed, _)| *allowed == rel);
    let skip_file_allowed = SKIP_FILE_ALLOWED.contains(&rel);
    let mut out = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let mut flag = |rule| {
            out.push(Violation {
                path: path.to_path_buf(),
                line: index + 1,
                rule,
            });
        };
        if line.contains(IGNORE_NEEDLE) {
            flag(ScanRule::IgnoreAttribute);
        }
        if !env_allowed && ENV_NEEDLES.iter().any(|needle| line.contains(needle)) {
            flag(ScanRule::DirectEnvRead);
        }
        if !skip_file_allowed && !is_pure_comment(line) && line.contains(SKIP_FILE_NEEDLE) {
            flag(ScanRule::DirectSkipFileWrite);
        }
    }
    out
}

/// Refusal reasons spelled as literals in production code outside the allowlist.
fn refusal_reason_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    if REFUSAL_REASON_ALLOWLIST
        .iter()
        .any(|(allowed, _)| *allowed == rel)
    {
        return Vec::new();
    }
    text.lines()
        .enumerate()
        .filter(|(_, line)| {
            !is_pure_comment(line)
                && REFUSAL_REASON_NEEDLES
                    .iter()
                    .any(|needle| line.contains(needle))
        })
        .map(|(index, _)| Violation {
            path: path.to_path_buf(),
            line: index + 1,
            rule: ScanRule::RetypedRefusalReason,
        })
        .collect()
}

/// Environment reads in production code beyond what `CRATE_ENV_READS` allows for the file.
fn crate_env_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    let allowed = CRATE_ENV_READS
        .iter()
        .find(|(file, _, _)| *file == rel)
        .map_or(0, |(_, reads, _)| *reads);
    let reads: Vec<usize> = text
        .lines()
        .enumerate()
        .filter(|(_, line)| ENV_NEEDLES.iter().any(|needle| line.contains(needle)))
        .map(|(index, _)| index + 1)
        .collect();
    if reads.len() <= allowed {
        return Vec::new();
    }
    reads
        .into_iter()
        .map(|line| Violation {
            path: path.to_path_buf(),
            line,
            rule: ScanRule::DirectEnvRead,
        })
        .collect()
}

fn listed(allowlist: &[(&str, &str, &str)], rel: &str, line: &str) -> bool {
    allowlist
        .iter()
        .any(|(file, text, _)| *file == rel && line.contains(text))
}

/// Clamps of a client-derived limit in production code outside `CLAMP_ALLOWLIST`.
fn clamp_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| {
            !is_pure_comment(line)
                && CLAMP_CALLS.iter().any(|call| line.contains(call))
                && CLIENT_LIMIT_NEEDLES
                    .iter()
                    .any(|needle| line.contains(needle))
                && !listed(&CLAMP_ALLOWLIST, rel, line)
        })
        .map(|(index, _)| Violation {
            path: path.to_path_buf(),
            line: index + 1,
            rule: ScanRule::ClampedClientValue,
        })
        .collect()
}

/// The byte ranges of the bodies of `impl ... *Flows for ...` blocks, the `flows!` form
/// included: from the first `{` after the header to its matching brace.
fn flows_impl_bodies(text: &str) -> Vec<(usize, usize)> {
    let mut bodies = Vec::new();
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let header = !is_pure_comment(line)
            && line.find("Flows for ").is_some_and(|at| {
                at > 0
                    && line
                        .as_bytes()
                        .get(at - 1)
                        .copied()
                        .is_some_and(is_ident_byte)
            });
        if header
            && let Some(open) = next_open_brace(text, offset)
            && let Some(close) = matching_brace(text, open)
        {
            bodies.push((open, close));
        }
        offset += line.len();
    }
    bodies
}

/// `_actor` parameters inside admin flow implementations outside `UNUSED_ACTOR_ALLOWLIST`.
fn unused_actor_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    let bodies = flows_impl_bodies(text);
    let mut out = Vec::new();
    let mut offset = 0usize;
    for (index, line) in text.split_inclusive('\n').enumerate() {
        let inside = bodies
            .iter()
            .any(|(open, close)| offset > *open && offset < *close);
        if inside
            && !is_pure_comment(line)
            && line.contains("_actor:")
            && !listed(&UNUSED_ACTOR_ALLOWLIST, rel, line)
        {
            out.push(Violation {
                path: path.to_path_buf(),
                line: index + 1,
                rule: ScanRule::UnusedActorInFlows,
            });
        }
        offset += line.len();
    }
    out
}

/// Definitions of `actor_orgs`/`actor_teams` outside `ACTOR_SCOPE_HELPER_ALLOWLIST`.
fn actor_helper_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    if ACTOR_SCOPE_HELPER_ALLOWLIST
        .iter()
        .any(|(allowed, _)| *allowed == rel)
    {
        return Vec::new();
    }
    text.lines()
        .enumerate()
        .filter(|(_, line)| {
            !is_pure_comment(line) && ACTOR_SCOPE_HELPERS.iter().any(|fun| line.contains(fun))
        })
        .map(|(index, _)| Violation {
            path: path.to_path_buf(),
            line: index + 1,
            rule: ScanRule::ActorScopeHelperCopy,
        })
        .collect()
}

/// The variants of `AdminResource` with their lines: the identifiers of the enum body, doc
/// comments and attributes skipped.
fn admin_resource_variants(text: &str) -> Vec<(usize, &str)> {
    let Some(start) = text.find(ADMIN_RESOURCE_ENUM) else {
        return Vec::new();
    };
    let open = start + ADMIN_RESOURCE_ENUM.len() - 1;
    let Some(body) = matching_brace(text, open).and_then(|close| text.get(open + 1..close)) else {
        return Vec::new();
    };
    let first_line = line_of(text, open + 1);
    body.lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let trimmed = line.trim();
            let name = trimmed.strip_suffix(',').unwrap_or(trimmed);
            let variant = !name.is_empty() && name.bytes().all(is_ident_byte);
            variant.then_some((first_line + index, name))
        })
        .collect()
}

/// `AdminResource` variants that no row of the authz matrix names, outside
/// `MATRIX_ROW_PENDING`. A row names its resource as its third string.
fn matrix_row_violations(root: &Path) -> Result<Vec<Violation>, XtaskError> {
    let enum_path = root.join(ADMIN_RESOURCE_FILE);
    let matrix_path = root.join(AUTHZ_MATRIX_FILE);
    if !enum_path.is_file() || !matrix_path.is_file() {
        return Ok(Vec::new());
    }
    let source = std::fs::read_to_string(&enum_path)?;
    let matrix = std::fs::read_to_string(&matrix_path)?;
    Ok(admin_resource_variants(&source)
        .into_iter()
        .filter(|(_, name)| {
            !matrix.contains(&format!("\", \"{name}\", \""))
                && !MATRIX_ROW_PENDING
                    .iter()
                    .any(|(pending, _)| pending == name)
        })
        .map(|(line, _)| Violation {
            path: enum_path.clone(),
            line,
            rule: ScanRule::AdminResourceWithoutMatrixRow,
        })
        .collect())
}

struct TestFn<'a> {
    name: &'a str,
    offset: usize,
    body: &'a str,
}

fn is_test_attribute(line: &str) -> bool {
    let line = line.trim();
    line == "#[test]" || line.starts_with("#[tokio::test")
}

fn test_functions(text: &str) -> Vec<TestFn<'_>> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    let mut recent: Vec<&str> = Vec::new();
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let declared = trimmed
            .strip_prefix("async fn ")
            .or_else(|| trimmed.strip_prefix("fn "));
        if let Some(rest) = declared
            && recent.iter().any(|attribute| is_test_attribute(attribute))
        {
            let name_end = rest
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            if let Some(open) = next_open_brace(text, offset)
                && let Some(close) = matching_brace(text, open)
                && let Some(name) = rest.get(..name_end)
                && let Some(body) = text.get(open..=close)
            {
                out.push(TestFn { name, offset, body });
            }
        }
        if trimmed.starts_with("#[") {
            recent.push(line);
        } else if !trimmed.trim().is_empty() {
            recent.clear();
        }
        offset += line.len();
    }
    out
}

fn live_module_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let named_live = trimmed
            .strip_prefix("mod live")
            .or_else(|| trimmed.strip_prefix("pub mod live"))
            .or_else(|| trimmed.strip_prefix("pub(crate) mod live"));
        if named_live.is_some_and(|rest| rest.trim_start().starts_with('{'))
            && let Some(open) = next_open_brace(text, offset)
            && let Some(close) = matching_brace(text, open)
        {
            ranges.push((open, close));
        }
        offset += line.len();
    }
    ranges
}

fn gate_violations(text: &str, path: &Path) -> Vec<Violation> {
    let ranges = live_module_ranges(text);
    test_functions(text)
        .into_iter()
        .filter(|function| {
            let live_named = function.name.ends_with(LIVE_SUFFIX);
            let in_live_module = ranges
                .iter()
                .any(|(open, close)| function.offset > *open && function.offset < *close);
            (live_named || in_live_module)
                && !LIVE_CALLS.iter().any(|call| function.body.contains(call))
        })
        .map(|function| Violation {
            path: path.to_path_buf(),
            line: line_of(text, function.offset),
            rule: ScanRule::LiveTestWithoutGate,
        })
        .collect()
}

fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// The content of the Rust string literal (`"..."`, `r"..."` or `r#"..."#`) starting at `at`,
/// with the offset of its first content byte.
fn string_literal(text: &str, at: usize) -> Option<(usize, &str)> {
    let bytes = text.as_bytes();
    if bytes.get(at) == Some(&b'"') {
        let start = at + 1;
        let mut index = start;
        while let Some(byte) = bytes.get(index) {
            match byte {
                b'\\' => index += 2,
                b'"' => return Some((start, text.get(start..index)?)),
                _ => index += 1,
            }
        }
        return None;
    }
    if bytes.get(at) != Some(&b'r') {
        return None;
    }
    let hashes = bytes
        .get(at + 1..)?
        .iter()
        .take_while(|b| **b == b'#')
        .count();
    let quote = at + 1 + hashes;
    if bytes.get(quote) != Some(&b'"') {
        return None;
    }
    let start = quote + 1;
    let closing = format!("\"{}", "#".repeat(hashes));
    let end = text.get(start..)?.find(&closing)?;
    Some((start, text.get(start..start + end)?))
}

/// The SQL tokens with their byte offsets: upper-cased words and single punctuation bytes;
/// string literals, quoted identifiers and comments are skipped.
fn sql_tokens(sql: &str) -> Vec<(usize, String)> {
    let bytes = sql.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while let Some(&byte) = bytes.get(index) {
        let skip_to = match byte {
            b'\'' | b'"' => bytes
                .get(index + 1..)
                .and_then(|rest| rest.iter().position(|b| *b == byte))
                .map_or(bytes.len(), |end| index + end + 2),
            b'-' if bytes.get(index + 1) == Some(&b'-') => sql
                .get(index..)
                .and_then(|rest| rest.find('\n'))
                .map_or(bytes.len(), |end| index + end),
            b'/' if bytes.get(index + 1) == Some(&b'*') => sql
                .get(index..)
                .and_then(|rest| rest.find("*/"))
                .map_or(bytes.len(), |end| index + end + 2),
            _ => index,
        };
        if skip_to != index {
            index = skip_to;
        } else if is_ident_byte(byte) {
            let len = bytes.get(index..).map_or(0, |rest| {
                rest.iter().take_while(|b| is_ident_byte(**b)).count()
            });
            let word = sql.get(index..index + len).unwrap_or_default();
            tokens.push((index, word.to_ascii_uppercase()));
            index += len;
        } else {
            if !byte.is_ascii_whitespace() {
                tokens.push((index, char::from(byte).to_string()));
            }
            index += 1;
        }
    }
    tokens
}

/// Offsets of the star projections in `sql`: a `*` or a qualified `alias.*` that directly
/// follows SELECT, DISTINCT, RETURNING or a select-list comma. `count(*)`, a row value such as
/// `f(t.*)` and a multiplication are not projections.
fn star_projections(sql: &str) -> Vec<usize> {
    let tokens = sql_tokens(sql);
    let token = |at: usize| tokens.get(at).map(|(_, token)| token.as_str());
    let mut out = Vec::new();
    for (at, (offset, current)) in tokens.iter().enumerate() {
        if current != "*" {
            continue;
        }
        let qualified = at >= 2
            && token(at - 1) == Some(".")
            && token(at - 2).is_some_and(|word| word.bytes().all(is_ident_byte));
        let head = if qualified { at - 2 } else { at };
        if head > 0 && token(head - 1).is_some_and(|prev| STAR_PRECEDERS.contains(&prev)) {
            out.push(*offset);
        }
    }
    out
}

/// Star projections inside the SQL text of the compile-time checked sqlx macros (design §3:
/// every query names its columns).
fn sql_violations(text: &str, path: &Path) -> Vec<Violation> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    for (needle, typed) in SQL_MACROS {
        let mut from = 0usize;
        while let Some(found) = text.get(from..).and_then(|rest| rest.find(needle)) {
            let at = from + found;
            from = at + needle.len();
            if at > 0 && bytes.get(at - 1).copied().is_some_and(is_ident_byte) {
                continue;
            }
            let mut arg = from;
            if typed {
                match text.get(arg..).and_then(|rest| rest.find(',')) {
                    Some(comma) => arg += comma + 1,
                    None => continue,
                }
            }
            while bytes.get(arg).is_some_and(u8::is_ascii_whitespace) {
                arg += 1;
            }
            let Some((start, sql)) = string_literal(text, arg) else {
                continue;
            };
            out.extend(star_projections(sql).into_iter().map(|offset| Violation {
                path: path.to_path_buf(),
                line: line_of(text, start + offset),
                rule: ScanRule::SelectStar,
            }));
        }
    }
    out.sort_by_key(|violation| violation.line);
    out
}

fn relative(root: &Path, file: &Path) -> String {
    file.strip_prefix(root)
        .unwrap_or(file)
        .to_string_lossy()
        .replace('\\', "/")
}

pub fn scan(root: &Path) -> Result<Vec<Violation>, XtaskError> {
    let mut files = Vec::new();
    for scan_root in SCAN_ROOTS {
        let dir = root.join(scan_root);
        if dir.is_dir() {
            rust_files(&dir, &mut files)?;
        }
    }
    let mut sql_only = Vec::new();
    for scan_root in SQL_ONLY_ROOTS {
        let dir = root.join(scan_root);
        if dir.is_dir() {
            rust_files(&dir, &mut sql_only)?;
        }
    }
    let mut violations = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file)?;
        let rel = relative(root, &file);
        violations.extend(line_violations(&rel, &text, &file));
        violations.extend(gate_violations(&text, &file));
        violations.extend(sql_violations(&text, &file));
    }
    for file in sql_only {
        let text = std::fs::read_to_string(&file)?;
        let rel = relative(root, &file);
        violations.extend(sql_violations(&text, &file));
        violations.extend(refusal_reason_violations(&rel, &text, &file));
        violations.extend(crate_env_violations(&rel, &text, &file));
        violations.extend(clamp_violations(&rel, &text, &file));
        violations.extend(unused_actor_violations(&rel, &text, &file));
        violations.extend(actor_helper_violations(&rel, &text, &file));
    }
    violations.extend(matrix_row_violations(root)?);
    Ok(violations)
}
