//! The aggregate checks of the P10 exit (plan Task 48): each one reads the fixtures, the
//! management document, the console registry or the source it is about, and asserts something
//! that can fail. The checks that need a running gateway (a sample request per write route and the
//! secret canary walk) are `http_identity::admin_samples`, because the rig they use is private to
//! that module; `every_sample_route_exists_in_the_management_document` here ties its fixture to
//! the document.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ::xtask::parity::rows::extract_a1_a2;
use axum::extract::FromRequestParts;
use litellm_api_http::admin::extract::Page;
use litellm_api_http::admin::openapi::admin_document;
use litellm_api_http::admin::paging::{decode_cursor, encode_cursor};
use litellm_test_suite::workspace_root;
use serde_json::Value;

fn read(relative: &str) -> String {
    std::fs::read_to_string(workspace_root().join(relative))
        .unwrap_or_else(|error| panic!("{relative}: {error}"))
}

fn files_under(dir: &Path, extension: &str, skip: &[&str]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if skip.contains(&name.as_str()) {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == extension) {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn toml_rows(relative: &str) -> Vec<[String; 4]> {
    let table: toml::Table = read(relative).parse().unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let cells: Vec<String> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|cell| cell.as_str().unwrap().to_owned())
                .collect();
            <[String; 4]>::try_from(cells)
                .unwrap_or_else(|cells| panic!("{relative}: a row has four cells: {cells:?}"))
        })
        .collect()
}

/// `(METHOD, path)` of every operation of the management document and of the data-plane document
/// (the console's public and plugin routes are documented there).
fn documented() -> BTreeSet<(String, String)> {
    [
        admin_document().unwrap(),
        litellm_api_http::data_plane_openapi::data_plane_document().unwrap(),
    ]
    .iter()
    .flat_map(|text| {
        let doc: Value = serde_json::from_str(text).unwrap();
        doc["paths"]
            .as_object()
            .unwrap()
            .iter()
            .flat_map(|(path, item)| {
                item.as_object()
                    .unwrap()
                    .keys()
                    .map(|method| (method.to_uppercase(), path.clone()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    })
    .collect()
}

const PARITY: &str = "tests/test_suite/fixtures/admin/parity";

/// The appendix A.2 groups P10 owns, and the fixtures that map their legacy routes (design
/// appendix A.2 numbers its groups by heading order: g26 is Keys).
const GROUPS: [(u8, &[&str]); 13] = [
    (26, &["g26-keys"]),
    (27, &["g27-orgs-teams-projects", "g27-users-endusers"]),
    (28, &["g28-access-groups", "g28-me", "g28-models"]),
    (29, &["g29-catalog"]),
    (32, &["g32-routing"]),
    (
        33,
        &[
            "g33-analytics",
            "g33-audit",
            "g33-billing",
            "g33-spend-logs",
            "g33-spend",
        ],
    ),
    (34, &["g34-budgets-tags"]),
    (35, &["g35-pricing"]),
    (38, &["g38-cache"]),
    (42, &["g42-secret-backends", "g42-settings"]),
    (43, &["g43-ui-config"]),
    (48, &["g48-console-assets"]),
    (49, &["g49-health", "g49-warnings"]),
];

/// The groups whose every legacy route belongs to P10: their fixtures cover the appendix rows of
/// the group exactly, no more and no fewer.
const WHOLE_GROUPS: [u8; 8] = [26, 27, 29, 32, 34, 35, 38, 48];

/// `route` targets that are not operations of the management document: the console's own static
/// routes (design §8.25.1, §8.25.2).
const STATIC_TARGETS: [(&str, &str); 3] = [("GET", "/"), ("GET", "/swagger"), ("GET", "/ui")];

#[test]
fn admin_parity_every_group_row_has_exactly_one_entry_and_route_rows_exist_in_openapi() {
    let design = read("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md");
    let inventory = extract_a1_a2(&design).unwrap();
    // `A2-gNN:METHOD /path` split into the group and the route.
    let appendix: Vec<(u8, String)> = inventory
        .rows
        .iter()
        .filter_map(|row| {
            let rest = row.id.0.strip_prefix("A2-g")?;
            let (group, route) = rest.split_once(':')?;
            Some((group.parse().ok()?, route.to_owned()))
        })
        .collect();
    assert!(
        appendix.len() > 900,
        "the appendix inventory is read: {}",
        appendix.len()
    );
    let anywhere: BTreeSet<&str> = appendix.iter().map(|(_, route)| route.as_str()).collect();
    let documented = documented();
    for (group, fixtures) in GROUPS {
        let mut mapped: BTreeSet<String> = BTreeSet::new();
        for fixture in fixtures {
            let rows = toml_rows(&format!("{PARITY}/{fixture}.toml"));
            assert!(!rows.is_empty(), "{fixture} has no rows");
            for [method, path, disposition, detail] in rows {
                let route = format!("{method} {path}");
                assert!(
                    anywhere.contains(route.as_str()),
                    "{fixture}: `{route}` is not a row of appendix A.2"
                );
                assert!(
                    mapped.insert(route.clone()),
                    "{fixture}: `{route}` is mapped twice in group g{group}"
                );
                match disposition.as_str() {
                    "route" => {
                        let mut words = detail.split_whitespace();
                        let (Some(target_method), Some(target)) = (words.next(), words.next())
                        else {
                            panic!("{fixture}: `{route}` names no route: {detail}");
                        };
                        let target = target.split('?').next().unwrap();
                        let known = documented
                            .contains(&(target_method.to_owned(), target.to_owned()))
                            || STATIC_TARGETS.contains(&(target_method, target));
                        assert!(
                            known,
                            "{fixture}: `{route}` points at `{target_method} {target}`, which \
                             neither the document nor the static routes have"
                        );
                    }
                    "not_applicable" | "other_phase" | "replaced_by_bootstrap_config" => assert!(
                        detail.len() > 10,
                        "{fixture}: `{route}` carries no reason: {detail}"
                    ),
                    other => panic!(
                        "{fixture}: `{route}` has the disposition `{other}`; every group is merged, \
                         so a row is a route or says why it is not"
                    ),
                }
            }
        }
        if WHOLE_GROUPS.contains(&group) {
            let expected: BTreeSet<String> = appendix
                .iter()
                .filter(|(number, _)| *number == group)
                .map(|(_, route)| route.clone())
                .collect();
            assert!(!expected.is_empty(), "g{group} has appendix rows");
            let missing: Vec<&String> = expected.difference(&mapped).collect();
            let extra: Vec<&String> = mapped.difference(&expected).collect();
            assert!(
                missing.is_empty() && extra.is_empty(),
                "g{group}: the fixtures miss {missing:?} and map {extra:?} that are not its rows"
            );
        }
    }
}

/// The write operations a sample may name: a method that changes state.
fn is_write(method: &str) -> bool {
    matches!(method, "POST" | "PUT" | "PATCH" | "DELETE")
}

/// Path templates compare by shape: a `{name}` or `${name}` segment is one wildcard, and a query
/// string is not part of the path.
fn shape(path: &str) -> String {
    path.split('?')
        .next()
        .unwrap_or_default()
        .split('/')
        .map(|segment| {
            if segment.contains('{') && segment.contains('}') && !segment.contains(':') {
                "{}".to_owned()
            } else {
                segment.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// The document operation a sample step names: its own shape when the document has it, else the
/// only operation of that method whose template the concrete path is an instance of (a literal
/// segment of the sample, such as a seeded sequence number or a fixed credential name, fills a
/// `{name}` segment). Several such operations name none, so an ambiguous sample fails.
fn operation_of(
    ops: &BTreeSet<(String, String)>,
    method: &str,
    path: &str,
) -> Option<(String, String)> {
    let exact = (method.to_owned(), shape(path));
    if ops.contains(&exact) {
        return Some(exact);
    }
    let segments: Vec<&str> = exact.1.split('/').collect();
    let mut matching = ops.iter().filter(|(op_method, template)| {
        let template: Vec<&str> = template.split('/').collect();
        op_method == method
            && template.len() == segments.len()
            && template
                .iter()
                .zip(&segments)
                .all(|(fixed, given)| *fixed == "{}" || fixed == given)
    });
    let first = matching.next()?;
    matching.next().is_none().then(|| first.clone())
}

/// The steps of every `samples/*.toml`.
fn sample_steps() -> Vec<toml::Value> {
    files_under(
        &workspace_root().join("tests/test_suite/fixtures/admin/samples"),
        "toml",
        &[],
    )
    .iter()
    .flat_map(|file| {
        let table: toml::Table = std::fs::read_to_string(file).unwrap().parse().unwrap();
        table["step"].as_array().unwrap().clone()
    })
    .collect()
}

#[test]
fn every_sample_route_exists_in_the_management_document() {
    let steps = sample_steps();
    assert!(steps.len() >= 10, "the sample scenario is not empty");
    let documented: BTreeSet<(String, String)> = documented()
        .into_iter()
        .map(|(method, path)| (method, shape(&path)))
        .collect();
    let mut writes = 0;
    for step in steps {
        let method = step["method"].as_str().unwrap();
        let path = step["path"].as_str().unwrap();
        assert!(
            operation_of(&documented, method, path).is_some(),
            "the sample `{method} {path}` is not an operation of the management document"
        );
        if is_write(method) {
            writes += 1;
            assert!(
                step.get("audit_rows").is_some(),
                "the write sample `{method} {path}` states how many audit rows it writes"
            );
        } else {
            assert_eq!(
                step.get("audit_rows").and_then(|rows| rows.as_integer()),
                Some(0),
                "a read sample `{method} {path}` writes no audit row"
            );
        }
        assert!(step["status"].as_integer().is_some(), "{method} {path}");
    }
    assert!(writes >= 8, "the scenario writes through at least 8 routes");
}

fn admin_sources() -> Vec<(String, String)> {
    let root = workspace_root();
    files_under(&root.join("crates/api-http/src/admin"), "rs", &[])
        .into_iter()
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read_to_string(&path).unwrap())
        })
        .collect()
}

/// `(function name, signature)` of every `async fn` in `text`: the text from `async fn` to the `{`
/// that opens its body.
fn async_fns(text: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("async fn ") {
        let after = &rest[at + "async fn ".len()..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        // The signature ends at the first `{` that is not part of a generic default or a pattern:
        // handler signatures contain none, so the first one opens the body.
        let end = after.find('{').unwrap_or(after.len());
        found.push((name, after[..end].to_owned()));
        rest = &after[end.min(after.len())..];
    }
    found
}

/// Handlers of `crates/api-http/src/admin` that take the router state and are public by design:
/// the master-key bootstrap, the IdP's redirect target of a debug login, and the two public
/// brand images.
const PUBLIC_HANDLERS: [(&str, &str); 4] = [
    ("bootstrap.rs", "bootstrap"),
    ("diagnostics.rs", "debug_callback"),
    ("settings.rs", "public_logo"),
    ("settings.rs", "public_favicon"),
];

#[test]
fn every_admin_route_requires_authentication_except_the_public_list() {
    let sources = admin_sources();
    assert!(sources.len() > 40, "the admin sources are read");
    let mut handlers = 0;
    let mut unauthenticated: BTreeSet<(String, String)> = BTreeSet::new();
    for (file, text) in &sources {
        for (name, signature) in async_fns(text) {
            if !signature.contains("State(") {
                continue;
            }
            handlers += 1;
            if !signature.contains("AdminCaller") {
                unauthenticated.insert((file.clone(), name));
            }
        }
    }
    assert!(handlers > 300, "the handlers are found: {handlers}");
    let public: BTreeSet<(String, String)> = PUBLIC_HANDLERS
        .iter()
        .map(|(file, name)| ((*file).to_owned(), (*name).to_owned()))
        .collect();
    assert_eq!(
        unauthenticated, public,
        "a handler without `AdminCaller` is public by design or it is a gap, and a public entry \
         that no longer exists is stale"
    );
}

/// Names that read a credential off a request; outside the files below they mean a handler
/// authenticates on its own.
const CREDENTIAL_READERS: [&str; 5] = [
    "authenticate_inference",
    "authenticate_admin",
    "ApiAuthentication",
    "read_cookies",
    "credentials(&parts.headers",
];

/// The one place that authenticates a management request, the master-key bootstrap, and the
/// invitation accept that reads the session's verified email.
const AUTHENTICATING_FILES: [&str; 3] = ["extract.rs", "bootstrap.rs", "invitations.rs"];

#[test]
fn every_admin_route_uses_admin_caller() {
    let sources = admin_sources();
    let extract = &sources
        .iter()
        .find(|(file, _)| file == "extract.rs")
        .unwrap()
        .1;
    assert!(
        extract.contains("impl<Au, T> FromRequestParts<Group<Au, T>> for AdminCaller"),
        "the extractor is where it was"
    );
    for (file, text) in &sources {
        if AUTHENTICATING_FILES.contains(&file.as_str()) || file == "openapi.rs" {
            continue;
        }
        for line in text.lines().map(str::trim) {
            if line.starts_with("//") {
                continue;
            }
            for reader in CREDENTIAL_READERS {
                assert!(
                    !line.contains(reader),
                    "{file} reads a credential with `{reader}` outside the admin extractor: {line}"
                );
            }
        }
    }
}

/// The hosted admin MCP server (design §8.17.4) sits outside `admin/` because it reads the
/// credential header itself, so the two scans above do not reach it. Its only authentication is
/// `AdminAuthority::authenticate` after the session cookie is removed; its one credential reader
/// besides that is the presence check of the header in front of it (and the forwarding of the same
/// header to the tool's route); its only handler is `serve`, which admits before anything else;
/// and every tool call goes to the management router, where `AdminCaller` authorizes it.
#[test]
fn the_hosted_admin_mcp_authenticates_only_through_the_admin_authority() {
    let text = read("crates/api-http/src/admin_mcp.rs");
    let code: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .collect();
    let lines_with = |needle: &str| -> Vec<usize> {
        code.iter()
            .enumerate()
            .filter(|(_, line)| line.contains(needle))
            .map(|(at, _)| at)
            .collect()
    };
    for reader in CREDENTIAL_READERS {
        let found = lines_with(reader);
        if reader == "credentials(&parts.headers" {
            assert_eq!(
                found.len(),
                1,
                "one presence check of the credential header"
            );
        } else {
            assert!(
                found.is_empty(),
                "admin_mcp.rs reads a credential with `{reader}`"
            );
        }
    }
    for other in [
        "authenticate_with",
        "read_cookie",
        "get(COOKIE)",
        "CookieJar",
        "SESSION_COOKIE",
    ] {
        assert!(lines_with(other).is_empty(), "admin_mcp.rs uses `{other}`");
    }
    let authenticate = lines_with(".authenticate(parts)");
    assert_eq!(
        authenticate.len(),
        1,
        "one call of AdminAuthority::authenticate"
    );
    let cookie_removed = lines_with("parts.headers.remove(COOKIE)");
    let presence = lines_with("credentials(&parts.headers");
    assert_eq!(cookie_removed.len(), 1);
    assert!(
        cookie_removed[0] < presence[0] && presence[0] < authenticate[0],
        "the cookie is removed, then the header is required, then the caller is authenticated"
    );
    assert!(
        text.contains("use crate::admin::extract::AdminAuthority;"),
        "the authority is the admin extractor's"
    );
    let handlers: Vec<String> = async_fns(&text)
        .into_iter()
        .filter(|(_, signature)| signature.contains("State("))
        .map(|(name, _)| name)
        .collect();
    assert_eq!(handlers, ["serve"], "the one handler of the hosted server");
    let serve = &text[text.find("async fn serve").unwrap()..];
    let serve = &serve[..serve.find("\n}\n").unwrap()];
    let admitted = serve.find("admitted(&st, &mut parts)").unwrap();
    assert!(
        serve[..admitted].lines().count() <= 6,
        "serve admits the request before it reads the body or calls the protocol service"
    );
    let dispatch = lines_with(".oneshot(");
    assert_eq!(dispatch.len(), 1, "one in-process dispatch");
    assert!(
        code[dispatch[0]].contains("self.management.clone().oneshot(call)"),
        "a tool call goes to the management router: {}",
        code[dispatch[0]]
    );
}

async fn page_of(query: &str) -> Result<Page, ()> {
    let (mut parts, ()) = http::Request::builder()
        .uri(format!("/x{query}"))
        .body(())
        .unwrap()
        .into_parts();
    Page::from_request_parts(&mut parts, &())
        .await
        .map_err(|_| ())
}

#[tokio::test]
async fn every_list_route_refuses_a_limit_outside_its_range_and_uses_opaque_cursors() {
    assert_eq!(page_of("").await.unwrap().limit, 50, "the default page");
    assert_eq!(page_of("?limit=1").await.unwrap().limit, 1);
    assert_eq!(page_of("?limit=200").await.unwrap().limit, 200);
    for above in ["?limit=201", "?limit=100000"] {
        assert!(
            page_of(above).await.is_err(),
            "a limit above the cap is refused, never clamped: {above}"
        );
    }
    assert!(page_of("?limit=0").await.is_err(), "zero is refused");
    assert!(page_of("?limit=many").await.is_err());
    assert_eq!(
        page_of("?cursor=abc").await.unwrap().cursor.as_deref(),
        Some("abc")
    );
    // A cursor is URL-safe base64 of a pair: it does not show the id, it decodes to it, and
    // anything that is not one this API issued is refused.
    let id = "01J9Z0ABCDEFGHJKMNPQRSTVWX";
    let cursor = encode_cursor(&"2026-12-01T00:00:00Z", id);
    assert!(!cursor.contains(id), "{cursor}");
    assert!(
        cursor
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    );
    let (key, decoded): (String, String) = decode_cursor(&cursor).unwrap();
    assert_eq!(
        (key.as_str(), decoded.as_str()),
        ("2026-12-01T00:00:00Z", id)
    );
    assert!(decode_cursor::<String>("not a cursor!").is_err());
    assert!(
        decode_cursor::<String>("e30").is_err(),
        "`{{}}` is not a pair"
    );
    // The pages of the table routes are built by the one shared function, which keeps the
    // extra row back and gives a cursor only when there is a next page.
    let source = read("crates/api-http/src/admin/extract.rs");
    assert!(source.contains("const MAX_LIMIT: usize = 200;"));
    assert!(source.contains("(1..=MAX_LIMIT).contains(&limit)"));
    assert!(
        !source.contains("limit.min(MAX_LIMIT)"),
        "a limit is refused, never clamped"
    );
}

/// Sources whose SQL reads money; none may add up `cost_display`.
#[test]
fn money_comes_only_from_spend_tables() {
    let root = workspace_root();
    let mut mentions = 0;
    for dir in [
        "crates/infra-postgres/src",
        "crates/app/src",
        "crates/api-http/src",
    ] {
        for path in files_under(&root.join(dir), "rs", &[]) {
            let text = std::fs::read_to_string(&path).unwrap();
            let squeezed = text.replace(char::is_whitespace, "").to_lowercase();
            for aggregate in ["sum(", "avg(", "min(", "max("] {
                for prefix in ["", "r.", "l.", "rl."] {
                    let needle = format!("{aggregate}{prefix}cost_display");
                    assert!(
                        !squeezed.contains(&needle),
                        "{} aggregates cost_display: `{needle}`",
                        path.display()
                    );
                }
            }
            mentions += text.matches("cost_display").count();
        }
    }
    assert!(
        mentions > 0,
        "the detector sees the column where it is written and read"
    );
    // The rollup tables have no money column to add up.
    let schema = read("scripts/schema.sql");
    for table in ["request_rollups", "tool_call_rollups"] {
        let start = schema
            .find(&format!("CREATE TABLE {table} ("))
            .unwrap_or_else(|| panic!("{table} is in the schema"));
        let body = &schema[start..start + schema[start..].find(");").unwrap()];
        assert!(
            !body.contains("cost") && !body.contains("amount"),
            "{table} has a money column"
        );
    }
    // The analytics reads that report money read the spend rollups.
    let analytics = read("crates/infra-postgres/src/request_log/analytics.rs");
    assert!(analytics.contains("spend_rollups"));
}

fn console_pages() -> Vec<Value> {
    let registry: Value = serde_json::from_str(&read("console/pages.json")).unwrap();
    registry["pages"].as_array().unwrap().clone()
}

/// Design pages that `pages.json` does not list: the dashboard is the shell of the console (not a
/// page of its own; its root route is the landing redirect).
const DESIGN_ONLY_PAGES: [&str; 1] = ["dashboard"];

#[test]
fn console_pages_matrix_is_complete() {
    let pages = console_pages();
    assert_eq!(pages.len(), 53, "14 top pages and 39 console pages");
    let ids: BTreeSet<&str> = pages.iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), pages.len(), "page ids are unique");
    // The page set against the design's A.3.11 table.
    let design = read("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md");
    let table: Vec<&str> = design
        .lines()
        .skip_while(|line| !line.starts_with("#### A.3.11"))
        .skip(1)
        .take_while(|line| !line.starts_with("#### A.3.12"))
        .filter(|line| line.starts_with("| ") && !line.starts_with("| ---"))
        .collect();
    let design_pages: BTreeSet<String> = table
        .iter()
        .filter(|line| {
            line.contains("| 顶层页 |")
                || line.contains("| 顶层子页 |")
                || line.contains("| 控制台页 |")
        })
        .map(|line| line.split('|').nth(1).unwrap().trim().to_owned())
        .collect();
    assert_eq!(
        design_pages.len(),
        54,
        "A.3.11 lists 54 pages: {design_pages:?}"
    );
    let json_pages: BTreeSet<String> = pages
        .iter()
        .map(|p| {
            p["path"]
                .as_str()
                .unwrap()
                .trim_start_matches('/')
                .to_owned()
        })
        .collect();
    let design_only: BTreeSet<&str> = design_pages
        .difference(&json_pages)
        .map(String::as_str)
        .collect();
    assert_eq!(
        design_only,
        DESIGN_ONLY_PAGES.iter().copied().collect::<BTreeSet<_>>(),
        "pages the design lists and the registry lacks"
    );
    let registry_only: Vec<&String> = json_pages.difference(&design_pages).collect();
    assert!(
        registry_only.is_empty(),
        "pages the registry lists and the design does not: {registry_only:?}"
    );
    // Every page is run by a vitest batch the Rust suite names, and the batch file exists.
    let batches: Vec<String> = files_under(
        &workspace_root().join("tests/test_suite/suite/console"),
        "rs",
        &[],
    )
    .into_iter()
    .map(|path| std::fs::read_to_string(path).unwrap())
    .collect();
    for id in &ids {
        let quoted = format!("\"{id}\"");
        let batch = batches
            .iter()
            .find(|text| text.contains(&quoted) && text.contains("src/pages/"))
            .unwrap_or_else(|| panic!("no vitest batch of the Rust suite runs page `{id}`"));
        let file = batch
            .split('"')
            .find(|piece| piece.starts_with("src/pages/") && piece.ends_with(".test.tsx"))
            .unwrap_or_else(|| panic!("the batch of `{id}` names no vitest file"));
        assert!(
            workspace_root().join("console").join(file).exists(),
            "{file} does not exist"
        );
    }
    // Every function key of a page is a name the page code defines (a panel, a form or an
    // unavailable notice), so the case `<page>::<function>` the conformance suite derives from
    // `pages.json` runs something.
    let sources: String = files_under(
        &workspace_root().join("console/src/pages"),
        "ts",
        &["node_modules"],
    )
    .into_iter()
    .chain(files_under(
        &workspace_root().join("console/src/pages"),
        "tsx",
        &["node_modules"],
    ))
    .map(|path| std::fs::read_to_string(path).unwrap())
    .collect();
    for page in &pages {
        let id = page["id"].as_str().unwrap();
        let functions = page["functions"].as_array().unwrap();
        assert!(!functions.is_empty(), "page `{id}` declares no function");
        for function in functions {
            let function = function.as_str().unwrap();
            assert!(
                sources.contains(function),
                "page `{id}`: function `{function}` appears in no page source"
            );
        }
    }
    let conformance = read("console/src/test/pages.tsx");
    assert!(conformance.contains("pages.json") && conformance.contains("::"));
}

/// The P2 virtual-key authenticator and its methods; the management API reaches keys only
/// through `api_auth` (R-9).
const P2_NAMES: [&str; 4] = [
    "Authenticator",
    "authenticate_key",
    "authenticate_key_admin",
    "authenticate_key_for",
];

fn names_word(line: &str, word: &str) -> bool {
    line.match_indices(word).any(|(at, _)| {
        let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let before = line[..at].chars().next_back();
        let after = line[at + word.len()..].chars().next();
        !before.is_some_and(ident) && !after.is_some_and(ident)
    })
}

#[test]
fn single_api_authenticator_still_holds() {
    // The detector is live: it flags a direct use.
    assert!(
        P2_NAMES
            .iter()
            .any(|word| names_word("let p = keys.authenticate_key_for(&creds).await?;", word))
    );
    assert!(
        !P2_NAMES
            .iter()
            .any(|word| names_word("api.authenticate_admin(creds, ctx)", word))
    );
    let sources = admin_sources();
    assert!(sources.iter().any(|(file, _)| file == "extract.rs"));
    for (file, text) in sources {
        for line in text.lines().map(str::trim).filter(|l| !l.starts_with("//")) {
            for word in P2_NAMES {
                assert!(
                    !names_word(line, word),
                    "{file} reaches the P2 authenticator directly: {line}"
                );
            }
        }
    }
}

#[test]
fn no_python_in_console_build_or_tests() {
    let root = workspace_root();
    let console = root.join("console");
    let python_files: Vec<PathBuf> = files_under(&console, "py", &["node_modules", "dist"]);
    assert!(python_files.is_empty(), "{python_files:?}");
    let package: Value = serde_json::from_str(&read("console/package.json")).unwrap();
    let scripts = package["scripts"].as_object().unwrap();
    assert!(
        !scripts.is_empty(),
        "the console has build and test scripts"
    );
    for (name, command) in scripts {
        let command = command.as_str().unwrap().to_lowercase();
        for word in ["python", "pip ", "pip3", "node-gyp"] {
            assert!(
                !command.contains(word),
                "script `{name}` runs `{word}`: {command}"
            );
        }
    }
    // The harness that builds and tests the console starts node and npm, never an interpreter.
    for relative in ["tests/test_suite/src/console.rs", "xtask/src/console.rs"] {
        let text = read(relative).to_lowercase();
        for word in ["command::new(\"python", "\"python3\"", "\"pip\""] {
            assert!(
                !text.contains(word),
                "{relative} starts a Python tool: {word}"
            );
        }
    }
    let lock = read("console/package-lock.json");
    assert!(
        lock.contains("\"lockfileVersion\""),
        "the lock file is the npm one"
    );
}

/// The write operations of the management document, by `(METHOD, shape)`.
fn admin_writes() -> BTreeSet<(String, String)> {
    let doc: Value = serde_json::from_str(&admin_document().unwrap()).unwrap();
    doc["paths"]
        .as_object()
        .unwrap()
        .iter()
        .flat_map(|(path, item)| {
            item.as_object()
                .unwrap()
                .keys()
                .map(|method| (method.to_uppercase(), shape(path)))
                .filter(|(method, _)| is_write(method))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The `METHOD path` strings of `pending` in `samples_pending.toml` as `(METHOD, shape)`.
fn pending_writes() -> Vec<(String, String)> {
    let table: toml::Table = read("tests/test_suite/fixtures/admin/samples_pending.toml")
        .parse()
        .unwrap();
    table["pending"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let entry = entry.as_str().unwrap();
            let (method, path) = entry
                .split_once(' ')
                .unwrap_or_else(|| panic!("`{entry}` is not `METHOD path`"));
            (method.to_owned(), shape(path))
        })
        .collect()
}

#[test]
fn every_write_route_writes_one_audit_row() {
    // Every write operation of the management document is either exercised by a step of
    // `samples/*.toml` (which `http_identity::admin_samples` runs and which states the audit rows
    // the step writes) or still listed as pending; none is in both, and the pending list stays
    // empty. A read step states no audit row.
    let writes = admin_writes();
    let sampled: BTreeSet<(String, String)> = sample_steps()
        .iter()
        .filter(|step| is_write(step["method"].as_str().unwrap()))
        .map(|step| {
            let method = step["method"].as_str().unwrap();
            let path = step["path"].as_str().unwrap();
            operation_of(&writes, method, path).unwrap_or_else(|| (method.to_owned(), shape(path)))
        })
        .collect();
    let pending = pending_writes();
    let pending_set: BTreeSet<(String, String)> = pending.iter().cloned().collect();
    assert_eq!(
        pending.len(),
        pending_set.len(),
        "a pending route is listed twice"
    );
    assert!(
        pending.is_empty(),
        "the pending list holds {} routes; a new write route needs a sample, not a row there",
        pending.len()
    );
    let unknown: Vec<_> = sampled.difference(&writes).collect();
    assert!(
        unknown.is_empty(),
        "samples name no write operation of the document: {unknown:?}"
    );
    let stale: Vec<_> = pending_set.difference(&writes).collect();
    assert!(
        stale.is_empty(),
        "pending routes the document no longer has: {stale:?}"
    );
    let both: Vec<_> = sampled.intersection(&pending_set).collect();
    assert!(
        both.is_empty(),
        "routes both sampled and pending, drop them from pending: {both:?}"
    );
    let unaccounted: Vec<_> = writes
        .iter()
        .filter(|route| !sampled.contains(*route) && !pending_set.contains(*route))
        .collect();
    assert!(
        unaccounted.is_empty(),
        "write routes with neither a sample nor a pending row: {unaccounted:?}"
    );
}

/// The rows of the design's table of runtime-registered routes as `(method, path)`: the cell text
/// before its first full-width parenthesis, the path as its first backtick span.
fn runtime_route_rows(design: &str) -> Vec<(String, String)> {
    let start = design
        .find("**逐条清单**（11 条")
        .expect("the runtime route list is in the design");
    design[start..]
        .lines()
        .skip_while(|line| !line.starts_with("| 方法"))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let method = cells[1].split('（').next().unwrap().trim().to_owned();
            let path = cells[2]
                .split('`')
                .nth(1)
                .unwrap_or_else(|| panic!("no path in `{line}`"))
                .to_owned();
            (method, path)
        })
        .collect()
}

/// Targets of `route` rows that the management document does not list: `GET /redoc` is served by
/// the console (`crates/api-http/src/console.rs`).
const RUNTIME_ROUTE_TARGETS: [(&str, &str); 1] = [("GET", "/redoc")];

#[test]
fn runtime_registered_route_rows_have_exactly_one_disposition_each() {
    let design = read("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md");
    let mut expected = runtime_route_rows(&design);
    assert_eq!(expected.len(), 11, "the design lists 11 runtime routes");
    let rows = toml_rows(&format!("{PARITY}/g50-docs.toml"));
    let mut mapped: Vec<(String, String)> = rows
        .iter()
        .map(|[method, path, _, _]| (method.clone(), path.clone()))
        .collect();
    expected.sort();
    mapped.sort();
    assert_eq!(
        mapped, expected,
        "g50-docs.toml carries the rows of the design table, no more and no fewer"
    );
    let documented = documented();
    for [method, path, disposition, detail] in rows {
        match disposition.as_str() {
            "route" => {
                let mut words = detail.split_whitespace();
                let (Some(target_method), Some(target)) = (words.next(), words.next()) else {
                    panic!("`{method} {path}` names no route: {detail}");
                };
                let known = documented.contains(&(target_method.to_owned(), target.to_owned()))
                    || STATIC_TARGETS.contains(&(target_method, target))
                    || RUNTIME_ROUTE_TARGETS.contains(&(target_method, target));
                assert!(
                    known,
                    "`{method} {path}` points at `{target_method} {target}`, which is not served"
                );
            }
            "not_applicable" | "other_phase" => assert!(
                detail.len() > 10,
                "`{method} {path}` carries no reason: {detail}"
            ),
            other => panic!("`{method} {path}` has the disposition `{other}`"),
        }
    }
}
