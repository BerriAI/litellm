//! The console's repository gates and build (plan P10 Tasks 34, 35; D1, D12, D14, D15).
//!
//! `check` reads `console/` and reports one finding per broken rule, each with the stable code
//! the tests assert: unpinned or disallowed dependencies, a lock file that does not resolve
//! from the npm registry with integrity, inline styles, raw HTML injection, hard-coded visible
//! text, locale files with different keys, and a page registry that is not the fixed set.
//! `build` installs from the lock file without running scripts and builds `console/dist`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use regex::Regex;
use serde_json::Value;

use crate::XtaskError;

/// The packages `console/package.json` may name directly (D14), runtime and development.
pub const ALLOWED_DEPENDENCIES: [&str; 20] = [
    "react",
    "react-dom",
    "react-router-dom",
    "i18next",
    "react-i18next",
    "vite",
    "@vitejs/plugin-react",
    "typescript",
    "openapi-typescript",
    "@types/react",
    "@types/react-dom",
    "@types/node",
    "vitest",
    "jsdom",
    "@testing-library/react",
    "@testing-library/dom",
    "@testing-library/user-event",
    "@testing-library/jest-dom",
    "axe-core",
    "@playwright/test",
];

/// Most direct dependencies (D14).
pub const DEPENDENCY_CAP: usize = 22;
const REGISTRY: &str = "https://registry.npmjs.org/";
const TOP_PAGES: usize = 14;
const DASHBOARD_PAGES: usize = 39;

/// The rule a finding breaks; `code` is the stable name tests and CI match on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rule {
    UnpinnedDependency,
    LockMissingIntegrity,
    LockNonRegistryResolved,
    DependencyNotAllowed,
    DependencyCountOverCap,
    GeneratedSchemaStale,
    InlineStyleAttribute,
    DangerouslySetInnerHtml,
    HardcodedVisibleText,
    LocaleKeyMismatch,
    PagesJsonInvalid,
    CaseCollision,
}

impl Rule {
    pub fn code(self) -> &'static str {
        match self {
            Rule::UnpinnedDependency => "unpinned_dependency",
            Rule::LockMissingIntegrity => "lock_missing_integrity",
            Rule::LockNonRegistryResolved => "lock_non_registry_resolved",
            Rule::DependencyNotAllowed => "dependency_not_allowed",
            Rule::DependencyCountOverCap => "dependency_count_over_cap",
            Rule::GeneratedSchemaStale => "generated_schema_stale",
            Rule::InlineStyleAttribute => "inline_style_attribute",
            Rule::DangerouslySetInnerHtml => "dangerously_set_inner_html",
            Rule::HardcodedVisibleText => "hardcoded_visible_text",
            Rule::LocaleKeyMismatch => "locale_key_mismatch",
            Rule::PagesJsonInvalid => "pages_json_invalid",
            Rule::CaseCollision => "case_collision",
        }
    }
}

/// One broken rule and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub rule: Rule,
    pub detail: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule.code(), self.detail)
    }
}

fn found(rule: Rule, detail: impl Into<String>) -> Finding {
    Finding {
        rule,
        detail: detail.into(),
    }
}

fn read_json(path: &Path) -> Result<Value, XtaskError> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// `name -> version` of every direct dependency, development ones included.
fn direct_dependencies(package: &Value) -> BTreeMap<String, String> {
    ["dependencies", "devDependencies"]
        .iter()
        .filter_map(|section| package.get(*section)?.as_object())
        .flatten()
        .map(|(name, version)| {
            (
                name.clone(),
                version.as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

/// The package manifest rules: exact versions, the allowlist and the cap.
pub fn check_package(package: &Value) -> Vec<Finding> {
    let exact = Regex::new(r"^\d+\.\d+\.\d+$");
    let deps = direct_dependencies(package);
    let mut findings = Vec::new();
    for (name, version) in &deps {
        if !exact.as_ref().is_ok_and(|re| re.is_match(version)) {
            findings.push(found(
                Rule::UnpinnedDependency,
                format!("{name} is `{version}`, not an exact version"),
            ));
        }
        if !ALLOWED_DEPENDENCIES.contains(&name.as_str()) {
            findings.push(found(
                Rule::DependencyNotAllowed,
                format!("{name} is not in the allowlist"),
            ));
        }
    }
    if deps.len() > DEPENDENCY_CAP {
        findings.push(found(
            Rule::DependencyCountOverCap,
            format!(
                "{} direct dependencies, at most {DEPENDENCY_CAP}",
                deps.len()
            ),
        ));
    }
    findings
}

/// The lock file rules: every package comes from the npm registry and carries an integrity hash.
pub fn check_lock(lock: &Value) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Some(packages) = lock.get("packages").and_then(Value::as_object) else {
        return vec![found(
            Rule::LockMissingIntegrity,
            "the lock file has no `packages`",
        )];
    };
    for (path, entry) in packages {
        if path.is_empty() || entry.get("link").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        match entry.get("resolved").and_then(Value::as_str) {
            Some(resolved) if resolved.starts_with(REGISTRY) => {}
            Some(resolved) => findings.push(found(
                Rule::LockNonRegistryResolved,
                format!("{path} resolves from {resolved}"),
            )),
            None => findings.push(found(
                Rule::LockNonRegistryResolved,
                format!("{path} has no resolved URL"),
            )),
        }
        if entry.get("integrity").and_then(Value::as_str).is_none() {
            findings.push(found(
                Rule::LockMissingIntegrity,
                format!("{path} has no integrity"),
            ));
        }
    }
    findings
}

/// The page registry rules: the 14 top-level and 39 dashboard pages, with well-formed entries.
pub fn check_pages(pages: &Value, locale_keys: &BTreeSet<String>) -> Vec<Finding> {
    let invalid = |detail: String| vec![found(Rule::PagesJsonInvalid, detail)];
    let Some(list) = pages.get("pages").and_then(Value::as_array) else {
        return invalid("`pages` is not an array".to_owned());
    };
    let permission = Regex::new(r"^[a-z_]+:[a-z_]+$");
    let mut findings = Vec::new();
    let mut ids = BTreeSet::new();
    let (mut top, mut dashboard) = (0usize, 0usize);
    for page in list {
        let id = page.get("id").and_then(Value::as_str).unwrap_or_default();
        if id.is_empty() || !ids.insert(id.to_owned()) {
            findings.push(found(
                Rule::PagesJsonInvalid,
                format!("page id `{id}` is empty or repeated"),
            ));
        }
        if page
            .get("path")
            .and_then(Value::as_str)
            .is_none_or(|path| !path.starts_with('/'))
        {
            findings.push(found(
                Rule::PagesJsonInvalid,
                format!("page `{id}` has no absolute path"),
            ));
        }
        match page.get("group").and_then(Value::as_str) {
            Some("top") => top += 1,
            Some("dashboard") => dashboard += 1,
            other => findings.push(found(
                Rule::PagesJsonInvalid,
                format!("page `{id}` has group {other:?}"),
            )),
        }
        for list in ["requires", "gated", "functions", "api", "depends"] {
            if page.get(list).and_then(Value::as_array).is_none() {
                findings.push(found(
                    Rule::PagesJsonInvalid,
                    format!("page `{id}` lacks `{list}`"),
                ));
            }
        }
        let requires = page
            .get("requires")
            .and_then(Value::as_array)
            .into_iter()
            .flatten();
        for name in requires.filter_map(Value::as_str) {
            if !permission.as_ref().is_ok_and(|re| re.is_match(name)) {
                findings.push(found(
                    Rule::PagesJsonInvalid,
                    format!("page `{id}` requires `{name}`"),
                ));
            }
        }
        if !locale_keys.contains(&format!("nav.{id}")) {
            findings.push(found(
                Rule::LocaleKeyMismatch,
                format!("no `nav.{id}` text in the locale"),
            ));
        }
    }
    if top != TOP_PAGES || dashboard != DASHBOARD_PAGES {
        findings.push(found(
            Rule::PagesJsonInvalid,
            format!("{top} top and {dashboard} dashboard pages, expected {TOP_PAGES} and {DASHBOARD_PAGES}"),
        ));
    }
    findings
}

/// The keys of a locale file.
fn locale_keys(path: &Path) -> Result<BTreeSet<String>, XtaskError> {
    Ok(read_json(path)?
        .as_object()
        .map(|object| object.keys().cloned().collect())
        .unwrap_or_default())
}

/// Locale files must share one key set.
pub fn check_locales(sets: &BTreeMap<String, BTreeSet<String>>) -> Vec<Finding> {
    let Some((first_name, first)) = sets.iter().next() else {
        return vec![found(Rule::LocaleKeyMismatch, "there is no locale file")];
    };
    sets.iter()
        .skip(1)
        .filter(|(_, keys)| *keys != first)
        .map(|(name, _)| {
            found(
                Rule::LocaleKeyMismatch,
                format!("{name} differs from {first_name}"),
            )
        })
        .collect()
}

fn without_comments(source: &str) -> String {
    let block = Regex::new(r"(?s)/\*.*?\*/");
    let line = Regex::new(r"(?m)^\s*//.*$|\s//\s.*$");
    let text = block
        .as_ref()
        .map(|re| re.replace_all(source, "").into_owned())
        .unwrap_or_else(|_| source.to_owned());
    line.as_ref()
        .map(|re| re.replace_all(&text, "").into_owned())
        .unwrap_or(text)
}

/// The source rules for one component file: no inline style attribute, no raw HTML injection and
/// no visible text outside `t()` (a JSX text node with letters, or a literal `aria-label`,
/// `title`, `alt` or `placeholder`).
pub fn check_source(file: &str, source: &str) -> Vec<Finding> {
    let text = without_comments(source);
    let mut findings = Vec::new();
    let style = Regex::new(r"\sstyle=[{\x22']");
    if style.as_ref().is_ok_and(|re| re.is_match(&text)) {
        findings.push(found(Rule::InlineStyleAttribute, file));
    }
    if text.contains("dangerouslySetInnerHTML") {
        findings.push(found(Rule::DangerouslySetInnerHtml, file));
    }
    let node = Regex::new(r"(?:^|[^=])>\s*([A-Za-z][^<>{}=;()\[\]]*?)\s*<");
    let attribute = Regex::new(r#"\s(?:aria-label|title|alt|placeholder)="[^"{}]*[A-Za-z]"#);
    if let Ok(re) = node {
        for caps in re.captures_iter(&text) {
            findings.push(found(
                Rule::HardcodedVisibleText,
                format!("{file}: `{}`", caps.get(1).map_or("", |m| m.as_str())),
            ));
        }
    }
    if attribute.as_ref().is_ok_and(|re| re.is_match(&text)) {
        findings.push(found(
            Rule::HardcodedVisibleText,
            format!("{file}: a literal attribute text"),
        ));
    }
    findings
}

fn component_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), XtaskError> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() {
            if name != "test" {
                component_files(&path, out)?;
            }
            continue;
        }
        if name.ends_with(".tsx") && !name.ends_with(".test.tsx") {
            out.push(path);
        }
    }
    Ok(())
}

/// Checks the console project at `dir` (`console/`); an empty result is a pass.
pub fn check(dir: &Path) -> Result<Vec<Finding>, XtaskError> {
    let mut findings = check_package(&read_json(&dir.join("package.json"))?);
    findings.extend(check_lock(&read_json(&dir.join("package-lock.json"))?));
    let locales_dir = dir.join("src/i18n/locales");
    let mut sets = BTreeMap::new();
    for entry in std::fs::read_dir(&locales_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_owned();
            sets.insert(name, locale_keys(&path)?);
        }
    }
    findings.extend(check_locales(&sets));
    let english = sets.get("en.json").cloned().unwrap_or_default();
    findings.extend(check_pages(&read_json(&dir.join("pages.json"))?, &english));
    let mut files = Vec::new();
    component_files(&dir.join("src"), &mut files)?;
    files.sort();
    for path in files {
        let relative = path
            .strip_prefix(dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        findings.extend(check_source(&relative, &std::fs::read_to_string(&path)?));
    }
    findings.extend(check_case_collisions(&tracked_files(dir)?));
    if dir.join("openapi/admin.json").exists() && !dir.join("src/api/schema.d.ts").exists() {
        findings.push(found(
            Rule::GeneratedSchemaStale,
            "openapi/admin.json has no generated schema.d.ts",
        ));
    }
    Ok(findings)
}

/// Two tracked files whose names differ only by case cannot both exist on a case-insensitive
/// file system: one silently overwrites the other in a checkout.
pub fn check_case_collisions(tracked: &[String]) -> Vec<Finding> {
    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    let mut findings = Vec::new();
    for name in tracked {
        if let Some(first) = seen.insert(name.to_lowercase(), name) {
            findings.push(found(
                Rule::CaseCollision,
                format!("{first} and {name} differ only by case"),
            ));
        }
    }
    findings
}

fn tracked_files(dir: &Path) -> Result<Vec<String>, XtaskError> {
    let output = Command::new("git")
        .args(["ls-files", "--", "."])
        .current_dir(dir)
        .output()?;
    if !output.status.success() {
        return Err(XtaskError::Command {
            program: "git",
            status: output.status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect())
}

fn npm(dir: &Path, args: &[&str]) -> Result<(), XtaskError> {
    let output = Command::new("npm").args(args).current_dir(dir).output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(XtaskError::Command {
        program: "npm",
        status: output.status.code().unwrap_or(-1),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// Installs from the lock file without running any package script, then builds `dir/dist`.
pub fn build(dir: &Path) -> Result<(), XtaskError> {
    npm(dir, &["ci", "--ignore-scripts", "--no-audit", "--no-fund"])?;
    npm(dir, &["run", "build"])
}

/// The console's committed OpenAPI documents: the management API and the data plane, each with the
/// argument `litellm-server openapi` prints it for.
pub const OPENAPI_DOCUMENTS: [(&str, &str); 2] = [
    ("openapi/admin.json", "admin"),
    ("openapi/data_plane.json", "data-plane"),
];

/// `xtask openapi`: asks the built server binary for both OpenAPI documents and writes them under
/// `console/openapi/`; with `check` it only compares and fails when a committed file differs.
/// `server` is the `litellm-server` executable.
pub fn openapi(dir: &Path, server: &Path, check: bool) -> Result<(), XtaskError> {
    for (file, argument) in OPENAPI_DOCUMENTS {
        let output = Command::new(server).args(["openapi", argument]).output()?;
        if !output.status.success() {
            return Err(XtaskError::Command {
                program: "litellm-server",
                status: output.status.code().unwrap_or(-1),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        let fresh = String::from_utf8(output.stdout)?;
        let target = dir.join(file);
        if check {
            let committed = std::fs::read_to_string(&target)?;
            if committed != fresh {
                return Err(XtaskError::Release(format!(
                    "{} is stale: run `xtask openapi`",
                    target.display()
                )));
            }
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, fresh)?;
    }
    Ok(())
}
