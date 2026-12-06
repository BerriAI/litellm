//! Release artifact checks: fills the Homebrew formula template from the release checksums
//! file and refuses a formula that still carries a template placeholder or whose `sha256`
//! differs from the checksums file (plan Task 41, S14).

use std::collections::BTreeMap;

use crate::XtaskError;

/// Platforms the formula downloads, as named in the release asset file names.
pub const FORMULA_TARGETS: [&str; 4] = [
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-musl",
];

const VERSION_PLACEHOLDER: &str = "@VERSION@";

fn release_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Release(message.to_string())
}

/// Release asset file name of the CLI archive for `target`.
pub fn asset_name(version: &str, target: &str) -> String {
    format!("litellm-{version}-{target}.tar.gz")
}

fn sha256_placeholder(target: &str) -> String {
    format!("@SHA256_{}@", target.to_ascii_uppercase().replace('-', "_"))
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_version(version: &str) -> Result<(), XtaskError> {
    let (core, pre) = version
        .split_once('-')
        .map_or((version, None), |(core, pre)| (core, Some(pre)));
    let numeric = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    let core_ok = core.split('.').count() == 3 && core.split('.').all(numeric);
    let pre_ok = pre.is_none_or(|pre| {
        !pre.is_empty()
            && pre
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'-')
    });
    if core_ok && pre_ok {
        Ok(())
    } else {
        Err(release_error(format!(
            "`{version}` is not a release version"
        )))
    }
}

/// Parses a `sha256sum` checksums file into asset name to lowercase hex digest. Identical
/// duplicate lines are accepted, a name with two different digests is refused.
pub fn parse_checksums(text: &str) -> Result<BTreeMap<String, String>, XtaskError> {
    let mut parsed = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = || {
            release_error(format!(
                "checksums line {} is not `<sha256>  <name>`",
                index + 1
            ))
        };
        let (digest, rest) = line.split_once(' ').ok_or_else(bad)?;
        let name = rest
            .strip_prefix(' ')
            .or_else(|| rest.strip_prefix('*'))
            .ok_or_else(bad)?;
        if !is_sha256_hex(digest) || name.is_empty() || name.contains('/') {
            return Err(bad());
        }
        if parsed
            .insert(name.to_owned(), digest.to_owned())
            .is_some_and(|previous| previous != digest)
        {
            return Err(release_error(format!(
                "checksums list `{name}` with two digests"
            )));
        }
    }
    Ok(parsed)
}

fn is_placeholder_name(inner: &str) -> bool {
    !inner.is_empty()
        && inner
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
}

/// Fails when `text` still contains an `@NAME@` template placeholder.
pub fn reject_placeholders(text: &str) -> Result<(), XtaskError> {
    let mut rest = text;
    while let Some((_, after)) = rest.split_once('@') {
        let Some((inner, _)) = after.split_once('@') else {
            break;
        };
        if is_placeholder_name(inner) {
            return Err(release_error(format!(
                "placeholder `@{inner}@` is still present"
            )));
        }
        rest = after;
    }
    Ok(())
}

/// Fills the formula template for `version` with the digests of `checksums`. Every platform
/// needs its own placeholder exactly once and a digest in the checksums file.
pub fn fill_formula(
    template: &str,
    version: &str,
    checksums: &BTreeMap<String, String>,
) -> Result<String, XtaskError> {
    validate_version(version)?;
    let mut text = template.replace(VERSION_PLACEHOLDER, version);
    for target in FORMULA_TARGETS {
        let asset = asset_name(version, target);
        let digest = checksums
            .get(&asset)
            .ok_or_else(|| release_error(format!("checksums have no entry for `{asset}`")))?;
        if !is_sha256_hex(digest) {
            return Err(release_error(format!(
                "digest of `{asset}` is not a sha256"
            )));
        }
        let placeholder = sha256_placeholder(target);
        if text.matches(&placeholder).count() != 1 {
            return Err(release_error(format!(
                "template must carry `{placeholder}` exactly once"
            )));
        }
        text = text.replace(&placeholder, digest);
    }
    reject_placeholders(&text)?;
    Ok(text)
}

/// Checks a filled formula: no placeholder left, the declared version, and for every platform
/// a download URL of the release asset followed by the `sha256` of the checksums file.
pub fn verify_formula(
    text: &str,
    version: &str,
    checksums: &BTreeMap<String, String>,
) -> Result<(), XtaskError> {
    validate_version(version)?;
    reject_placeholders(text)?;
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    if !lines.contains(&format!("version \"{version}\"").as_str()) {
        return Err(release_error(format!(
            "formula does not declare version `{version}`"
        )));
    }
    let mut seen = Vec::new();
    for pair in lines.windows(2) {
        let [first, second] = pair else { continue };
        let Some(url) = first.strip_prefix("url ").map(|url| url.trim_matches('"')) else {
            continue;
        };
        let asset = url.rsplit('/').next().unwrap_or_default();
        let expected = checksums
            .get(asset)
            .ok_or_else(|| release_error(format!("checksums have no entry for `{asset}`")))?;
        if !url.starts_with("https://") || !url.contains(&format!("/v{version}/")) {
            return Err(release_error(format!(
                "`{url}` is not a release download of v{version}"
            )));
        }
        let declared = second
            .strip_prefix("sha256 ")
            .map(|value| value.trim_matches('"'));
        if declared != Some(expected.as_str()) {
            return Err(release_error(format!(
                "sha256 after `{asset}` differs from the checksums file"
            )));
        }
        seen.push(asset);
    }
    for target in FORMULA_TARGETS {
        let asset = asset_name(version, target);
        if !seen.contains(&asset.as_str()) {
            return Err(release_error(format!("formula has no url for `{asset}`")));
        }
    }
    Ok(())
}

/// The workspace crates a published client may depend on (design 8.27.1).
const CLIENT_CLOSURE: [&str; 2] = ["litellm-protocol", "litellm-util"];
const CLIENT_PACKAGE: &str = "litellm-client";

/// The `N` of the `/admin/vN` prefixes in the OpenAPI document; the prefixes must agree.
fn api_major(spec: &serde_json::Value) -> Result<u64, XtaskError> {
    let paths = spec
        .get("paths")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| release_error("the OpenAPI document has no `paths`"))?;
    let majors: std::collections::BTreeSet<u64> = paths
        .keys()
        .filter_map(|path| path.strip_prefix("/admin/v"))
        .filter_map(|rest| rest.split('/').next())
        .filter_map(|digits| digits.parse().ok())
        .collect();
    let mut majors = majors.into_iter();
    match (majors.next(), majors.next()) {
        (Some(major), None) => Ok(major),
        (None, _) => Err(release_error(
            "no `/admin/v<N>` path in the OpenAPI document",
        )),
        (Some(_), Some(_)) => Err(release_error("the OpenAPI document mixes admin API majors")),
    }
}

fn package_of<'a>(
    metadata: &'a serde_json::Value,
    name: &str,
) -> Result<&'a serde_json::Value, XtaskError> {
    metadata
        .get("packages")
        .and_then(serde_json::Value::as_array)
        .and_then(|packages| {
            packages
                .iter()
                .find(|p| p.get("name").and_then(serde_json::Value::as_str) == Some(name))
        })
        .ok_or_else(|| release_error(format!("`{name}` is not in the cargo metadata")))
}

/// The client's major version must equal the major of the HTTP API it speaks. A `0.y.z` client is
/// a pre-release and passes (plan OD-12); the result says so.
pub fn check_client_release(
    metadata: &serde_json::Value,
    spec: &serde_json::Value,
) -> Result<String, XtaskError> {
    let version = package_of(metadata, CLIENT_PACKAGE)?
        .get("version")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| release_error("litellm-client has no version"))?;
    let api = api_major(spec)?;
    Ok(match check_client_major(version, api)? {
        ClientMajor::PreRelease => {
            format!("litellm-client {version} is a 0.y.z pre-release; 1.0.0 is due with API v{api}")
        }
        ClientMajor::Agrees => format!("litellm-client {version} follows API v{api}"),
    })
}

/// The versions the release artifacts declare. An artifact that does not exist yet is `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactVersions {
    pub workspace: String,
    pub chart_app_version: String,
    pub vscode_extension: String,
    pub provider: Option<String>,
    pub client: Option<String>,
}

/// How the client major version relates to the HTTP API path major version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientMajor {
    Agrees,
    /// A `0.y.z` client before GA: the rule applies from `1.0.0` on (plan OD-12).
    PreRelease,
}

fn major_of(version: &str) -> Result<u64, XtaskError> {
    validate_version(version)?;
    version
        .split(['.', '-'])
        .next()
        .and_then(|major| major.parse().ok())
        .ok_or_else(|| release_error(format!("`{version}` has no major version")))
}

/// Fails unless every declared artifact version equals the workspace version.
pub fn check_versions(versions: &ArtifactVersions) -> Result<(), XtaskError> {
    validate_version(&versions.workspace)?;
    let declared = [
        ("helm chart appVersion", Some(&versions.chart_app_version)),
        ("vscode extension", Some(&versions.vscode_extension)),
        ("terraform provider", versions.provider.as_ref()),
        ("litellm-client", versions.client.as_ref()),
    ];
    let differing: Vec<String> = declared
        .iter()
        .filter_map(|(label, version)| {
            version
                .filter(|version| **version != versions.workspace)
                .map(|version| format!("{label} is {version}"))
        })
        .collect();
    if differing.is_empty() {
        Ok(())
    } else {
        Err(release_error(format!(
            "versions disagree with the workspace version {}: {}",
            versions.workspace,
            differing.join(", ")
        )))
    }
}

/// Fails unless the release tag is `v` followed by the workspace version. The Terraform provider
/// declares no version in the tree: goreleaser takes it from this tag (`.Version` is the tag
/// without its leading `v`, injected as `-X main.version`), so the tag check is what binds the
/// provider version to the workspace version.
pub fn check_release_tag(tag: &str, workspace: &str) -> Result<(), XtaskError> {
    let version = tag
        .strip_prefix('v')
        .ok_or_else(|| release_error(format!("release tag `{tag}` does not start with `v`")))?;
    validate_version(version)?;
    if version == workspace {
        Ok(())
    } else {
        Err(release_error(format!(
            "release tag `{tag}` disagrees with the workspace version {workspace}"
        )))
    }
}

/// The workspace crates in the normal dependency closure of the client, read from the declared
/// dependencies of the workspace members.
pub fn client_closure(metadata: &serde_json::Value) -> Result<Vec<String>, XtaskError> {
    let mut closure: Vec<String> = Vec::new();
    let mut queue = vec![CLIENT_PACKAGE.to_owned()];
    while let Some(name) = queue.pop() {
        let package = package_of(metadata, &name)?;
        let declared = package
            .get("dependencies")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| release_error(format!("`{name}` lacks `dependencies`")))?;
        for dependency in declared {
            let normal = dependency
                .get("kind")
                .is_none_or(serde_json::Value::is_null);
            let dep_name = dependency.get("name").and_then(serde_json::Value::as_str);
            let Some(dep_name) = dep_name.filter(|n| n.starts_with("litellm-")) else {
                continue;
            };
            if normal && !closure.iter().any(|seen| seen == dep_name) {
                closure.push(dep_name.to_owned());
                queue.push(dep_name.to_owned());
            }
        }
    }
    closure.sort();
    Ok(closure)
}

/// Fails when the client's closure holds a workspace crate other than protocol and util.
pub fn check_client_closure(metadata: &serde_json::Value) -> Result<(), XtaskError> {
    let closure = client_closure(metadata)?;
    match closure
        .iter()
        .find(|name| !CLIENT_CLOSURE.contains(&name.as_str()))
    {
        Some(extra) => Err(release_error(format!(
            "litellm-client depends on `{extra}`; only litellm-protocol and litellm-util are allowed"
        ))),
        None => Ok(()),
    }
}

/// Checks the client major against the `/admin/v<N>` major of the exported API paths. A `0.y.z`
/// client passes as [`ClientMajor::PreRelease`].
pub fn check_client_major(client_version: &str, api_major: u64) -> Result<ClientMajor, XtaskError> {
    let major = major_of(client_version)?;
    if major == 0 {
        Ok(ClientMajor::PreRelease)
    } else if major == api_major {
        Ok(ClientMajor::Agrees)
    } else {
        Err(release_error(format!(
            "client major {major} differs from the API path major {api_major}"
        )))
    }
}

/// The one `N` of the `/admin/v<N>` prefix of the admin paths of an OpenAPI document; paths of
/// other surfaces (for example `/ui/v1`) are not admin paths and are ignored.
pub fn api_path_major(openapi_json: &str) -> Result<u64, XtaskError> {
    let document: serde_json::Value = serde_json::from_str(openapi_json)
        .map_err(|err| release_error(format!("openapi document: {err}")))?;
    api_major(&document)
}

fn quoted_after(text: &str, key: &str) -> Option<String> {
    text.lines()
        .find_map(|line| line.trim().strip_prefix(key))
        .map(|rest| {
            rest.trim()
                .trim_matches(|c| c == '"' || c == ',')
                .to_owned()
        })
        .filter(|value| !value.is_empty())
}

/// `[workspace.package] version` of a root manifest.
pub fn workspace_version(cargo_toml: &str) -> Result<String, XtaskError> {
    let manifest: toml::Value =
        toml::from_str(cargo_toml).map_err(|err| release_error(format!("root manifest: {err}")))?;
    manifest
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| release_error("root manifest has no workspace.package.version"))
}

/// The `appVersion` of a Helm `Chart.yaml`.
pub fn chart_app_version(chart_yaml: &str) -> Result<String, XtaskError> {
    quoted_after(chart_yaml, "appVersion:")
        .ok_or_else(|| release_error("Chart.yaml has no appVersion"))
}

/// The top-level `version` of a `package.json`.
pub fn extension_version(package_json: &str) -> Result<String, XtaskError> {
    let package: serde_json::Value = serde_json::from_str(package_json)
        .map_err(|err| release_error(format!("package.json: {err}")))?;
    package
        .get("version")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| release_error("package.json has no version"))
}

const CHART_PATH: &str = "deploy/helm/litellm/Chart.yaml";
const EXTENSION_PATH: &str = "clients/vscode/package.json";
const CLIENT_MANIFEST_PATH: &str = "crates/client/Cargo.toml";

/// Reads the versions of the artifacts in the checkout at `root`. The client takes the workspace
/// version when its manifest says `version.workspace = true`, and is `None` while the crate does
/// not exist. The provider declares no version in the tree (goreleaser injects it with
/// `-X main.version` from the release tag), so it is always `None` and [`check_release_tag`]
/// binds it instead.
pub fn collect_versions(root: &std::path::Path) -> Result<ArtifactVersions, XtaskError> {
    let read =
        |relative: &str| std::fs::read_to_string(root.join(relative)).map_err(XtaskError::from);
    let workspace = workspace_version(&read("Cargo.toml")?)?;
    let client = match std::fs::read_to_string(root.join(CLIENT_MANIFEST_PATH)) {
        Ok(text) => {
            let manifest: toml::Value = toml::from_str(&text)
                .map_err(|err| release_error(format!("{CLIENT_MANIFEST_PATH}: {err}")))?;
            let version = manifest.get("package").and_then(|p| p.get("version"));
            Some(match version.and_then(toml::Value::as_str) {
                Some(literal) => literal.to_owned(),
                None => workspace.clone(),
            })
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err.into()),
    };
    Ok(ArtifactVersions {
        chart_app_version: chart_app_version(&read(CHART_PATH)?)?,
        vscode_extension: extension_version(&read(EXTENSION_PATH)?)?,
        provider: None,
        client,
        workspace,
    })
}

/// The conventional-commit types the repository uses; `cliff.toml` must group each of them.
pub const COMMIT_TYPES: [&str; 10] = [
    "feat", "fix", "perf", "refactor", "docs", "test", "build", "ci", "style", "chore",
];

const CLIFF_PATH: &str = "cliff.toml";

/// Checks the git-cliff configuration: conventional commits are on, every commit type of
/// [`COMMIT_TYPES`] has a parser, and the body writes the `## [<version>]` headings that
/// [`verify_changelog`] looks for.
pub fn verify_cliff_config(text: &str) -> Result<(), XtaskError> {
    let config: toml::Value =
        toml::from_str(text).map_err(|err| release_error(format!("{CLIFF_PATH}: {err}")))?;
    let git = config
        .get("git")
        .ok_or_else(|| release_error(format!("{CLIFF_PATH} has no [git] table")))?;
    if git
        .get("conventional_commits")
        .and_then(toml::Value::as_bool)
        != Some(true)
    {
        return Err(release_error(format!(
            "{CLIFF_PATH} must set git.conventional_commits = true"
        )));
    }
    let parsers = git
        .get("commit_parsers")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| release_error(format!("{CLIFF_PATH} has no git.commit_parsers")))?;
    let patterns: Vec<&str> = parsers
        .iter()
        .filter_map(|parser| parser.get("message").and_then(toml::Value::as_str))
        .collect();
    if let Some(missing) = COMMIT_TYPES.iter().find(|commit_type| {
        !patterns
            .iter()
            .any(|pattern| pattern.trim_start_matches('^').starts_with(**commit_type))
    }) {
        return Err(release_error(format!(
            "{CLIFF_PATH} has no commit parser for `{missing}`"
        )));
    }
    let body = config
        .get("changelog")
        .and_then(|changelog| changelog.get("body"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| release_error(format!("{CLIFF_PATH} has no changelog.body")))?;
    if !body.contains("## [") {
        return Err(release_error(format!(
            "{CLIFF_PATH} body does not write `## [<version>]` headings"
        )));
    }
    Ok(())
}

/// Fails unless the generated changelog has a `## [<version>]` section with at least one entry.
pub fn verify_changelog(text: &str, version: &str) -> Result<(), XtaskError> {
    validate_version(version)?;
    let heading = format!("## [{version}]");
    let mut lines = text.lines();
    if !lines.any(|line| {
        line.strip_prefix(&heading)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
    }) {
        return Err(release_error(format!(
            "the changelog has no `{heading}` section"
        )));
    }
    let has_entry = lines
        .take_while(|line| !line.starts_with("## ["))
        .any(|line| !line.trim().is_empty() && !line.starts_with('#'));
    if has_entry {
        Ok(())
    } else {
        Err(release_error(format!(
            "the `{heading}` section of the changelog has no entries"
        )))
    }
}

/// `release-check changelog`: the git-cliff configuration of the checkout at `root` is sound and
/// the generated changelog `text` has the section of `version`.
pub fn check_changelog(
    root: &std::path::Path,
    text: &str,
    version: &str,
) -> Result<(), XtaskError> {
    verify_cliff_config(&std::fs::read_to_string(root.join(CLIFF_PATH))?)?;
    verify_changelog(text, version)
}
