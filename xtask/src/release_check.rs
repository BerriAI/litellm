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
        (None, _) => Err(release_error("no `/admin/v<N>` path in the OpenAPI document")),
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
pub fn check_client_major(
    metadata: &serde_json::Value,
    spec: &serde_json::Value,
) -> Result<String, XtaskError> {
    let version = package_of(metadata, CLIENT_PACKAGE)?
        .get("version")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| release_error("litellm-client has no version"))?;
    let major: u64 = version
        .split('.')
        .next()
        .and_then(|part| part.parse().ok())
        .ok_or_else(|| release_error(format!("`{version}` is not a version")))?;
    let api = api_major(spec)?;
    if major == 0 {
        return Ok(format!(
            "litellm-client {version} is a 0.y.z pre-release; 1.0.0 is due with API v{api}"
        ));
    }
    if major == api {
        Ok(format!("litellm-client {version} follows API v{api}"))
    } else {
        Err(release_error(format!(
            "litellm-client {version} has major {major} but the API is v{api}"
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
