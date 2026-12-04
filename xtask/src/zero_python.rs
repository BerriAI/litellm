//! Zero-Python repository gate (design section 2.4).
//!
//! Flags Python source and packaging files by name, and Python usage in
//! script-like files (shebangs and command-position invocations only; prose
//! words are never matched). One finding is reported per file.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::XtaskError;

const PYTHON_EXTENSIONS: [&str; 7] = ["py", "pyi", "pyc", "pyo", "pyd", "pyx", "ipynb"];
const PYTHON_FILE_NAMES: [&str; 8] = [
    "pyproject.toml",
    "poetry.lock",
    "pipfile",
    "pipfile.lock",
    "tox.ini",
    ".python-version",
    "setup.cfg",
    "uv.lock",
];
/// Bytes of a file inspected to decide whether an extensionless file is a script.
const HEAD_LEN: u64 = 512;
/// Tokens that may precede the real command in a shell segment.
const COMMAND_PREFIXES: [&str; 15] = [
    "exec", "sudo", "env", "time", "then", "do", "else", "nohup", "command", "if", "elif", "while",
    "until", "xargs", "!",
];
/// Dockerfile instructions that introduce a command, valid as the first token only.
const DOCKERFILE_KEYWORDS: [&str; 3] = ["run", "cmd", "entrypoint"];
/// Tools that count as Python tooling when run as a command.
const PYTHON_TOOLS: [&str; 5] = ["uv", "uvx", "pytest", "poetry", "pipx"];

/// Why a file was flagged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HitRule {
    /// Python source/bytecode/notebook extension (lowercased, without the dot).
    Extension(String),
    /// Python packaging/tooling file name (lowercased).
    FileName(String),
    /// A `requirements*.txt` file.
    RequirementsTxt,
    /// First line is a shebang naming python.
    Shebang,
    /// A script line runs python or Python tooling as a command.
    ScriptInvokesPython {
        /// 1-based line number.
        line: usize,
    },
    /// An image file or link named like a Python interpreter or its package installer.
    Interpreter(String),
    /// A `site-packages` or `dist-packages` path component.
    PackageDir(String),
}

impl fmt::Display for HitRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Extension(ext) => write!(f, "python extension .{ext}"),
            Self::FileName(name) => write!(f, "python tooling file {name}"),
            Self::RequirementsTxt => write!(f, "requirements*.txt"),
            Self::Shebang => write!(f, "python shebang"),
            Self::ScriptInvokesPython { line } => write!(f, "python invocation at line {line}"),
            Self::Interpreter(name) => write!(f, "python interpreter file {name}"),
            Self::PackageDir(name) => write!(f, "python package directory {name}"),
        }
    }
}

/// A flagged file with every reason found for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonHit {
    /// Path relative to the scan root.
    pub path: PathBuf,
    /// All rules the file violated (never empty).
    pub reasons: Vec<HitRule>,
}

fn lowercase_name(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
}

fn lowercase_extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

/// Classifies a path by its extension and file name alone.
pub fn classify_path(rel: &Path) -> Option<HitRule> {
    if let Some(ext) = lowercase_extension(rel)
        && PYTHON_EXTENSIONS.contains(&ext.as_str())
    {
        return Some(HitRule::Extension(ext));
    }
    let name = lowercase_name(rel)?;
    if PYTHON_FILE_NAMES.contains(&name.as_str()) {
        return Some(HitRule::FileName(name));
    }
    if name.starts_with("requirements") && name.ends_with(".txt") {
        return Some(HitRule::RequirementsTxt);
    }
    None
}

/// Whether the file's content must be inspected; `head` is its first 512 bytes.
pub fn is_script_like(path: &Path, head: &[u8]) -> bool {
    if path
        .components()
        .any(|c| c.as_os_str() == std::ffi::OsStr::new(".githooks"))
    {
        return true;
    }
    let ext = lowercase_extension(path);
    if matches!(
        ext.as_deref(),
        Some("sh" | "bash" | "zsh" | "bats" | "yml" | "yaml")
    ) {
        return true;
    }
    let Some(name) = lowercase_name(path) else {
        return false;
    };
    if name == "build.rs" || name == "makefile" || name.starts_with("dockerfile") {
        return true;
    }
    ext.is_none() && head.starts_with(b"#!")
}

fn is_python_shebang(line: &str) -> bool {
    line.starts_with("#!") && line.to_ascii_lowercase().contains("python")
}

/// Splits a shell line into command segments at `; & | ( ) \`` outside quotes.
fn command_segments(line: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for c in line.chars() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
                current.push(c);
            }
            None if c == '\'' || c == '"' => {
                quote = Some(c);
                current.push(c);
            }
            None if matches!(c, ';' | '&' | '|' | '(' | ')' | '`') => {
                segments.push(std::mem::take(&mut current));
            }
            None => current.push(c),
        }
    }
    segments.push(current);
    segments
}

fn is_env_assignment(token: &str) -> bool {
    token.split_once('=').is_some_and(|(name, _)| {
        !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

fn is_version_suffix(rest: &str) -> bool {
    rest.chars().all(|c| c.is_ascii_digit() || c == '.')
}

fn is_python_command(token: &str) -> bool {
    let base = token.rsplit('/').next().unwrap_or(token);
    if PYTHON_TOOLS.contains(&base) {
        return true;
    }
    ["python", "pip"]
        .iter()
        .any(|prefix| base.strip_prefix(prefix).is_some_and(is_version_suffix))
}

/// Whether a shell/YAML segment runs python or Python tooling as its command.
fn segment_runs_python(segment: &str, yaml: bool) -> bool {
    let mut after_prefix = false;
    for (idx, raw) in segment.split_whitespace().enumerate() {
        // Makefile recipe prefixes (`@`, `-`, `+`) only precede the first token.
        let token = if idx == 0 {
            raw.trim_start_matches(['@', '-', '+'])
        } else {
            raw
        };
        if token.is_empty() || (yaml && (token == "-" || token == "run:")) {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if COMMAND_PREFIXES.contains(&lower.as_str())
            || (idx == 0 && DOCKERFILE_KEYWORDS.contains(&lower.as_str()))
        {
            after_prefix = true;
            continue;
        }
        if is_env_assignment(token) || (after_prefix && token.starts_with('-')) {
            continue;
        }
        // Dockerfile exec form: `CMD ["python", ...]`.
        let command = token.trim_matches(['\'', '"', '[', ']', ',']);
        if command.is_empty() {
            continue;
        }
        return is_python_command(command);
    }
    false
}

fn line_invokes_python(line: &str, yaml: bool) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') {
        return false;
    }
    command_segments(trimmed)
        .iter()
        .any(|segment| segment_runs_python(segment, yaml))
}

/// Returns every python-related finding in a script-like file's content.
pub fn scan_content(rel: &Path, content: &str) -> Vec<HitRule> {
    let yaml = matches!(lowercase_extension(rel).as_deref(), Some("yml" | "yaml"));
    let mut hits = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let number = idx + 1;
        if number == 1 && is_python_shebang(line) {
            hits.push(HitRule::Shebang);
        }
        if line_invokes_python(line, yaml) {
            hits.push(HitRule::ScriptInvokesPython { line: number });
        }
    }
    hits
}

fn read_head(path: &Path) -> Result<Vec<u8>, XtaskError> {
    let mut head = Vec::new();
    File::open(path)?.take(HEAD_LEN).read_to_end(&mut head)?;
    Ok(head)
}

/// Scans `files` (relative to `root`), reporting one hit per offending file
/// that aggregates every reason. Unreadable files are errors, never skipped.
pub fn scan(root: &Path, files: &[PathBuf]) -> Result<Vec<PythonHit>, XtaskError> {
    let mut hits = Vec::new();
    for rel in files {
        let mut reasons: Vec<HitRule> = classify_path(rel).into_iter().collect();
        let abs = root.join(rel);
        if is_script_like(rel, &read_head(&abs)?) {
            let content = String::from_utf8(std::fs::read(&abs)?)?;
            reasons.extend(scan_content(rel, &content));
        }
        if !reasons.is_empty() {
            hits.push(PythonHit {
                path: rel.clone(),
                reasons,
            });
        }
    }
    Ok(hits)
}

// ---------------------------------------------------------------------------------------------
// Container image scan (`--image`): OCI layout or `docker save` archive, read by hand.
// ---------------------------------------------------------------------------------------------

const BLOCK: usize = 512;
/// Bytes of an executable file read to find a shebang.
const SHEBANG_LEN: usize = 128;
/// Largest PAX extended header or GNU long name accepted.
const MAX_META_BYTES: u64 = 1 << 20;
/// Largest JSON document (manifest, index, config) held in memory.
const MAX_JSON_BYTES: u64 = 16 << 20;
/// Largest decompressed layer accepted: the bound of a gzip stream whose size is not stated.
const MAX_LAYER_BYTES: u64 = 64 << 30;
/// Deepest chain of OCI image indexes followed.
const MAX_INDEX_DEPTH: usize = 4;
const WHITEOUT_PREFIX: &str = ".wh.";
const OPAQUE_MARKER: &str = ".wh..wh..opq";
const INTERPRETERS: [&str; 5] = ["python", "python2", "python3", "pip", "pip3"];

fn image_error(message: impl fmt::Display) -> XtaskError {
    XtaskError::Image(message.to_string())
}

/// A hit in an image: the layer that put the file there and why it was flagged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageHit {
    pub layer: String,
    pub path: String,
    pub reason: HitRule,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Dir,
    Symlink,
    Hardlink,
    Other,
}

struct Entry {
    path: String,
    kind: Kind,
    mode: u32,
    size: u64,
}

fn parse_octal(field: &[u8], what: &str) -> Result<u64, XtaskError> {
    if field.first().is_some_and(|byte| byte & 0x80 != 0) {
        return Err(image_error(format!(
            "{what} uses a base-256 field, refused"
        )));
    }
    let text: String = field
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| char::from(*byte))
        .collect();
    let digits = text.trim_matches(' ');
    if digits.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(digits, 8).map_err(|_| image_error(format!("{what} is not octal")))
}

fn text_field(field: &[u8]) -> String {
    String::from_utf8_lossy(field.split(|byte| *byte == 0).next().unwrap_or_default()).into_owned()
}

/// A tar entry path normalised for comparison: no `./` prefix, no trailing `/`. Absolute paths
/// and `..` components are refused.
fn clean_path(raw: &str) -> Result<String, XtaskError> {
    if raw.starts_with('/') {
        return Err(image_error(format!("absolute path `{raw}`")));
    }
    let mut parts = Vec::new();
    for part in raw.split('/') {
        match part {
            "" | "." => {}
            ".." => return Err(image_error(format!("path `{raw}` climbs out with `..`"))),
            other => parts.push(other),
        }
    }
    Ok(parts.join("/"))
}

/// Pairs `key=value` of a PAX extended header; every record is `<len> <key>=<value>\n` and its
/// length must fit the header.
fn pax_records(data: &[u8]) -> Result<Vec<(String, String)>, XtaskError> {
    let bad = || image_error("malformed PAX record");
    let mut records = Vec::new();
    let mut at = 0usize;
    while at < data.len() {
        let rest = data.get(at..).ok_or_else(bad)?;
        let space = rest.iter().position(|b| *b == b' ').ok_or_else(bad)?;
        let length: usize = std::str::from_utf8(rest.get(..space).ok_or_else(bad)?)
            .ok()
            .and_then(|digits| digits.parse().ok())
            .ok_or_else(bad)?;
        if length <= space + 1 || length > rest.len() {
            return Err(bad());
        }
        let record = rest.get(space + 1..length).ok_or_else(bad)?;
        let record = record.strip_suffix(b"\n").ok_or_else(bad)?;
        let text = String::from_utf8_lossy(record);
        let (key, value) = text.split_once('=').ok_or_else(bad)?;
        records.push((key.to_owned(), value.to_owned()));
        at += length;
    }
    Ok(records)
}

fn skip(reader: &mut dyn Read, count: u64) -> Result<(), XtaskError> {
    let copied = std::io::copy(&mut (&mut *reader).take(count), &mut std::io::sink())?;
    if copied == count {
        Ok(())
    } else {
        Err(image_error("archive ends inside an entry"))
    }
}

fn padded(size: u64) -> u64 {
    size.div_ceil(BLOCK as u64) * BLOCK as u64
}

/// Walks the entries of one tar stream of at most `budget` bytes. Every size field is checked
/// against the bytes the stream can still hold. `visit` reads what it needs of the entry from
/// the reader, which stops at the entry's size.
fn walk(
    reader: &mut dyn Read,
    mut budget: u64,
    visit: &mut dyn FnMut(&Entry, &mut dyn Read) -> Result<(), XtaskError>,
) -> Result<(), XtaskError> {
    let mut long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;
    loop {
        let mut header = [0u8; BLOCK];
        let mut filled = 0usize;
        while filled < BLOCK {
            let got = reader.read(header.get_mut(filled..).unwrap_or_default())?;
            if got == 0 {
                break;
            }
            filled += got;
        }
        if filled < BLOCK {
            return Err(image_error("archive ends without an end-of-archive block"));
        }
        budget = budget
            .checked_sub(BLOCK as u64)
            .ok_or_else(|| image_error("archive is longer than its container"))?;
        if header.iter().all(|byte| *byte == 0) {
            return Ok(());
        }
        let field = |from: usize, to: usize| header.get(from..to).unwrap_or_default();
        let stated = parse_octal(field(148, 156), "checksum")?;
        let sum: u64 = header
            .iter()
            .enumerate()
            .map(|(at, byte)| {
                if (148..156).contains(&at) {
                    32
                } else {
                    u64::from(*byte)
                }
            })
            .sum();
        if stated != sum {
            return Err(image_error("header checksum mismatch"));
        }
        let mut size = parse_octal(field(124, 136), "size")?;
        let typeflag = header.get(156).copied().unwrap_or(b'0');
        let mut path = text_field(field(0, 100));
        if field(257, 262) == b"ustar" {
            let prefix = text_field(field(345, 500));
            if !prefix.is_empty() {
                path = format!("{prefix}/{path}");
            }
        }
        if matches!(typeflag, b'x' | b'g' | b'L') {
            if size > MAX_META_BYTES {
                return Err(image_error("extended header is too large"));
            }
            budget = budget
                .checked_sub(padded(size))
                .ok_or_else(|| image_error("extended header runs past the archive"))?;
            let mut data = vec![0u8; usize::try_from(size).map_err(image_error)?];
            reader
                .read_exact(&mut data)
                .map_err(|_| image_error("archive ends inside an extended header"))?;
            skip(reader, padded(size) - size)?;
            match typeflag {
                b'L' => long_name = Some(text_field(&data)),
                b'x' => {
                    for (key, value) in pax_records(&data)? {
                        match key.as_str() {
                            "path" => pax_path = Some(value),
                            "size" => {
                                pax_size = Some(
                                    value
                                        .parse()
                                        .map_err(|_| image_error("PAX size is not a number"))?,
                                );
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if let Some(name) = long_name.take() {
            path = name;
        }
        if let Some(name) = pax_path.take() {
            path = name;
        }
        if let Some(overridden) = pax_size.take() {
            size = overridden;
        }
        let kind = match typeflag {
            b'0' | 0 | b'7' => Kind::File,
            b'5' => Kind::Dir,
            b'2' => Kind::Symlink,
            b'1' => Kind::Hardlink,
            _ => Kind::Other,
        };
        let data_size = if matches!(kind, Kind::File | Kind::Other) {
            size
        } else {
            0
        };
        budget = budget
            .checked_sub(padded(data_size))
            .ok_or_else(|| image_error(format!("entry `{path}` is larger than the archive")))?;
        let mode = u32::try_from(parse_octal(field(100, 108), "mode")?).map_err(image_error)?;
        let entry = Entry {
            path: clean_path(&path)?,
            kind,
            mode,
            size: data_size,
        };
        let mut limited = (&mut *reader).take(data_size);
        visit(&entry, &mut limited)?;
        let left = limited.limit();
        skip(reader, left)?;
        skip(reader, padded(data_size) - data_size)?;
    }
}

enum Event {
    Put {
        path: String,
        reason: Option<HitRule>,
    },
    Whiteout(String),
    Opaque(String),
}

fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn parent_of(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

fn classify_entry(entry: &Entry, head: &[u8]) -> Option<HitRule> {
    if let Some(component) = entry
        .path
        .split('/')
        .find(|part| matches!(*part, "site-packages" | "dist-packages"))
    {
        return Some(HitRule::PackageDir(component.to_owned()));
    }
    if entry.kind == Kind::Dir {
        return None;
    }
    let name = base_name(&entry.path).to_ascii_lowercase();
    let linkable = matches!(entry.kind, Kind::File | Kind::Symlink | Kind::Hardlink);
    if linkable && (INTERPRETERS.contains(&name.as_str()) || name.starts_with("python3.")) {
        return Some(HitRule::Interpreter(name));
    }
    if let Some(rule) = classify_path(Path::new(&entry.path)) {
        return Some(rule);
    }
    let executable = entry.mode & 0o111 != 0;
    let first_line = head.split(|byte| *byte == b'\n').next().unwrap_or_default();
    if entry.kind == Kind::File
        && executable
        && head.starts_with(b"#!")
        && String::from_utf8_lossy(first_line).contains("python")
    {
        return Some(HitRule::Shebang);
    }
    None
}

fn scan_layer(reader: &mut dyn Read, budget: u64) -> Result<Vec<Event>, XtaskError> {
    let mut events = Vec::new();
    walk(reader, budget, &mut |entry, data| {
        let name = base_name(&entry.path);
        if name == OPAQUE_MARKER {
            events.push(Event::Opaque(parent_of(&entry.path).to_owned()));
        } else if let Some(removed) = name.strip_prefix(WHITEOUT_PREFIX) {
            let parent = parent_of(&entry.path);
            let target = if parent.is_empty() {
                removed.to_owned()
            } else {
                format!("{parent}/{removed}")
            };
            events.push(Event::Whiteout(target));
        } else {
            let mut head = Vec::new();
            if entry.kind == Kind::File && entry.mode & 0o111 != 0 {
                (&mut *data)
                    .take(SHEBANG_LEN as u64)
                    .read_to_end(&mut head)?;
            }
            events.push(Event::Put {
                path: entry.path.clone(),
                reason: classify_entry(entry, &head),
            });
        }
        Ok(())
    })?;
    Ok(events)
}

/// Reads one layer blob: gzip is detected by its magic bytes, anything else is a plain tar.
fn scan_layer_blob(data: &mut dyn Read, size: u64) -> Result<Vec<Event>, XtaskError> {
    let mut magic = [0u8; 2];
    let mut got = 0usize;
    while got < magic.len() {
        let n = data.read(magic.get_mut(got..).unwrap_or_default())?;
        if n == 0 {
            break;
        }
        got += n;
    }
    let head = magic.get(..got).unwrap_or_default();
    let mut chained = head.chain(data);
    if head == [0x1f, 0x8b] {
        let mut decoder = flate2::read::GzDecoder::new(chained);
        scan_layer(&mut decoder, MAX_LAYER_BYTES)
    } else {
        scan_layer(&mut chained, size)
    }
}

/// Applies the layers in order: a later file replaces an earlier one, a whiteout deletes a path
/// and everything below it, an opaque marker deletes everything below its directory so far.
fn apply_layers(layers: &[(&str, &[Event])]) -> Vec<ImageHit> {
    let mut live: std::collections::BTreeMap<String, (String, HitRule)> =
        std::collections::BTreeMap::new();
    for (layer, events) in layers {
        for event in *events {
            match event {
                Event::Put {
                    path,
                    reason: Some(reason),
                } => {
                    live.insert(path.clone(), ((*layer).to_owned(), reason.clone()));
                }
                Event::Put { path, reason: None } => {
                    live.remove(path);
                }
                Event::Whiteout(target) => {
                    let below = format!("{target}/");
                    live.retain(|path, _| path != target && !path.starts_with(&below));
                }
                Event::Opaque(dir) => {
                    let below = if dir.is_empty() {
                        String::new()
                    } else {
                        format!("{dir}/")
                    };
                    live.retain(|path, _| !path.starts_with(&below));
                }
            }
        }
    }
    live.into_iter()
        .map(|(path, (layer, reason))| ImageHit {
            layer,
            path,
            reason,
        })
        .collect()
}

/// Layer names of each image, in order, from a `docker save` `manifest.json`.
fn docker_layers(manifest: &[u8]) -> Result<Vec<Vec<String>>, XtaskError> {
    let value: serde_json::Value = serde_json::from_slice(manifest)?;
    let images = value
        .as_array()
        .ok_or_else(|| image_error("manifest.json is not an array"))?;
    images
        .iter()
        .map(|image| {
            image
                .get("Layers")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| image_error("a manifest.json entry has no Layers"))?
                .iter()
                .map(|layer| {
                    let name = layer
                        .as_str()
                        .ok_or_else(|| image_error("a layer name is not a string"))?;
                    clean_path(name)
                })
                .collect()
        })
        .collect()
}

fn blob_name(digest: &str) -> Result<String, XtaskError> {
    let alnum =
        |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_alphanumeric());
    match digest.split_once(':') {
        Some((algorithm, hex)) if alnum(algorithm) && alnum(hex) => {
            Ok(format!("blobs/{algorithm}/{hex}"))
        }
        _ => Err(image_error(format!("`{digest}` is not a digest"))),
    }
}

type JsonBlobs = std::collections::BTreeMap<String, Vec<u8>>;

/// Layer names of each image reachable from an OCI `index.json`.
fn oci_layers(
    document: &serde_json::Value,
    json: &JsonBlobs,
    depth: usize,
    out: &mut Vec<Vec<String>>,
) -> Result<(), XtaskError> {
    if depth > MAX_INDEX_DEPTH {
        return Err(image_error("image indexes are nested too deeply"));
    }
    if let Some(manifests) = document
        .get("manifests")
        .and_then(serde_json::Value::as_array)
    {
        for descriptor in manifests {
            let digest = descriptor
                .get("digest")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| image_error("an index descriptor has no digest"))?;
            let name = blob_name(digest)?;
            let blob = json.get(&name).ok_or_else(|| {
                image_error(format!("manifest blob `{name}` is not in the archive"))
            })?;
            oci_layers(&serde_json::from_slice(blob)?, json, depth + 1, out)?;
        }
        return Ok(());
    }
    let layers = document
        .get("layers")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| image_error("a manifest has neither manifests nor layers"))?;
    let names = layers
        .iter()
        .map(|layer| {
            let digest = layer
                .get("digest")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| image_error("a layer has no digest"))?;
            blob_name(digest)
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.push(names);
    Ok(())
}

fn is_layer_candidate(path: &str) -> bool {
    path.ends_with(".tar") || path.ends_with(".tar.gz") || path.starts_with("blobs/")
}

/// Scans an image archive (OCI layout or `docker save`) for Python: interpreters, `.py`
/// sources, package directories and python shebang scripts, after applying whiteouts. A
/// malformed archive is an error, never a pass.
pub fn scan_image(path: &Path) -> Result<Vec<ImageHit>, XtaskError> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut reader = std::io::BufReader::new(file);
    let mut json = JsonBlobs::new();
    let mut layers: std::collections::BTreeMap<String, Vec<Event>> =
        std::collections::BTreeMap::new();
    walk(&mut reader, length, &mut |entry, data| {
        if entry.kind != Kind::File {
            return Ok(());
        }
        let mut first = [0u8; 1];
        let got = data.read(&mut first)?;
        let looks_json = got == 1 && first.first() == Some(&b'{');
        let mut rest = first.get(..got).unwrap_or_default().chain(data);
        if looks_json || entry.path == "manifest.json" || entry.path == "index.json" {
            if entry.size > MAX_JSON_BYTES {
                return Err(image_error(format!(
                    "`{}` is too large for a document",
                    entry.path
                )));
            }
            let mut bytes = Vec::new();
            rest.read_to_end(&mut bytes)?;
            json.insert(entry.path.clone(), bytes);
        } else if is_layer_candidate(&entry.path) {
            layers.insert(entry.path.clone(), scan_layer_blob(&mut rest, entry.size)?);
        }
        Ok(())
    })?;
    let images: Vec<Vec<String>> = if let Some(manifest) = json.get("manifest.json") {
        docker_layers(manifest)?
    } else if let Some(index) = json.get("index.json") {
        let mut out = Vec::new();
        oci_layers(&serde_json::from_slice(index)?, &json, 0, &mut out)?;
        out
    } else {
        return Err(image_error(
            "the archive has neither manifest.json nor index.json",
        ));
    };
    let mut hits: Vec<ImageHit> = Vec::new();
    for names in &images {
        let ordered = names
            .iter()
            .map(|name| {
                layers
                    .get(name)
                    .map(|events| (name.as_str(), events.as_slice()))
                    .ok_or_else(|| image_error(format!("layer `{name}` is not in the archive")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for hit in apply_layers(&ordered) {
            if !hits.contains(&hit) {
                hits.push(hit);
            }
        }
    }
    Ok(hits)
}
