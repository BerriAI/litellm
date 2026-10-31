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
}

impl fmt::Display for HitRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Extension(ext) => write!(f, "python extension .{ext}"),
            Self::FileName(name) => write!(f, "python tooling file {name}"),
            Self::RequirementsTxt => write!(f, "requirements*.txt"),
            Self::Shebang => write!(f, "python shebang"),
            Self::ScriptInvokesPython { line } => write!(f, "python invocation at line {line}"),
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
