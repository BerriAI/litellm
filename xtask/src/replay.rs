//! Replay recordings (§11, adr_010 §3): `replay-import` turns a recorded batch into the fixture
//! layout with account, organization and project ids replaced by fixed placeholders, and
//! `replay-scan` fails on any secret pattern in the fixtures. Findings never carry the matched
//! bytes: only the path, the offset and the rule name.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use bytes::Bytes;
use litellm_infra_http::record::{
    BodyEncoding, ExchangeRecord, Frame, decode_frames, encode_frames,
};

use crate::XtaskError;

/// Fixture root, relative to the workspace root.
pub const DEFAULT_FIXTURES: &str = "tests/test_suite/fixtures/replay";

const MIN_ENTROPY_LEN: usize = 20;
const MIN_ENTROPY_BITS: f64 = 3.5;
const SK_MIN_TAIL: usize = 20;
const SK_ANT_MIN_TAIL: usize = 10;
const AKIA_TAIL: usize = 16;
const AIZA_MIN_TAIL: usize = 35;
const JWT_MIN_PART: usize = 10;

/// Which secret pattern matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// `sk-ant-` Anthropic key.
    SkAnt,
    /// `sk-` OpenAI-style key.
    Sk,
    /// `AKIA` AWS access key id.
    Akia,
    /// `AIza` Google API key.
    Aiza,
    /// Three-part JWT.
    Jwt,
    /// A mixed-case alphanumeric token of at least 20 characters with high entropy.
    HighEntropy,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SkAnt => "sk-ant-",
            Self::Sk => "sk-",
            Self::Akia => "AKIA",
            Self::Aiza => "AIza",
            Self::Jwt => "jwt",
            Self::HighEntropy => "high-entropy",
        })
    }
}

/// Which view of a file a finding was found in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// The stored bytes.
    Raw,
    /// The decoded bytes of a hex-encoded request body.
    HexBody,
    /// A copy with JSON `\uXXXX` escapes decoded.
    Unescaped,
}

impl fmt::Display for View {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Raw => "raw",
            Self::HexBody => "hex-body",
            Self::Unescaped => "unescaped",
        })
    }
}

/// One secret-pattern hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// File containing the hit.
    pub path: PathBuf,
    /// Byte offset of the match in the file.
    pub offset: usize,
    /// The rule that matched.
    pub rule: Rule,
    /// The view of the file the offset refers to.
    pub view: View,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {} ({})",
            self.path.display(),
            self.offset,
            self.rule,
            self.view
        )
    }
}

/// Process exit code of a scan: `0` when clean, `1` on any finding.
pub fn exit_code(findings: &[Finding]) -> u8 {
    u8::from(!findings.is_empty())
}

fn is_run_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')
}

fn is_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')
}

/// Maximal runs of bytes satisfying `keep`, with their start offsets.
fn runs(bytes: &[u8], keep: fn(u8) -> bool) -> Vec<(usize, &[u8])> {
    let mut found = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match (keep(b), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                found.extend(bytes.get(s..i).map(|run| (s, run)));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        found.extend(bytes.get(s..).map(|run| (s, run)));
    }
    found
}

fn leading(bytes: &[u8], keep: fn(u8) -> bool) -> usize {
    bytes.iter().take_while(|&&b| keep(b)).count()
}

fn is_upper_digit(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit()
}

fn is_jwt(run: &[u8]) -> bool {
    let parts: Vec<&[u8]> = run.split(|&b| b == b'.').collect();
    matches!(parts.as_slice(), [header, payload, signature, ..]
        if header.starts_with(b"eyJ")
            && header.len() >= JWT_MIN_PART
            && payload.len() >= JWT_MIN_PART
            && signature.len() >= JWT_MIN_PART)
}

/// The pattern rule a token (a run of `[A-Za-z0-9._-]` starting at a boundary) matches.
fn prefixed_rule(run: &[u8]) -> Option<Rule> {
    if let Some(rest) = run.strip_prefix(b"sk-ant-") {
        return (leading(rest, is_key_byte) >= SK_ANT_MIN_TAIL).then_some(Rule::SkAnt);
    }
    if let Some(rest) = run.strip_prefix(b"sk-") {
        return (leading(rest, is_key_byte) >= SK_MIN_TAIL).then_some(Rule::Sk);
    }
    if let Some(rest) = run.strip_prefix(b"AKIA") {
        return (leading(rest, is_upper_digit) >= AKIA_TAIL).then_some(Rule::Akia);
    }
    if let Some(rest) = run.strip_prefix(b"AIza") {
        return (leading(rest, is_key_byte) >= AIZA_MIN_TAIL).then_some(Rule::Aiza);
    }
    is_jwt(run).then_some(Rule::Jwt)
}

fn shannon_bits(token: &[u8]) -> f64 {
    let mut counts = [0usize; 256];
    for &b in token {
        if let Some(count) = counts.get_mut(usize::from(b)) {
            *count += 1;
        }
    }
    let total = token.len() as f64;
    counts
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| {
            let p = count as f64 / total;
            -p * p.log2()
        })
        .sum()
}

fn is_high_entropy(token: &[u8]) -> bool {
    token.len() >= MIN_ENTROPY_LEN
        && token.iter().any(u8::is_ascii_digit)
        && token.iter().any(u8::is_ascii_lowercase)
        && token.iter().any(u8::is_ascii_uppercase)
        && shannon_bits(token) >= MIN_ENTROPY_BITS
}

/// Secret-pattern hits in `bytes` as `(offset, rule)`, in offset order. A high-entropy token
/// right after `-` or `_` is the tail of a typed identifier (`chatcmpl-`, `msg_`, `call_`) and
/// is not reported on its own.
pub fn scan_bytes(bytes: &[u8]) -> Vec<(usize, Rule)> {
    let pattern_hits: Vec<(usize, usize, Rule)> = runs(bytes, is_run_byte)
        .into_iter()
        .filter_map(|(start, run)| prefixed_rule(run).map(|rule| (start, start + run.len(), rule)))
        .collect();
    let entropy_hits = runs(bytes, |b| b.is_ascii_alphanumeric())
        .into_iter()
        .filter(|(start, token)| {
            let after_separator = start
                .checked_sub(1)
                .and_then(|prev| bytes.get(prev))
                .is_some_and(|&prev| matches!(prev, b'-' | b'_'));
            let covered = pattern_hits
                .iter()
                .any(|&(from, to, _)| (from..to).contains(start));
            !after_separator && !covered && is_high_entropy(token) && !opaque_value(bytes, *start)
        })
        .map(|(start, _)| (start, Rule::HighEntropy));
    let mut hits: Vec<(usize, Rule)> = pattern_hits
        .iter()
        .map(|&(start, _, rule)| (start, rule))
        .chain(entropy_hits)
        .collect();
    hits.sort_by_key(|&(offset, _)| offset);
    hits
}

fn files_under(path: &Path) -> Result<Vec<PathBuf>, XtaskError> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_file() {
        return Ok(vec![path.to_owned()]);
    }
    if !meta.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    let mut files = Vec::new();
    for entry in entries {
        files.extend(files_under(&entry)?);
    }
    Ok(files)
}

struct IdRule {
    literal: &'static [u8],
    span: fn(u8) -> bool,
    min: usize,
    max: usize,
    follow: Option<u8>,
    boundary: bool,
    replacement: &'static [u8],
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_segment(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

fn is_guid(b: u8) -> bool {
    b.is_ascii_hexdigit() || b == b'-'
}

fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

const ID_RULES: [IdRule; 6] = [
    IdRule {
        literal: b"org-",
        span: is_word,
        min: 6,
        max: usize::MAX,
        follow: None,
        boundary: true,
        replacement: b"org-REDACTED_ORG",
    },
    IdRule {
        literal: b"proj_",
        span: is_word,
        min: 6,
        max: usize::MAX,
        follow: None,
        boundary: true,
        replacement: b"proj_REDACTED_PROJECT",
    },
    IdRule {
        literal: b"projects/",
        span: is_segment,
        min: 1,
        max: usize::MAX,
        follow: None,
        boundary: false,
        replacement: b"projects/REDACTED_PROJECT",
    },
    IdRule {
        literal: b"organizations/",
        span: is_segment,
        min: 1,
        max: usize::MAX,
        follow: None,
        boundary: false,
        replacement: b"organizations/REDACTED_ORG",
    },
    IdRule {
        literal: b"subscriptions/",
        span: is_guid,
        min: 8,
        max: usize::MAX,
        follow: None,
        boundary: false,
        replacement: b"subscriptions/00000000-0000-0000-0000-000000000000",
    },
    IdRule {
        literal: b":",
        span: is_digit,
        min: 12,
        max: 12,
        follow: Some(b':'),
        boundary: false,
        replacement: b":000000000000",
    },
];

impl IdRule {
    /// Length of the match at `input[at..]`, when this rule matches there.
    fn matched_len(&self, input: &[u8], at: usize) -> Option<usize> {
        let after = input.get(at..)?.strip_prefix(self.literal)?;
        let boundary_ok = !self.boundary
            || at
                .checked_sub(1)
                .and_then(|prev| input.get(prev))
                .is_none_or(|&prev| !is_word(prev) && prev != b'-');
        let span = after
            .iter()
            .take_while(|&&b| (self.span)(b))
            .take(self.max)
            .count();
        let follow_ok = self
            .follow
            .is_none_or(|expected| after.get(span) == Some(&expected));
        (boundary_ok && span >= self.min && follow_ok).then_some(self.literal.len() + span)
    }
}

/// Replaces account, organization, project and subscription ids with fixed placeholders.
/// Idempotent: a placeholder maps to itself.
pub fn replace_ids(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut at = 0;
    while let Some(&byte) = input.get(at) {
        let hit = ID_RULES.iter().find_map(|rule| {
            rule.matched_len(input, at)
                .map(|len| (len, rule.replacement))
        });
        match hit {
            Some((len, replacement)) => {
                out.extend_from_slice(replacement);
                at += len;
            }
            None => {
                out.push(byte);
                at += 1;
            }
        }
    }
    out
}

/// Arguments of `replay-import`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportArgs {
    /// Directory holding the recorded `exchange-*` files of one batch.
    pub batch: PathBuf,
    /// Provider the batch was recorded against.
    pub provider: String,
    /// Protocol family of the recorded samples.
    pub family: String,
    /// Mode of the recorded samples (for example `stream` or `non_stream`).
    pub mode: String,
    /// Fixture root receiving the layout.
    pub out: PathBuf,
}

/// What an import wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportReport {
    /// Sample directories written.
    pub samples: usize,
    /// Exchanges (json plus frames pairs) written.
    pub exchanges: usize,
}

fn invalid(message: impl Into<String>) -> XtaskError {
    XtaskError::Replay(message.into())
}

/// A value used as one directory name: a single normal path component of `[A-Za-z0-9._-]`.
fn check_component(what: &str, value: &str) -> Result<(), XtaskError> {
    let mut components = Path::new(value).components();
    let single = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(name)), None) if name == value
    );
    let plain = value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if single && plain {
        Ok(())
    } else {
        Err(invalid(format!(
            "{what} `{value}` is not a plain directory name"
        )))
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), XtaskError> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    Ok(())
}

fn exchange_json_files(batch: &Path) -> Result<Vec<PathBuf>, XtaskError> {
    let mut files: Vec<PathBuf> = files_under(batch)?
        .into_iter()
        .filter(|path| {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            name.starts_with("exchange-") && name.ends_with(".json")
        })
        .collect();
    files.sort();
    Ok(files)
}

fn manifest_skeleton(batch_id: &str, provider: &str, samples: &[String]) -> String {
    let listed: Vec<String> = samples.iter().map(|id| format!("\"{id}\"")).collect();
    format!(
        "batch_id = \"{batch_id}\"\nprovider = \"{provider}\"\nsamples = [{}]\n\
         window_start = \"\"\nwindow_end = \"\"\ngateway_tip_sha = \"\"\nprice_version = \"\"\n\
         credential_label = \"\"\nrecorder = \"\"\nreviewer = \"\"\n\n\
         [reconciliation]\nstatus = \"pending\"\n",
        listed.join(", ")
    )
}

/// Replaces ids frame by frame so the container stays decodable. A frame that is not UTF-8 is
/// never rewritten (import fails when an id in it would change), and an id split across frames
/// fails the import. Lengths and checksums of binary protocols are not recomputed.
fn replace_frames(raw: &[u8], file: &Path) -> Result<Vec<u8>, XtaskError> {
    let shown = file.display();
    let frames = decode_frames(raw).map_err(|e| invalid(format!("{shown}: {e}")))?;
    let mut replaced = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let bytes = replace_ids(&frame.bytes);
        if bytes != frame.bytes.as_ref() && std::str::from_utf8(&frame.bytes).is_err() {
            return Err(invalid(format!(
                "{shown}: frame {index} is not UTF-8 and holds an id"
            )));
        }
        replaced.push(Frame {
            offset_us: frame.offset_us,
            bytes: Bytes::from(bytes),
        });
    }
    let original: Vec<u8> = frames.iter().flat_map(|f| f.bytes.to_vec()).collect();
    let per_frame: Vec<u8> = replaced.iter().flat_map(|f| f.bytes.to_vec()).collect();
    if replace_ids(&original) != per_frame {
        return Err(invalid(format!("{shown}: an id is split across frames")));
    }
    encode_frames(&replaced).map_err(|e| invalid(format!("{shown}: {e}")))
}

/// Writes the adr_010 layout for a recorded batch and a `manifest.toml` skeleton. Existing
/// files are never overwritten.
pub fn import(args: &ImportArgs) -> Result<ImportReport, XtaskError> {
    check_component("provider", &args.provider)?;
    check_component("family", &args.family)?;
    check_component("mode", &args.mode)?;
    let batch_id = args
        .batch
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("batch directory has no name"))?;
    check_component("batch id", batch_id)?;
    let provider_dir = args.out.join(&args.provider);
    let mut sample_ids: Vec<String> = Vec::new();
    let mut exchanges = 0;
    for json_path in exchange_json_files(&args.batch)? {
        let json = std::fs::read(&json_path)?;
        let record: ExchangeRecord = serde_json::from_slice(&json)?;
        check_component("request id", &record.request_id)?;
        let frames_path = json_path.with_extension("frames");
        let frames = replace_frames(&std::fs::read(&frames_path)?, &frames_path)?;
        let json = replace_ids(&json);
        let sample_dir = provider_dir
            .join(&args.family)
            .join(&args.mode)
            .join(&record.request_id);
        std::fs::create_dir_all(&sample_dir)?;
        let stem = format!("exchange-{}", record.attempt_index);
        write_new(&sample_dir.join(format!("{stem}.json")), &json)?;
        write_new(&sample_dir.join(format!("{stem}.frames")), &frames)?;
        exchanges += 1;
        if !sample_ids.contains(&record.request_id) {
            sample_ids.push(record.request_id);
        }
    }
    let manifest_dir = provider_dir.join("batches").join(batch_id);
    std::fs::create_dir_all(&manifest_dir)?;
    write_new(
        &manifest_dir.join("manifest.toml"),
        manifest_skeleton(batch_id, &args.provider, &sample_ids).as_bytes(),
    )?;
    Ok(ImportReport {
        samples: sample_ids.len(),
        exchanges,
    })
}

/// Parses `--name value` pairs; every name must be in `names` and appear at most once.
pub fn parse_flags(
    flags: &[String],
    names: &[&str],
) -> Result<BTreeMap<String, String>, XtaskError> {
    let mut parsed = BTreeMap::new();
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        let name = flag
            .strip_prefix("--")
            .filter(|name| names.contains(name))
            .ok_or_else(|| invalid(format!("unknown flag `{flag}`")))?;
        let value = iter
            .next()
            .ok_or_else(|| invalid(format!("flag `{flag}` needs a value")))?;
        if parsed.insert(name.to_owned(), value.clone()).is_some() {
            return Err(invalid(format!("flag `{flag}` given twice")));
        }
    }
    Ok(parsed)
}

const OPAQUE_KEYS: [&[u8]; 5] = [
    b"signature",
    b"encrypted_content",
    b"thoughtSignature",
    b"data",
    b"b64_json",
];

fn is_payload_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_')
}

/// Whether the token at `start` sits in a JSON string value of an opaque upstream field (the
/// frozen volatile keys of adr_010 §4, `data`, `b64_json`) or in a `data:...;base64,` payload.
/// Only the high-entropy rule is exempt there; prefix rules always apply.
fn opaque_value(bytes: &[u8], start: usize) -> bool {
    let Some(head) = bytes.get(..start) else {
        return false;
    };
    let payload = head
        .iter()
        .rev()
        .take_while(|&&b| is_payload_byte(b))
        .count();
    let Some(before) = head.get(..head.len() - payload) else {
        return false;
    };
    if before.ends_with(b";base64,") {
        return true;
    }
    before
        .strip_suffix(b"\"")
        .map(<[u8]>::trim_ascii_end)
        .and_then(|b| b.strip_suffix(b":"))
        .map(<[u8]>::trim_ascii_end)
        .and_then(|b| b.strip_suffix(b"\""))
        .and_then(|b| {
            let key_start = b.iter().rposition(|&c| c == b'"').map_or(0, |p| p + 1);
            b.get(key_start..)
        })
        .is_some_and(|key| OPAQUE_KEYS.contains(&key))
}

/// The code unit of a `\uXXXX` escape starting at `at`.
fn code_unit(bytes: &[u8], at: usize) -> Option<u32> {
    (bytes.get(at) == Some(&b'\\') && bytes.get(at + 1) == Some(&b'u'))
        .then(|| bytes.get(at + 2..at + 6))
        .flatten()
        .and_then(|digits| std::str::from_utf8(digits).ok())
        .filter(|digits| digits.bytes().all(|d| d.is_ascii_hexdigit()))
        .and_then(|digits| u32::from_str_radix(digits, 16).ok())
}

/// The character of the escape(s) at `at` (one escape, or a high+low surrogate pair) and the
/// number of bytes they span.
fn escaped_char(bytes: &[u8], at: usize) -> Option<(char, usize)> {
    let unit = code_unit(bytes, at)?;
    if (0xD800..0xDC00).contains(&unit) {
        let low = code_unit(bytes, at + 6).filter(|low| (0xDC00..0xE000).contains(low))?;
        let scalar = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
        return char::from_u32(scalar).map(|c| (c, 12));
    }
    char::from_u32(unit).map(|c| (c, 6))
}

/// Decodes `\uXXXX` escapes (surrogate pairs included), which let a secret hide from the
/// pattern rules in upstream JSON.
fn unescape_json(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while let Some(&byte) = bytes.get(at) {
        match escaped_char(bytes, at) {
            Some((c, len)) => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                at += len;
            }
            None => {
                out.push(byte);
                at += 1;
            }
        }
    }
    out
}

/// The decoded bytes of a hex-encoded request body in an `exchange-*.json`.
fn hex_body(bytes: &[u8]) -> Option<Vec<u8>> {
    let record: ExchangeRecord = serde_json::from_slice(bytes).ok()?;
    if record.request.body.encoding != BodyEncoding::Hex {
        return None;
    }
    hex::decode(record.request.body.content.as_str()?).ok()
}

fn file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
}

fn findings_in(file: &Path, view: View, bytes: &[u8]) -> Vec<Finding> {
    scan_bytes(bytes)
        .into_iter()
        .map(|(offset, rule)| Finding {
            path: file.to_owned(),
            offset,
            rule,
            view,
        })
        .collect()
}

/// Scans every file under `path` (a directory or one file), without following symlinks. Besides
/// the stored bytes, a hex request body of an `exchange-*.json` is scanned decoded and a
/// `.frames` file is scanned with JSON `\u` escapes decoded.
pub fn scan(path: &Path) -> Result<Vec<Finding>, XtaskError> {
    let mut findings = Vec::new();
    for file in files_under(path)? {
        let bytes = std::fs::read(&file)?;
        findings.extend(findings_in(&file, View::Raw, &bytes));
        let name = file_name(&file);
        if name.starts_with("exchange-")
            && name.ends_with(".json")
            && let Some(body) = hex_body(&bytes)
        {
            findings.extend(findings_in(&file, View::HexBody, &body));
        }
        if name.ends_with(".frames") {
            let unescaped = unescape_json(&bytes);
            if unescaped != bytes {
                findings.extend(findings_in(&file, View::Unescaped, &unescaped));
            }
        }
    }
    Ok(findings)
}
