//! `xtask license sign|srl-sign|verify` and `xtask license-keys --check` (design §8.17.11).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use ed25519_dalek::SigningKey;
use jiff::Timestamp;
use litellm_domain::license::document::{DocError, KeyPurpose, parse_envelope};
use litellm_infra_license::{Ed25519Verifier, KeySetError, TrustedKey, TrustedKeys};
use litellm_license_signer::{Pkcs11Signer, SignError, sign_license, sign_srl};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::XtaskError;
use crate::deps::{CrateGraph, cargo_metadata};

/// The only source of the token PIN: never a command-line argument.
pub const PIN_ENV: &str = "LITELLM_SIGNER_PIN";
/// The production key manifest, relative to the workspace root.
pub const MANIFEST: &str = "config/license/production-keys.toml";
pub const SIGN_USAGE: &str = "usage: xtask license <sign|srl-sign> --payload <file> --module <pkcs11 module> \
     --token <label> --key <label> --key-id <id> --out <file> [--keys <manifest>] \
     (PIN from LITELLM_SIGNER_PIN)";
pub const VERIFY_USAGE: &str = "usage: xtask license verify --envelope <file> --keys <manifest>";

const SERVER: &str = "litellm-server";
const SIGNER: &str = "litellm-license-signer";
const SCANNED_DIRS: [&str; 2] = ["crates", "xtask"];
const FIXTURE_DIR: [&str; 4] = ["tests", "test_suite", "fixtures", "license"];
const FIXTURE_FILE: &str = "test_keys.toml";
const SIGN_FLAGS: [&str; 7] = [
    "--payload",
    "--module",
    "--token",
    "--key",
    "--key-id",
    "--out",
    "--keys",
];
const VERIFY_FLAGS: [&str; 2] = ["--envelope", "--keys"];

#[derive(Debug, thiserror::Error)]
pub enum LicenseKeysError {
    /// Bad command line. Never echoes an argument value, which could be a PIN.
    #[error("{0}")]
    Usage(String),
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{}: {message}", path.display())]
    Manifest { path: PathBuf, message: String },
    #[error("key manifest: {0}")]
    KeySet(#[from] KeySetError),
    #[error("embedded key table: {0}")]
    EmbeddedTable(KeySetError),
    #[error("the {table} key table contains test key {fingerprint}")]
    TestKeyInKeySet {
        table: &'static str,
        fingerprint: String,
    },
    #[error(
        "embedded key entries differ from {MANIFEST} \
         (embedded only: {embedded_only:?}, manifest only: {manifest_only:?})"
    )]
    EntryMismatch {
        embedded_only: Vec<String>,
        manifest_only: Vec<String>,
    },
    #[error("test license key material is referenced in {}", path.display())]
    TestKeyInProductionTree { path: PathBuf },
    #[error("{SERVER} depends on {SIGNER}")]
    SignerInServerClosure,
    #[error("key `{0}` is not in the key manifest")]
    UnknownKey(String),
    #[error("key `{0}` is not identical to a key the release embeds")]
    NotEmbedded(String),
    #[error("{PIN_ENV} is not set")]
    MissingPin,
    #[error("signing failed: {0}")]
    Sign(#[from] SignError),
    #[error("envelope rejected: {0}")]
    Rejected(String),
    #[error(transparent)]
    Xtask(#[from] XtaskError),
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> LicenseKeysError {
    let path = path.to_path_buf();
    move |source| LicenseKeysError::Io { path, source }
}

fn usage(message: String, text: &str) -> LicenseKeysError {
    LicenseKeysError::Usage(format!("{message}\n{text}"))
}

/// Pairs each known flag with its value; repeated, unknown or value-less arguments are refused
/// by position so that a stray secret is never printed.
fn parse_flags<'a>(
    args: &'a [String],
    known: &[&'static str],
    text: &str,
) -> Result<BTreeMap<&'static str, &'a str>, LicenseKeysError> {
    let mut found = BTreeMap::new();
    let mut iter = args.iter().enumerate();
    while let Some((position, arg)) = iter.next() {
        let Some(flag) = known.iter().copied().find(|flag| flag == arg) else {
            return Err(usage(
                format!("unexpected argument #{}", position + 1),
                text,
            ));
        };
        let Some((_, value)) = iter.next() else {
            return Err(usage(format!("{flag} needs a value"), text));
        };
        if found.insert(flag, value.as_str()).is_some() {
            return Err(usage(format!("{flag} is given twice"), text));
        }
    }
    Ok(found)
}

fn required<'a>(
    flags: &BTreeMap<&'static str, &'a str>,
    flag: &str,
    text: &str,
) -> Result<&'a str, LicenseKeysError> {
    flags
        .get(flag)
        .copied()
        .ok_or_else(|| usage(format!("{flag} is required"), text))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignArgs {
    pub payload: PathBuf,
    pub module: PathBuf,
    pub token: String,
    pub key_label: String,
    pub key_id: String,
    pub out: PathBuf,
    /// Key manifest; defaults to [`MANIFEST`] under the workspace root.
    pub keys: Option<PathBuf>,
}

impl SignArgs {
    pub fn parse(args: &[String]) -> Result<SignArgs, LicenseKeysError> {
        let flags = parse_flags(args, &SIGN_FLAGS, SIGN_USAGE)?;
        let get = |flag| required(&flags, flag, SIGN_USAGE);
        Ok(SignArgs {
            payload: PathBuf::from(get("--payload")?),
            module: PathBuf::from(get("--module")?),
            token: get("--token")?.to_owned(),
            key_label: get("--key")?.to_owned(),
            key_id: get("--key-id")?.to_owned(),
            out: PathBuf::from(get("--out")?),
            keys: flags.get("--keys").map(PathBuf::from),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyArgs {
    pub envelope: PathBuf,
    pub keys: PathBuf,
}

impl VerifyArgs {
    pub fn parse(args: &[String]) -> Result<VerifyArgs, LicenseKeysError> {
        let flags = parse_flags(args, &VERIFY_FLAGS, VERIFY_USAGE)?;
        Ok(VerifyArgs {
            envelope: PathBuf::from(required(&flags, "--envelope", VERIFY_USAGE)?),
            keys: PathBuf::from(required(&flags, "--keys", VERIFY_USAGE)?),
        })
    }
}

pub fn pin_from_env() -> Result<SecretValue, LicenseKeysError> {
    std::env::var(PIN_ENV)
        .map(SecretValue::new)
        .map_err(|_| LicenseKeysError::MissingPin)
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum PurposeName {
    License,
    Srl,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestEntry {
    key_id: String,
    purpose: PurposeName,
    public_key: String,
    window_from: Timestamp,
    window_until: Option<Timestamp>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    #[serde(default)]
    key: Vec<ManifestEntry>,
}

/// Parses a key manifest into a validated trusted key set (duplicate ids or public keys,
/// weak keys and empty windows are refused).
pub fn load_manifest(path: &Path) -> Result<TrustedKeys, LicenseKeysError> {
    let text = std::fs::read_to_string(path).map_err(io(path))?;
    let manifest_error = |message: String| LicenseKeysError::Manifest {
        path: path.to_path_buf(),
        message,
    };
    let file: ManifestFile = toml::from_str(&text).map_err(|e| manifest_error(e.to_string()))?;
    let keys = file
        .key
        .into_iter()
        .map(|entry| {
            let public_key = hex::decode(&entry.public_key)
                .ok()
                .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
                .ok_or_else(|| {
                    manifest_error(format!("{}: public_key is not 32 hex bytes", entry.key_id))
                })?;
            Ok(TrustedKey {
                key_id: Cow::Owned(entry.key_id),
                purpose: match entry.purpose {
                    PurposeName::License => KeyPurpose::License,
                    PurposeName::Srl => KeyPurpose::Srl,
                },
                public_key,
                window_from: entry.window_from,
                window_until: entry.window_until,
            })
        })
        .collect::<Result<Vec<_>, LicenseKeysError>>()?;
    Ok(TrustedKeys::new(keys, Vec::new())?)
}

/// Signs the payload with the HSM key `args.key_id`. The manifest entry must equal an entry
/// the release embeds (E-T11-1 ②), so the self-check runs with the exact key id, purpose and
/// window the shipped server verifies against; everything is refused before the token opens.
pub fn sign(
    root: &Path,
    args: &SignArgs,
    document: KeyPurpose,
    pin: SecretValue,
) -> Result<(), LicenseKeysError> {
    let manifest = args.keys.clone().unwrap_or_else(|| root.join(MANIFEST));
    let key = load_manifest(&manifest)?
        .entries()
        .find(|key| key.key_id == args.key_id)
        .cloned()
        .ok_or_else(|| LicenseKeysError::UnknownKey(args.key_id.clone()))?;
    if !TrustedKeys::try_embedded()
        .map_err(LicenseKeysError::EmbeddedTable)?
        .entries()
        .any(|embedded| *embedded == key)
    {
        return Err(LicenseKeysError::NotEmbedded(args.key_id.clone()));
    }
    let payload = std::fs::read(&args.payload).map_err(io(&args.payload))?;
    let signer = Pkcs11Signer::open(
        &args.module,
        &args.token,
        pin,
        &args.key_label,
        args.key_id.clone(),
        key.purpose,
    )?;
    let envelope = match document {
        KeyPurpose::License => sign_license(&payload, &signer, &key)?,
        KeyPurpose::Srl => sign_srl(&payload, &signer, &key)?,
    };
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.out)
        .and_then(|mut file| file.write_all(&envelope))
        .map_err(io(&args.out))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified {
    pub purpose: KeyPurpose,
    pub key_id: String,
}

/// Verifies an envelope against a key manifest with the server's verifier.
pub fn verify(envelope: &Path, manifest: &Path) -> Result<Verified, LicenseKeysError> {
    let verifier = Ed25519Verifier::new(load_manifest(manifest)?);
    let bytes = std::fs::read(envelope).map_err(io(envelope))?;
    let rejected = |e: DocError| LicenseKeysError::Rejected(e.to_string());
    let parsed = parse_envelope(&bytes).map_err(rejected)?;
    let purpose =
        KeyPurpose::from_format(&parsed.format).ok_or_else(|| rejected(DocError::Format))?;
    verifier
        .verify_document(&bytes, purpose)
        .map_err(|e| LicenseKeysError::Rejected(e.to_string()))?;
    Ok(Verified {
        purpose,
        key_id: parsed.key_id,
    })
}

/// The CI gates of §8.17.11 against the embedded key table: see [`check_key_tables`], no test
/// key material in `crates/` or `xtask/`, and the signer outside the server's closure.
pub fn check(root: &Path) -> Result<(), LicenseKeysError> {
    check_key_tables(root, TrustedKeys::try_embedded())?;
    scan_test_keys(root)?;
    check_server_closure(&CrateGraph::from_metadata(&cargo_metadata(root)?)?)
}

/// No test-fixture key in `embedded` or the manifest, compared by fingerprint so any spelling
/// of the key in source is caught (E-T11-1 ①); then both tables hold exactly the same entries
/// (key id, purpose, public key, window; E-T11-1 ②).
/// An invalid embedded table fails the gate (E-T10-1 ②) instead of degrading to the empty set
/// the server falls back to.
pub fn check_key_tables(
    root: &Path,
    embedded: Result<TrustedKeys, KeySetError>,
) -> Result<(), LicenseKeysError> {
    let embedded = &embedded.map_err(LicenseKeysError::EmbeddedTable)?;
    let manifest = load_manifest(&root.join(MANIFEST))?;
    let fixture = fixture_seeds(root)?
        .iter()
        .map(|seed| SigningKey::from_bytes(seed).verifying_key().to_bytes())
        .map(|public_key| hex::encode(Sha256::digest(public_key)))
        .collect::<BTreeSet<_>>();
    for (table, keys) in [("embedded", embedded), ("manifest", &manifest)] {
        if let Some(fingerprint) = keys.fingerprints().intersection(&fixture).next() {
            return Err(LicenseKeysError::TestKeyInKeySet {
                table,
                fingerprint: fingerprint.clone(),
            });
        }
    }
    let only_in = |a: &TrustedKeys, b: &TrustedKeys| -> Vec<String> {
        a.entries()
            .filter(|entry| !b.entries().any(|other| other == *entry))
            .map(|entry| entry.key_id.clone().into_owned())
            .collect()
    };
    let embedded_only = only_in(embedded, &manifest);
    let manifest_only = only_in(&manifest, embedded);
    if embedded_only.is_empty() && manifest_only.is_empty() {
        return Ok(());
    }
    Err(LicenseKeysError::EntryMismatch {
        embedded_only,
        manifest_only,
    })
}

#[derive(Deserialize)]
struct FixtureKey {
    seed: String,
}

#[derive(Deserialize)]
struct FixtureFile {
    key: Vec<FixtureKey>,
}

fn fixture_path(root: &Path) -> PathBuf {
    FIXTURE_DIR
        .iter()
        .fold(root.to_path_buf(), |path, part| path.join(part))
        .join(FIXTURE_FILE)
}

/// The seeds of the test-key fixture; a missing or malformed fixture fails the gate.
fn fixture_seeds(root: &Path) -> Result<Vec<[u8; 32]>, LicenseKeysError> {
    let fixture = fixture_path(root);
    let fixture_error = |message: String| LicenseKeysError::Manifest {
        path: fixture.clone(),
        message,
    };
    let text = std::fs::read_to_string(&fixture).map_err(io(&fixture))?;
    let file: FixtureFile = toml::from_str(&text).map_err(|e| fixture_error(e.to_string()))?;
    file.key
        .iter()
        .map(|key| {
            hex::decode(&key.seed)
                .ok()
                .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
                .ok_or_else(|| fixture_error("seed is not 32 hex bytes".to_owned()))
        })
        .collect()
}

/// Lowercase needles: every fixture seed, its public key, and the fixture's path. The path is
/// assembled at runtime so this file does not match its own scan.
fn test_key_needles(root: &Path) -> Result<Vec<String>, LicenseKeysError> {
    let path = [FIXTURE_DIR.join("/"), FIXTURE_FILE.to_owned()].join("/");
    let keys = fixture_seeds(root)?.into_iter().flat_map(|seed| {
        [
            hex::encode(seed),
            hex::encode(SigningKey::from_bytes(&seed).verifying_key().to_bytes()),
        ]
    });
    Ok(std::iter::once(path).chain(keys).collect())
}

fn scan_test_keys(root: &Path) -> Result<(), LicenseKeysError> {
    let needles = test_key_needles(root)?;
    let mut files = Vec::new();
    for dir in SCANNED_DIRS {
        collect_files(&root.join(dir), &mut files)?;
    }
    files.sort();
    for path in files {
        let bytes = std::fs::read(&path).map_err(io(&path))?;
        let text = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
        if needles.iter().any(|needle| text.contains(needle.as_str())) {
            return Err(LicenseKeysError::TestKeyInProductionTree { path });
        }
    }
    Ok(())
}

/// Regular files under `dir` (recursively); a missing `dir` has none.
fn collect_files(dir: &Path, files: &mut Vec<PathBuf>) -> Result<(), LicenseKeysError> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir).map_err(io(dir))? {
        let path = entry.map_err(io(dir))?.path();
        let kind = std::fs::symlink_metadata(&path)
            .map_err(io(&path))?
            .file_type();
        if kind.is_dir() {
            collect_files(&path, files)?;
        } else if kind.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

/// Fails when `litellm-license-signer` is reachable from `litellm-server`.
pub fn check_server_closure(graph: &CrateGraph) -> Result<(), LicenseKeysError> {
    let closure = graph.closure(SERVER);
    if closure.is_empty() {
        return Err(
            XtaskError::Metadata(format!("`{SERVER}` has no workspace dependencies")).into(),
        );
    }
    if closure.contains(SIGNER) {
        return Err(LicenseKeysError::SignerInServerClosure);
    }
    Ok(())
}
