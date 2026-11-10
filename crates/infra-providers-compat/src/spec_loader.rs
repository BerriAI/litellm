//! Specs appended at runtime from `providers.spec_dirs` (design §7.4.6, plan P5 Task 12): every
//! `*.toml` file of a directory is validated as an appended spec. A file that fails is refused and
//! reported, the last-good version of that file stays served, and the report never carries file
//! contents.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use litellm_domain::ids::DeploymentId;
use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_infra_providers_core::spec::{KnownIds, ProviderSpec, SpecError, Trust, ValidatedSpec};
use litellm_infra_providers_core::validate::validate_appended;
use litellm_ports::catalog::StoredSpec;
use litellm_ports::config::DeploymentRow;

const MAX_SPEC_BYTES: u64 = 256 * 1024;
const MAX_REPORTED_ID: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Unreadable {
    #[error("not a regular file")]
    NotRegular,
    #[error("larger than {MAX_SPEC_BYTES} bytes")]
    TooLarge,
    #[error("not UTF-8 text")]
    NotUtf8,
    #[error("io error: {0}")]
    Io(io::ErrorKind),
}

/// Why a file or directory was refused. No variant holds file contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    Unreadable(Unreadable),
    /// The text is not a spec; the parser's message can quote the text, so only the line stays.
    Unparsable {
        line: Option<usize>,
    },
    Invalid(Vec<SpecError>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejected {
    pub path: PathBuf,
    /// The spec id the file declares, when it parses and the id is a plain name.
    pub id: Option<String>,
    pub refusal: Refusal,
}

#[derive(Debug, Clone)]
struct Loaded {
    spec: Arc<ValidatedSpec>,
    text: String,
}

/// The appended specs being served, keyed by the file each came from.
#[derive(Debug, Clone, Default)]
pub struct LoadedSpecs {
    files: BTreeMap<PathBuf, Loaded>,
}

impl LoadedSpecs {
    pub fn get(&self, id: &str) -> Option<&Arc<ValidatedSpec>> {
        self.iter().find(|spec| spec.spec().id == id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<ValidatedSpec>> {
        self.files.values().map(|loaded| &loaded.spec)
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.files
            .values()
            .flat_map(|l| names_of(&l.spec))
            .collect()
    }

    /// The id and hash of the attested spec served under `name`, an id or an alias.
    pub fn attested(&self, name: &str) -> Option<(String, [u8; 32])> {
        self.iter()
            .find(|spec| {
                spec.spec().trust == Trust::Attested
                    && (spec.spec().id == name || spec.spec().aliases.contains(name))
            })
            .map(|spec| (spec.spec().id.clone(), spec.hash()))
    }

    /// The `(id, hash, text)` rows a catalog activation pins (D28).
    pub fn stored(&self) -> Vec<StoredSpec> {
        self.files
            .values()
            .map(|loaded| StoredSpec {
                spec_id: loaded.spec.spec().id.clone(),
                spec_hash: loaded.spec.hash(),
                content: loaded.text.clone(),
            })
            .collect()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Ids served from a file that is new or whose spec hash changed.
    pub loaded: Vec<String>,
    pub rejected: Vec<Rejected>,
    /// Ids whose file was refused but whose previous version keeps being served.
    pub kept_last_good: Vec<String>,
    /// Ids and aliases that were served before and have no version now: their file is gone or
    /// was refused without a last-good version.
    pub unavailable: BTreeSet<String>,
}

fn names_of(spec: &ValidatedSpec) -> impl Iterator<Item = String> + '_ {
    std::iter::once(spec.spec().id.clone()).chain(spec.spec().aliases.iter().cloned())
}

fn spec_files(dir: &Path) -> Result<Vec<PathBuf>, io::ErrorKind> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| e.kind())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension() == Some(OsStr::new("toml")))
        .collect();
    files.sort();
    Ok(files)
}

fn read_text(path: &Path) -> Result<String, Unreadable> {
    let meta = fs::symlink_metadata(path).map_err(|e| Unreadable::Io(e.kind()))?;
    if !meta.is_file() {
        return Err(Unreadable::NotRegular);
    }
    if meta.len() > MAX_SPEC_BYTES {
        return Err(Unreadable::TooLarge);
    }
    let bytes = fs::read(path).map_err(|e| Unreadable::Io(e.kind()))?;
    String::from_utf8(bytes).map_err(|_| Unreadable::NotUtf8)
}

fn parse_failure_line(text: &str) -> Option<usize> {
    let span = toml::from_str::<ProviderSpec>(text).err()?.span()?;
    Some(
        text.as_bytes()[..span.start]
            .iter()
            .filter(|b| **b == b'\n')
            .count()
            + 1,
    )
}

fn declared_id(text: &str) -> Option<String> {
    let id = text.parse::<toml::Table>().ok()?.remove("id")?;
    let toml::Value::String(id) = id else {
        return None;
    };
    let plain = !id.is_empty()
        && id.len() <= MAX_REPORTED_ID
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
    plain.then_some(id)
}

/// Loads every `*.toml` file of `dirs`. `known` holds the built-in ids and aliases, `attested`
/// answers whether a spec id and hash carry an attestation: only then is an `attested` spec
/// served as such, otherwise as `unattested`. `previous` is what is served now; it supplies the
/// last-good version of a file that no longer validates.
pub fn load(
    dirs: &[PathBuf],
    known: &KnownIds,
    tokenizers: &[&'static str],
    quirks: &QuirkRegistry,
    attested: &dyn Fn(&str, &[u8; 32]) -> bool,
    previous: &LoadedSpecs,
) -> (LoadedSpecs, LoadReport) {
    let mut report = LoadReport::default();
    let mut unreadable_dirs: Vec<&Path> = Vec::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        match spec_files(dir) {
            Ok(files) => paths.extend(files),
            Err(kind) => {
                unreadable_dirs.push(dir);
                report.rejected.push(Rejected {
                    path: dir.clone(),
                    id: None,
                    refusal: Refusal::Unreadable(Unreadable::Io(kind)),
                });
            }
        }
    }
    paths.extend(
        previous
            .files
            .keys()
            .filter(|path| path.parent().is_some_and(|p| unreadable_dirs.contains(&p)))
            .cloned(),
    );
    paths.sort();
    paths.dedup();

    let mut taken: BTreeSet<String> = BTreeSet::new();
    let mut files: BTreeMap<PathBuf, Loaded> = BTreeMap::new();
    for path in paths {
        let in_unreadable_dir = path
            .parent()
            .is_some_and(|parent| unreadable_dirs.contains(&parent));
        let outcome = if in_unreadable_dir {
            None
        } else {
            Some(load_file(
                &path, known, &taken, tokenizers, quirks, attested,
            ))
        };
        let last_good = previous.files.get(&path);
        match (outcome, last_good) {
            (Some(Ok(loaded)), _) => {
                taken.extend(names_of(&loaded.spec));
                let id = loaded.spec.spec().id.clone();
                let changed = last_good.is_none_or(|old| old.spec.hash() != loaded.spec.hash());
                if changed {
                    report.loaded.push(id);
                }
                files.insert(path, loaded);
            }
            (Some(Err(rejected)), last_good) => {
                let kept = last_good.filter(|old| names_of(&old.spec).all(|n| !taken.contains(&n)));
                if let Some(old) = kept {
                    taken.extend(names_of(&old.spec));
                    report.kept_last_good.push(old.spec.spec().id.clone());
                    files.insert(path, old.clone());
                }
                report.rejected.push(rejected);
            }
            (None, Some(old)) => {
                taken.extend(names_of(&old.spec));
                files.insert(path, old.clone());
            }
            (None, None) => {}
        }
    }
    let served = LoadedSpecs { files };
    let now = served.names();
    report.unavailable = previous.names().difference(&now).cloned().collect();
    for rejected in &report.rejected {
        tracing::warn!(
            path = %rejected.path.display(),
            id = rejected.id.as_deref().unwrap_or(""),
            refusal = ?rejected.refusal,
            "appended provider spec refused"
        );
    }
    (served, report)
}

fn load_file(
    path: &Path,
    known: &KnownIds,
    taken: &BTreeSet<String>,
    tokenizers: &[&'static str],
    quirks: &QuirkRegistry,
    attested: &dyn Fn(&str, &[u8; 32]) -> bool,
) -> Result<Loaded, Rejected> {
    let reject = |id, refusal| Rejected {
        path: path.to_path_buf(),
        id,
        refusal,
    };
    let text = read_text(path).map_err(|e| reject(None, Refusal::Unreadable(e)))?;
    let id = declared_id(&text);
    let spec = ProviderSpec::from_toml(&text).map_err(|_| {
        let line = parse_failure_line(&text);
        reject(id.clone(), Refusal::Unparsable { line })
    })?;
    let all_known = known.with(taken.iter().cloned());
    let valid = validate_appended(spec, &all_known, tokenizers, quirks)
        .map_err(|errors| reject(id.clone(), Refusal::Invalid(errors)))?;
    let valid = match valid.spec().trust {
        Trust::Attested if !attested(&valid.spec().id, &valid.hash()) => valid.unattested(),
        _ => valid,
    };
    Ok(Loaded {
        spec: Arc::new(valid),
        text,
    })
}

/// The enabled deployments whose provider has no spec now (§7.4.6): they are set disabled, never
/// routed to another provider.
pub fn deployments_to_disable(
    rows: &[DeploymentRow],
    unavailable: &BTreeSet<String>,
) -> Vec<DeploymentId> {
    rows.iter()
        .filter(|row| row.enabled && unavailable.contains(&row.provider))
        .map(|row| row.id)
        .collect()
}
