//! Zip inspection by the central directory: nothing is decompressed.

use std::collections::HashSet;
use std::io::{Cursor, Read};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{ArchiveInspector, ZipError, ZipLimits, ZipReport};

use crate::collect_limited;

const NESTED_EXTENSIONS: [&str; 12] = [
    "zip", "jar", "war", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar", "zst", "apk",
];
const TYPE_MASK: u32 = 0o170_000;
const REGULAR: u32 = 0o100_000;
const DIRECTORY: u32 = 0o040_000;

#[derive(Debug, Clone, Copy, Default)]
pub struct ZipInspector;

fn safe_path(name: &str) -> Option<Vec<&str>> {
    let bytes = name.as_bytes();
    let drive = matches!(bytes, [first, b':', ..] if first.is_ascii_alphabetic());
    if name.is_empty() || name.contains('\0') || name.starts_with(['/', '\\']) || drive {
        return None;
    }
    let parts: Vec<&str> = name
        .split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .collect();
    let escapes = parts.iter().any(|part| *part == ".." || *part == ".");
    (!parts.is_empty() && !escapes).then_some(parts)
}

fn is_nested_archive(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(_, extension)| {
        NESTED_EXTENSIONS
            .iter()
            .any(|nested| extension.eq_ignore_ascii_case(nested))
    })
}

/// The number of entries the end-of-directory record declares, which the zip reader lowers when
/// two entries share a name. `None` when the record is missing or the count needs zip64.
fn declared_entries(bytes: &[u8]) -> Option<usize> {
    const SIGNATURE: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const RECORD: usize = 22;
    let start = bytes.len().checked_sub(RECORD)?;
    let floor = start.saturating_sub(usize::from(u16::MAX));
    let at = (floor..=start)
        .rev()
        .find(|at| bytes.get(*at..*at + 4) == Some(&SIGNATURE[..]))?;
    let count = u16::from_le_bytes([*bytes.get(at + 10)?, *bytes.get(at + 11)?]);
    (count != u16::MAX).then_some(usize::from(count))
}

fn inspect(bytes: Bytes, limits: ZipLimits) -> Result<ZipReport, ZipError> {
    let declared = declared_entries(&bytes);
    let mut archive = ::zip::ZipArchive::new(Cursor::new(bytes)).map_err(|error| match error {
        ::zip::result::ZipError::InvalidArchive(message)
            if message.to_ascii_lowercase().contains("duplicate") =>
        {
            ZipError::DuplicatePath
        }
        _ => ZipError::Malformed,
    })?;
    match declared {
        None => return Err(ZipError::Malformed),
        Some(count) if count != archive.len() => return Err(ZipError::DuplicatePath),
        Some(_) => {}
    }
    if archive.len() > limits.max_files {
        return Err(ZipError::TooManyFiles);
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut unpacked: u64 = 0;
    let mut files = 0usize;
    let (mut has_skill_md, mut has_readme) = (false, false);
    for index in 0..archive.len() {
        let entry = archive
            .by_index_raw(index)
            .map_err(|_| ZipError::Malformed)?;
        let name = entry.name().map_err(|_| ZipError::UnsafePath)?.into_owned();
        let parts = safe_path(&name).ok_or(ZipError::UnsafePath)?;
        if is_special(entry.unix_mode()) {
            return Err(ZipError::SpecialEntry);
        }
        if !seen.insert(parts.join("/")) {
            return Err(ZipError::DuplicatePath);
        }
        if entry.is_dir() {
            continue;
        }
        if is_nested_archive(&name) {
            return Err(ZipError::NestedArchive);
        }
        let size = entry.size();
        let compressed = entry.compressed_size();
        let abnormal = size >= limits.ratio_floor_bytes
            && (compressed == 0 || size / compressed > limits.max_ratio);
        if abnormal {
            return Err(ZipError::CompressionRatio);
        }
        unpacked = unpacked
            .checked_add(size)
            .filter(|total| *total <= limits.max_unpacked_bytes)
            .ok_or(ZipError::UnpackedTooLarge)?;
        files += 1;
        if parts.len() <= 2 {
            match parts.last().copied() {
                Some("SKILL.md") => has_skill_md = true,
                Some("README.md") => has_readme = true,
                _ => {}
            }
        }
    }
    Ok(ZipReport {
        files,
        unpacked_bytes: unpacked,
        has_skill_md,
        has_readme,
    })
}

fn list_files(bytes: Bytes, limits: ZipLimits) -> Result<Vec<String>, ZipError> {
    inspect(bytes.clone(), limits)?;
    let mut archive =
        ::zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| ZipError::Malformed)?;
    let mut paths = Vec::new();
    for index in 0..archive.len() {
        let entry = archive
            .by_index_raw(index)
            .map_err(|_| ZipError::Malformed)?;
        if entry.is_dir() {
            continue;
        }
        paths.push(entry.name().map_err(|_| ZipError::UnsafePath)?.into_owned());
    }
    Ok(paths)
}

fn is_special(mode: Option<u32>) -> bool {
    mode.is_some_and(|mode| {
        let kind = mode & TYPE_MASK;
        kind != 0 && kind != REGULAR && kind != DIRECTORY
    })
}

fn read_entry(bytes: Bytes, path: &str, limits: ZipLimits) -> Result<Bytes, ZipError> {
    safe_path(path).ok_or(ZipError::UnsafePath)?;
    let mut archive =
        ::zip::ZipArchive::new(Cursor::new(bytes)).map_err(|_| ZipError::Malformed)?;
    let index = (0..archive.len())
        .find(|index| {
            archive
                .by_index_raw(*index)
                .ok()
                .and_then(|entry| entry.name().ok().map(|name| name == path))
                .unwrap_or(false)
        })
        .ok_or(ZipError::EntryNotFound)?;
    let entry = archive.by_index(index).map_err(|_| ZipError::Malformed)?;
    if is_special(entry.unix_mode()) || entry.is_dir() {
        return Err(ZipError::SpecialEntry);
    }
    let declared = entry.size();
    if declared > limits.max_unpacked_bytes {
        return Err(ZipError::UnpackedTooLarge);
    }
    let mut out = Vec::new();
    let read = entry.take(declared.saturating_add(1)).read_to_end(&mut out);
    if let Err(error) = read {
        let reached = u64::try_from(out.len()).is_ok_and(|read| read >= declared)
            || error.to_string().contains("declared uncompressed size");
        return Err(if reached {
            ZipError::SizeMismatch
        } else {
            ZipError::Malformed
        });
    }
    if u64::try_from(out.len()).ok() != Some(declared) {
        return Err(ZipError::SizeMismatch);
    }
    Ok(Bytes::from(out))
}

impl ArchiveInspector for ZipInspector {
    fn inspect_zip<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<ZipReport, ZipError>> {
        Box::pin(async move {
            let bytes = collect_limited(body, limits.max_archive_bytes)
                .await
                .map_err(|_| ZipError::Source)?
                .ok_or(ZipError::ArchiveTooLarge)?;
            tokio::task::spawn_blocking(move || inspect(bytes, limits))
                .await
                .map_err(|error| {
                    tracing::error!(event = "zip_inspection_panicked", panic = error.is_panic());
                    ZipError::Failed
                })?
        })
    }

    fn read_entry<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        path: &'a str,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<Bytes, ZipError>> {
        Box::pin(async move {
            let bytes = collect_limited(body, limits.max_archive_bytes)
                .await
                .map_err(|_| ZipError::Source)?
                .ok_or(ZipError::ArchiveTooLarge)?;
            let path = path.to_owned();
            tokio::task::spawn_blocking(move || read_entry(bytes, &path, limits))
                .await
                .map_err(|error| {
                    tracing::error!(event = "zip_read_panicked", panic = error.is_panic());
                    ZipError::Failed
                })?
        })
    }

    fn list_files<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<Vec<String>, ZipError>> {
        Box::pin(async move {
            let bytes = collect_limited(body, limits.max_archive_bytes)
                .await
                .map_err(|_| ZipError::Source)?
                .ok_or(ZipError::ArchiveTooLarge)?;
            tokio::task::spawn_blocking(move || list_files(bytes, limits))
                .await
                .map_err(|error| {
                    tracing::error!(event = "zip_list_panicked", panic = error.is_panic());
                    ZipError::Failed
                })?
        })
    }
}
