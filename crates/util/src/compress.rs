//! gzip helpers with a hard output cap against decompression bombs.

use std::io::{Read, Write};

use flate2::Compression;
use flate2::bufread::GzDecoder;
use flate2::write::GzEncoder;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CompressError {
    #[error("gzip data is corrupt or truncated")]
    Corrupt,
    #[error("decompressed data exceeds {max} bytes")]
    TooLarge { max: usize },
    #[error("gzip encoding failed")]
    Encode,
}

/// Compresses `bytes` into a single gzip member.
pub fn gzip(bytes: &[u8]) -> Result<Vec<u8>, CompressError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .map_err(|_| CompressError::Encode)?;
    encoder.finish().map_err(|_| CompressError::Encode)
}

/// Decompresses exactly one gzip member, reading at most `max` output bytes; more is `TooLarge`.
/// Empty input and bytes after the member are `Corrupt`.
pub fn gunzip_limited(bytes: &[u8], max: usize) -> Result<Vec<u8>, CompressError> {
    let cap = u64::try_from(max).unwrap_or(u64::MAX).saturating_add(1);
    if bytes.is_empty() {
        return Err(CompressError::Corrupt);
    }
    let mut rest = bytes;
    let mut out = Vec::new();
    GzDecoder::new(&mut rest)
        .take(cap)
        .read_to_end(&mut out)
        .map_err(|_| CompressError::Corrupt)?;
    if out.len() > max {
        return Err(CompressError::TooLarge { max });
    }
    if !rest.is_empty() {
        return Err(CompressError::Corrupt);
    }
    Ok(out)
}
