//! gzip helpers with a hard output cap against decompression bombs.

use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CompressError {
    #[error("gzip data is corrupt or truncated")]
    Corrupt,
    #[error("decompressed data exceeds {max} bytes")]
    TooLarge { max: usize },
}

/// Compresses `bytes`. Writing to a `Vec` cannot fail; should it ever, the empty result is not
/// valid gzip, so `gunzip_limited` reports `Corrupt` instead of yielding wrong data.
pub fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    if encoder.write_all(bytes).is_err() {
        return Vec::new();
    }
    encoder.finish().unwrap_or_default()
}

/// Decompresses `bytes`, reading at most `max` output bytes; more is `TooLarge`.
pub fn gunzip_limited(bytes: &[u8], max: usize) -> Result<Vec<u8>, CompressError> {
    let cap = u64::try_from(max).unwrap_or(u64::MAX).saturating_add(1);
    let mut out = Vec::new();
    GzDecoder::new(bytes)
        .take(cap)
        .read_to_end(&mut out)
        .map_err(|_| CompressError::Corrupt)?;
    if out.len() > max {
        return Err(CompressError::TooLarge { max });
    }
    Ok(out)
}
