//! Safe inspection of uploaded documents (design §8.23.4, §8.23.8): zip archives are judged by
//! their central directory without unpacking, PDF text is extracted under hard limits.

use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;

use crate::blob::BlobError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipLimits {
    pub max_archive_bytes: u64,
    pub max_unpacked_bytes: u64,
    pub max_files: usize,
    /// Largest declared size over compressed size of one file.
    pub max_ratio: u64,
    /// Files declared smaller than this are not judged by their ratio.
    pub ratio_floor_bytes: u64,
}

/// What the central directory declares. The sizes in it are written by whoever made the archive,
/// so this is a screening result and never a safety verdict for decompressing: anything that
/// decompresses goes through [`ArchiveInspector::read_entry`], which counts the real bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipReport {
    pub files: usize,
    pub unpacked_bytes: u64,
    pub has_skill_md: bool,
    pub has_readme: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ZipError {
    #[error("the archive is larger than allowed")]
    ArchiveTooLarge,
    #[error("the archive unpacks to more than allowed")]
    UnpackedTooLarge,
    #[error("the archive has too many files")]
    TooManyFiles,
    #[error("a file has an abnormal compression ratio")]
    CompressionRatio,
    #[error("a path is absolute, empty or leaves the archive")]
    UnsafePath,
    #[error("an entry is a symbolic link or a device")]
    SpecialEntry,
    #[error("the archive contains an archive")]
    NestedArchive,
    #[error("a path appears twice")]
    DuplicatePath,
    #[error("the archive is not a readable zip file")]
    Malformed,
    #[error("the inspection failed")]
    Failed,
    #[error("the body could not be read")]
    Source,
    #[error("the archive has no such file")]
    EntryNotFound,
    #[error("a file's real size differs from the size the archive declares")]
    SizeMismatch,
}

pub trait ArchiveInspector: Send + Sync {
    /// Screens the archive by its declared sizes and paths without decompressing anything.
    fn inspect_zip<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<ZipReport, ZipError>>;

    /// Decompresses one file, counting the bytes really produced: at most the smaller of the
    /// declared size and `limits.max_unpacked_bytes` are read, and a file whose real size is not
    /// the declared one is `SizeMismatch`.
    fn read_entry<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        path: &'a str,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<Bytes, ZipError>>;

    /// The paths of the regular files of an archive that passes [`ArchiveInspector::inspect_zip`],
    /// in archive order. Nothing is decompressed.
    fn list_files<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: ZipLimits,
    ) -> BoxFuture<'a, Result<Vec<String>, ZipError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfLimits {
    /// The organization the upload belongs to; each one has its own share of the parse slots.
    pub owner: Option<litellm_domain::ids::OrgId>,
    /// The most bytes buffered for extraction (`[rag] pdf_buffer_limit`).
    pub max_bytes: u64,
    pub max_pages: usize,
    pub max_chars: usize,
    pub timeout: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DocError {
    #[error("the document is too large for inline extraction")]
    TooLargeForInline,
    #[error("the document has too many pages")]
    TooManyPages,
    #[error("the extracted text is longer than allowed")]
    TextTooLong,
    #[error("the document is not readable")]
    Malformed,
    #[error("the extraction failed")]
    Failed,
    #[error("the extraction did not finish in time")]
    Timeout,
    #[error("too many extractions are running")]
    Busy,
    #[error("the body could not be read")]
    Source,
}

pub trait PdfExtractor: Send + Sync {
    fn extract_text<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: PdfLimits,
    ) -> BoxFuture<'a, Result<String, DocError>>;
}
