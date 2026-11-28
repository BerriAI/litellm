//! What a RAG ingest accepts as an upload (design §8.23.8): a PDF or strictly UTF-8 text no
//! larger than [`MAX_UPLOAD_BYTES`], never the EICAR test file, and a vector store section that
//! names a stored credential instead of carrying one.

use serde_json::Value;

pub const MAX_UPLOAD_BYTES: u64 = 512 * 1024 * 1024;

/// A scan of a stream must overlap consecutive windows by one less than this.
pub const EICAR_LEN: usize = EICAR.len();

const EICAR: &str = concat!(
    "X5O!P%@AP[4\\PZX54(P^)7CC)7}$",
    "EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
);

const PDF_MAGIC: &[u8] = b"%PDF-";

/// The settings of a vector store an ingest may carry. Everything else, every credential and
/// every field that decides where a connection goes, is refused: the connection comes from the
/// stored credential `litellm_credential_name` names.
const VECTOR_STORE_FIELDS: [&str; 17] = [
    "custom_llm_provider",
    "vector_store_id",
    "litellm_credential_name",
    "data_source_id",
    "s3_bucket",
    "s3_prefix",
    "embedding_model",
    "wait_for_ingestion",
    "ingestion_timeout",
    "distance_metric",
    "non_filterable_metadata_keys",
    "dimension",
    "custom_metadata",
    "ttl_days",
    "description",
    "file_description",
    "max_embedding_requests_per_min",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sniffed {
    Pdf,
    Utf8Text,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UploadError {
    #[error("only PDF and UTF-8 text files can be ingested")]
    UnsupportedType,
    #[error("the declared content type does not match the content")]
    TypeMismatch,
    #[error("the file is larger than {MAX_UPLOAD_BYTES} bytes")]
    TooLarge,
    #[error("the file is the EICAR test file")]
    Eicar,
    #[error("`vector_store` must be an object")]
    VectorStoreNotAnObject,
    #[error("`vector_store.{0}` is not accepted, name a stored credential instead")]
    VectorStoreField(String),
}

/// What the first bytes of a file say it is. Text is valid UTF-8 without a NUL byte; a character
/// cut off by the end of `head` does not make it invalid.
pub fn sniff(head: &[u8]) -> Sniffed {
    if head.starts_with(PDF_MAGIC) {
        return Sniffed::Pdf;
    }
    if head.contains(&0) {
        return Sniffed::Other;
    }
    match std::str::from_utf8(head) {
        Ok(_) => Sniffed::Utf8Text,
        Err(error) if error.error_len().is_none() => Sniffed::Utf8Text,
        Err(_) => Sniffed::Other,
    }
}

/// The kind of an upload with the content type its sender declared (`None` or
/// `application/octet-stream` declares nothing).
pub fn accept(declared_content_type: Option<&str>, head: &[u8]) -> Result<Sniffed, UploadError> {
    let sniffed = sniff(head);
    if sniffed == Sniffed::Other {
        return Err(UploadError::UnsupportedType);
    }
    let declared = declared_content_type.map(|raw| {
        raw.split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
    });
    let matches = match declared.as_deref() {
        None | Some("" | "application/octet-stream") => true,
        Some("application/pdf") => sniffed == Sniffed::Pdf,
        Some(other) if other.starts_with("text/") => sniffed == Sniffed::Utf8Text,
        Some(_) => true,
    };
    if matches {
        Ok(sniffed)
    } else {
        Err(UploadError::TypeMismatch)
    }
}

pub fn within_size(bytes: u64) -> Result<(), UploadError> {
    if bytes > MAX_UPLOAD_BYTES {
        return Err(UploadError::TooLarge);
    }
    Ok(())
}

/// Whether `data` holds the EICAR antivirus test string.
pub fn eicar(data: &[u8]) -> bool {
    data.windows(EICAR_LEN)
        .any(|window| window == EICAR.as_bytes())
}

/// Checks the `ingest_options.vector_store` section: absent or an object whose every key is a
/// setting of [`VECTOR_STORE_FIELDS`]. The error names the key and never its value.
pub fn validate_vector_store_options(section: &Value) -> Result<(), UploadError> {
    match section {
        Value::Null => Ok(()),
        Value::Object(fields) => match fields
            .keys()
            .find(|key| !VECTOR_STORE_FIELDS.contains(&key.as_str()))
        {
            Some(key) => Err(UploadError::VectorStoreField(key.clone())),
            None => Ok(()),
        },
        _ => Err(UploadError::VectorStoreNotAnObject),
    }
}
