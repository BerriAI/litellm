//! Numeric limits of the platform features that the design fixes (§8.23).

/// Largest skill archive accepted, before and after unpacking (§8.23.4).
pub const MAX_ZIP_BYTES: u64 = 64 * 1024 * 1024;

/// Skills one organization may hold (§8.23.4).
pub const MAX_ORG_SKILLS: usize = 10_000;

/// Skills the public discovery index lists (§8.23.4).
pub const MAX_PUBLIC_SKILLS_INDEX: usize = 1_000;

/// Largest stored chunk of a blob (§8.23.4).
pub const BLOB_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Largest PDF a RAG ingest buffers for inline text extraction unless `[rag] pdf_buffer_limit`
/// says otherwise (§8.23.8, OD-18).
pub const DEFAULT_PDF_BUFFER_BYTES: u64 = 64 * 1024 * 1024;

/// PDF text extractions that may run at the same time unless `[rag] pdf_max_concurrent` says
/// otherwise: a parse cannot be interrupted, so the number of running ones is the bound.
pub const DEFAULT_PDF_EXTRACTIONS: usize = 2;

/// Files a skill archive may hold (§8.23.4).
pub const MAX_SKILL_FILES: usize = 1_000;

/// Largest ratio of a skill file's declared size to its compressed size, and the size under which
/// the ratio is not judged (§8.23.4).
pub const MAX_SKILL_RATIO: u64 = 100;
pub const SKILL_RATIO_FLOOR_BYTES: u64 = 1024 * 1024;

/// Prompt names one key or team may be bound to (§8.23.1); the design gives no number.
pub const MAX_BOUND_PROMPTS: usize = 1_000;

/// Policy names one key, project, team or user may be attached to (§8.23.2); the design gives no
/// number.
pub const MAX_BOUND_POLICIES: usize = 1_000;

/// Entries of the `policies` a request body may name; the design gives no number.
pub const MAX_REQUEST_POLICIES: usize = 32;

/// Longest memory key in characters, largest memory value and largest memory metadata (as
/// serialized JSON) in bytes (§8.23.5); the design gives no numbers.
pub const MAX_MEMORY_KEY_CHARS: usize = 1_024;
pub const MAX_MEMORY_VALUE_BYTES: usize = 1024 * 1024;
pub const MAX_MEMORY_METADATA_BYTES: usize = 64 * 1024;

/// Longest workflow type, event type, step name and message role in characters, and largest
/// workflow input, output, metadata and event data (as serialized JSON) and message content in
/// bytes (§8.23.14); the design gives no numbers.
pub const MAX_WORKFLOW_NAME_CHARS: usize = 256;
pub const MAX_WORKFLOW_JSON_BYTES: usize = 1024 * 1024;
pub const MAX_WORKFLOW_MESSAGE_BYTES: usize = 1024 * 1024;

/// Search tool names one team, project, user or key may list (§8.23.9).
pub const MAX_ALLOWED_SEARCH_TOOLS: usize = 1_000;

/// Agents one team or key may list in `allowed_agents` (§8.23.7).
pub const MAX_ALLOWED_AGENTS: usize = 1_000;
