//! The retrieve tools a compressing guardrail may add to a request (§8.20.10). A driver that
//! shortens text asks for one of these by name; it can never hand the gateway a tool definition of
//! its own, so the tool list of a client only ever grows by a tool the gateway itself serves.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// How many hex characters of the content hash a marker carries.
pub const HASH_CHARS: usize = 24;

const ID_OPEN: &str = "(retrieval id: ";

/// A retrieve tool: the model calls it with the hash of a marker and the gateway answers with the
/// original text of that marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RetrieveTool {
    Headroom,
    Compresr,
}

impl RetrieveTool {
    pub const ALL: [RetrieveTool; 2] = [RetrieveTool::Headroom, RetrieveTool::Compresr];

    /// The tool name the model calls.
    pub fn name(self) -> &'static str {
        match self {
            RetrieveTool::Headroom => "headroom_retrieve",
            RetrieveTool::Compresr => "compresr_retrieve",
        }
    }

    /// The vendor name a marker carries.
    pub fn label(self) -> &'static str {
        match self {
            RetrieveTool::Headroom => "headroom",
            RetrieveTool::Compresr => "compresr",
        }
    }

    /// The tool of `name`, `None` for any other name.
    pub fn of_name(name: &str) -> Option<RetrieveTool> {
        RetrieveTool::ALL
            .into_iter()
            .find(|tool| tool.name() == name)
    }

    /// What is appended to a compressed text so the model can ask for the original.
    pub fn marker(self, hash: &str) -> String {
        format!(
            "\n\n[{} hash={hash}: parts of this content were compressed away. If you need the \
             full original, call the {} tool with this hash.]",
            self.label(),
            self.name()
        )
    }

    /// The tool description. It ends with the retrieval id of the call whose originals the tool
    /// reads, which `retrieval_id_of` reads back from the request.
    pub fn description(self, call: &str) -> String {
        let what = match self {
            RetrieveTool::Headroom => {
                "Retrieve original content that was compressed by Headroom. Call this when you \
                 encounter a compression marker containing a hash."
            }
            RetrieveTool::Compresr => {
                "Retrieve the original, uncompressed content behind a Compresr compression \
                 marker. Call this when a compression marker's hash points at content you need \
                 in full."
            }
        };
        format!("{what} {ID_OPEN}{call})")
    }

    /// The JSON schema of the tool's arguments.
    pub fn parameters(self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "hash": {
                    "type": "string",
                    "description": "The hex hash from the compression marker.",
                },
            },
            "required": ["hash"],
        })
    }
}

/// The hash a marker carries for `text`: the first [`HASH_CHARS`] hex characters of its SHA-256.
pub fn content_hash(text: &str) -> String {
    let mut hex = hex::encode(Sha256::digest(text.as_bytes()));
    hex.truncate(HASH_CHARS);
    hex
}

/// Whether `hash` has the shape of a marker hash. A model-supplied hash is checked before it is
/// echoed anywhere.
pub fn is_hash(hash: &str) -> bool {
    hash.len() == HASH_CHARS
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The retrieval id a tool description ends with, `None` when it carries none.
pub fn retrieval_id_of(description: &str) -> Option<&str> {
    let (_, tail) = description.rsplit_once(ID_OPEN)?;
    let id = tail.strip_suffix(')')?;
    (!id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric())).then_some(id)
}

/// `description` without its retrieval id, so a request that carries it names the tool but no
/// call's originals.
pub fn without_retrieval_id(description: &str) -> String {
    match description.rsplit_once(ID_OPEN) {
        Some((head, _)) => head.trim_end().to_owned(),
        None => description.to_owned(),
    }
}
