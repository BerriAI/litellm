//! Affinity keys (§8.3): keep a caller on one deployment to raise upstream prompt-cache hits.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ids::ApiKeyId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityMode {
    Key,
    Session,
    PromptPrefix,
}

persisted_names!(AffinityMode, name, {
    Key => "key",
    Session => "session",
    PromptPrefix => "prompt_prefix",
});

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AffinityKey {
    Key(ApiKeyId),
    Session(String),
    PromptPrefix([u8; 32]),
}

/// `None` means no affinity: a keyless principal in `Key` mode (P-21), a missing or empty session
/// id, or no messages. `prefix_messages` are canonical JSON messages; the prefix key is the sha256
/// of the JSON array of the first `n` of them, so message boundaries stay unambiguous.
pub fn affinity_key(
    mode: AffinityMode,
    key: Option<ApiKeyId>,
    session: Option<&str>,
    prefix_messages: &[&[u8]],
    n: usize,
) -> Option<AffinityKey> {
    match mode {
        AffinityMode::Key => key.map(AffinityKey::Key),
        AffinityMode::Session => session
            .filter(|s| !s.is_empty())
            .map(|s| AffinityKey::Session(s.to_owned())),
        AffinityMode::PromptPrefix => {
            prompt_prefix(prefix_messages, n).map(AffinityKey::PromptPrefix)
        }
    }
}

fn prompt_prefix(messages: &[&[u8]], n: usize) -> Option<[u8; 32]> {
    let prefix: Vec<&[u8]> = messages.iter().copied().take(n).collect();
    if prefix.is_empty() {
        return None;
    }
    let hasher =
        prefix
            .iter()
            .enumerate()
            .fold(Sha256::new().chain_update(b"["), |hasher, (i, message)| {
                let separator: &[u8] = if i == 0 { b"" } else { b"," };
                hasher.chain_update(separator).chain_update(message)
            });
    Some(hasher.chain_update(b"]").finalize().into())
}
