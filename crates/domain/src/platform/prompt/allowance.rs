use std::collections::BTreeSet;

/// The prompts a principal may reference: one list per layer that binds prompts (its key, its
/// project, its team). A prompt is allowed only when every layer lists it, so an empty list, an
/// absent layer set and an unknown name all refuse.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptAllowance {
    layers: Vec<BTreeSet<String>>,
}

impl PromptAllowance {
    pub fn from_layers<I>(layers: I) -> PromptAllowance
    where
        I: IntoIterator<Item = Vec<String>>,
    {
        PromptAllowance {
            layers: layers
                .into_iter()
                .map(|names| names.into_iter().collect())
                .collect(),
        }
    }

    pub fn permits(&self, name: &str) -> bool {
        !self.layers.is_empty() && self.layers.iter().all(|layer| layer.contains(name))
    }
}

/// SHA-256 of a binding's names, sorted and newline-joined, lower-case hex. The audit records this
/// instead of the names.
pub fn names_hash(names: &[String]) -> String {
    use sha2::{Digest, Sha256};
    let sorted: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    let joined = sorted.into_iter().collect::<Vec<_>>().join("\n");
    hex::encode(Sha256::digest(joined.as_bytes()))
}
