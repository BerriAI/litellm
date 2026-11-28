//! Target selection R1–R4 (§7.5.1) over the bridge matrix (§7.5.2).

use litellm_ports::provider::{Protocol, ProtocolSet};

use super::Bridge;

/// The protocol to call a deployment with, and the one bridge that gets there (R3: single hop).
/// R1: a native source protocol is never bridged. R2: only chat, messages and responses are
/// bridge targets. R4: among the deployment's core protocols, the source's preference order
/// decides. `None` when no direct bridge reaches any native protocol.
pub fn select_target(source: Protocol, native: ProtocolSet) -> Option<(Protocol, Option<Bridge>)> {
    if native.contains(source) {
        return Some((source, None));
    }
    preferences(source)
        .iter()
        .filter(|target| native.contains(**target))
        .find_map(|target| Bridge::between(source, *target).map(|bridge| (*target, Some(bridge))))
}

/// R4's preference table, the source itself excluded (R1 handles it).
fn preferences(source: Protocol) -> &'static [Protocol] {
    use Protocol::{Chat, Messages, Responses};
    match source {
        Protocol::Chat => &[Responses, Messages],
        Protocol::Messages => &[Responses, Chat],
        Protocol::Responses => &[Messages, Chat],
        Protocol::TextCompletion => &[Chat, Responses, Messages],
        Protocol::GenerateContent => &[Chat, Messages, Responses],
        Protocol::Interactions => &[Responses, Messages, Chat],
        Protocol::A2a => &[Chat, Messages, Responses],
        Protocol::Embeddings
        | Protocol::ImageGeneration
        | Protocol::ImageEdit
        | Protocol::ImageVariation
        | Protocol::Transcription
        | Protocol::Translation
        | Protocol::Speech
        | Protocol::Moderations
        | Protocol::Rerank
        | Protocol::Ocr
        | Protocol::Decisions
        | Protocol::Extraction
        | Protocol::AssistantsRuns => &[],
    }
}
