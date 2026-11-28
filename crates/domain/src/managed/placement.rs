//! Where a managed resource lives and when it may be used (design §8.18.7.2, §8.18.7.3).

use crate::ids::DeploymentId;
use crate::state::managed_resource::{
    BindingState, MinBindings, ResourceEvent, bindings_satisfied,
};
use crate::usage::detail::EndpointFamily;

/// How many of `targets` placement targets must hold an active binding.
pub fn required_bindings(targets: usize, min: MinBindings) -> usize {
    match min {
        MinBindings::All => targets,
        MinBindings::Any => 1,
    }
}

/// The event the end of a creation leads to.
pub fn creation_event(active: usize, targets: usize, min: MinBindings) -> ResourceEvent {
    if bindings_satisfied(active, targets, min) {
        ResourceEvent::BindingsSatisfied
    } else {
        ResourceEvent::BindingsInsufficient
    }
}

/// Router candidate filter ④: a deployment serves a request that references a resource only
/// when the resource has an `active` binding on it. A deployment without a binding row, or with
/// any other state, is out.
pub fn binding_allows(bindings: &[(DeploymentId, BindingState)], deployment: DeploymentId) -> bool {
    bindings
        .iter()
        .any(|(bound, state)| *bound == deployment && *state == BindingState::Active)
}

/// What the catalog says about the model of a deployment and what the endpoint family needs: a
/// listed `supported_endpoints` entry set must contain one of the family's paths, otherwise the
/// catalog `mode` must be one of the family's modes. A family without a catalog contract, and a
/// catalog entry that says neither, do not exclude the deployment: only a contradiction does.
pub fn catalog_serves(
    mode: Option<&str>,
    supported_endpoints: &[String],
    family: EndpointFamily,
) -> bool {
    let Some((modes, paths)) = contract(family) else {
        return true;
    };
    if !supported_endpoints.is_empty() {
        return supported_endpoints
            .iter()
            .any(|path| paths.contains(&path.as_str()));
    }
    mode.is_none_or(|mode| modes.contains(&mode))
}

fn contract(family: EndpointFamily) -> Option<(&'static [&'static str], &'static [&'static str])> {
    use EndpointFamily as F;
    Some(match family {
        F::Chat => (&["chat"], &["/v1/chat/completions"]),
        F::Messages => (&["chat"], &["/v1/messages", "/v1/chat/completions"]),
        F::Responses => (&["responses", "chat"], &["/v1/responses"]),
        F::TextCompletion => (&["completion", "chat"], &["/v1/completions"]),
        F::Embeddings => (&["embedding"], &["/v1/embeddings"]),
        F::Images => (
            &["image_generation", "image_edit"],
            &["/v1/images/generations", "/v1/images/edits"],
        ),
        F::Audio => (
            &["audio_transcription", "audio_speech"],
            &["/v1/audio/transcriptions", "/v1/audio/speech"],
        ),
        F::Moderations => (&["moderation"], &["/v1/moderations"]),
        F::Rerank => (&["rerank"], &["/v1/rerank"]),
        F::Ocr => (&["ocr"], &["/v1/ocr"]),
        F::Decisions => (
            &["decisions", "evaluation"],
            &["/v1/decisions", "/v1/systemone"],
        ),
        F::Extraction => (&["extraction"], &["/v1/extraction"]),
        F::Video => (&["video_generation"], &["/v1/videos"]),
        _ => return None,
    })
}
