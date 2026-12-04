//! `encrypted_content_affinity`: a turn that replays encrypted reasoning goes back to the
//! deployment that produced it, or to one sharing its encryption boundary.
//!
//! The check exists for the Responses API. With `store: false`, encrypted reasoning decrypts only
//! under the organization that produced it, so the proxy marks each output item with its origin
//! deployment and a later turn replaying it has to reach that deployment. A Messages turn meets it
//! only when it ran on a Responses-backed deployment through the proxy's adapter, which wraps that
//! reasoning in thinking blocks naming the origin.
//!
//! The Python proxy runs the check itself (`EncryptedContentAffinityCheck`) and never lists it for
//! the core. The gateway serves Messages alone and sends a turn replaying wrapped reasoning to
//! Python, so every turn reaching this filter names no origin and keeps every candidate.

use std::sync::Arc;

use crate::registry::Deployment;

/// The `filter` stage.
pub(crate) fn filter(candidates: Vec<Arc<Deployment>>) -> Vec<Arc<Deployment>> {
    candidates
}
