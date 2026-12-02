//! What a pipeline plugin may learn about the call it runs in (design §8.6, §8.23): the principal
//! the call runs as, the request it belongs to and the way to stop it. A plugin sees only
//! `CallContextView`, which has none of these, but a plugin that asks the model again or books a
//! sub call must do it as that principal under that request. The scope is a task-local set around
//! the plugin hooks of one call, so a hook outside a call has none.

use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};

use litellm_domain::ids::RequestId;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::auth::Principal;

tokio::task_local! {
    static SCOPE: CallScope;
}

/// The call a plugin hook runs in.
#[derive(Clone)]
pub struct CallScope {
    pub principal: Arc<Principal>,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
    controls: Arc<Mutex<Vec<Value>>>,
}

impl CallScope {
    pub fn new(
        principal: Arc<Principal>,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> CallScope {
        CallScope {
            principal,
            request_id,
            cancel,
            controls: Arc::default(),
        }
    }

    /// Runs `work` with this scope as the current one.
    pub async fn run<F: Future>(&self, work: F) -> F::Output {
        SCOPE.scope(self.clone(), work).await
    }

    /// The scope of the plugin hook that is running, `None` outside one.
    pub fn current() -> Option<CallScope> {
        SCOPE.try_with(Clone::clone).ok()
    }

    /// Adds an entry to the controls the usage event of the call lists (`controls_used`).
    pub fn note_control(&self, entry: Value) {
        self.controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(entry);
    }

    /// The entries plugins noted so far, taken.
    pub fn take_controls(&self) -> Vec<Value> {
        std::mem::take(&mut *self.controls.lock().unwrap_or_else(PoisonError::into_inner))
    }
}
