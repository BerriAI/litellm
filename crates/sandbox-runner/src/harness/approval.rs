//! Pending tool approvals of one session. An unanswered request, a dropped waiter and an answer
//! that cannot be delivered are all denials.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use tokio::sync::oneshot;

use super::events::Decision;

#[derive(Default)]
pub struct ApprovalBroker {
    pending: Mutex<HashMap<String, oneshot::Sender<Decision>>>,
}

pub struct PendingApproval {
    receiver: oneshot::Receiver<Decision>,
}

impl PendingApproval {
    pub async fn decision(self, timeout: Duration) -> Decision {
        match tokio::time::timeout(timeout, self.receiver).await {
            Ok(Ok(decision)) => decision,
            Ok(Err(_)) => Decision::deny("approval request was dropped"),
            Err(_) => Decision::deny("approval not answered in time"),
        }
    }
}

impl ApprovalBroker {
    pub fn register(&self, approval_id: String) -> PendingApproval {
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(approval_id, tx);
        PendingApproval { receiver: rx }
    }

    /// False when no such approval is waiting, or its waiter already gave up.
    pub fn answer(&self, approval_id: &str, decision: Decision) -> bool {
        let sender = self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(approval_id);
        sender.is_some_and(|tx| tx.send(decision).is_ok())
    }

    pub fn forget(&self, approval_id: &str) {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(approval_id);
    }

    pub fn deny_all(&self, reason: &str) {
        let drained: Vec<oneshot::Sender<Decision>> = self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
            .map(|(_, tx)| tx)
            .collect();
        for tx in drained {
            if tx.send(Decision::deny(reason)).is_err() {
                tracing::debug!("approval waiter already gone");
            }
        }
    }
}
