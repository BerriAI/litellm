//! Shutdown signals: SIGTERM (orchestrators) and SIGINT (terminals).

use tokio::signal::unix::{Signal, SignalKind, signal};

/// Both handlers, installed once at startup so a signal that arrives while starting is kept.
pub(crate) struct ShutdownSignals {
    term: Signal,
    int: Signal,
}

impl ShutdownSignals {
    pub(crate) fn install() -> std::io::Result<ShutdownSignals> {
        Ok(ShutdownSignals {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
        })
    }

    /// Waits for the first of them; returns its name.
    pub(crate) async fn recv(&mut self) -> &'static str {
        tokio::select! {
            _ = self.term.recv() => "SIGTERM",
            _ = self.int.recv() => "SIGINT",
        }
    }
}
