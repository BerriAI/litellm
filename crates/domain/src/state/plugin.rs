//! Plugin result folding (§6.6, §8.20.4): a plugin fault becomes an outcome
//! according to the plugin's failure mode.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginOutcome {
    Continue,
    Modify,
    Reject { status: u16, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureMode {
    FailOpen,
    FailClosed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginFault {
    Error(String),
    Timeout,
}

/// `Ok` passes through; a fault continues under `FailOpen` and rejects with 503 under `FailClosed`.
pub fn fold(
    plugin_id: &str,
    result: Result<PluginOutcome, PluginFault>,
    mode: FailureMode,
) -> PluginOutcome {
    match (result, mode) {
        (Ok(outcome), _) => outcome,
        (Err(_), FailureMode::FailOpen) => PluginOutcome::Continue,
        (Err(_), FailureMode::FailClosed) => PluginOutcome::Reject {
            status: 503,
            message: format!("plugin {plugin_id} unavailable"),
        },
    }
}
