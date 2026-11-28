#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyStatus {
    Draft,
    Published,
    Production,
}

persisted_names!(PolicyStatus, as_str, {
    Draft => "draft",
    Published => "published",
    Production => "production",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a policy cannot go from {} to {}", from.as_str(), to.as_str())]
pub struct IllegalTransition {
    pub from: PolicyStatus,
    pub to: PolicyStatus,
}

/// What a legal change of status also does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    None,
    /// The policy's current production version becomes published.
    DemoteCurrentProduction,
}

/// `draft -> published`, `published -> production` and `production -> published` are the only
/// changes.
pub fn transition(from: PolicyStatus, to: PolicyStatus) -> Result<Effect, IllegalTransition> {
    match (from, to) {
        (PolicyStatus::Draft, PolicyStatus::Published)
        | (PolicyStatus::Production, PolicyStatus::Published) => Ok(Effect::None),
        (PolicyStatus::Published, PolicyStatus::Production) => Ok(Effect::DemoteCurrentProduction),
        _ => Err(IllegalTransition { from, to }),
    }
}
