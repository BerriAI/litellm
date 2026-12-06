//! Why a submitted match cannot be a budget scope.

/// A scope match no counter could be rebuilt for.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("Unsupported budget scope dimensions: {0}. Use team_id, ai_tool, org_id, or user_id.")]
    Unsupported(String),
    #[error("Budget scopes require team_id, or one user_id for a user without a team.")]
    NoTeam,
    #[error("Each scope dimension must have at least one non-empty value.")]
    EmptyValue,
    #[error("The scope anchor must identify one organization, one team, or one user.")]
    SeveralAnchors,
}
