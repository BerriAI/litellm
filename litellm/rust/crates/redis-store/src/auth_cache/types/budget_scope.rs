use super::record::{record, required};

record! {
    /// What a budget scope matches, as `ScopeMatch` dumps it: every named field must hold one of
    /// its values.
    pub struct ScopeMatchEntry {
        team_id: Vec<String> = required!("team_id"),
        ai_tool: Option<Vec<String>>,
        org_id: Option<Vec<String>>,
        user_id: Option<Vec<String>>,
    }
}

record! {
    /// One budget scope a team's requests can fall under with its budget's limit, as `ScopePolicy`
    /// dumps it, nested in [`TeamEntry`](super::TeamEntry).
    pub struct BudgetScopeEntry {
        scope_id: String = required!("scope_id"),
        budget_id: String = required!("budget_id"),
        r#match: ScopeMatchEntry = required!("match"),
        group_by: Vec<String> = required!("group_by"),
        max_budget: f64 = required!("max_budget"),
        budget_duration: String = required!("budget_duration"),
    }
}
