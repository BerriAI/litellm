use crate::{
    AuthHost, Error,
    authn::key::KeyRequest,
    host::{KeyRow, UserRow},
};

/// The budgets Python runs inside authentication, in Python's order. A free request skips them.
pub(super) async fn enforce_key_budgets<H: AuthHost>(
    host: &H,
    key: &KeyRow<H>,
    owner: Option<&UserRow<H>>,
    request: &KeyRequest<'_>,
) -> Result<(), Error> {
    if host.key_skips_budget_checks(key).await? {
        return Ok(());
    }
    host.check_team_member_budget(key, owner).await?;
    host.check_key_budgets(key, owner, request.runs_inference_checks)
        .await
}
