//! Checks that need reads and decide whether an authenticated, authorized caller may spend.
//! They run last, so nothing is read or written here for a request a cheaper check refuses.

mod budgets;
mod models;

use crate::{
    AuthHost, KeyDenial, Named,
    authn::key::{KeyRequest, KeySettings},
    identity::key::KeyPrincipal,
    outcome::Refused,
};

/// The key's temporary budget, the model it resolves to, its budgets and the proxy budget alert.
pub(crate) async fn admit_key<H: AuthHost>(
    host: &H,
    principal: KeyPrincipal<H::Rows>,
    request: &KeyRequest<'_>,
    settings: &KeySettings,
) -> Result<KeyPrincipal<H::Rows>, Refused<H::Rows>> {
    if project_is_required(
        settings,
        request,
        principal
            .affiliation
            .project
            .as_ref()
            .and_then(Named::as_stored)
            .is_some(),
    ) {
        return Err(Refused::new(
            KeyDenial::ProjectRequired,
            Some(&principal.key.row),
        ));
    }
    let key = host.with_temp_budget(principal.key).await?;
    models::normalize(host, &key.row).await?;
    let owner = principal
        .affiliation
        .holder
        .user()
        .and_then(Named::as_stored);
    budgets::enforce_key_budgets(host, &key.row, owner, request)
        .await
        .map_err(|error| Refused::new(error, Some(&key.row)))?;
    if settings.proxy_budget && settings.has_db {
        host.send_proxy_budget_alert(&key.row).await?;
    }
    Ok(KeyPrincipal { key, ..principal })
}

pub(crate) fn project_is_required(
    settings: &KeySettings,
    request: &KeyRequest<'_>,
    has_project: bool,
) -> bool {
    settings.require_project_for_virtual_keys && request.is_spend_capable() && !has_project
}
