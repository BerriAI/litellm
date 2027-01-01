use crate::{AuthHost, Error, KeyDenial, Named, host::UserRow};

/// The key owner named `user_id`, refusing a key whose owner SCIM deactivated, or whose row under
/// the id it was created for, when `strip_user_id_affixes` changed that id, is. An owner that
/// cannot be read is named by its id alone.
pub(super) async fn read<H: AuthHost>(
    host: &H,
    created_for: Option<&str>,
    user_id: Option<String>,
) -> Result<Option<Named<UserRow<H>>>, Error> {
    let Some(user_id) = user_id else {
        return Ok(None);
    };
    if let Some(created_for) = created_for.filter(|created_for| *created_for != user_id)
        && Error::absent_unless_declined(host.find_key_owner(created_for).await)?
            .is_some_and(|row| row.deactivated)
    {
        return Err(KeyDenial::UserDeactivated {
            user_id: created_for.to_owned(),
        }
        .into());
    }
    match Error::absent_unless_declined(host.find_key_owner(&user_id).await)? {
        Some(owner) if owner.deactivated => Err(KeyDenial::UserDeactivated { user_id }.into()),
        owner => Ok(Named::of(Some(user_id), owner.map(|owner| owner.row))),
    }
}
