use crate::{AuthHost, Error, KeyDenial, Named, host::UserRow};

/// The key owner named `user_id`, refusing a key whose owner SCIM deactivated. An owner that
/// cannot be read is named by its id alone.
pub(super) async fn read<H: AuthHost>(
    host: &H,
    user_id: Option<String>,
) -> Result<Option<Named<UserRow<H>>>, Error> {
    let Some(user_id) = user_id else {
        return Ok(None);
    };
    match Error::absent_unless_declined(host.find_key_owner(&user_id).await)? {
        Some(owner) if owner.deactivated => Err(KeyDenial::UserDeactivated { user_id }.into()),
        owner => Ok(Named::of(Some(user_id), owner.map(|owner| owner.row))),
    }
}
