use litellm_gateway_auth_core::{
    DATABASE_UNAVAILABLE_KEY, DATABASE_UNAVAILABLE_ROLE, DATABASE_UNAVAILABLE_USER_ID,
};
use pyo3::prelude::*;

/// The key, the user id and the role of the caller a request is served as while the database is
/// unavailable, which `handle_authentication_error` builds its `UserAPIKeyAuth` from.
#[pyfunction]
pub(crate) fn auth_database_unavailable_caller() -> (&'static str, &'static str, &'static str) {
    (
        DATABASE_UNAVAILABLE_KEY,
        DATABASE_UNAVAILABLE_USER_ID,
        DATABASE_UNAVAILABLE_ROLE.into(),
    )
}
