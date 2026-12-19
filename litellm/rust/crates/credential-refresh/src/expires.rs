use std::time::SystemTime;

/// A credential that knows when it stops being usable. `None` is a credential with no expiry.
pub trait Expires {
    fn expires_at(&self) -> Option<SystemTime>;
}

impl<T> Expires for (T, Option<SystemTime>) {
    fn expires_at(&self) -> Option<SystemTime> {
        self.1
    }
}

#[cfg(feature = "aws")]
impl Expires for aws_credential_types::Credentials {
    fn expires_at(&self) -> Option<SystemTime> {
        self.expiry()
    }
}
