/// Why a [`crate::Holder`] could not hand out a credential.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error<E> {
    #[error("the credential source answered a credential that has already expired")]
    Expired,
    #[error(transparent)]
    Source(E),
}
