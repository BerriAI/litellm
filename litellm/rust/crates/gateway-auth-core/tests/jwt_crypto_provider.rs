//! The JWT crypto provider installed when another was installed first, in a process of its own since the provider is
//! process-wide.

use jsonwebtoken::crypto::rust_crypto;
use litellm_gateway_auth_core::{OtherJwtCryptoProvider, authn::jwt::install_crypto_provider};

#[test]
fn only_the_fips_build_refuses_a_provider_installed_before_it() {
    let _ = rust_crypto::DEFAULT_PROVIDER.install_default();

    let expected = match cfg!(feature = "fips") {
        true => Err(OtherJwtCryptoProvider),
        false => Ok(()),
    };
    assert_eq!(install_crypto_provider(), expected);
}
