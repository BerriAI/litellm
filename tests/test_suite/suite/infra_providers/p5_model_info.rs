//! The `remote_model_info` declaration of a compat spec (plan P5 Task 11, design §7.3.3): which
//! specs may declare it and which adapters report that their model lists are refreshed.

use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec, SpecError};
use litellm_infra_providers_compat::validate::validate;

use super::p5_services::BASE;

const LISTING: &str = "\n[model_listing]\nkind = \"openai_models\"\n";
const REMOTE: &str = "\n[model_listing]\nkind = \"openai_models\"\nremote_model_info = true\n";
const REMOTE_WITHOUT_LISTING: &str = "\n[model_listing]\nremote_model_info = true\n";

fn check(extra: &str) -> Result<CompatAdapter, Vec<SpecError>> {
    let spec = ProviderSpec::from_toml(&format!("{BASE}{extra}")).unwrap();
    let validated = validate(spec, &KnownIds::default(), &[], builtin_registry())?;
    Ok(super::p5_services::adapter_of(validated))
}

fn refreshes(extra: &str) -> bool {
    let adapter = check(extra).unwrap();
    adapter
        .ports()
        .models
        .expect("a spec that lists models fills the port")
        .refreshes_model_info()
}

#[test]
fn only_a_spec_declaring_remote_model_info_asks_for_the_refresh() {
    assert!(refreshes(REMOTE));
    assert!(!refreshes(LISTING));
}

#[test]
fn remote_model_info_needs_model_listing() {
    let errors = check(REMOTE_WITHOUT_LISTING).err().unwrap();
    assert_eq!(errors, [SpecError::RemoteModelInfoWithoutListing]);
}

#[test]
fn a_spec_that_does_not_declare_it_keeps_its_hash() {
    let canonical = |extra: &str| {
        let spec = ProviderSpec::from_toml(&format!("{BASE}{extra}")).unwrap();
        validate(spec, &KnownIds::default(), &[], builtin_registry())
            .unwrap()
            .spec()
            .canonical_toml()
            .unwrap()
    };
    assert!(!canonical(LISTING).contains("remote_model_info"));
    assert!(canonical(REMOTE).contains("remote_model_info = true"));
}
