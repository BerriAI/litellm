//! The provider alias table and variant resolution (plan P5 Task 13, design §7.3.4).

use std::collections::{BTreeMap, BTreeSet};

use litellm_app::providers::aliases::{AliasError, AliasTable, AliasTarget, Declared};
use litellm_ports::provider::{Protocol, ProviderId, ProviderRegistry, RegistryError};

use crate::infra_providers::p5_services::{BASE, adapter};

fn adapter_named(id: &str) -> litellm_infra_providers_compat::adapter::CompatAdapter {
    adapter(&BASE.replace("id = \"mistral\"", &format!("id = \"{id}\"")))
}

fn pid(name: &str) -> ProviderId {
    ProviderId(name.to_owned())
}

fn declared(provider: &str, aliases: &[&str], variants: &[(&str, Protocol)]) -> Declared {
    Declared {
        provider: pid(provider),
        aliases: aliases
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<BTreeSet<_>>(),
        variants: variants
            .iter()
            .map(|(name, protocol)| ((*name).to_owned(), *protocol))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn registry(ids: &[&str]) -> ProviderRegistry {
    ProviderRegistry::new(ids.iter().map(|id| adapter_named(id).ports())).unwrap()
}

#[test]
fn alias_resolves_to_the_parent_adapter() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let registry = registry(&["acme", "other"])
        .with_aliases(table.providers())
        .unwrap();

    let by_alias = registry.resolve("acme_alt").unwrap();
    assert_eq!(by_alias.provider().id(), pid("acme"));
    assert_eq!(
        registry.resolve("acme").unwrap().provider().id(),
        pid("acme")
    );
    assert_eq!(
        table.target("acme_alt"),
        Some(&AliasTarget {
            provider: pid("acme"),
            protocol: None
        })
    );
}

#[test]
fn alias_never_creates_a_second_registry_entry() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let plain = registry(&["acme", "other"]);
    let before: Vec<ProviderId> = plain.ids().cloned().collect();

    let named = plain.with_aliases(table.providers()).unwrap();

    assert_eq!(named.ids().cloned().collect::<Vec<_>>(), before);
    let shadowing = registry(&["acme", "acme_alt"]).with_aliases(table.providers());
    assert_eq!(
        shadowing.err(),
        Some(RegistryError::AliasIsId("acme_alt".to_owned()))
    );
}

#[test]
fn alias_colliding_with_an_id_is_rejected() {
    let with_id = AliasTable::from_adapters([
        declared("acme", &["other"], &[]),
        declared("other", &[], &[]),
    ]);
    assert_eq!(with_id.err(), Some(AliasError::IsId("other".to_owned())));
}

#[test]
fn alias_declared_by_two_adapters_is_rejected() {
    let twice = AliasTable::from_adapters([
        declared("acme", &["shared"], &[]),
        declared("other", &["shared"], &[]),
    ]);
    assert_eq!(
        twice.err(),
        Some(AliasError::Duplicate("shared".to_owned()))
    );
}

#[test]
fn alias_of_an_unregistered_provider_is_rejected() {
    let unknown =
        registry(&["acme"]).with_aliases(BTreeMap::from([("ghost".to_owned(), pid("missing"))]));
    assert!(matches!(
        unknown.err(),
        Some(RegistryError::AliasTargetUnknown { .. })
    ));
}

#[test]
fn variant_protocol_selects_the_parent_native_protocol() {
    let table =
        AliasTable::from_adapters([declared("acme", &[], &[("acme_chat", Protocol::Chat)])])
            .unwrap();
    let registry = registry(&["acme"]).with_aliases(table.providers()).unwrap();

    let target = table.target("acme_chat").unwrap();
    assert_eq!(target.protocol, Some(Protocol::Chat));
    let ports = registry.resolve("acme_chat").unwrap();
    assert_eq!(ports.provider().id(), target.provider);
    assert!(ports.chat.is_some());
}

#[test]
fn unknown_name_resolves_to_none() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let registry = registry(&["acme"]).with_aliases(table.providers()).unwrap();
    assert!(registry.resolve("nope").is_none());
    assert!(table.target("nope").is_none());
}
