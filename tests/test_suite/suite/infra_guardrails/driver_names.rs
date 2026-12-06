//! The registered guardrail names of appendix A.3.2 against the production registry (the
//! generated composition root of the server, compiled here unchanged): every name the manifest
//! gives a gateway-owned driver resolves to a driver that declares the manifest's modes and
//! capabilities, the names the MCP pipeline owns and the names without a driver resolve to
//! nothing, and the enterprise names carry their license feature. The driver behaviour itself
//! is covered by the per-family suites of this directory.

use std::collections::{BTreeMap, BTreeSet};

use ::xtask::gen_integrations::{DriverEntry, GUARDRAIL_MANIFEST, Owner, parse_manifest};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::ids::GuardrailId;
use litellm_ports::egress::GuardrailRegistry;
use litellm_ports::guardrail::{DriverMetering, GuardrailDriver, ResolvedGuardrail, Unmetered};
use litellm_test_suite::workspace_root;
use serde::Deserialize;
use serde_json::json;
use ulid::Ulid;

use super::production_registry::guardrail_registry;

#[derive(Deserialize)]
struct NotImplemented {
    id: String,
}

#[derive(Deserialize)]
struct NotImplementedList {
    not_implemented: Vec<NotImplemented>,
}

fn entries() -> Vec<DriverEntry> {
    parse_manifest(&std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap())
        .unwrap()
        .driver
}

fn names(entry: &DriverEntry) -> Vec<&str> {
    std::iter::once(entry.id.as_str())
        .chain(entry.aliases.iter().map(String::as_str))
        .chain(entry.legacy_names.iter().map(String::as_str))
        .collect()
}

fn capability_names(driver: &dyn GuardrailDriver) -> BTreeSet<&'static str> {
    let c = driver.capabilities();
    [
        (c.block, "block"),
        (c.mask, "mask"),
        (c.modify, "modify"),
        (c.route, "route"),
        (c.flag, "flag"),
        (c.reversible_mask, "reversible_mask"),
        (c.stream_incremental, "stream_incremental"),
        (c.adds_tools, "adds_tools"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect()
}

#[test]
fn every_gateway_owned_name_resolves_to_a_driver_with_the_manifest_modes_and_capabilities() {
    let registry = guardrail_registry().unwrap();
    let mut seen = 0;
    for entry in entries().iter().filter(|e| e.owner == Owner::P8) {
        for name in names(entry) {
            let driver = registry
                .driver(name)
                .unwrap_or_else(|| panic!("`{name}` of `{}` is not registered", entry.id));
            let modes = driver.supported_modes();
            for mode in Mode::ALL {
                assert_eq!(
                    modes.contains(mode),
                    entry.supported_modes.iter().any(|m| m == mode.name()),
                    "`{name}` mode {}",
                    mode.name()
                );
            }
            let declared: BTreeSet<&str> = entry.capabilities.iter().map(String::as_str).collect();
            assert_eq!(
                capability_names(driver.as_ref()),
                declared,
                "`{name}` capabilities"
            );
            seen += 1;
        }
    }
    assert!(
        seen >= 60,
        "the manifest lists the gateway-owned drivers, saw {seen} names"
    );
}

#[test]
fn the_names_the_mcp_pipeline_owns_and_the_names_without_a_driver_resolve_to_nothing() {
    let registry = guardrail_registry().unwrap();
    for entry in entries().iter().filter(|e| e.owner == Owner::P7) {
        for name in names(entry) {
            assert!(
                registry.driver(name).is_none(),
                "`{name}` is a pipeline entry"
            );
        }
    }
    let text = std::fs::read_to_string(
        workspace_root().join("crates/infra-guardrails-core/not_implemented.toml"),
    )
    .unwrap();
    let list: NotImplementedList = toml::from_str(&text).unwrap();
    assert!(!list.not_implemented.is_empty());
    for entry in list.not_implemented {
        assert!(
            registry.driver(&entry.id).is_none(),
            "`{}` has no driver",
            entry.id
        );
    }
    assert!(
        registry.driver("custom_code").is_none(),
        "replaced by CEL and webhook"
    );
    assert!(registry.driver("no_such_driver").is_none());
}

#[test]
fn a_license_feature_is_declared_by_the_manifest_and_the_domain_for_the_same_drivers() {
    let mut licensed = BTreeSet::new();
    for entry in entries() {
        let kind = DriverKind::from_name(&entry.id)
            .unwrap_or_else(|| panic!("`{}` is a driver kind", entry.id));
        assert_eq!(
            kind.license_feature().map(|f| f.id().to_owned()),
            entry.license_feature,
            "`{}` license feature",
            entry.id
        );
        if entry.license_feature.is_some() {
            licensed.insert(entry.id);
        }
    }
    for enterprise in [
        "banned_keywords",
        "google_text_moderation",
        "llama_guard",
        "llm_guard",
        "hide-secrets",
        "openai_moderations",
    ] {
        assert!(
            licensed.contains(enterprise),
            "{enterprise} is an [ENT] driver"
        );
    }
    assert!(!licensed.contains("cel_rule"), "the CEL driver is open");
}

#[derive(Deserialize)]
struct MeteringFixture {
    drivers: BTreeMap<String, String>,
}

fn metering_kind(metering: &DriverMetering) -> &'static str {
    match metering {
        DriverMetering::Metered(_) => "metered",
        DriverMetering::Unmetered(Unmetered::InProcess) => "in_process",
        DriverMetering::Unmetered(Unmetered::FreeVendorApi) => "free_vendor_api",
        DriverMetering::Unmetered(Unmetered::OperatorBorne) => "operator_borne",
    }
}

/// Ruling 120: no driver has a metering default. Every gateway-owned driver states its kind as the
/// fixture lists it, a metered one bills the manifest's `cost_units`, and the fixture names no
/// driver the manifest does not, so a new driver cannot be added without stating what it costs.
#[test]
fn every_gateway_owned_driver_states_its_metering_kind_as_the_fixture_lists_it() {
    let registry = guardrail_registry().unwrap();
    let text = std::fs::read_to_string(
        workspace_root().join("tests/test_suite/fixtures/guardrails/metering.toml"),
    )
    .unwrap();
    let fixture: MeteringFixture = toml::from_str(&text).unwrap();
    let owned: Vec<DriverEntry> = entries()
        .into_iter()
        .filter(|e| e.owner == Owner::P8)
        .collect();
    assert_eq!(
        owned.iter().map(|e| e.id.as_str()).collect::<BTreeSet<_>>(),
        fixture
            .drivers
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        "the fixture lists exactly the gateway-owned drivers"
    );
    for entry in owned {
        let driver = registry.driver(&entry.id).unwrap();
        let metering = driver.metering(&ResolvedGuardrail {
            id: GuardrailId::new(Ulid::from_parts(1, 1)),
            driver: entry.id.clone(),
            config: json!({}),
            secrets: BTreeMap::new(),
        });
        assert_eq!(
            Some(metering_kind(&metering)),
            fixture.drivers.get(&entry.id).map(String::as_str),
            "`{}` metering kind",
            entry.id
        );
        let units: Vec<String> = metering
            .metered()
            .map(|m| {
                m.units
                    .into_iter()
                    .map(|rule| rule.unit.as_str().to_owned())
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(units, entry.cost_units, "`{}` billed units", entry.id);
    }
}
