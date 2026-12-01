//! The guardrail manifest against the legacy names (plan Task 61, design §8.20.10, appendix
//! A.3.2): every one of the 64 registered names of the old system is a driver of the manifest,
//! is replaced on purpose, or is on the not-implemented list with a reason, a source and a date.
//! The two entries the MCP pipeline owns are registered without a driver of P8.

use std::collections::BTreeSet;

use ::xtask::gen_integrations::{GUARDRAIL_MANIFEST, Owner, parse_manifest};
use litellm_domain::guardrails::{RETIRED_DRIVERS, retired_driver};
use litellm_test_suite::workspace_root;
use serde::Deserialize;

const NOT_IMPLEMENTED: &str = "crates/infra-guardrails-core/not_implemented.toml";

/// The 64 names of the old registry, the first column of the table of design §8.20.10.
const LEGACY: [&str; 64] = [
    "aporia",
    "bedrock",
    "dynamoai",
    "guardrails_ai",
    "lakera",
    "lakera_v2",
    "presidio",
    "hide-secrets",
    "hiddenlayer",
    "aim",
    "cato_networks",
    "pangea",
    "crowdstrike_aidr",
    "lasso",
    "pillar",
    "grayswan",
    "panw_prisma_airs",
    "cisco_ai_defense",
    "azure/prompt_shield",
    "azure/text_moderations",
    "model_armor",
    "openai_moderation",
    "noma",
    "noma_v2",
    "tool_permission",
    "zscaler_ai_guard",
    "javelin",
    "enkryptai",
    "ibm_guardrails",
    "litellm_content_filter",
    "mcp_security",
    "onyx",
    "promptguard",
    "xecguard",
    "prompt_security",
    "generic_guardrail_api",
    "qualifire",
    "custom_code",
    "ovalix",
    "microsoft_purview",
    "semantic_guard",
    "mcp_end_user_permission",
    "block_code_execution",
    "akto",
    "mcp_jwt_signer",
    "llm_as_a_judge",
    "deepkeep",
    "qostodian_nexus",
    "rubrik",
    "vigil_guard",
    "repelloai",
    "singulr",
    "headroom",
    "compresr",
    "typesafe",
    "straiker",
    "alice",
    "reco",
    "agent_365",
    "llm_shield_proxy",
    "conduct",
    "airia",
    "wingback",
    "decision_model",
];

/// Replaced on purpose: user Python code is replaced by CEL rules and webhooks (§8.20.8).
const REPLACED: [(&str, &str); 1] = [("custom_code", "cel_rule")];

#[derive(Debug, Deserialize)]
struct Entry {
    id: String,
    disposition: String,
    replacement: Option<String>,
    reason: String,
    source: String,
    date: String,
}

#[derive(Debug, Deserialize)]
struct List {
    not_implemented: Vec<Entry>,
}

fn not_implemented() -> List {
    let text = std::fs::read_to_string(workspace_root().join(NOT_IMPLEMENTED)).unwrap();
    toml::from_str(&text).unwrap()
}

fn manifest_names() -> BTreeSet<String> {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    manifest
        .driver
        .iter()
        .flat_map(|d| {
            std::iter::once(d.id.clone())
                .chain(d.aliases.iter().cloned())
                .chain(d.legacy_names.iter().cloned())
        })
        .collect()
}

#[test]
fn every_legacy_guardrail_name_is_accounted_for() {
    let registered = manifest_names();
    let listed: BTreeSet<String> = not_implemented()
        .not_implemented
        .into_iter()
        .map(|e| e.id)
        .collect();
    let replaced: BTreeSet<&str> = REPLACED.iter().map(|(old, _)| *old).collect();
    let mut seen = BTreeSet::new();
    for name in LEGACY {
        assert!(seen.insert(name), "{name} is listed twice");
        let ways = [
            registered.contains(name),
            listed.contains(name),
            replaced.contains(name),
        ];
        assert_eq!(
            ways.iter().filter(|w| **w).count(),
            1,
            "{name} must be a driver, replaced or not implemented, and exactly one of them"
        );
    }
    for name in &listed {
        assert!(
            LEGACY.contains(&name.as_str()),
            "{name} is on the not-implemented list but is not a legacy name"
        );
    }
    for (_, replacement) in REPLACED {
        assert!(registered.contains(replacement), "{replacement}");
    }
}

#[test]
fn a_name_without_a_driver_says_why_where_it_looked_and_when() {
    for entry in not_implemented().not_implemented {
        assert!(entry.reason.len() > 20, "{} gives no reason", entry.id);
        assert!(!entry.source.is_empty(), "{} names no source", entry.id);
        assert!(
            entry.source == "none" || entry.source.starts_with("https://"),
            "{}: {}",
            entry.id,
            entry.source
        );
        let parts: Vec<&str> = entry.date.split('-').collect();
        assert!(
            parts.len() == 3 && parts[0].len() == 4 && parts[1].len() == 2 && parts[2].len() == 2,
            "{} has no date: {}",
            entry.id,
            entry.date
        );
    }
}

#[test]
fn the_entries_the_mcp_pipeline_owns_are_registered_without_a_p8_driver() {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    for id in ["mcp_end_user_permission", "mcp_jwt_signer"] {
        let entry = manifest
            .driver
            .iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("{id} is not in the manifest"));
        assert_eq!(entry.owner, Owner::P7, "{id}");
        assert!(entry.crate_name.is_none() && entry.driver.is_none(), "{id}");
    }
}

#[test]
fn a_retired_name_is_refused_with_the_code_that_names_its_replacement() {
    let retired: Vec<_> = not_implemented()
        .not_implemented
        .into_iter()
        .filter(|e| e.disposition == "retired")
        .collect();
    assert_eq!(retired.len(), RETIRED_DRIVERS.len());
    let registered = manifest_names();
    for entry in &retired {
        let known = retired_driver(&entry.id)
            .unwrap_or_else(|| panic!("{} is retired in the file but not in the domain", entry.id));
        assert_eq!(
            known.replacement,
            entry.replacement.as_deref(),
            "{}",
            entry.id
        );
        match known.replacement {
            Some(replacement) => {
                assert!(registered.contains(replacement), "{replacement}");
                assert_eq!(known.code, format!("driver_retired_use_{replacement}"));
            }
            None => assert_eq!(known.code, "driver_retired_service_ended"),
        }
        assert!(
            !registered.contains(&entry.id),
            "{} is still registered",
            entry.id
        );
    }
    assert!(retired_driver("aim").is_none());
}

#[test]
fn every_name_without_a_driver_is_retired_or_blocked() {
    for entry in not_implemented().not_implemented {
        assert!(
            ["retired", "blocked"].contains(&entry.disposition.as_str()),
            "{}: {}",
            entry.id,
            entry.disposition
        );
        assert_eq!(
            entry.replacement.is_some(),
            entry.disposition == "retired"
                && entry.id != "pangea"
                && entry.id != "crowdstrike_aidr",
            "{}",
            entry.id
        );
    }
}

#[test]
fn the_names_that_gained_a_driver_are_registered_and_no_longer_listed() {
    let registered = manifest_names();
    let listed: BTreeSet<String> = not_implemented()
        .not_implemented
        .into_iter()
        .map(|e| e.id)
        .collect();
    for name in ["javelin", "aim", "cato_networks", "llm_shield_proxy"] {
        assert!(registered.contains(name), "{name}");
        assert!(!listed.contains(name), "{name}");
    }
}
