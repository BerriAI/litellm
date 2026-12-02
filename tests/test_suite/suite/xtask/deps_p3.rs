use ::xtask::deps::{CrateGraph, Violation, check, layer_of};

const P3_CRATES: [&str; 10] = [
    "litellm-protocol",
    "litellm-infra-providers-core",
    "litellm-infra-providers-openai",
    "litellm-infra-providers-compat",
    "litellm-infra-providers-anthropic",
    "litellm-infra-providers-aws",
    "litellm-infra-providers-google",
    "litellm-infra-providers-azure-ai",
    "litellm-infra-providers-native",
    "litellm-infra-cache-memory",
];

const FAMILIES: [&str; 7] = [
    "openai",
    "compat",
    "anthropic",
    "aws",
    "google",
    "azure-ai",
    "native",
];

fn forbidden(from: &str, to: &str) -> Violation {
    Violation::Forbidden {
        from: from.into(),
        to: to.into(),
    }
}

fn workspace_metadata() -> serde_json::Value {
    ::xtask::deps::cargo_metadata(&litellm_test_suite::workspace_root()).unwrap()
}

#[test]
fn p3_crates_are_classified_and_clean() {
    let metadata = workspace_metadata();
    let names: Vec<&str> = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    for krate in P3_CRATES {
        assert!(names.contains(&krate), "{krate} is not a workspace member");
        assert!(layer_of(krate).is_some(), "{krate} is not classified");
    }
    let graph = CrateGraph::from_metadata(&metadata).unwrap();
    assert_eq!(check(&graph), vec![]);
}

#[test]
fn every_provider_family_depends_on_providers_core() {
    let metadata = workspace_metadata();
    for family in FAMILIES {
        let name = format!("litellm-infra-providers-{family}");
        let package = metadata["packages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == name.as_str())
            .unwrap();
        let depends_on_core = package["dependencies"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["name"] == "litellm-infra-providers-core");
        assert!(depends_on_core, "{name} must depend on providers-core");
    }
}

#[test]
fn family_crates_do_not_depend_on_each_other() {
    let g = CrateGraph::from_edges(
        &[
            "litellm-infra-providers-openai",
            "litellm-infra-providers-compat",
        ],
        &[(
            "litellm-infra-providers-openai",
            "litellm-infra-providers-compat",
        )],
    );
    assert_eq!(
        check(&g),
        vec![forbidden(
            "litellm-infra-providers-openai",
            "litellm-infra-providers-compat"
        )]
    );
}

#[test]
fn no_production_crate_may_depend_on_test_support() {
    let production = [
        "litellm-util",
        "litellm-protocol",
        "litellm-domain",
        "litellm-ports",
        "litellm-app",
        "litellm-infra-postgres",
        "litellm-infra-cache-memory",
        "litellm-infra-providers-core",
        "litellm-infra-providers-openai",
        "litellm-api-http",
        "litellm-server",
        "litellm-sandbox-runner",
        "litellm-client",
        "litellm-cli",
        "litellm-license-signer",
    ];
    for prod in production {
        let g = CrateGraph::from_edges(
            &[prod, "litellm-test-support"],
            &[(prod, "litellm-test-support")],
        );
        assert_eq!(
            check(&g),
            vec![forbidden(prod, "litellm-test-support")],
            "{prod} -> litellm-test-support"
        );
    }
}

#[test]
fn guardrail_families_reach_only_their_core_and_never_each_other() {
    let saas = "litellm-infra-guardrails-saas";
    let core = "litellm-infra-guardrails-core";
    let local = "litellm-infra-guardrails-local";
    assert!(layer_of(saas).is_some());
    let allowed = CrateGraph::from_edges(&[saas, core], &[(saas, core)]);
    assert_eq!(check(&allowed), vec![]);
    for (from, to) in [
        (saas, local),
        (local, saas),
        (saas, "litellm-infra-integrations-core"),
        (core, saas),
    ] {
        let g = CrateGraph::from_edges(&[from, to], &[(from, to)]);
        assert_eq!(check(&g), vec![forbidden(from, to)], "{from} -> {to}");
    }
}

#[test]
fn semantic_cache_may_use_the_redis_crate_and_nothing_else_may_cross_infra() {
    let allowed = CrateGraph::from_edges(
        &[],
        &[
            ("litellm-infra-cache-semantic", "litellm-infra-redis"),
            ("litellm-infra-cache-semantic", "litellm-infra-http"),
            ("litellm-infra-cache-object", "litellm-infra-cloud-auth"),
        ],
    );
    assert_eq!(check(&allowed), vec![]);
    let refused = CrateGraph::from_edges(
        &[],
        &[
            ("litellm-infra-cache-object", "litellm-infra-redis"),
            ("litellm-infra-cache-semantic", "litellm-infra-cache-object"),
            ("litellm-infra-redis", "litellm-infra-cache-semantic"),
        ],
    );
    assert_eq!(
        check(&refused),
        vec![
            forbidden("litellm-infra-cache-object", "litellm-infra-redis"),
            forbidden("litellm-infra-cache-semantic", "litellm-infra-cache-object"),
            forbidden("litellm-infra-redis", "litellm-infra-cache-semantic"),
        ]
    );
}

#[test]
fn cache_backend_crates_are_workspace_members_and_classified() {
    let metadata = workspace_metadata();
    let names: Vec<&str> = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    for krate in ["litellm-infra-cache-semantic", "litellm-infra-cache-object"] {
        assert!(names.contains(&krate), "{krate} is not a workspace member");
        assert!(layer_of(krate).is_some(), "{krate} is not classified");
    }
    let graph = CrateGraph::from_metadata(&metadata).unwrap();
    assert_eq!(check(&graph), vec![]);
}
