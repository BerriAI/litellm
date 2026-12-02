use ::xtask::deps::{CrateGraph, Violation, check};

fn v(from: &str, to: &str) -> Violation {
    Violation::Forbidden {
        from: from.into(),
        to: to.into(),
    }
}

#[test]
fn provider_adapter_may_depend_on_providers_core() {
    let g = CrateGraph::from_edges(
        &[
            "litellm-infra-providers-openai",
            "litellm-infra-providers-core",
            "litellm-infra-http",
            "litellm-ports",
        ],
        &[
            (
                "litellm-infra-providers-openai",
                "litellm-infra-providers-core",
            ),
            ("litellm-infra-providers-openai", "litellm-infra-http"),
            ("litellm-infra-providers-core", "litellm-ports"),
        ],
    );
    assert_eq!(check(&g), vec![]);
}

#[test]
fn core_must_not_depend_on_a_concrete_adapter() {
    let g = CrateGraph::from_edges(
        &[
            "litellm-infra-providers-core",
            "litellm-infra-providers-openai",
        ],
        &[(
            "litellm-infra-providers-core",
            "litellm-infra-providers-openai",
        )],
    );
    assert_eq!(
        check(&g),
        vec![v(
            "litellm-infra-providers-core",
            "litellm-infra-providers-openai"
        )]
    );
}

#[test]
fn unrelated_infra_must_not_depend_on_providers_core() {
    let g = CrateGraph::from_edges(
        &["litellm-infra-redis", "litellm-infra-providers-core"],
        &[("litellm-infra-redis", "litellm-infra-providers-core")],
    );
    assert_eq!(
        check(&g),
        vec![v("litellm-infra-redis", "litellm-infra-providers-core")]
    );
}

#[test]
fn semantic_cache_must_not_depend_on_provider_crates() {
    let g = CrateGraph::from_edges(
        &[
            "litellm-infra-cache-semantic",
            "litellm-infra-providers-openai",
        ],
        &[(
            "litellm-infra-cache-semantic",
            "litellm-infra-providers-openai",
        )],
    );
    assert_eq!(
        check(&g),
        vec![v(
            "litellm-infra-cache-semantic",
            "litellm-infra-providers-openai"
        )]
    );
}

#[test]
fn server_must_not_depend_on_test_support() {
    let g = CrateGraph::from_edges(
        &["litellm-server", "litellm-test-support"],
        &[("litellm-server", "litellm-test-support")],
    );
    assert_eq!(check(&g), vec![v("litellm-server", "litellm-test-support")]);
}

#[test]
fn api_http_must_not_touch_infra_or_ports() {
    let g = CrateGraph::from_edges(
        &[
            "litellm-api-http",
            "litellm-infra-postgres",
            "litellm-ports",
        ],
        &[
            ("litellm-api-http", "litellm-infra-postgres"),
            ("litellm-api-http", "litellm-ports"),
        ],
    );
    assert_eq!(
        check(&g),
        vec![
            v("litellm-api-http", "litellm-infra-postgres"),
            v("litellm-api-http", "litellm-ports")
        ]
    );
}

#[test]
fn domain_must_not_depend_on_protocol() {
    let g = CrateGraph::from_edges(
        &["litellm-domain", "litellm-protocol"],
        &[("litellm-domain", "litellm-protocol")],
    );
    assert_eq!(check(&g), vec![v("litellm-domain", "litellm-protocol")]);
}

#[test]
fn cycles_are_rejected() {
    let g = CrateGraph::from_edges(
        &["litellm-infra-http", "litellm-infra-secrets"],
        &[
            ("litellm-infra-http", "litellm-infra-secrets"),
            ("litellm-infra-secrets", "litellm-infra-http"),
        ],
    );
    assert!(check(&g).contains(&Violation::Cycle {
        path: vec![
            "litellm-infra-http".into(),
            "litellm-infra-secrets".into(),
            "litellm-infra-http".into()
        ]
    }));
}

#[test]
fn unknown_workspace_crate_is_reported() {
    let g = CrateGraph::from_edges(&["litellm-misc"], &[]);
    assert_eq!(
        check(&g),
        vec![Violation::UnknownWorkspaceCrate {
            name: "litellm-misc".into()
        }]
    );
}

#[test]
fn real_workspace_has_no_violations() {
    let root = litellm_test_suite::workspace_root();
    let metadata = ::xtask::deps::cargo_metadata(&root).unwrap();
    let g = CrateGraph::from_metadata(&metadata).unwrap();
    assert_eq!(check(&g), vec![]);
}

#[rstest::rstest]
#[case("litellm-util")]
#[case("litellm-protocol")]
#[case("litellm-domain")]
#[case("litellm-ports")]
#[case("litellm-app")]
#[case("litellm-infra-postgres")]
#[case("litellm-api-http")]
#[case("litellm-server")]
#[case("litellm-sandbox-runner")]
#[case("litellm-client")]
#[case("litellm-cli")]
#[case("litellm-license-signer")]
fn production_crates_must_not_depend_on_test_or_tool_crates(#[case] prod: &str) {
    for dev_only in ["litellm-test-suite", "xtask"] {
        let g = CrateGraph::from_edges(&[prod, dev_only], &[(prod, dev_only)]);
        assert_eq!(check(&g), vec![v(prod, dev_only)], "{prod} -> {dev_only}");
    }
}

#[test]
fn self_dependency_is_reported_once_and_not_as_a_cycle() {
    let g = CrateGraph::from_edges(&["litellm-domain"], &[("litellm-domain", "litellm-domain")]);
    let found = check(&g);
    assert_eq!(
        found,
        vec![Violation::SelfDependency {
            name: "litellm-domain".into()
        }]
    );
    assert_eq!(found[0].to_string(), "self dependency: litellm-domain");
}

#[test]
fn client_depends_only_on_util_and_protocol() {
    let metadata = ::xtask::deps::cargo_metadata(&litellm_test_suite::workspace_root()).unwrap();
    let graph = CrateGraph::from_metadata(&metadata).unwrap();
    assert_eq!(check(&graph), vec![]);
    let client = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "litellm-client")
        .expect("litellm-client is a workspace member");
    let internal: Vec<&str> = client["dependencies"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|d| d["name"].as_str())
        .filter(|name| name.starts_with("litellm-"))
        .collect();
    for name in &internal {
        assert!(
            ["litellm-util", "litellm-protocol"].contains(name),
            "litellm-client depends on {name}"
        );
    }
}

#[test]
fn cli_depends_only_on_util_and_client() {
    let metadata = ::xtask::deps::cargo_metadata(&litellm_test_suite::workspace_root()).unwrap();
    let cli = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "litellm-cli")
        .expect("litellm-cli is a workspace member");
    for dep in cli["dependencies"].as_array().unwrap() {
        let name = dep["name"].as_str().unwrap();
        if name.starts_with("litellm-") {
            assert!(
                ["litellm-util", "litellm-client"].contains(&name),
                "litellm-cli depends on {name}"
            );
        }
    }
}
