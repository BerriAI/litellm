//! The Anthropic beta header catalog (design §8.23.19) over the document the gateway embeds.

use litellm_domain::catalog::beta_headers::{
    CatalogIssue, IntegrityError, MAX_BETA_CATALOG_BYTES, Placed, Placement, check_integrity,
    parse, place, resolve,
};
use litellm_domain::cost::catalog::content_sha256;
use serde_json::{Value, json};

fn real_bytes() -> Vec<u8> {
    std::fs::read(
        litellm_test_suite::workspace_root()
            .join("crates/infra-catalog/data/anthropic_beta_headers_config.json"),
    )
    .unwrap()
}

#[test]
fn the_embedded_document_parses_and_carries_its_digest() {
    let raw = real_bytes();
    let catalog = parse(&raw).unwrap();
    assert_eq!(catalog.content_sha256(), content_sha256(&raw));
    assert_eq!(catalog.entry_count(), 242);
    assert_eq!(catalog.load_report()["providers"], 7);
}

#[test]
fn resolve_table_per_provider_for_header_body_strip_and_mapped() {
    let catalog = parse(&real_bytes()).unwrap();
    let cases = [
        // identity entries travel in the body field as well
        ("anthropic", "computer-use-2025-01-24", Placement::Body),
        // a null entry is unsupported
        ("anthropic", "bash_20241022", Placement::Strip),
        // a beta the column does not name is dropped (allowlist)
        ("anthropic", "never-heard-of-it", Placement::Strip),
        // a provider the catalog does not name accepts nothing
        ("nobody", "computer-use-2025-01-24", Placement::Strip),
        // renamed for the provider
        (
            "bedrock",
            "advanced-tool-use-2025-11-20",
            Placement::Mapped("tool-search-tool-2025-10-19".to_owned()),
        ),
        (
            "vertex_ai",
            "advanced-tool-use-2025-11-20",
            Placement::Mapped("tool-search-tool-2025-10-19".to_owned()),
        ),
        // not accepted by this provider although another one takes it
        (
            "bedrock_converse",
            "advanced-tool-use-2025-11-20",
            Placement::Strip,
        ),
        // header-only column: header, and it adds what the provider column says null
        ("vertex_ai", "inline-tools-2026-09-15", Placement::Header),
        ("vertex_ai", "compact-2026-09-04", Placement::Header),
        // surrounding blanks of a value from a comma list do not matter
        ("anthropic", " computer-use-2025-01-24 ", Placement::Body),
    ];
    for (provider, beta, expected) in cases {
        assert_eq!(
            resolve(&catalog, provider, beta),
            expected,
            "{provider} {beta}"
        );
    }
}

#[test]
fn an_alias_resolves_to_its_provider_column() {
    let raw = json!({
        "anthropic": {"a-1": "a-1"},
        "bedrock": {"a-1": "b-1", "x-1": null},
        "provider_aliases": {"bedrock_invoke": "bedrock"}
    });
    let catalog = parse(raw.to_string().as_bytes()).unwrap();
    assert_eq!(
        resolve(&catalog, "bedrock_invoke", "a-1"),
        Placement::Mapped("b-1".to_owned())
    );
    assert_eq!(resolve(&catalog, "bedrock_invoke", "x-1"), Placement::Strip);
}

fn parse_issue(value: &Value) -> CatalogIssue {
    parse(value.to_string().as_bytes()).unwrap_err()
}

#[test]
fn parse_rejects_unknown_placement_and_oversized_documents() {
    assert_eq!(
        parse_issue(&json!({"anthropic": {"a-1": "a-1"}, "bedrock_header_only": {"a-1": "a-1"}})),
        CatalogIssue::OrphanHeaderOnly("bedrock_header_only".to_owned())
    );
    assert_eq!(
        parse_issue(&json!({"anthropic": {"a-1": 1}})),
        CatalogIssue::BadColumn("anthropic".to_owned())
    );
    assert_eq!(
        parse_issue(&json!({"anthropic": {"a b": "a-1"}})),
        CatalogIssue::BadName {
            column: "anthropic".to_owned(),
            beta: "a b".to_owned()
        }
    );
    assert_eq!(
        parse_issue(&json!({"anthropic": {"a-1": "x y"}})),
        CatalogIssue::BadName {
            column: "anthropic".to_owned(),
            beta: "a-1".to_owned()
        }
    );
    assert_eq!(
        parse_issue(&json!({"anthropic": {}, "provider_aliases": {"z": "missing"}})),
        CatalogIssue::BadAlias("z".to_owned())
    );
    assert_eq!(
        parse_issue(&json!({"anthropic": {}, "description": 5})),
        CatalogIssue::UnknownMember("description".to_owned())
    );
    assert_eq!(
        parse_issue(&json!({"description": "no provider"})),
        CatalogIssue::NoProvider
    );
    assert_eq!(
        parse_issue(&json!({"only_unknown": {"a-1": "a-1"}})),
        CatalogIssue::NoProvider
    );
    assert_eq!(parse(b"[]").unwrap_err(), CatalogIssue::NotAnObject);
    assert_eq!(parse(b"{").unwrap_err(), CatalogIssue::NotJson);
    assert_eq!(
        parse(&vec![b' '; MAX_BETA_CATALOG_BYTES + 1]).unwrap_err(),
        CatalogIssue::TooLarge
    );
}

#[test]
fn a_document_that_lost_most_entries_is_refused_by_the_shrink_guard() {
    let catalog = parse(&real_bytes()).unwrap();
    assert_eq!(check_integrity(&catalog, None, 500), Ok(()));
    assert_eq!(check_integrity(&catalog, Some(242), 500), Ok(()));
    assert_eq!(check_integrity(&catalog, Some(484), 500), Ok(()));
    assert_eq!(
        check_integrity(&catalog, Some(485), 500),
        Err(IntegrityError::ShrankTooMuch {
            previous: 485,
            loaded: 242
        })
    );
}

#[test]
fn place_table_splits_header_and_body_by_provider() {
    let catalog = parse(&real_bytes()).unwrap();
    let placed = |provider: &str, beta: &str| place(&catalog, provider, beta);
    let both = |name: &str| Placed {
        header: Some(name.to_owned()),
        body: Some(name.to_owned()),
    };
    assert_eq!(
        placed("vertex_ai", "computer-use-2025-01-24"),
        both("computer-use-2025-01-24")
    );
    assert_eq!(
        placed("vertex_ai", "advanced-tool-use-2025-11-20"),
        both("tool-search-tool-2025-10-19"),
        "a renamed beta is placed under the provider's name in both places"
    );
    assert_eq!(
        placed("vertex_ai", "compact-2026-09-04"),
        Placed {
            header: Some("compact-2026-09-04".to_owned()),
            body: None
        },
        "a header-only beta never reaches the body"
    );
    for (provider, beta) in [
        ("bedrock", "bash_20241022"),
        ("bedrock_converse", "advanced-tool-use-2025-11-20"),
        ("azure_ai", "advisor-tool-2026-03-01"),
        ("vertex_ai", "not-in-the-catalog"),
        ("not-a-provider", "computer-use-2025-01-24"),
    ] {
        assert_eq!(
            placed(provider, beta),
            Placed::default(),
            "{provider} {beta}"
        );
    }
}
