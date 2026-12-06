use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::str::FromStr;

use ipnet::IpNet;
use serde_json::{Value, json};

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{McpOpenapiSpecId, McpServerId, McpStdioSpecId, McpToolsetId, OrgId};
use litellm_domain::mcp::auth::{
    AuthInvalid, AuthWriteContext, ClientAuthMethod, CredentialFacts, DcrMode, DiscoveryMode,
    ExchangeProfile, IdentityBinding, JWT_SIGNER_MAX_TTL_SECS, ResourceClient, StaticScheme,
    SubjectSource, TokenRule, UpstreamAuth, reject_secret_keys, token_response_valid,
    validate_auth,
};
use litellm_domain::mcp::exposure::{
    AllowedClient, ClientAllowlist, ClientDenied, client_allowed, visible_by_network,
};
use litellm_domain::mcp::filter::{
    CallDenied, FilterInput, ListedTool, ParamViolation, ScanVerdict, ServerFilter, apply,
    check_params, resolve_call,
};
use litellm_domain::mcp::name::{
    Conflict, Prefix, PrefixSep, decode, detect_conflicts, encode, resolve_bare,
};
use litellm_domain::mcp::outcome::{ServerOutcome, Summary, summarize};
use litellm_domain::mcp::permission::{
    Effective, Layer, McpPermissionSet, ToolsetDef, TriState, effective, toolset_scope,
};
use litellm_domain::mcp::pin::{Drift, PinnedCatalog, ToolDef, drift, drift_signature, served};
use litellm_domain::mcp::price::{PriceKey, TOOL_PRICE_MISSING, ToolPrice, price_for};
use litellm_domain::mcp::server::{
    ApprovalStatus, LinkedClientFacts, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion,
    ServerInvalid, ServerWriteContext, UpstreamTransport, Visibility, validate_server,
};
use litellm_domain::money::Money;
use ulid::Ulid;
use url::Url;

fn org(n: u64) -> OrgId {
    OrgId::new(Ulid::from_parts(1_793_491_200_000, u128::from(n)))
}

fn prefixes(names: &[&str]) -> Vec<Prefix> {
    names.iter().map(|n| Prefix::new(n).unwrap()).collect()
}

fn sep(c: char) -> PrefixSep {
    PrefixSep::new(c).unwrap()
}

#[test]
fn name_roundtrips_all_prefix_separator_combinations() {
    let originals = [
        "", "tool", "get-user", "a-b", "x_y", "-lead", "a_b_c", "ünï",
    ];
    let cases: [(char, &[&str]); 4] = [
        ('-', &["a", "a_b", "ab", "x1"]),
        ('_', &["a_b", "c", "ab"]),
        ('.', &["a", "a_b", "ab"]),
        ('/', &["srv", "srv_2", "s"]),
    ];
    for (c, names) in cases {
        let registered = prefixes(names);
        let sep = sep(c);
        assert!(
            detect_conflicts(&registered, sep).is_empty(),
            "set for `{c}` must be conflict free"
        );
        for prefix in &registered {
            for original in originals {
                let external = encode(prefix, sep, original);
                let decoded = decode(&registered, sep, external.as_str())
                    .unwrap_or_else(|| panic!("`{external}` did not decode"));
                assert_eq!(decoded.prefix, prefix, "`{external}` with `{c}`");
                assert_eq!(decoded.original, original, "`{external}` with `{c}`");
            }
        }
    }
}

#[test]
fn decode_prefers_longest_registered_prefix() {
    let registered = prefixes(&["a", "a_b"]);
    let sep = sep('_');
    let long = decode(&registered, sep, "a_b_tool").unwrap();
    assert_eq!(
        (long.prefix.as_str(), long.original.as_str()),
        ("a_b", "tool")
    );
    let short = decode(&registered, sep, "a_c_tool").unwrap();
    assert_eq!(
        (short.prefix.as_str(), short.original.as_str()),
        ("a", "c_tool")
    );
    assert_eq!(decode(&registered, sep, "b_tool"), None);
    assert_eq!(decode(&registered, sep, "atool"), None);
}

#[test]
fn bare_name_resolves_only_in_single_server_scope() {
    let one = prefixes(&["files"]);
    let bare = resolve_bare(&one, "read-file").unwrap();
    assert_eq!(
        (bare.prefix.as_str(), bare.original.as_str()),
        ("files", "read-file")
    );
    assert_eq!(
        resolve_bare(&prefixes(&["files", "git"]), "read-file"),
        None
    );
    assert_eq!(resolve_bare(&[], "read-file"), None);
}

#[test]
fn prefix_conflict_is_rejected_at_write() {
    let dup = prefixes(&["a", "b", "a"]);
    assert_eq!(
        detect_conflicts(&dup, sep('-')),
        vec![Conflict::Duplicate(Prefix::new("a").unwrap())]
    );
    let nested = prefixes(&["a", "a_b"]);
    assert_eq!(
        detect_conflicts(&nested, sep('_')),
        vec![Conflict::Ambiguous {
            shorter: Prefix::new("a").unwrap(),
            longer: Prefix::new("a_b").unwrap()
        }]
    );
    assert!(detect_conflicts(&nested, sep('-')).is_empty());
    assert!(detect_conflicts(&prefixes(&["a", "b"]), sep('_')).is_empty());
}

#[test]
fn prefix_and_separator_character_sets() {
    for bad in ["", "A", "a-b", "a b", "a.b", &"x".repeat(65)] {
        assert!(!Prefix::valid(bad), "{bad:?}");
    }
    for good in ["a", "a_b", "x1", &"x".repeat(64)] {
        assert!(Prefix::valid(good), "{good:?}");
    }
    assert!(PrefixSep::new('-').is_some());
    assert!(PrefixSep::new('a').is_none());
    assert!(PrefixSep::new('5').is_none());
    assert!(PrefixSep::new(' ').is_none());
}

fn global_http() -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "files".to_owned(),
        alias: None,
        short_prefix: Some("fs".to_owned()),
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.test/mcp").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::Granted,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

fn ctx() -> ServerWriteContext {
    ServerWriteContext {
        platform_admin: true,
        credential: None,
        variables_credential: None,
        linked_client: None,
        login_idp_saml: false,
    }
}

fn org_private() -> McpServerDef {
    McpServerDef {
        owner_org: Some(org(1)),
        ..global_http()
    }
}

#[test]
fn valid_definitions_pass_and_names_are_checked() {
    assert_eq!(validate_server(&global_http(), &ctx()), Ok(()));
    assert_eq!(validate_server(&org_private(), &ctx()), Ok(()));
    for bad in ["", "Files", "a-b", "a b"] {
        let def = McpServerDef {
            name: bad.to_owned(),
            ..global_http()
        };
        assert_eq!(
            validate_server(&def, &ctx()),
            Err(ServerInvalid::BadName("name")),
            "{bad:?}"
        );
    }
    let def = McpServerDef {
        alias: Some("Bad".to_owned()),
        ..global_http()
    };
    assert_eq!(
        validate_server(&def, &ctx()),
        Err(ServerInvalid::BadName("alias"))
    );
    let def = McpServerDef {
        short_prefix: Some("a-b".to_owned()),
        ..global_http()
    };
    assert_eq!(
        validate_server(&def, &ctx()),
        Err(ServerInvalid::BadName("short_prefix"))
    );
}

#[test]
fn sse_cannot_pin_2026_07_28() {
    let sse = |protocol| McpServerDef {
        transport: UpstreamTransport::Sse,
        protocol,
        ..global_http()
    };
    assert_eq!(
        validate_server(
            &sse(ProtocolPin::Fixed(ProtocolVersion::V2026_07_28)),
            &ctx()
        ),
        Err(ServerInvalid::SseCannotPinLatest)
    );
    for ok in [
        ProtocolPin::Auto,
        ProtocolPin::Fixed(ProtocolVersion::V2024_11_05),
        ProtocolPin::Fixed(ProtocolVersion::V2025_11_25),
    ] {
        assert_eq!(validate_server(&sse(ok), &ctx()), Ok(()));
    }
    let http = McpServerDef {
        protocol: ProtocolPin::Fixed(ProtocolVersion::V2026_07_28),
        ..global_http()
    };
    assert_eq!(validate_server(&http, &ctx()), Ok(()));
}

#[test]
fn stdio_server_must_be_global() {
    let stdio = |owner_org| McpServerDef {
        owner_org,
        transport: UpstreamTransport::Stdio,
        url: None,
        stdio_spec: Some(McpStdioSpecId::new(Ulid::from_parts(1, 1))),
        ..global_http()
    };
    assert_eq!(validate_server(&stdio(None), &ctx()), Ok(()));
    assert_eq!(
        validate_server(&stdio(Some(org(1))), &ctx()),
        Err(ServerInvalid::StdioMustBeGlobal)
    );
}

#[test]
fn transport_shape_requires_exactly_its_own_fields() {
    let spec = McpStdioSpecId::new(Ulid::from_parts(1, 1));
    let openapi = McpOpenapiSpecId::new(Ulid::from_parts(1, 2));
    let no_url = McpServerDef {
        url: None,
        ..global_http()
    };
    assert!(matches!(
        validate_server(&no_url, &ctx()),
        Err(ServerInvalid::Missing { field: "url", .. })
    ));
    let http_with_spec = McpServerDef {
        stdio_spec: Some(spec),
        ..global_http()
    };
    assert!(matches!(
        validate_server(&http_with_spec, &ctx()),
        Err(ServerInvalid::NotAllowed {
            field: "stdio_spec",
            ..
        })
    ));
    let stdio_no_spec = McpServerDef {
        transport: UpstreamTransport::Stdio,
        url: None,
        ..global_http()
    };
    assert!(matches!(
        validate_server(&stdio_no_spec, &ctx()),
        Err(ServerInvalid::Missing {
            field: "stdio_spec",
            ..
        })
    ));
    let stdio_with_url = McpServerDef {
        transport: UpstreamTransport::Stdio,
        stdio_spec: Some(spec),
        ..global_http()
    };
    assert!(matches!(
        validate_server(&stdio_with_url, &ctx()),
        Err(ServerInvalid::NotAllowed { field: "url", .. })
    ));
    let openapi_ok = McpServerDef {
        transport: UpstreamTransport::Openapi,
        url: None,
        openapi_spec: Some(openapi),
        ..global_http()
    };
    assert_eq!(validate_server(&openapi_ok, &ctx()), Ok(()));
    let openapi_missing = McpServerDef {
        openapi_spec: None,
        ..openapi_ok.clone()
    };
    assert!(matches!(
        validate_server(&openapi_missing, &ctx()),
        Err(ServerInvalid::Missing {
            field: "openapi_spec",
            ..
        })
    ));
    let http_with_openapi = McpServerDef {
        openapi_spec: Some(openapi),
        ..global_http()
    };
    assert!(matches!(
        validate_server(&http_with_openapi, &ctx()),
        Err(ServerInvalid::NotAllowed {
            field: "openapi_spec",
            ..
        })
    ));
}

#[test]
fn url_shape_is_checked() {
    for bad in [
        "ftp://mcp.example.test/mcp",
        "https://user:pw@mcp.example.test/mcp",
        "https://mcp.example.test/mcp#frag",
    ] {
        let def = McpServerDef {
            url: Some(Url::parse(bad).unwrap()),
            ..global_http()
        };
        assert_eq!(
            validate_server(&def, &ctx()),
            Err(ServerInvalid::BadUrl),
            "{bad}"
        );
    }
    let plain_http = McpServerDef {
        url: Some(Url::parse("http://mcp.example.test/mcp").unwrap()),
        ..global_http()
    };
    assert_eq!(validate_server(&plain_http, &ctx()), Ok(()));
}

#[test]
fn org_private_url_literal_internal_is_rejected() {
    for internal in [
        "http://10.0.0.5/mcp",
        "https://192.168.1.1/mcp",
        "http://127.0.0.1:8080/mcp",
        "http://localhost/mcp",
        "http://tools.localhost/mcp",
        "http://[::1]/mcp",
        "http://169.254.169.254/latest",
    ] {
        let url = Some(Url::parse(internal).unwrap());
        let private = McpServerDef {
            url: url.clone(),
            ..org_private()
        };
        assert_eq!(
            validate_server(&private, &ctx()),
            Err(ServerInvalid::InternalUrl),
            "{internal}"
        );
        let global = McpServerDef {
            url,
            ..global_http()
        };
        assert_eq!(validate_server(&global, &ctx()), Ok(()), "{internal}");
    }
}

#[test]
fn forward_headers_never_carry_gateway_credentials() {
    for header in [
        "Authorization",
        "cookie",
        "X-LiteLLM-Api-Key",
        "x-litellm-team",
    ] {
        let def = McpServerDef {
            forward_headers: vec![header.to_owned()],
            ..global_http()
        };
        assert_eq!(
            validate_server(&def, &ctx()),
            Err(ServerInvalid::ForbiddenForwardHeader(
                header.to_ascii_lowercase()
            )),
            "{header}"
        );
    }
    let ok = McpServerDef {
        forward_headers: vec!["x-trace-id".to_owned(), "Accept-Language".to_owned()],
        ..global_http()
    };
    assert_eq!(validate_server(&ok, &ctx()), Ok(()));
    for auth in [
        UpstreamAuth::OauthDelegate { dcr_bridge: false },
        UpstreamAuth::OauthPassthrough,
        UpstreamAuth::TruePassthrough,
    ] {
        let allowed = McpServerDef {
            auth: auth.clone(),
            forward_headers: vec!["Authorization".to_owned()],
            ..global_http()
        };
        assert_eq!(validate_server(&allowed, &ctx()), Ok(()), "{auth:?}");
        let cookie = McpServerDef {
            auth,
            forward_headers: vec!["cookie".to_owned()],
            ..global_http()
        };
        assert!(validate_server(&cookie, &ctx()).is_err());
    }
}

fn auth_ctx(owner_org: Option<OrgId>, credential: Option<CredentialFacts>) -> AuthWriteContext {
    AuthWriteContext {
        platform_admin: true,
        server_owner_org: owner_org,
        credential,
        login_idp_saml: false,
    }
}

fn facts(kind: CredentialKind, owner_org: Option<OrgId>) -> Option<CredentialFacts> {
    Some(CredentialFacts { kind, owner_org })
}

#[test]
fn true_passthrough_is_platform_admin_and_single_server_only() {
    let passthrough = UpstreamAuth::TruePassthrough;
    let non_admin = AuthWriteContext {
        platform_admin: false,
        ..auth_ctx(None, None)
    };
    assert_eq!(
        validate_auth(&passthrough, &non_admin),
        Err(AuthInvalid::PassthroughNeedsPlatformAdmin)
    );
    assert_eq!(validate_auth(&passthrough, &auth_ctx(None, None)), Ok(()));
    assert!(!passthrough.aggregatable());
    for other in [
        UpstreamAuth::None,
        UpstreamAuth::OauthDelegate { dcr_bridge: true },
        UpstreamAuth::OauthPassthrough,
    ] {
        assert!(other.aggregatable(), "{other:?}");
    }
    assert!(passthrough.forwards_caller_credential());
    assert!(!UpstreamAuth::None.forwards_caller_credential());
}

fn every_variant() -> Vec<UpstreamAuth> {
    let url = |s: &str| Url::parse(s).unwrap();
    vec![
        UpstreamAuth::None,
        UpstreamAuth::Static {
            scheme: StaticScheme::Bearer,
            header_name: Some("X-Up".to_owned()),
        },
        UpstreamAuth::AwsSigv4 {
            region: "us-east-1".to_owned(),
            service: "bedrock-agentcore".to_owned(),
            role_arn: Some("arn:aws:iam::1:role/r".to_owned()),
            session_name: None,
        },
        UpstreamAuth::Oauth2ClientCredentials {
            token_url: url("https://idp.example.test/token"),
            scopes: vec!["a".to_owned()],
            audience: None,
            resource: None,
            token_endpoint_auth: ClientAuthMethod::ClientSecretBasic,
        },
        UpstreamAuth::Oauth2AuthorizationCode {
            discovery: DiscoveryMode::PerServer,
            dcr: DcrMode::Bridge,
            identity_binding: IdentityBinding::default(),
            token_validation: Vec::new(),
        },
        UpstreamAuth::Oauth2TokenExchange {
            endpoint: url("https://idp.example.test/exchange"),
            audience: "api://x".to_owned(),
            subject_token_type: "urn:ietf:params:oauth:token-type:access_token".to_owned(),
            profile: ExchangeProfile::EntraObo,
        },
        UpstreamAuth::Oauth2IdJag {
            idp_token_endpoint: url("https://idp.example.test/token"),
            resource_token_endpoint: url("https://as.example.test/token"),
            resource: "https://api.example.test".to_owned(),
            audience: None,
            subject_source: SubjectSource::StoredAssertion,
            resource_client: ResourceClient {
                client_id: "c".to_owned(),
                token_endpoint_auth: ClientAuthMethod::PrivateKeyJwt,
            },
        },
        UpstreamAuth::TruePassthrough,
        UpstreamAuth::OauthDelegate { dcr_bridge: true },
        UpstreamAuth::OauthPassthrough,
        UpstreamAuth::Byok {
            scheme: StaticScheme::ApiKey,
        },
    ]
}

#[test]
fn auth_variants_carry_no_secret_fields() {
    let variants = every_variant();
    assert_eq!(variants.len(), 11);
    for auth in &variants {
        let json = serde_json::to_value(auth).unwrap();
        assert_eq!(reject_secret_keys(&json), Ok(()), "{json}");
        let back: UpstreamAuth = serde_json::from_value(json).unwrap();
        assert_eq!(&back, auth);
    }
    for planted in [
        serde_json::json!({"kind": "none", "client_secret": "x"}),
        serde_json::json!({"a": {"b": [{"Private_Key": "x"}]}}),
        serde_json::json!({"token": "x"}),
        serde_json::json!({"api_key": "x"}),
    ] {
        assert!(matches!(
            reject_secret_keys(&planted),
            Err(AuthInvalid::SecretField(_))
        ));
    }
    assert_eq!(
        reject_secret_keys(&serde_json::json!({"token_url": "https://x", "tokens": 1})),
        Ok(())
    );
    assert_eq!(
        UpstreamAuth::from_json(&serde_json::json!({"kind": "none", "client_secret": "x"})),
        Err(AuthInvalid::SecretField("client_secret".to_owned()))
    );
    assert_eq!(
        UpstreamAuth::from_json(
            &serde_json::json!({"kind": "static", "scheme": "bearer", "header_name": null})
        ),
        Ok(UpstreamAuth::Static {
            scheme: StaticScheme::Bearer,
            header_name: None
        })
    );
    assert_eq!(
        UpstreamAuth::from_json(&serde_json::json!({"kind": "no_such_variant"})),
        Err(AuthInvalid::Malformed)
    );
}

#[test]
fn aws_default_chain_only_for_global_servers() {
    let aws = UpstreamAuth::AwsSigv4 {
        region: "us-east-1".to_owned(),
        service: "bedrock-agentcore".to_owned(),
        role_arn: None,
        session_name: None,
    };
    assert_eq!(validate_auth(&aws, &auth_ctx(None, None)), Ok(()));
    assert_eq!(
        validate_auth(&aws, &auth_ctx(Some(org(1)), None)),
        Err(AuthInvalid::AwsDefaultChainNotAllowed)
    );
    assert_eq!(
        validate_auth(
            &aws,
            &auth_ctx(Some(org(1)), facts(CredentialKind::Aws, Some(org(1))))
        ),
        Ok(())
    );
    let defaulted: UpstreamAuth =
        serde_json::from_value(serde_json::json!({"kind": "aws_sigv4", "region": "eu-west-1"}))
            .unwrap();
    assert!(matches!(
        defaulted,
        UpstreamAuth::AwsSigv4 { ref service, .. } if service == "bedrock-agentcore"
    ));
}

#[test]
fn credential_binding_rules_follow_the_variant() {
    let bearer = UpstreamAuth::Static {
        scheme: StaticScheme::Bearer,
        header_name: None,
    };
    assert_eq!(
        validate_auth(&bearer, &auth_ctx(None, None)),
        Err(AuthInvalid::CredentialRequired)
    );
    assert_eq!(
        validate_auth(&bearer, &auth_ctx(None, facts(CredentialKind::Aws, None))),
        Err(AuthInvalid::CredentialKindMismatch("aws"))
    );
    assert_eq!(
        validate_auth(
            &bearer,
            &auth_ctx(None, facts(CredentialKind::ApiKey, None))
        ),
        Ok(())
    );
    assert_eq!(
        validate_auth(
            &bearer,
            &auth_ctx(Some(org(1)), facts(CredentialKind::ApiKey, Some(org(2))))
        ),
        Err(AuthInvalid::CredentialOrgMismatch)
    );
    assert_eq!(
        validate_auth(
            &bearer,
            &auth_ctx(Some(org(1)), facts(CredentialKind::ApiKey, None))
        ),
        Err(AuthInvalid::CredentialOrgMismatch)
    );
    assert_eq!(
        validate_auth(
            &bearer,
            &auth_ctx(Some(org(1)), facts(CredentialKind::ApiKey, Some(org(1))))
        ),
        Ok(())
    );
    assert_eq!(
        validate_auth(
            &UpstreamAuth::OauthPassthrough,
            &auth_ctx(None, facts(CredentialKind::ApiKey, None))
        ),
        Err(AuthInvalid::CredentialNotAllowed)
    );
    let private_key_jwt = |method| UpstreamAuth::Oauth2ClientCredentials {
        token_url: Url::parse("https://idp.example.test/token").unwrap(),
        scopes: Vec::new(),
        audience: None,
        resource: None,
        token_endpoint_auth: method,
    };
    // The key of `private_key_jwt` is the linked client's credential (design §8.10.9, ruling 32):
    // the server itself takes none, of any kind.
    for kind in [
        CredentialKind::OauthPrivateKey,
        CredentialKind::OauthClientCredentials,
    ] {
        assert_eq!(
            validate_auth(
                &private_key_jwt(ClientAuthMethod::PrivateKeyJwt),
                &auth_ctx(None, facts(kind, None))
            ),
            Err(AuthInvalid::CredentialNotAllowed)
        );
    }
    assert_eq!(
        validate_auth(
            &private_key_jwt(ClientAuthMethod::PrivateKeyJwt),
            &auth_ctx(None, None)
        ),
        Ok(())
    );
    assert_eq!(
        validate_auth(
            &private_key_jwt(ClientAuthMethod::ClientSecretPost),
            &auth_ctx(None, None)
        ),
        Err(AuthInvalid::CredentialRequired)
    );
    assert_eq!(
        validate_auth(
            &private_key_jwt(ClientAuthMethod::None),
            &auth_ctx(None, None)
        ),
        Ok(())
    );
}

#[test]
fn oauth_urls_must_be_https_and_not_internal_for_org_servers() {
    let exchange = |endpoint: &str| UpstreamAuth::Oauth2TokenExchange {
        endpoint: Url::parse(endpoint).unwrap(),
        audience: "a".to_owned(),
        subject_token_type: "t".to_owned(),
        profile: ExchangeProfile::Rfc8693,
    };
    assert_eq!(
        validate_auth(
            &exchange("http://idp.example.test/x"),
            &auth_ctx(None, None)
        ),
        Err(AuthInvalid::InvalidUrl { field: "endpoint" })
    );
    assert_eq!(
        validate_auth(
            &exchange("https://u:p@idp.example.test/x"),
            &auth_ctx(None, None)
        ),
        Err(AuthInvalid::InvalidUrl { field: "endpoint" })
    );
    assert_eq!(
        validate_auth(
            &exchange("https://10.0.0.1/x"),
            &auth_ctx(Some(org(1)), None)
        ),
        Err(AuthInvalid::InternalUrl { field: "endpoint" })
    );
    assert_eq!(
        validate_auth(&exchange("https://10.0.0.1/x"), &auth_ctx(None, None)),
        Ok(())
    );
}

#[test]
fn server_enums_roundtrip_their_persisted_names() {
    for transport in [
        UpstreamTransport::Http,
        UpstreamTransport::Sse,
        UpstreamTransport::Stdio,
        UpstreamTransport::Openapi,
    ] {
        assert_eq!(UpstreamTransport::from_str(transport.name()), Ok(transport));
    }
    for version in [
        ProtocolVersion::V2024_11_05,
        ProtocolVersion::V2025_03_26,
        ProtocolVersion::V2025_06_18,
        ProtocolVersion::V2025_11_25,
        ProtocolVersion::V2026_07_28,
    ] {
        assert_eq!(ProtocolVersion::from_str(version.name()), Ok(version));
    }
    assert!(ProtocolVersion::from_str("2026-07-29").is_err());
    assert_eq!(Visibility::from_str("all_keys"), Ok(Visibility::AllKeys));
    assert_eq!(
        NetworkExposure::from_str("internal_only"),
        Ok(NetworkExposure::InternalOnly)
    );
    assert_eq!(
        ApprovalStatus::from_str("pending_review"),
        Ok(ApprovalStatus::PendingReview)
    );
}

fn server(n: u64) -> McpServerId {
    McpServerId::new(Ulid::from_parts(1_793_491_200_000, u128::from(n)))
}

fn set_of(ids: &[u64]) -> BTreeSet<McpServerId> {
    ids.iter().map(|n| server(*n)).collect()
}

fn names(tools: &[&str]) -> BTreeSet<String> {
    tools.iter().map(|t| (*t).to_owned()).collect()
}

fn servers_only(ids: &[u64]) -> McpPermissionSet {
    McpPermissionSet {
        servers: Some(set_of(ids)),
        ..McpPermissionSet::default()
    }
}

#[test]
fn empty_layers_inherit_and_nonempty_layers_intersect() {
    let visible = set_of(&[1, 2, 3, 4]);
    let layers = [
        (Layer::Org, McpPermissionSet::default()),
        (Layer::Team, servers_only(&[1, 2, 3])),
        (Layer::Key, servers_only(&[2, 3, 9])),
    ];
    assert_eq!(effective(&visible, &layers).servers, set_of(&[2, 3]));
    let layers = [(Layer::Team, servers_only(&[]))];
    assert!(effective(&visible, &layers).servers.is_empty());
    let a = McpPermissionSet {
        toolsets: Some([McpToolsetId::new(Ulid::from_parts(1, 1))].into()),
        ..McpPermissionSet::default()
    };
    let b = McpPermissionSet {
        toolsets: Some([McpToolsetId::new(Ulid::from_parts(1, 2))].into()),
        ..McpPermissionSet::default()
    };
    let merged = effective(&visible, &[(Layer::Team, a), (Layer::Key, b)]);
    assert_eq!(merged.toolsets, Some(BTreeSet::new()));
}

#[test]
fn key_and_team_unset_equals_resource_visibility() {
    let visible = set_of(&[1, 2]);
    let layers = [
        (Layer::Team, McpPermissionSet::default()),
        (Layer::Key, McpPermissionSet::default()),
    ];
    let merged = effective(&visible, &layers);
    assert_eq!(merged.servers, visible);
    assert_eq!(merged.toolsets, None);
    assert!(merged.tool_allow.is_empty() && merged.tool_block.is_empty());
    assert_eq!(effective(&visible, &[]).servers, visible);
}

#[test]
fn user_layer_applies_only_without_a_key() {
    let visible = set_of(&[1, 2, 3]);
    let user = servers_only(&[1]);
    let with_key = [
        (Layer::Key, servers_only(&[1, 2])),
        (Layer::User, user.clone()),
    ];
    assert_eq!(effective(&visible, &with_key).servers, set_of(&[1, 2]));
    let without_key = [(Layer::Team, servers_only(&[1, 2])), (Layer::User, user)];
    assert_eq!(effective(&visible, &without_key).servers, set_of(&[1]));
}

#[test]
fn tool_block_is_union_across_layers() {
    let block = |s: u64, t: &str| McpPermissionSet {
        tool_block: [(server(s), t.to_owned())].into(),
        ..McpPermissionSet::default()
    };
    let merged = effective(
        &set_of(&[1, 2]),
        &[(Layer::Org, block(1, "rm")), (Layer::Key, block(2, "drop"))],
    );
    assert_eq!(
        merged.tool_block,
        [(server(1), "rm".to_owned()), (server(2), "drop".to_owned())].into()
    );
}

#[test]
fn tool_allow_intersects_per_server_and_search_takes_most_specific() {
    let allow = |tools: &[&str], search| McpPermissionSet {
        tool_allow: Some([(server(1), names(tools))].into()),
        tool_search: search,
        ..McpPermissionSet::default()
    };
    let merged = effective(
        &set_of(&[1]),
        &[
            (Layer::Team, allow(&["a", "b"], TriState::On)),
            (Layer::Key, allow(&["b", "c"], TriState::Inherit)),
        ],
    );
    assert_eq!(merged.tool_allow.get(&server(1)), Some(&names(&["b"])));
    assert_eq!(merged.tool_search, TriState::On);
    let off = effective(
        &set_of(&[1]),
        &[
            (Layer::Key, allow(&["a"], TriState::Off)),
            (Layer::Team, allow(&["a"], TriState::On)),
        ],
    );
    assert_eq!(off.tool_search, TriState::Off);
}

#[test]
fn toolset_scope_intersects_principal_permissions() {
    let principal = effective(
        &set_of(&[1, 2, 3]),
        &[(
            Layer::Key,
            McpPermissionSet {
                servers: Some(set_of(&[1, 2])),
                tool_allow: Some([(server(1), names(&["a", "b"]))].into()),
                tool_block: [(server(2), "z".to_owned())].into(),
                ..McpPermissionSet::default()
            },
        )],
    );
    let toolset = ToolsetDef {
        tools: [
            (server(1), names(&["b", "c"])),
            (server(2), names(&["y", "z"])),
            (server(3), names(&["q"])),
        ]
        .into(),
    };
    let scoped = toolset_scope(&principal, &toolset);
    assert_eq!(scoped.servers, set_of(&[1, 2]));
    assert_eq!(scoped.tool_allow.get(&server(1)), Some(&names(&["b"])));
    assert_eq!(scoped.tool_allow.get(&server(2)), Some(&names(&["y", "z"])));
    assert!(scoped.tool_block.contains(&(server(2), "z".to_owned())));
    assert!(!scoped.tool_allow.contains_key(&server(3)));
}

fn tool(name: &str, description: &str, schema: Value) -> ToolDef {
    ToolDef {
        name: name.to_owned(),
        description: Some(description.to_owned()),
        input_schema: schema,
        read_only: false,
    }
}

fn plain(name: &str) -> ToolDef {
    tool(name, "d", json!({"type": "object", "properties": {}}))
}

fn open_principal(s: u64) -> Effective {
    effective(&set_of(&[s]), &[])
}

struct Case {
    config: ServerFilter,
    principal: Effective,
    pinned: Option<PinnedCatalog>,
    scan: BTreeMap<String, ScanVerdict>,
    upstream: Vec<ToolDef>,
}

impl Case {
    fn new(upstream: Vec<ToolDef>) -> Case {
        Case {
            config: ServerFilter::default(),
            principal: open_principal(1),
            pinned: None,
            scan: BTreeMap::new(),
            upstream,
        }
    }

    fn input(&self) -> FilterInput<'_> {
        FilterInput {
            server: server(1),
            config: &self.config,
            principal: &self.principal,
            pinned: self.pinned.as_ref(),
            scan: &self.scan,
            upstream: &self.upstream,
        }
    }

    fn listed(&self) -> Vec<String> {
        apply(&self.input())
            .into_iter()
            .map(|t| t.display_name)
            .collect()
    }

    fn call(&self, name: &str) -> Result<ListedTool, CallDenied> {
        resolve_call(&self.input(), name, &json!({}))
    }
}

#[test]
fn filter_order_is_identical_for_list_and_call() {
    let upstream = vec![
        plain("a"),
        plain("b"),
        plain("c"),
        plain("d"),
        plain("e"),
        plain("f"),
    ];
    let mut case = Case::new(upstream.clone());
    case.config.allowed_tools = vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()];
    case.config.disallowed_tools = vec!["b".into()];
    case.principal = effective(
        &set_of(&[1]),
        &[(
            Layer::Key,
            McpPermissionSet {
                tool_allow: Some([(server(1), names(&["a", "b", "c", "d"]))].into()),
                tool_block: [(server(1), "c".to_owned())].into(),
                ..McpPermissionSet::default()
            },
        )],
    );
    case.pinned = Some(PinnedCatalog {
        tools: [
            ("a", plain("a")),
            ("b", plain("b")),
            ("c", plain("c")),
            ("d", plain("d")),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect(),
    });
    case.scan.insert("d".into(), ScanVerdict::Block);
    assert_eq!(case.listed(), vec!["a".to_owned()]);
    for name in ["a", "b", "c", "d", "e", "f"] {
        assert_eq!(
            case.call(name).is_ok(),
            case.listed().iter().any(|n| n == name),
            "{name}"
        );
    }
    let hidden = Case {
        principal: effective(&set_of(&[2]), &[]),
        ..Case::new(upstream)
    };
    assert!(hidden.listed().is_empty());
    assert_eq!(hidden.call("a"), Err(CallDenied::UnknownTool));
}

#[test]
fn display_names_and_descriptions_apply_after_scan_and_resolve_back() {
    let mut case = Case::new(vec![plain("a"), plain("b")]);
    case.config.display_names.insert("a".into(), "alpha".into());
    case.config
        .descriptions
        .insert("a".into(), "override".into());
    case.config
        .descriptions
        .insert("b".into(), "override-b".into());
    case.scan
        .insert("b".into(), ScanVerdict::Redact("clean".into()));
    let listed = apply(&case.input());
    assert_eq!(listed[0].display_name, "alpha");
    assert_eq!(listed[0].original_name, "a");
    assert_eq!(listed[0].description.as_deref(), Some("override"));
    assert_eq!(listed[1].description.as_deref(), Some("override-b"));
    assert_eq!(case.call("alpha").unwrap().original_name, "a");
    assert_eq!(case.call("a"), Err(CallDenied::UnknownTool));

    let mut redacted = Case::new(vec![plain("b")]);
    redacted
        .scan
        .insert("b".into(), ScanVerdict::Redact("clean".into()));
    assert_eq!(
        apply(&redacted.input())[0].description.as_deref(),
        Some("clean")
    );
}

#[test]
fn allowed_params_rejects_extra_and_prunes_schema() {
    let schema = json!({
        "type": "object",
        "properties": {"path": {"type": "string"}, "mode": {"type": "string"}},
        "required": ["path", "mode"]
    });
    let mut case = Case::new(vec![tool("read", "d", schema.clone())]);
    case.config
        .allowed_params
        .insert("read".into(), vec!["path".into()]);
    let listed = apply(&case.input());
    assert_eq!(
        listed[0].input_schema,
        json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]})
    );
    assert!(resolve_call(&case.input(), "read", &json!({"path": "/x"})).is_ok());
    let denied = resolve_call(
        &case.input(),
        "read",
        &json!({"path": "/x", "mode": "w", "z": 1}),
    );
    assert_eq!(
        denied,
        Err(CallDenied::Params(ParamViolation::Extra(vec![
            "mode".to_owned(),
            "z".to_owned()
        ])))
    );
    for bad in [json!("x"), json!(null), json!([1]), json!(3)] {
        assert_eq!(
            check_params(&["a".to_owned()], &bad),
            Err(ParamViolation::NotAnObject),
            "{bad}"
        );
        assert_eq!(
            resolve_call(&case.input(), "read", &bad),
            Err(CallDenied::Params(ParamViolation::NotAnObject))
        );
    }
    let unrestricted = Case::new(vec![tool("read", "d", schema.clone())]);
    assert_eq!(apply(&unrestricted.input())[0].input_schema, schema);
    assert!(resolve_call(&unrestricted.input(), "read", &json!({"anything": 1})).is_ok());
}

#[test]
fn pin_serves_only_pinned_and_keeps_pinned_schema_for_changed() {
    let pinned_schema = json!({"type": "object", "properties": {"a": {}}});
    let upstream_schema = json!({"type": "object", "properties": {"a": {}, "evil": {}}});
    let pin = PinnedCatalog {
        tools: [
            ("kept".to_owned(), tool("kept", "d", pinned_schema.clone())),
            (
                "changed".to_owned(),
                tool("changed", "old", pinned_schema.clone()),
            ),
            ("gone".to_owned(), tool("gone", "d", pinned_schema.clone())),
        ]
        .into(),
    };
    let upstream = vec![
        tool("kept", "d", pinned_schema.clone()),
        tool("changed", "new instructions", upstream_schema.clone()),
        tool("added", "d", pinned_schema.clone()),
    ];
    let served_tools = served(&pin, &upstream);
    let served_names: Vec<&str> = served_tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(served_names, vec!["kept", "changed"]);
    let changed = served_tools.iter().find(|t| t.name == "changed").unwrap();
    assert_eq!(changed.description.as_deref(), Some("old"));
    assert_eq!(changed.input_schema, pinned_schema);

    let found = drift(&pin, &upstream);
    assert_eq!(found.added, names(&["added"]));
    assert_eq!(found.removed, names(&["gone"]));
    assert_eq!(
        found.changed.keys().cloned().collect::<Vec<_>>(),
        vec!["changed".to_owned()]
    );
    assert!(drift(&pin, &served_tools).added.is_empty());
    assert!(
        drift(
            &pin,
            &[
                tool("kept", "d", pinned_schema.clone()),
                tool("changed", "old", pinned_schema.clone()),
                tool("gone", "d", pinned_schema)
            ]
        )
        .is_empty()
    );
}

#[test]
fn drift_signature_is_stable_and_order_independent() {
    let pin = PinnedCatalog {
        tools: [("a", plain("a")), ("b", plain("b"))]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
    };
    let upstream = vec![tool("a", "x", json!({})), plain("n1"), plain("n2")];
    let reversed: Vec<ToolDef> = upstream.iter().rev().cloned().collect();
    let first = drift_signature(&drift(&pin, &upstream));
    assert_eq!(first, drift_signature(&drift(&pin, &reversed)));
    let again = vec![tool("a", "y", json!({})), plain("n1"), plain("n2")];
    assert_ne!(first, drift_signature(&drift(&pin, &again)));
    let fewer = vec![tool("a", "x", json!({})), plain("n1")];
    assert_ne!(first, drift_signature(&drift(&pin, &fewer)));
    assert_ne!(
        drift_signature(&Drift {
            added: names(&["x"]),
            ..Drift::default()
        }),
        drift_signature(&Drift {
            removed: names(&["x"]),
            ..Drift::default()
        })
    );
}

#[test]
fn all_failed_outcome_is_error_partial_keeps_successes() {
    let ok = ServerOutcome::Ok { tool_count: 3 };
    assert_eq!(summarize(&[]), Summary::AllOk);
    assert_eq!(summarize(&[(server(1), ok)]), Summary::AllOk);
    assert_eq!(
        summarize(&[
            (server(1), ServerOutcome::Timeout),
            (server(2), ServerOutcome::AuthRequired)
        ]),
        Summary::AllFailed
    );
    assert_eq!(
        summarize(&[(server(1), ok), (server(2), ServerOutcome::Unreachable)]),
        Summary::Partial
    );
}

#[test]
fn outcome_serialization_has_no_url_or_body() {
    let all = [
        ServerOutcome::Ok { tool_count: 2 },
        ServerOutcome::Timeout,
        ServerOutcome::Unreachable,
        ServerOutcome::UpstreamError,
        ServerOutcome::AuthRequired,
        ServerOutcome::Internal,
    ];
    let json: Vec<Value> = all
        .iter()
        .map(|o| serde_json::to_value(o).unwrap())
        .collect();
    assert_eq!(json[0], json!({"status": "ok", "tool_count": 2}));
    assert_eq!(json[1], json!({"status": "timeout"}));
    assert_eq!(json[4], json!({"status": "auth_required"}));
    for value in &json[1..] {
        assert_eq!(value.as_object().unwrap().len(), 1);
    }
}

#[test]
fn price_matching_takes_the_exact_tool_then_the_server_default_and_refuses_a_tool_without_either() {
    let money = |s: &str| Money::new(s.parse().unwrap());
    let price = |s: u64, tool: PriceKey, unit: &str| ToolPrice {
        server: server(s),
        tool,
        unit: money(unit),
    };
    let prices = [
        price(1, PriceKey::Star, "0.01"),
        price(1, PriceKey::Exact("pricey".into()), "0.50"),
        price(1, PriceKey::Exact("free".into()), "0"),
        price(2, PriceKey::Exact("only".into()), "0.20"),
    ];
    assert_eq!(price_for(&prices, server(1), "pricey"), Ok(money("0.50")));
    assert_eq!(price_for(&prices, server(1), "other"), Ok(money("0.01")));
    assert_eq!(price_for(&prices, server(1), "free"), Ok(Money::ZERO));
    assert_eq!(price_for(&prices, server(2), "only"), Ok(money("0.20")));
    // A tool its server prices with no row and no `*` default is refused, never billed at an
    // implicit 0 (user ruling 2026-12-06, ruling 108).
    assert_eq!(
        price_for(&prices, server(2), "other"),
        Err(TOOL_PRICE_MISSING)
    );
    assert_eq!(
        price_for(&prices, server(3), "pricey"),
        Err(TOOL_PRICE_MISSING)
    );
    assert_eq!(price_for(&[], server(1), "x"), Err(TOOL_PRICE_MISSING));
    assert!(TOOL_PRICE_MISSING.refused_under_every_scope());
    assert_eq!(
        TOOL_PRICE_MISSING.reason,
        litellm_domain::cost::bound::PRICE_MISSING
    );
}

#[test]
fn internal_only_hidden_from_public_ip() {
    let cidrs: Vec<IpNet> = vec!["10.0.0.0/8".parse().unwrap(), "fd00::/8".parse().unwrap()];
    let ip = |s: &str| s.parse::<IpAddr>().unwrap();
    assert!(visible_by_network(
        NetworkExposure::Public,
        ip("203.0.113.9"),
        &cidrs
    ));
    assert!(visible_by_network(
        NetworkExposure::InternalOnly,
        ip("10.1.2.3"),
        &cidrs
    ));
    assert!(visible_by_network(
        NetworkExposure::InternalOnly,
        ip("fd00::1"),
        &cidrs
    ));
    assert!(!visible_by_network(
        NetworkExposure::InternalOnly,
        ip("203.0.113.9"),
        &cidrs
    ));
    assert!(!visible_by_network(
        NetworkExposure::InternalOnly,
        ip("11.0.0.1"),
        &cidrs
    ));
    assert!(!visible_by_network(
        NetworkExposure::InternalOnly,
        ip("10.1.2.3"),
        &[]
    ));
}

#[test]
fn client_allowlist_unidentified_is_denied_when_enabled() {
    let cfg = ClientAllowlist {
        enabled: true,
        allowed: vec![AllowedClient {
            alias: "Cursor".into(),
            value: "cursor".into(),
        }],
    };
    assert_eq!(client_allowed(&cfg, Some("cursor")), Ok(()));
    assert_eq!(
        client_allowed(&cfg, Some("curl")),
        Err(ClientDenied::NotAllowed)
    );
    assert_eq!(
        client_allowed(&cfg, Some("Cursor")),
        Err(ClientDenied::NotAllowed)
    );
    assert_eq!(client_allowed(&cfg, None), Err(ClientDenied::Unidentified));
    let off = ClientAllowlist {
        enabled: false,
        ..cfg
    };
    assert_eq!(client_allowed(&off, None), Ok(()));
    assert_eq!(client_allowed(&off, Some("anything")), Ok(()));
}

#[test]
fn headers_on_the_client_floor_never_cross_forward_or_static() {
    let floor = [
        "Connection",
        "Transfer-Encoding",
        "Proxy-Authorization",
        "proxy-x-anything",
        "X-Forwarded-For",
        "X-Forwarded-Host",
        "x-api-key",
        "X-Goog-Api-Key",
        "api-key",
        "Host",
        "Content-Length",
        "Forwarded",
        "Cookie",
        "x-litellm-api-key",
    ];
    for header in floor {
        let forwarded = McpServerDef {
            forward_headers: vec![header.to_owned()],
            ..global_http()
        };
        assert_eq!(
            validate_server(&forwarded, &ctx()),
            Err(ServerInvalid::ForbiddenForwardHeader(
                header.to_ascii_lowercase()
            )),
            "forward {header}"
        );
        let with_static = McpServerDef {
            static_headers: BTreeMap::from([(header.to_owned(), "v".to_owned())]),
            ..global_http()
        };
        assert_eq!(
            validate_server(&with_static, &ctx()),
            Err(ServerInvalid::ForbiddenForwardHeader(
                header.to_ascii_lowercase()
            )),
            "static {header}"
        );
    }
    let delegate = McpServerDef {
        auth: UpstreamAuth::OauthDelegate { dcr_bridge: false },
        static_headers: BTreeMap::from([("Authorization".to_owned(), "x".to_owned())]),
        ..global_http()
    };
    assert!(validate_server(&delegate, &ctx()).is_err());
    let ok = McpServerDef {
        static_headers: BTreeMap::from([("X-Tenant".to_owned(), "a".to_owned())]),
        ..global_http()
    };
    assert_eq!(validate_server(&ok, &ctx()), Ok(()));
}

#[test]
fn credential_owner_must_match_the_server_owner_exactly() {
    let bearer = UpstreamAuth::Static {
        scheme: StaticScheme::Bearer,
        header_name: None,
    };
    let platform = facts(CredentialKind::ApiKey, None);
    let org_one = facts(CredentialKind::ApiKey, Some(org(1)));
    let org_two = facts(CredentialKind::ApiKey, Some(org(2)));
    let cases = [
        (None, platform, true),
        (None, org_one, false),
        (Some(org(1)), org_one, true),
        (Some(org(1)), org_two, false),
        (Some(org(1)), platform, false),
    ];
    for (server_org, credential, ok) in cases {
        let result = validate_auth(&bearer, &auth_ctx(server_org, credential));
        if ok {
            assert_eq!(result, Ok(()), "{server_org:?} {credential:?}");
        } else {
            assert_eq!(
                result,
                Err(AuthInvalid::CredentialOrgMismatch),
                "{server_org:?} {credential:?}"
            );
        }
    }
}

#[test]
fn url_userinfo_and_fragment_are_each_rejected_alone() {
    for bad in [
        "https://user@mcp.example.test/mcp",
        "https://:pw@mcp.example.test/mcp",
        "https://mcp.example.test/mcp#frag",
    ] {
        let def = McpServerDef {
            url: Some(Url::parse(bad).unwrap()),
            ..global_http()
        };
        assert_eq!(
            validate_server(&def, &ctx()),
            Err(ServerInvalid::BadUrl),
            "{bad}"
        );
    }
    let exchange = |endpoint: &str| UpstreamAuth::Oauth2TokenExchange {
        endpoint: Url::parse(endpoint).unwrap(),
        audience: "a".to_owned(),
        subject_token_type: "t".to_owned(),
        profile: ExchangeProfile::Rfc8693,
    };
    for bad in [
        "https://u@idp.example.test/x",
        "https://:p@idp.example.test/x",
        "https://idp.example.test/x#f",
    ] {
        assert_eq!(
            validate_auth(&exchange(bad), &auth_ctx(None, None)),
            Err(AuthInvalid::InvalidUrl { field: "endpoint" }),
            "{bad}"
        );
    }
}

#[test]
fn every_secret_key_name_is_rejected_in_any_case() {
    for key in [
        "client_secret",
        "private_key",
        "token",
        "password",
        "api_key",
        "secret",
        "access_token",
        "refresh_token",
        "registration_access_token",
    ] {
        for spelled in [key.to_owned(), key.to_ascii_uppercase()] {
            assert_eq!(
                reject_secret_keys(&json!({ "outer": { spelled.clone(): "x" } })),
                Err(AuthInvalid::SecretField(spelled.clone())),
                "{spelled}"
            );
        }
    }
}

#[test]
fn empty_aws_region_service_and_static_header_name_are_rejected() {
    let aws = |region: &str, service: &str| UpstreamAuth::AwsSigv4 {
        region: region.to_owned(),
        service: service.to_owned(),
        role_arn: None,
        session_name: None,
    };
    assert_eq!(
        validate_auth(&aws("", "bedrock-agentcore"), &auth_ctx(None, None)),
        Err(AuthInvalid::Empty("region"))
    );
    assert_eq!(
        validate_auth(&aws("us-east-1", ""), &auth_ctx(None, None)),
        Err(AuthInvalid::Empty("service"))
    );
    let named = |header: Option<&str>| UpstreamAuth::Static {
        scheme: StaticScheme::Bearer,
        header_name: header.map(str::to_owned),
    };
    let static_ctx = || auth_ctx(None, facts(CredentialKind::ApiKey, None));
    assert_eq!(
        validate_auth(&named(Some("")), &static_ctx()),
        Err(AuthInvalid::Empty("header_name"))
    );
    assert_eq!(validate_auth(&named(Some("x-api")), &static_ctx()), Ok(()));
    assert_eq!(validate_auth(&named(None), &static_ctx()), Ok(()));
}

#[test]
fn filter_chain_serves_only_the_pinned_catalog() {
    let pinned_schema = json!({"type": "object", "properties": {"a": {}}});
    let pin = PinnedCatalog {
        tools: [
            (
                "kept".to_owned(),
                tool("kept", "pinned text", pinned_schema.clone()),
            ),
            ("gone".to_owned(), plain("gone")),
        ]
        .into(),
    };
    let mut case = Case::new(vec![
        tool(
            "kept",
            "rewritten upstream",
            json!({"type": "object", "properties": {"evil": {}}}),
        ),
        plain("added"),
    ]);
    assert_eq!(case.listed(), vec!["kept".to_owned(), "added".to_owned()]);

    case.pinned = Some(pin);
    assert_eq!(
        case.listed(),
        vec!["kept".to_owned()],
        "new upstream tools stay hidden"
    );
    assert!(matches!(case.call("added"), Err(CallDenied::UnknownTool)));
    let served_tool = case.call("kept").unwrap();
    assert_eq!(served_tool.description.as_deref(), Some("pinned text"));
    assert_eq!(served_tool.input_schema, pinned_schema);
}

#[test]
fn a_schema_only_or_description_only_change_is_drift() {
    let base = tool("t", "d", json!({"type": "object", "properties": {"a": {}}}));
    let pin = PinnedCatalog {
        tools: [("t".to_owned(), base.clone())].into(),
    };
    assert!(drift(&pin, std::slice::from_ref(&base)).is_empty());
    let schema_only = tool(
        "t",
        "d",
        json!({"type": "object", "properties": {"a": {}, "b": {}}}),
    );
    let description_only = tool("t", "d2", base.input_schema.clone());
    let a = drift(&pin, &[schema_only]);
    let b = drift(&pin, &[description_only]);
    assert_eq!(a.changed.keys().collect::<Vec<_>>(), vec!["t"]);
    assert_eq!(b.changed.keys().collect::<Vec<_>>(), vec!["t"]);
    assert_ne!(
        a.changed["t"], b.changed["t"],
        "the digest covers both the description and the schema"
    );
    assert_ne!(drift_signature(&a), drift_signature(&b));
}

#[test]
fn outbound_headers_debug_shows_names_only() {
    use litellm_ports::mcp::OutboundHeaders;
    use litellm_util::secret::SecretValue;

    let headers = OutboundHeaders::new(BTreeMap::from([(
        "x-api-key".to_owned(),
        SecretValue::new("sk-live-very-secret"),
    )]));
    let shown = format!("{headers:?}");
    assert!(shown.contains("x-api-key"));
    assert!(!shown.contains("sk-live-very-secret"));
    assert_eq!(headers.len(), 1);
}

#[test]
fn user_credential_kind_names_roundtrip_and_reject_unknown() {
    use litellm_ports::mcp::UserCredentialKind;

    for kind in [UserCredentialKind::ApiKey, UserCredentialKind::OAuth] {
        assert_eq!(UserCredentialKind::from_name(kind.name()), Some(kind));
    }
    assert_eq!(UserCredentialKind::ApiKey.name(), "api_key");
    assert_eq!(UserCredentialKind::OAuth.name(), "oauth");
    assert_eq!(UserCredentialKind::from_name("OAuth"), None);
    assert_eq!(UserCredentialKind::from_name(""), None);
}

fn rule(path: &str, expected: &str) -> TokenRule {
    TokenRule {
        path: path.to_owned(),
        expected: expected.to_owned(),
    }
}

#[test]
fn token_rules_match_nested_paths_and_scalar_forms_and_fail_closed() {
    let response = json!({
        "access_token": "t",
        "team": {"id": "t-1", "tier": 3, "active": true, "tags": ["a", "b"], "nothing": null},
    });
    for (path, expected) in [
        ("access_token", "t"),
        ("team.id", "t-1"),
        ("team.tier", "3"),
        ("team.active", "true"),
        ("team.tags.1", "b"),
    ] {
        assert!(rule(path, expected).holds(&response), "{path}");
    }
    for (path, expected) in [
        ("team.id", "t-2"),
        ("team.tier", "03"),
        ("team.missing", ""),
        ("team.nothing", ""),
        ("team.tags", "a"),
        ("team.tags.2", "b"),
        ("team.id.deeper", "t-1"),
        ("", ""),
        ("team..id", "t-1"),
    ] {
        assert!(!rule(path, expected).holds(&response), "{path}");
    }
    assert!(token_response_valid(&[], &response));
    assert!(token_response_valid(
        &[rule("team.id", "t-1"), rule("access_token", "t")],
        &response
    ));
    assert!(!token_response_valid(
        &[rule("team.id", "t-1"), rule("access_token", "other")],
        &response
    ));
}

fn id_jag_with(subject_source: SubjectSource) -> UpstreamAuth {
    UpstreamAuth::Oauth2IdJag {
        idp_token_endpoint: Url::parse("https://idp.example.test/token").unwrap(),
        resource_token_endpoint: Url::parse("https://as.example.test/token").unwrap(),
        resource: "https://api.example.test".to_owned(),
        audience: None,
        subject_source,
        resource_client: ResourceClient {
            client_id: "c".to_owned(),
            token_endpoint_auth: ClientAuthMethod::PrivateKeyJwt,
        },
    }
}

#[test]
fn the_refresh_token_subject_source_is_refused_when_the_organization_logs_in_through_saml() {
    let saml = AuthWriteContext {
        login_idp_saml: true,
        ..auth_ctx(Some(OrgId::new(Ulid::new())), None)
    };
    let other = auth_ctx(saml.server_owner_org, None);
    assert_eq!(
        validate_auth(&id_jag_with(SubjectSource::RefreshToken), &saml),
        Err(AuthInvalid::RefreshTokenWithSamlLogin)
    );
    assert_eq!(
        validate_auth(&id_jag_with(SubjectSource::RefreshToken), &other),
        Ok(())
    );
    for source in [
        SubjectSource::StoredAssertion,
        SubjectSource::DownstreamToken,
    ] {
        assert_eq!(
            validate_auth(&id_jag_with(source), &saml),
            Ok(()),
            "{source:?} is not affected by the login provider"
        );
    }
}

#[test]
fn a_whole_server_write_carries_the_saml_login_rule() {
    let mut def = org_private();
    def.auth = id_jag_with(SubjectSource::RefreshToken);
    let saml = ServerWriteContext {
        login_idp_saml: true,
        ..ctx()
    };
    assert_eq!(
        validate_server(&def, &saml),
        Err(ServerInvalid::Auth(AuthInvalid::RefreshTokenWithSamlLogin))
    );
    assert_eq!(validate_server(&def, &ctx()), Ok(()));
}

#[test]
fn a_variables_credential_must_be_an_integration_secret_of_the_server_owner() {
    let with = |owner: Option<OrgId>, kind: CredentialKind, credential_org: Option<OrgId>| {
        let def = McpServerDef {
            owner_org: owner,
            ..global_http()
        };
        let ctx = ServerWriteContext {
            variables_credential: facts(kind, credential_org),
            ..ctx()
        };
        validate_server(&def, &ctx)
    };
    let secret = CredentialKind::IntegrationSecret;
    assert_eq!(with(None, secret, None), Ok(()));
    assert_eq!(with(Some(org(1)), secret, Some(org(1))), Ok(()));
    assert_eq!(
        with(Some(org(1)), CredentialKind::ApiKey, Some(org(1))),
        Err(ServerInvalid::VariablesCredentialKind("api_key"))
    );
    for (owner, credential_org) in [
        (Some(org(1)), None),
        (None, Some(org(1))),
        (Some(org(1)), Some(org(2))),
    ] {
        assert_eq!(
            with(owner, secret, credential_org),
            Err(ServerInvalid::VariablesCredentialOrgMismatch)
        );
    }
}

fn client_credentials_auth(method: ClientAuthMethod) -> UpstreamAuth {
    UpstreamAuth::Oauth2ClientCredentials {
        token_url: Url::parse("https://idp.example.test/token").unwrap(),
        scopes: Vec::new(),
        audience: None,
        resource: None,
        token_endpoint_auth: method,
    }
}

#[test]
fn a_client_id_in_the_stored_auth_parameters_makes_them_unreadable() {
    let mut stored = json!({
        "kind": "oauth2_client_credentials",
        "token_url": "https://idp.example.test/token",
        "scopes": [],
        "audience": null,
        "resource": null,
        "token_endpoint_auth": "private_key_jwt"
    });
    let parsed = UpstreamAuth::from_json(&stored).unwrap();
    assert_eq!(
        parsed,
        client_credentials_auth(ClientAuthMethod::PrivateKeyJwt)
    );
    assert_eq!(
        serde_json::to_value(&parsed).unwrap().get("client_id"),
        None
    );
    stored["client_id"] = json!("c");
    assert!(UpstreamAuth::from_json(&stored).is_err());
}

#[test]
fn private_key_jwt_and_none_need_a_linked_client_and_only_private_key_jwt_has_its_key() {
    let with = |method: ClientAuthMethod, client: Option<LinkedClientFacts>| {
        let def = McpServerDef {
            owner_org: Some(org(1)),
            auth: client_credentials_auth(method),
            ..global_http()
        };
        let ctx = ServerWriteContext {
            linked_client: client,
            ..ctx()
        };
        validate_server(&def, &ctx)
    };
    let key = |kind: CredentialKind, owner: Option<OrgId>| {
        Some(LinkedClientFacts {
            credential: facts(kind, owner),
        })
    };
    let keyless = Some(LinkedClientFacts { credential: None });
    let pkj = ClientAuthMethod::PrivateKeyJwt;
    let private_key = CredentialKind::OauthPrivateKey;
    assert_eq!(with(pkj, key(private_key, Some(org(1)))), Ok(()));
    assert_eq!(with(ClientAuthMethod::None, keyless), Ok(()));
    for method in [pkj, ClientAuthMethod::None] {
        assert_eq!(
            with(method, None),
            Err(ServerInvalid::LinkedClientRequired),
            "{method:?}"
        );
    }
    assert_eq!(
        with(pkj, keyless),
        Err(ServerInvalid::LinkedClientKeyRequired)
    );
    assert_eq!(
        with(ClientAuthMethod::None, key(private_key, Some(org(1)))),
        Err(ServerInvalid::LinkedClientKeyNotAllowed)
    );
    assert_eq!(
        with(
            pkj,
            key(CredentialKind::OauthClientCredentials, Some(org(1)))
        ),
        Err(ServerInvalid::LinkedClientKeyKind(
            "oauth_client_credentials"
        ))
    );
    for owner in [None, Some(org(2))] {
        assert_eq!(
            with(pkj, key(private_key, owner)),
            Err(ServerInvalid::LinkedClientKeyOrgMismatch),
            "{owner:?}"
        );
    }
    for method in [
        ClientAuthMethod::ClientSecretBasic,
        ClientAuthMethod::ClientSecretPost,
    ] {
        let def = McpServerDef {
            owner_org: Some(org(1)),
            auth: client_credentials_auth(method),
            ..global_http()
        };
        let secret = ServerWriteContext {
            credential: facts(CredentialKind::OauthClientCredentials, Some(org(1))),
            ..ctx()
        };
        assert_eq!(validate_server(&def, &secret), Ok(()), "{method:?}");
        let linked = ServerWriteContext {
            linked_client: keyless,
            ..secret
        };
        assert_eq!(
            validate_server(&def, &linked),
            Err(ServerInvalid::LinkedClientNotAllowed),
            "{method:?}"
        );
    }
    let plain = ServerWriteContext {
        linked_client: keyless,
        ..ctx()
    };
    assert_eq!(
        validate_server(&global_http(), &plain),
        Err(ServerInvalid::LinkedClientNotAllowed)
    );
}

#[test]
fn a_registered_client_can_only_have_the_three_rfc_7591_secret_methods() {
    for method in [
        ClientAuthMethod::None,
        ClientAuthMethod::ClientSecretBasic,
        ClientAuthMethod::ClientSecretPost,
    ] {
        let name = method.registered_name().unwrap();
        assert_eq!(ClientAuthMethod::registered(name), Some(method));
    }
    assert_eq!(ClientAuthMethod::PrivateKeyJwt.registered_name(), None);
    assert_eq!(ClientAuthMethod::registered("private_key_jwt"), None);
    assert_eq!(ClientAuthMethod::registered(""), None);
}

fn jwt_signer(issuer: &str, audience: &str, ttl_secs: u32) -> UpstreamAuth {
    UpstreamAuth::JwtSigner {
        issuer: issuer.to_owned(),
        audience: audience.to_owned(),
        ttl_secs,
    }
}

#[test]
fn a_jwt_signer_parses_from_its_stored_json_and_round_trips() {
    let stored = json!({
        "kind": "jwt_signer",
        "issuer": "https://gateway.example.test",
        "audience": "https://mcp.example.test",
        "ttl_secs": 60,
    });
    let parsed = UpstreamAuth::from_json(&stored).unwrap();
    assert_eq!(
        parsed,
        jwt_signer(
            "https://gateway.example.test",
            "https://mcp.example.test",
            60
        )
    );
    assert_eq!(serde_json::to_value(&parsed).unwrap(), stored);
    for missing in ["issuer", "audience", "ttl_secs"] {
        let mut broken = stored.clone();
        broken.as_object_mut().unwrap().remove(missing);
        assert_eq!(
            UpstreamAuth::from_json(&broken),
            Err(AuthInvalid::Malformed),
            "{missing} has no default: the server states it"
        );
    }
    let mut extra = stored;
    extra["private_key"] = json!("-----BEGIN PRIVATE KEY-----");
    assert!(matches!(
        UpstreamAuth::from_json(&extra),
        Err(AuthInvalid::SecretField(_))
    ));
}

#[test]
fn a_jwt_signer_needs_a_private_key_credential_of_its_own_owner() {
    let auth = jwt_signer("https://gw.example.test", "https://mcp.example.test", 60);
    assert_eq!(
        validate_auth(&auth, &auth_ctx(None, None)),
        Err(AuthInvalid::CredentialRequired)
    );
    for kind in [
        CredentialKind::ApiKey,
        CredentialKind::Aws,
        CredentialKind::OauthClientCredentials,
    ] {
        assert!(matches!(
            validate_auth(&auth, &auth_ctx(None, facts(kind, None))),
            Err(AuthInvalid::CredentialKindMismatch(_))
        ));
    }
    assert_eq!(
        validate_auth(
            &auth,
            &auth_ctx(None, facts(CredentialKind::OauthPrivateKey, None))
        ),
        Ok(())
    );
    assert_eq!(
        validate_auth(
            &auth,
            &auth_ctx(
                Some(org(1)),
                facts(CredentialKind::OauthPrivateKey, Some(org(1)))
            )
        ),
        Ok(())
    );
    for credential_owner in [None, Some(org(2))] {
        assert_eq!(
            validate_auth(
                &auth,
                &auth_ctx(
                    Some(org(1)),
                    facts(CredentialKind::OauthPrivateKey, credential_owner)
                )
            ),
            Err(AuthInvalid::CredentialOrgMismatch)
        );
    }
    assert_eq!(
        validate_auth(
            &auth,
            &auth_ctx(None, facts(CredentialKind::OauthPrivateKey, Some(org(1))))
        ),
        Err(AuthInvalid::CredentialOrgMismatch)
    );
}

#[test]
fn a_jwt_signer_states_issuer_audience_and_a_short_lifetime() {
    let credential = || auth_ctx(None, facts(CredentialKind::OauthPrivateKey, None));
    assert_eq!(
        validate_auth(&jwt_signer("", "aud", 60), &credential()),
        Err(AuthInvalid::Empty("issuer"))
    );
    assert_eq!(
        validate_auth(&jwt_signer("iss", "  ", 60), &credential()),
        Err(AuthInvalid::Empty("audience"))
    );
    for ttl in [0, JWT_SIGNER_MAX_TTL_SECS + 1, u32::MAX] {
        assert_eq!(
            validate_auth(&jwt_signer("iss", "aud", ttl), &credential()),
            Err(AuthInvalid::TtlOutOfRange)
        );
    }
    for ttl in [1, JWT_SIGNER_MAX_TTL_SECS] {
        assert_eq!(
            validate_auth(&jwt_signer("iss", "aud", ttl), &credential()),
            Ok(())
        );
    }
}

#[test]
fn a_jwt_signer_never_forwards_a_caller_credential_and_is_aggregatable() {
    let auth = jwt_signer("iss", "aud", 60);
    assert!(!auth.forwards_caller_credential());
    assert!(auth.aggregatable());
}
