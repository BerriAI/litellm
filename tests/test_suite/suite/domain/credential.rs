use std::str::FromStr;

use litellm_domain::UnknownVariant;
use litellm_domain::credential::{
    AzureCloud, CredentialError, CredentialKind, CredentialPayload, WorkloadProvider,
    credential_aad, parse_payload, validate_keypair_pem, validate_scope,
};
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_domain::scope::ConfigScope;
use litellm_domain::secret_ref::{SecretField, SecretRef, SecretRefError};
use ulid::Ulid;

fn org() -> ConfigScope {
    ConfigScope::Org(OrgId::new(Ulid::from_parts(1_793_491_200_000, 7)))
}

fn user() -> UserId {
    UserId::new(Ulid::from_parts(1_793_491_200_000, 9))
}

const ANTHROPIC_WORKLOAD: &str = r#"{"provider":"anthropic","audience":"a","token_file":"/t","federation_rule_id":"fdrl_1","organization_id":"org-1","service_account_id":"svac_1"}"#;
const OPENAI_WORKLOAD: &str = r#"{"provider":"openai","audience":"a","token_file":"/t","identity_provider_id":"idp_1","service_account_id":"sa_1"}"#;

fn parse(kind: CredentialKind, json: &str) -> Result<CredentialPayload, CredentialError> {
    parse_payload(kind, json.as_bytes())
}

#[test]
fn secret_ref_grammar_round_trips() {
    let valid = [
        "secret://env/OPENAI_API_KEY",
        "secret://env/_X9",
        "secret://aws-sm/prod/openai",
        "secret://aws-sm/prod/openai#api_key",
        "secret://aws-sm/prod/openai?version_stage=AWSPREVIOUS",
        "secret://aws-sm/prod/openai#api_key?version_stage=AWSCURRENT",
        "secret://aws-kms/AQICAHh+abc/def==",
        "secret://gcp-sm/projects/p1/secrets/s1",
        "secret://gcp-sm/projects/p1/secrets/s1/versions/3",
        "secret://gcp-kms/projects/p/locations/global/keyRings/r/cryptoKeys/k#Q2lwaGVy",
        "secret://azure-kv/myvault/mysecret",
        "secret://azure-kv/myvault/mysecret/abc123",
        "secret://vault/kv/team/openai#key",
        "secret://cyberark/acct/Database/prod/openai-key",
        "secret://file/run/secrets/litellm_master_key",
    ];
    for text in valid {
        let parsed = SecretRef::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(parsed.to_string(), text, "round trip of {text}");
    }
}

#[test]
fn secret_ref_parses_into_expected_variants() {
    assert_eq!(
        SecretRef::from_str("secret://env/OPENAI_API_KEY").unwrap(),
        SecretRef::Env {
            var: "OPENAI_API_KEY".into()
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://aws-sm/prod/openai#api_key?version_stage=AWSCURRENT")
            .unwrap(),
        SecretRef::AwsSm {
            secret_id: "prod/openai".into(),
            json_key: Some("api_key".into()),
            version_stage: Some("AWSCURRENT".into()),
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://aws-sm/prod/openai").unwrap(),
        SecretRef::AwsSm {
            secret_id: "prod/openai".into(),
            json_key: None,
            version_stage: None
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://aws-kms/AQICAHh+abc/def==").unwrap(),
        SecretRef::AwsKms {
            ciphertext_b64: "AQICAHh+abc/def==".into()
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://gcp-sm/projects/p1/secrets/s1").unwrap(),
        SecretRef::GcpSm {
            project: "p1".into(),
            secret: "s1".into(),
            version: None
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://gcp-sm/projects/p1/secrets/s1/versions/3").unwrap(),
        SecretRef::GcpSm {
            project: "p1".into(),
            secret: "s1".into(),
            version: Some("3".into())
        }
    );
    assert_eq!(
        SecretRef::from_str(
            "secret://gcp-kms/projects/p/locations/global/keyRings/r/cryptoKeys/k#Q2lwaGVy"
        )
        .unwrap(),
        SecretRef::GcpKms {
            key_name: "projects/p/locations/global/keyRings/r/cryptoKeys/k".into(),
            ciphertext_b64: "Q2lwaGVy".into(),
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://azure-kv/myvault/mysecret/abc123").unwrap(),
        SecretRef::AzureKv {
            vault: "myvault".into(),
            name: "mysecret".into(),
            version: Some("abc123".into()),
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://azure-kv/myvault/mysecret").unwrap(),
        SecretRef::AzureKv {
            vault: "myvault".into(),
            name: "mysecret".into(),
            version: None
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://vault/kv/team/openai#key").unwrap(),
        SecretRef::Vault {
            mount: "kv".into(),
            path: "team/openai".into(),
            field: "key".into()
        }
    );
    assert_eq!(
        SecretRef::from_str("secret://cyberark/acct/Database/prod/openai-key").unwrap(),
        SecretRef::CyberArk {
            account: "acct".into(),
            kind: "Database".into(),
            id: "prod/openai-key".into(),
        }
    );
}

#[test]
fn secret_ref_rejects_malformed() {
    let malformed = [
        "secret://",
        "secret://env",
        "secret://env/",
        "secret://env/lower",
        "secret://env/1ABC",
        "secret://aws-sm/",
        "secret://aws-sm/id#",
        "secret://aws-sm/id?foo=bar",
        "secret://aws-sm/id?version_stage=",
        "secret://aws-sm/#key",
        "secret://aws-kms/",
        "secret://aws-kms/not base64!",
        "secret://gcp-sm/projects/p/secrets",
        "secret://gcp-sm/projects//secrets/s",
        "secret://gcp-sm/projects/p/keys/s",
        "secret://gcp-sm/projects/p/secrets/s/versions",
        "secret://gcp-sm/projects/p/secrets/s/versions/1/extra",
        "secret://gcp-kms/projects/p/locations/l/keyRings/r/cryptoKeys/k",
        "secret://gcp-kms/projects/p/locations/l/keyRings/r/cryptoKeys/k#",
        "secret://gcp-kms/projects/p/locations/l/keyRings/r#Q2lw",
        "secret://gcp-kms/projects/p/locations/l/keyRings/r/other/k#Q2lw",
        "secret://gcp-kms/projects/p/locations/l/keyRings/r/cryptoKeys/k#not base64!",
        "secret://azure-kv/onlyvault",
        "secret://azure-kv/vault//v",
        "secret://azure-kv/vault/name/ver/extra",
        "secret://vault/kv/path",
        "secret://vault/kv#field",
        "secret://vault/kv/path#",
        "secret://vault//path#f",
        "secret://cyberark/a/b",
        "secret://cyberark/a/b/",
        "secret://cyberark//b/c",
    ];
    for text in malformed {
        assert!(
            SecretRef::from_str(text).is_err(),
            "{text} must be rejected"
        );
    }
}

#[test]
fn secret_ref_error_variants_identify_the_cause() {
    assert_eq!(
        SecretRef::from_str("https://x"),
        Err(SecretRefError::Scheme)
    );
    assert_eq!(
        SecretRef::from_str("secret://ftp/x"),
        Err(SecretRefError::UnknownBackend)
    );
    assert_eq!(
        SecretRef::from_str("secret://"),
        Err(SecretRefError::UnknownBackend)
    );
    assert!(matches!(
        SecretRef::from_str("secret://vault/kv/path"),
        Err(SecretRefError::Shape {
            backend: "vault",
            ..
        })
    ));
    assert!(matches!(
        SecretRef::from_str("secret://env/lower"),
        Err(SecretRefError::Shape { backend: "env", .. })
    ));
}

#[test]
fn credential_kind_names_round_trip_and_serde() {
    let names = [
        "api_key",
        "aws",
        "gcp_service_account",
        "azure_client_secret",
        "azure_api_key",
        "oauth_device",
        "oauth_client_credentials",
        "ibm_iam",
        "oci_api_key",
        "gdch_service_account",
        "workload_identity",
        "integration_secret",
        "tls_client",
        "databricks_oauth",
        "identity_secret",
        "saml_sp_keypair",
        "oauth_private_key",
    ];
    assert_eq!(CredentialKind::ALL.len(), names.len());
    for (kind, name) in CredentialKind::ALL.iter().zip(names) {
        assert_eq!(kind.name(), name);
        assert_eq!(CredentialKind::from_str(name).unwrap(), *kind);
        let json = serde_json::to_string(kind).unwrap();
        assert_eq!(json, format!("\"{name}\""));
        assert_eq!(
            serde_json::from_str::<CredentialKind>(&json).unwrap(),
            *kind
        );
    }
    assert_eq!(
        CredentialKind::from_str("nope"),
        Err(UnknownVariant("nope".into()))
    );
    assert!(serde_json::from_str::<CredentialKind>("\"nope\"").is_err());
}

const MINIMAL: [(CredentialKind, &str); 16] = [
    (CredentialKind::ApiKey, r#"{"api_key":"sk-inline-1"}"#),
    (
        CredentialKind::Aws,
        r#"{"access_key_id":"AKIA1","secret_access_key":"sak-1"}"#,
    ),
    (
        CredentialKind::GcpServiceAccount,
        r#"{"service_account_json":"{\"type\":\"x\"}"}"#,
    ),
    (
        CredentialKind::AzureClientSecret,
        r#"{"tenant_id":"t","client_id":"c","client_secret":"cs-1"}"#,
    ),
    (CredentialKind::AzureApiKey, r#"{"api_key":"az-1"}"#),
    (
        CredentialKind::OauthDevice,
        r#"{"client_id":"c","token_endpoint":"https://idp.example/token","scopes":["a","b"]}"#,
    ),
    (
        CredentialKind::OauthClientCredentials,
        r#"{"token_endpoint":"https://idp.example/token","client_id":"c","client_secret":"cs-1"}"#,
    ),
    (CredentialKind::IbmIam, r#"{"api_key":"ibm-1"}"#),
    (
        CredentialKind::OciApiKey,
        r#"{"tenancy_ocid":"ocid1.t","user_ocid":"ocid1.u","fingerprint":"aa:bb","private_key_pem":"pem-1"}"#,
    ),
    (
        CredentialKind::GdchServiceAccount,
        r#"{"service_account_json":"{}","audience":"https://gdch.example"}"#,
    ),
    (
        CredentialKind::WorkloadIdentity,
        r#"{"provider":"anthropic","audience":"aud","token_file":"/t","federation_rule_id":"fdrl_1","organization_id":"org-1","service_account_id":"svac_1"}"#,
    ),
    (
        CredentialKind::IntegrationSecret,
        r#"{"values":{"token":"tok-1"}}"#,
    ),
    (
        CredentialKind::TlsClient,
        r#"{"certificate_pem":"-----BEGIN CERTIFICATE-----","private_key_pem":"key-1"}"#,
    ),
    (
        CredentialKind::DatabricksOauth,
        r#"{"host":"https://dbc.example","client_id":"c","client_secret":"cs-1"}"#,
    ),
    (CredentialKind::IdentitySecret, r#"{"secret":"ids-1"}"#),
    (
        CredentialKind::OauthPrivateKey,
        r#"{"private_key_pem":"opk-1","key_id":"k1"}"#,
    ),
];

#[test]
fn each_kind_parses_minimal_payload() {
    for (kind, json) in MINIMAL {
        let payload = parse(kind, json).unwrap_or_else(|e| panic!("{}: {e}", kind.name()));
        let matches_kind = matches!(
            (&payload, kind),
            (CredentialPayload::ApiKey(_), CredentialKind::ApiKey)
                | (CredentialPayload::Aws(_), CredentialKind::Aws)
                | (
                    CredentialPayload::GcpServiceAccount(_),
                    CredentialKind::GcpServiceAccount
                )
                | (
                    CredentialPayload::AzureClientSecret(_),
                    CredentialKind::AzureClientSecret
                )
                | (
                    CredentialPayload::AzureApiKey(_),
                    CredentialKind::AzureApiKey
                )
                | (
                    CredentialPayload::OauthDevice(_),
                    CredentialKind::OauthDevice
                )
                | (
                    CredentialPayload::OauthClientCredentials(_),
                    CredentialKind::OauthClientCredentials,
                )
                | (CredentialPayload::IbmIam(_), CredentialKind::IbmIam)
                | (CredentialPayload::OciApiKey(_), CredentialKind::OciApiKey)
                | (
                    CredentialPayload::GdchServiceAccount(_),
                    CredentialKind::GdchServiceAccount
                )
                | (
                    CredentialPayload::WorkloadIdentity(_),
                    CredentialKind::WorkloadIdentity
                )
                | (
                    CredentialPayload::IntegrationSecret(_),
                    CredentialKind::IntegrationSecret
                )
                | (CredentialPayload::TlsClient(_), CredentialKind::TlsClient)
                | (
                    CredentialPayload::DatabricksOauth(_),
                    CredentialKind::DatabricksOauth
                )
                | (
                    CredentialPayload::IdentitySecret(_),
                    CredentialKind::IdentitySecret
                )
                | (
                    CredentialPayload::SamlSpKeypair(_),
                    CredentialKind::SamlSpKeypair
                )
                | (
                    CredentialPayload::OauthPrivateKey(_),
                    CredentialKind::OauthPrivateKey
                )
        );
        assert!(
            matches_kind,
            "{} parsed into the wrong variant",
            kind.name()
        );
    }
    match parse(
        CredentialKind::WorkloadIdentity,
        r#"{"provider":"openai","audience":"a","token_file":"/t","identity_provider_id":"idp_1","service_account_id":"sa_1"}"#,
    )
    .unwrap()
    {
        CredentialPayload::WorkloadIdentity(w) => {
            assert_eq!(w.provider, WorkloadProvider::Openai);
            assert_eq!(w.token_file, "/t");
            assert_eq!(w.identity_provider_id.as_deref(), Some("idp_1"));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn secret_field_is_inline_or_validated_reference() {
    match parse(CredentialKind::ApiKey, r#"{"api_key":"sk-inline-1"}"#).unwrap() {
        CredentialPayload::ApiKey(p) => match p.api_key {
            SecretField::Inline(v) => assert_eq!(v.expose(), "sk-inline-1"),
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
    match parse(
        CredentialKind::ApiKey,
        r#"{"api_key":"secret://env/OPENAI_API_KEY"}"#,
    )
    .unwrap()
    {
        CredentialPayload::ApiKey(p) => assert_eq!(
            p.api_key,
            SecretField::Reference(SecretRef::Env {
                var: "OPENAI_API_KEY".into()
            })
        ),
        other => panic!("{other:?}"),
    }
    // A malformed secret:// string is an error, never an inline secret.
    assert!(matches!(
        parse(
            CredentialKind::ApiKey,
            r#"{"api_key":"secret://env/lower"}"#
        ),
        Err(CredentialError::Json(_))
    ));
}

#[test]
fn unknown_payload_field_is_rejected() {
    assert!(matches!(
        parse(CredentialKind::ApiKey, r#"{"api_key":"k","extra":1}"#),
        Err(CredentialError::Json(_))
    ));
    assert!(matches!(
        parse(CredentialKind::ApiKey, "{"),
        Err(CredentialError::Json(_))
    ));
    assert!(matches!(
        parse(CredentialKind::ApiKey, "{}"),
        Err(CredentialError::Json(_))
    ));
}

/// [用户裁定 2026-12-05：ruling 47] the deployment-level device credential is removed: an
/// `oauth_device` payload holds only a personal connection's settings, never a refresh token.
#[test]
fn an_oauth_device_payload_with_a_refresh_token_is_rejected() {
    assert!(matches!(
        parse(
            CredentialKind::OauthDevice,
            r#"{"client_id":"c","token_endpoint":"https://idp.example/token","refresh_token":"rt-1","scopes":[]}"#
        ),
        Err(CredentialError::Json(_))
    ));
}

#[test]
fn json_error_never_echoes_quoted_input() {
    for json in [
        r#"{"api_key":"k","needle":1}"#,
        r#"{"api_key":"k","x":"needle"}"#,
        r#"{"api_key":["needle"]}"#,
    ] {
        let err = parse(CredentialKind::ApiKey, json).unwrap_err();
        assert!(!err.to_string().contains("needle"), "{err}");
    }
    let err = parse(
        CredentialKind::DatabricksOauth,
        r#"{"host":"not a needle url","client_id":"c","client_secret":"s"}"#,
    )
    .unwrap_err();
    assert!(!err.to_string().contains("needle"), "{err}");
}

#[test]
fn json_error_never_echoes_secret_values() {
    let err = parse(CredentialKind::ApiKey, r#"{"api_key":987654321}"#).unwrap_err();
    assert!(!err.to_string().contains("987654321"), "{err}");
}

#[test]
fn aws_half_key_pair_is_rejected() {
    assert_eq!(
        parse(CredentialKind::Aws, r#"{"access_key_id":"AKIA1"}"#),
        Err(CredentialError::AwsKeyPair)
    );
    assert_eq!(
        parse(CredentialKind::Aws, r#"{"secret_access_key":"s"}"#),
        Err(CredentialError::AwsKeyPair)
    );
    assert!(
        parse(
            CredentialKind::Aws,
            r#"{"role_arn":"arn:aws:iam::1:role/r"}"#
        )
        .is_ok()
    );
}

#[test]
fn integration_secret_requires_values() {
    assert_eq!(
        parse(CredentialKind::IntegrationSecret, r#"{"values":{}}"#),
        Err(CredentialError::EmptyValues)
    );
}

#[test]
fn non_https_token_endpoint_is_rejected() {
    assert_eq!(
        parse(
            CredentialKind::OauthDevice,
            r#"{"client_id":"c","token_endpoint":"http://idp.example/token","scopes":[]}"#
        ),
        Err(CredentialError::NonHttpsUrl {
            field: "token_endpoint"
        })
    );
    assert_eq!(
        parse(
            CredentialKind::OauthClientCredentials,
            r#"{"token_endpoint":"http://idp.example/token","client_id":"c","client_secret":"s"}"#
        ),
        Err(CredentialError::NonHttpsUrl {
            field: "token_endpoint"
        })
    );
    assert_eq!(
        parse(
            CredentialKind::IbmIam,
            r#"{"api_key":"k","iam_endpoint":"http://iam.example"}"#
        ),
        Err(CredentialError::NonHttpsUrl {
            field: "iam_endpoint"
        })
    );
    assert!(
        parse(
            CredentialKind::IbmIam,
            r#"{"api_key":"k","iam_endpoint":"https://iam.example"}"#
        )
        .is_ok()
    );
    assert_eq!(
        parse(
            CredentialKind::DatabricksOauth,
            r#"{"host":"http://dbc.example","client_id":"c","client_secret":"s"}"#
        ),
        Err(CredentialError::NonHttpsUrl { field: "host" })
    );
}

#[test]
fn org_scope_rejects_references_host_identity_and_workload_identity() {
    let reference_cases: [(CredentialKind, &str); 4] = [
        (CredentialKind::ApiKey, r#"{"api_key":"secret://env/K"}"#),
        (
            CredentialKind::Aws,
            r#"{"access_key_id":"A","secret_access_key":"secret://env/K"}"#,
        ),
        (
            CredentialKind::IntegrationSecret,
            r#"{"values":{"a":"inline","b":"secret://env/K"}}"#,
        ),
        (
            CredentialKind::Aws,
            r#"{"access_key_id":"A","secret_access_key":"s","session_token":"secret://env/T"}"#,
        ),
    ];
    for (kind, json) in reference_cases {
        let p = parse(kind, json).unwrap();
        assert_eq!(
            validate_scope(&p, &org(), None),
            Err(CredentialError::ExternalReferenceNotAllowed),
            "{json}"
        );
    }
    for (kind, json) in [
        (CredentialKind::Aws, "{}"),
        (
            CredentialKind::Aws,
            r#"{"role_arn":"arn:aws:iam::1:role/r"}"#,
        ),
        (CredentialKind::GcpServiceAccount, "{}"),
    ] {
        let p = parse(kind, json).unwrap();
        assert_eq!(
            validate_scope(&p, &org(), None),
            Err(CredentialError::HostIdentityNotAllowed),
            "{json}"
        );
    }
    let w = parse(CredentialKind::WorkloadIdentity, ANTHROPIC_WORKLOAD).unwrap();
    assert_eq!(
        validate_scope(&w, &org(), None),
        Err(CredentialError::WorkloadIdentityNotAllowed)
    );
    for (kind, json) in MINIMAL {
        if kind == CredentialKind::WorkloadIdentity {
            continue;
        }
        let p = parse(kind, json).unwrap();
        assert_eq!(
            validate_scope(&p, &org(), Some(user())),
            Ok(()),
            "{}",
            kind.name()
        );
    }
}

#[test]
fn global_scope_allows_references_and_host_identity() {
    let cases = [
        (CredentialKind::ApiKey, r#"{"api_key":"secret://env/K"}"#),
        (CredentialKind::Aws, "{}"),
        (CredentialKind::GcpServiceAccount, "{}"),
        (CredentialKind::WorkloadIdentity, OPENAI_WORKLOAD),
    ];
    for (kind, json) in cases {
        let p = parse(kind, json).unwrap();
        assert_eq!(
            validate_scope(&p, &ConfigScope::Global, None),
            Ok(()),
            "{json}"
        );
    }
}

#[test]
fn owner_user_requires_org_scope() {
    let p = parse(CredentialKind::ApiKey, r#"{"api_key":"k"}"#).unwrap();
    assert_eq!(
        validate_scope(&p, &ConfigScope::Global, Some(user())),
        Err(CredentialError::OwnerUserRequiresOrg)
    );
    assert_eq!(validate_scope(&p, &org(), Some(user())), Ok(()));
}

#[test]
fn config_scope_orders_global_before_orgs() {
    let a = ConfigScope::Org(OrgId::new(Ulid::from_parts(1, 1)));
    let b = ConfigScope::Org(OrgId::new(Ulid::from_parts(2, 1)));
    assert!(ConfigScope::Global < a && a < b);
}

#[test]
fn inline_secret_never_appears_in_debug() {
    let payload = parse(
        CredentialKind::IntegrationSecret,
        r#"{"values":{"token":"plaintext-needle-42"}}"#,
    )
    .unwrap();
    let debug = format!("{payload:?}");
    assert!(!debug.contains("plaintext-needle-42"), "{debug}");
    assert!(debug.contains("[REDACTED]"), "{debug}");
}

#[test]
fn credential_aad_is_prefixed_ulid() {
    let id = CredentialId::from_str("01ARZ3NDEKTSV4RRFFQ69G5FAV").unwrap();
    assert_eq!(
        credential_aad(id),
        b"credential:01ARZ3NDEKTSV4RRFFQ69G5FAV".to_vec()
    );
}

const URL_CASES: [(CredentialKind, &str, &str); 4] = [
    (
        CredentialKind::OauthDevice,
        "token_endpoint",
        r#"{"client_id":"c","token_endpoint":"URL","scopes":[]}"#,
    ),
    (
        CredentialKind::OauthClientCredentials,
        "token_endpoint",
        r#"{"token_endpoint":"URL","client_id":"c","client_secret":"s"}"#,
    ),
    (
        CredentialKind::IbmIam,
        "iam_endpoint",
        r#"{"api_key":"k","iam_endpoint":"URL"}"#,
    ),
    (
        CredentialKind::DatabricksOauth,
        "host",
        r#"{"host":"URL","client_id":"c","client_secret":"s"}"#,
    ),
];

fn url_payload(template: &str, url: &str) -> String {
    template.replace("URL", url)
}

#[test]
fn urls_with_userinfo_query_or_fragment_are_rejected_without_echo() {
    for (kind, field, template) in URL_CASES {
        for url in [
            "https://user:pw-needle@idp.example/t",
            "https://user-needle@idp.example/t",
            "https://:pw-needle@idp.example/t",
            "https://idp.example/t?token=needle",
            "https://idp.example/t#needle",
        ] {
            let err = parse(kind, &url_payload(template, url)).unwrap_err();
            assert_eq!(err, CredentialError::UrlHasCredentials { field }, "{url}");
            assert!(!format!("{err} {err:?}").contains("needle"));
        }
        assert!(parse(kind, &url_payload(template, "https://idp.example:8443/a/b")).is_ok());
    }
}

#[test]
fn payload_debug_never_contains_planted_secrets() {
    let secrets = [
        "sk-inline-1",
        "sak-1",
        "cs-1",
        "az-1",
        "ibm-1",
        "pem-1",
        "key-1",
        "tok-1",
        "ids-1",
        "opk-1",
    ];
    for (kind, json) in MINIMAL {
        let debug = format!("{:?}", parse(kind, json).unwrap());
        for secret in secrets {
            assert!(
                !debug.contains(secret),
                "{} leaks {secret}: {debug}",
                kind.name()
            );
        }
    }
}

#[test]
fn org_scope_rejects_internal_ip_literals_in_every_url_field() {
    let internal = [
        "https://127.0.0.1/",
        "https://10.1.2.3:8443/",
        "https://169.254.169.254/latest",
        "https://100.64.0.1/",
        "https://[::1]/",
        "https://[fd00::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://2130706433/",
        "https://0x7f000001/",
    ];
    for (kind, field, template) in URL_CASES {
        for url in internal {
            let p = parse(kind, &url_payload(template, url)).unwrap();
            assert_eq!(
                validate_scope(&p, &org(), None),
                Err(CredentialError::InternalAddress { field }),
                "{url}"
            );
            assert_eq!(
                validate_scope(&p, &ConfigScope::Global, None),
                Ok(()),
                "{url}"
            );
        }
        for url in [
            "https://8.8.8.8/t",
            "https://8.8.8.8:8443/t",
            "https://idp.example/t",
        ] {
            let p = parse(kind, &url_payload(template, url)).unwrap();
            assert_eq!(validate_scope(&p, &org(), None), Ok(()), "{url}");
        }
    }
    let ibm = parse(CredentialKind::IbmIam, r#"{"api_key":"k"}"#).unwrap();
    assert_eq!(validate_scope(&ibm, &org(), None), Ok(()));
}

#[test]
fn unknown_backend_name_is_never_echoed() {
    for text in [
        "secret://sk-live-abc",
        "secret://sk-live-abc/x",
        "secret://SK_LIVE_ABC/x",
        "secret://averyveryverylongbackendname/x",
        "secret://",
    ] {
        let err = SecretRef::from_str(text).unwrap_err();
        let shown = format!("{err} {err:?}");
        assert!(
            !shown.contains("sk-live")
                && !shown.contains("SK_LIVE")
                && !shown.contains("averyvery"),
            "{shown}"
        );
        assert!(matches!(err, SecretRefError::UnknownBackend));
    }
}

#[test]
fn aws_sm_rejects_fragment_inside_version_stage() {
    assert!(SecretRef::from_str("secret://aws-sm/id?version_stage=a#b").is_err());
}

#[test]
fn org_scope_rejects_localhost_names_only() {
    for (kind, field, template) in URL_CASES {
        for url in [
            "https://localhost/t",
            "https://LOCALHOST/t",
            "https://localhost./t",
            "https://api.localhost/t",
            "https://a.b.Localhost.:8443/t",
        ] {
            let p = parse(kind, &url_payload(template, url)).unwrap();
            assert_eq!(
                validate_scope(&p, &org(), None),
                Err(CredentialError::InternalAddress { field }),
                "{url}"
            );
            assert_eq!(
                validate_scope(&p, &ConfigScope::Global, None),
                Ok(()),
                "{url}"
            );
        }
        for url in [
            "https://notlocalhost/t",
            "https://localhost.example/t",
            "https://idp.example/t",
        ] {
            let p = parse(kind, &url_payload(template, url)).unwrap();
            assert_eq!(validate_scope(&p, &org(), None), Ok(()), "{url}");
        }
    }
}

#[test]
fn known_backend_with_bad_path_still_names_the_backend() {
    let err = SecretRef::from_str("secret://vault/kv/path").unwrap_err();
    assert!(err.to_string().contains("vault"), "{err}");
}

#[test]
fn integration_secret_origins_are_required_and_https_only() {
    use litellm_domain::credential::validate_allowed_origins;
    let secret = CredentialKind::IntegrationSecret;
    let owned = |entries: &[&str]| entries.iter().map(|e| (*e).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        validate_allowed_origins(secret, &[]),
        Err(CredentialError::OriginsRequired)
    );
    for refused in [
        "http://hooks.example.com",
        "https://hooks.example.com/path",
        "https://hooks.example.com/",
        "ftp://hooks.example.com",
        "hooks.example.com",
        ".",
        "*",
        "",
    ] {
        assert_eq!(
            validate_allowed_origins(secret, &owned(&[refused])),
            Err(CredentialError::InvalidOrigin),
            "{refused}"
        );
    }
    assert_eq!(
        validate_allowed_origins(
            secret,
            &owned(&["https://hooks.example.com", ".example.org"])
        ),
        Ok(())
    );
    assert_eq!(
        validate_allowed_origins(
            secret,
            &owned(&["https://hooks.example.com", "http://x.test"])
        ),
        Err(CredentialError::InvalidOrigin),
        "one bad entry refuses the list"
    );
}

#[test]
fn other_kinds_may_carry_no_origins_but_never_malformed_ones() {
    use litellm_domain::credential::validate_allowed_origins;
    assert_eq!(
        validate_allowed_origins(CredentialKind::ApiKey, &[]),
        Ok(())
    );
    assert_eq!(
        validate_allowed_origins(CredentialKind::ApiKey, &["not an origin".to_owned()]),
        Err(CredentialError::InvalidOrigin)
    );
}

const CHAIN: &str = "-----BEGIN CERTIFICATE-----\nMAMCAQA=\n-----END CERTIFICATE-----\n";

fn rsa_pem(bits: usize) -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    let key = rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, bits).unwrap();
    key.to_pkcs8_pem(LineEnding::LF).unwrap().to_string()
}

fn p256_key() -> p256::SecretKey {
    p256::SecretKey::random(&mut p256::elliptic_curve::rand_core::OsRng)
}

fn pkcs8_pem(key: &impl p256::pkcs8::EncodePrivateKey) -> String {
    key.to_pkcs8_pem(p256::pkcs8::LineEnding::LF)
        .unwrap()
        .to_string()
}

fn keypair_json(key: &str, chain: &str) -> String {
    serde_json::json!({"private_key_pem": key, "certificate_chain_pem": chain}).to_string()
}

fn invalid(reason: &'static str) -> Result<(), CredentialError> {
    Err(CredentialError::InvalidKeypair { reason })
}

#[test]
fn sp_keypair_accepts_rsa_2048_and_nist_p256_p384() {
    let p384 = p384::SecretKey::random(&mut p384::elliptic_curve::rand_core::OsRng);
    for pem in [rsa_pem(2048), pkcs8_pem(&p256_key()), pkcs8_pem(&p384)] {
        assert_eq!(validate_keypair_pem(&pem, CHAIN), Ok(()));
        let payload = parse(CredentialKind::SamlSpKeypair, &keypair_json(&pem, CHAIN)).unwrap();
        assert_eq!(validate_scope(&payload, &org(), None), Ok(()));
        assert!(!format!("{payload:?}").contains("PRIVATE"));
    }
}

#[test]
fn sp_keypair_rejects_weak_and_malformed_keys_through_parse_payload() {
    let p521 = p521::SecretKey::random(&mut p521::elliptic_curve::rand_core::OsRng);
    let public = {
        use p256::pkcs8::EncodePublicKey;
        p256_key()
            .public_key()
            .to_public_key_pem(p256::pkcs8::LineEnding::LF)
            .unwrap()
    };
    let strong = pkcs8_pem(&p256_key());
    let cases = [
        (rsa_pem(1024), CHAIN, "rsa_too_small"),
        (pkcs8_pem(&p521), CHAIN, "curve_not_allowed"),
        (public, CHAIN, "not_a_private_key"),
        ("not a pem document".to_owned(), CHAIN, "not_pem"),
        (strong.clone(), "", "empty_chain"),
        (strong.clone(), "just text", "empty_chain"),
        (
            strong.clone(),
            "-----BEGIN CERTIFICATE-----\n!!!\n-----END CERTIFICATE-----\n",
            "bad_certificate",
        ),
        (strong.clone(), &strong, "empty_chain"),
    ];
    for (key, chain, reason) in cases {
        assert_eq!(
            validate_keypair_pem(&key, chain),
            invalid(reason),
            "{reason}"
        );
        let parsed = parse(CredentialKind::SamlSpKeypair, &keypair_json(&key, chain));
        assert_eq!(parsed.map(|_| ()), invalid(reason), "{reason}");
        let shown = format!("{}", validate_keypair_pem(&key, chain).unwrap_err());
        assert!(!shown.contains("MIG") && !shown.contains(&key), "{shown}");
    }
}

#[test]
fn sp_keypair_reference_key_still_needs_a_certificate_chain() {
    let reference = "secret://env/SP_KEY";
    assert!(
        parse(
            CredentialKind::SamlSpKeypair,
            &keypair_json(reference, CHAIN)
        )
        .is_ok()
    );
    assert_eq!(
        parse(CredentialKind::SamlSpKeypair, &keypair_json(reference, "")).map(|_| ()),
        invalid("empty_chain")
    );
}

#[test]
fn a_gdch_file_naming_a_ca_cert_path_is_refused_and_one_without_is_accepted() {
    let payload = |file: &str| {
        serde_json::json!({"service_account_json": file, "audience": "https://gdch.example"})
            .to_string()
    };
    for file in [
        r#"{"project":"p","ca_cert_path":"/etc/ca.pem"}"#,
        r#"{"ca_cert_path":""}"#,
    ] {
        assert_eq!(
            parse(CredentialKind::GdchServiceAccount, &payload(file)).unwrap_err(),
            CredentialError::GdchCustomCa,
            "{file}"
        );
    }
    for file in [r#"{"project":"p"}"#, r#"{"ca_cert_path":null}"#, "not json"] {
        assert!(
            parse(CredentialKind::GdchServiceAccount, &payload(file)).is_ok(),
            "{file}"
        );
    }
}

fn workload(provider: &str, extra: &str) -> String {
    format!(r#"{{"provider":"{provider}","audience":"a",{extra}}}"#)
}

fn invalid_field(json: &str) -> Option<&'static str> {
    match parse(CredentialKind::WorkloadIdentity, json) {
        Err(CredentialError::InvalidWorkloadIdentity { field, .. }) => Some(field),
        _ => None,
    }
}

#[test]
fn workload_identity_requires_each_provider_field_and_an_absolute_token_file() {
    let anthropic = |fields: &[&str]| {
        let all = [
            ("token_file", "/t"),
            ("federation_rule_id", "f"),
            ("organization_id", "o"),
            ("service_account_id", "s"),
        ];
        let body = all
            .iter()
            .filter(|(name, _)| fields.contains(name))
            .map(|(name, value)| format!(r#""{name}":"{value}""#))
            .collect::<Vec<_>>()
            .join(",");
        workload("anthropic", &body)
    };
    let every = [
        "token_file",
        "federation_rule_id",
        "organization_id",
        "service_account_id",
    ];
    assert!(parse(CredentialKind::WorkloadIdentity, &anthropic(&every)).is_ok());
    for missing in every {
        let rest: Vec<&str> = every.iter().copied().filter(|n| *n != missing).collect();
        let json = anthropic(&rest);
        if missing == "token_file" {
            assert!(matches!(
                parse(CredentialKind::WorkloadIdentity, &json),
                Err(CredentialError::Json(_))
            ));
        } else {
            assert_eq!(invalid_field(&json), Some(missing), "{json}");
        }
    }
    let openai_missing_idp = workload("openai", r#""token_file":"/t","service_account_id":"s""#);
    assert_eq!(
        invalid_field(&openai_missing_idp),
        Some("identity_provider_id")
    );
    let openai_missing_sa = workload("openai", r#""token_file":"/t","identity_provider_id":"i""#);
    assert_eq!(
        invalid_field(&openai_missing_sa),
        Some("service_account_id")
    );
    let blank = workload(
        "openai",
        r#""token_file":"/t","identity_provider_id":" ","service_account_id":"s""#,
    );
    assert_eq!(invalid_field(&blank), Some("identity_provider_id"));
    let relative = workload(
        "openai",
        r#""token_file":"tokens/jwt","identity_provider_id":"i","service_account_id":"s""#,
    );
    assert_eq!(invalid_field(&relative), Some("token_file"));
}

#[test]
fn workload_identity_refuses_fields_of_the_other_provider() {
    let openai_with_anthropic_field = workload(
        "openai",
        r#""token_file":"/t","identity_provider_id":"i","service_account_id":"s","organization_id":"o""#,
    );
    assert_eq!(
        invalid_field(&openai_with_anthropic_field),
        Some("organization_id")
    );
    let openai_with_rule = workload(
        "openai",
        r#""token_file":"/t","identity_provider_id":"i","service_account_id":"s","federation_rule_id":"f""#,
    );
    assert_eq!(invalid_field(&openai_with_rule), Some("federation_rule_id"));
    let openai_with_workspace = workload(
        "openai",
        r#""token_file":"/t","identity_provider_id":"i","service_account_id":"s","workspace_id":"w""#,
    );
    assert_eq!(invalid_field(&openai_with_workspace), Some("workspace_id"));
    let anthropic_with_idp = workload(
        "anthropic",
        r#""token_file":"/t","federation_rule_id":"f","organization_id":"o","service_account_id":"s","identity_provider_id":"i""#,
    );
    assert_eq!(
        invalid_field(&anthropic_with_idp),
        Some("identity_provider_id")
    );
    let anthropic_with_workspace = workload(
        "anthropic",
        r#""token_file":"/t","federation_rule_id":"f","organization_id":"o","service_account_id":"s","workspace_id":"w""#,
    );
    assert!(parse(CredentialKind::WorkloadIdentity, &anthropic_with_workspace).is_ok());
}

#[test]
fn file_reference_holds_the_absolute_host_path() {
    let parsed = SecretRef::from_str("secret://file/run/secrets/litellm_master_key").unwrap();
    assert_eq!(
        parsed,
        SecretRef::File {
            path: "/run/secrets/litellm_master_key".into()
        }
    );
    assert!(parsed.is_host_file());
    assert!(
        !SecretRef::from_str("secret://env/K")
            .unwrap()
            .is_host_file()
    );
}

#[test]
fn file_reference_refuses_relative_dot_and_empty_paths() {
    for text in [
        "secret://file",
        "secret://file/",
        "secret://file//etc/passwd",
        "secret://file/run//secrets",
        "secret://file/run/secrets/",
        "secret://file/run/../etc/passwd",
        "secret://file/../etc/passwd",
        "secret://file/run/secrets/..",
        "secret://file/./run/secrets/key",
        "secret://file/run/./key",
        "secret://file/run\\secrets\\key",
        "secret://file/run/secrets/key\0",
    ] {
        assert!(
            matches!(
                SecretRef::from_str(text),
                Err(SecretRefError::Shape {
                    backend: "file",
                    ..
                })
            ),
            "{text:?}"
        );
    }
}

#[test]
fn file_reference_errors_do_not_echo_the_path() {
    let err = SecretRef::from_str("secret://file/run/../hunter2-path").unwrap_err();
    assert!(!err.to_string().contains("hunter2-path"), "{err}");
    assert!(!format!("{err:?}").contains("hunter2-path"), "{err:?}");
}

#[test]
fn file_reference_in_a_credential_is_refused_in_every_scope() {
    let cases = [
        (
            CredentialKind::ApiKey,
            r#"{"api_key":"secret://file/run/secrets/openai"}"#,
        ),
        (
            CredentialKind::Aws,
            r#"{"access_key_id":"A","secret_access_key":"secret://file/run/secrets/aws"}"#,
        ),
        (
            CredentialKind::IntegrationSecret,
            r#"{"values":{"a":"inline","b":"secret://file/run/secrets/b"}}"#,
        ),
    ];
    for (kind, json) in cases {
        let p = parse(kind, json).unwrap();
        for (scope, owner) in [
            (org(), None),
            (org(), Some(user())),
            (ConfigScope::Global, None),
        ] {
            assert_eq!(
                validate_scope(&p, &scope, owner),
                Err(CredentialError::HostFileReferenceNotAllowed),
                "{json} in {scope:?}"
            );
        }
    }
}

fn azure_cloud_of(json: &str) -> Result<AzureCloud, CredentialError> {
    match parse(CredentialKind::AzureClientSecret, json)? {
        CredentialPayload::AzureClientSecret(principal) => Ok(principal.cloud),
        other => panic!("not an azure principal: {other:?}"),
    }
}

#[test]
fn an_azure_principal_names_one_of_the_allowed_clouds_and_defaults_to_the_public_cloud() {
    let base = r#""tenant_id":"t","client_id":"c","client_secret":"s""#;
    assert_eq!(
        azure_cloud_of(&format!("{{{base}}}")).unwrap(),
        AzureCloud::Public
    );
    for (name, cloud) in [
        ("public", AzureCloud::Public),
        ("us_government", AzureCloud::UsGovernment),
        ("china", AzureCloud::China),
    ] {
        let json = format!(r#"{{{base},"cloud":"{name}"}}"#);
        assert_eq!(azure_cloud_of(&json).unwrap(), cloud, "{name}");
        assert_eq!(cloud.name(), name);
    }
}

#[test]
fn an_azure_principal_naming_any_other_cloud_or_an_authority_url_is_refused() {
    let base = r#""tenant_id":"t","client_id":"c","client_secret":"s""#;
    for value in [
        r#""custom""#,
        r#""germany""#,
        r#""PUBLIC""#,
        r#""https://login.attacker.test""#,
        r#""""#,
        r#"null"#,
        r#"{"authority_host":"https://login.attacker.test"}"#,
    ] {
        let json = format!(r#"{{{base},"cloud":{value}}}"#);
        assert!(
            matches!(azure_cloud_of(&json), Err(CredentialError::Json(_))),
            "{value}"
        );
    }
    let json = format!(r#"{{{base},"authority_host":"https://login.attacker.test"}}"#);
    assert!(matches!(
        azure_cloud_of(&json),
        Err(CredentialError::Json(_))
    ));
}
