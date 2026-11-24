use litellm_domain::ids::{ApiKeyId, OrgId, TeamId};
use litellm_domain::key_storage::{
    BackendSettings, PathTemplate, SettingsError, TemplateError, TemplateVars,
};
use rstest::rstest;
use serde_json::json;
use ulid::Ulid;

fn vars() -> TemplateVars {
    TemplateVars {
        org: OrgId::new(Ulid::from_parts(1, 1)),
        team: TeamId::new(Ulid::from_parts(2, 2)),
        key: ApiKeyId::new(Ulid::from_parts(3, 3)),
    }
}

fn vault() -> BackendSettings {
    BackendSettings::Vault {
        mount: "secret".to_owned(),
        field: "api_key".to_owned(),
        namespace: None,
    }
}

#[test]
fn the_template_renders_bare_ulids_for_its_three_variables() {
    let v = vars();
    let template = PathTemplate::parse("keys/{org}/{team}/{key_id}").unwrap();
    assert_eq!(
        template.render(&v),
        format!("keys/{}/{}/{}", v.org.ulid(), v.team.ulid(), v.key.ulid())
    );
    assert_eq!(template.as_str(), "keys/{org}/{team}/{key_id}");
}

#[rstest]
#[case("{key}")]
#[case("{secret}")]
#[case("{api_key}")]
#[case("{plaintext}")]
#[case("keys/{ORG}/{key_id}")]
fn variables_outside_the_three_ids_are_refused_so_no_key_material_reaches_a_path(
    #[case] source: &str,
) {
    let err = PathTemplate::parse(&format!("{source}/{{key_id}}")).unwrap_err();
    assert!(matches!(err, TemplateError::UnknownVariable(_)), "{err:?}");
}

#[rstest]
#[case("", TemplateError::Empty)]
#[case("keys/{org}", TemplateError::MissingKeyId)]
#[case("keys/{key_id", TemplateError::Unbalanced)]
#[case("keys/key_id}", TemplateError::Unbalanced)]
#[case("../{key_id}", TemplateError::InvalidPath)]
#[case("keys/./{key_id}", TemplateError::InvalidPath)]
#[case("/keys/{key_id}", TemplateError::InvalidPath)]
#[case("keys//{key_id}", TemplateError::InvalidPath)]
#[case("keys/{key_id}/", TemplateError::InvalidPath)]
#[case("keys/a b/{key_id}", TemplateError::InvalidPath)]
#[case("keys/%2e/{key_id}", TemplateError::InvalidPath)]
fn malformed_templates_are_refused(#[case] source: &str, #[case] expected: TemplateError) {
    assert_eq!(PathTemplate::parse(source).unwrap_err(), expected);
}

#[test]
fn an_overlong_template_is_refused() {
    let source = format!("{}/{{key_id}}", "a".repeat(300));
    assert_eq!(
        PathTemplate::parse(&source).unwrap_err(),
        TemplateError::TooLong
    );
}

#[test]
fn a_backend_takes_only_templates_that_render_to_names_it_holds() {
    let nested = PathTemplate::parse("keys/{key_id}").unwrap();
    let dashed = PathTemplate::parse("keys-{key_id}").unwrap();
    let underscored = PathTemplate::parse("keys_{key_id}").unwrap();
    let azure = BackendSettings::AzureKv {
        tenant_id: "t".to_owned(),
        client_id: "c".to_owned(),
    };
    let gcp = BackendSettings::GcpSm {
        project: "p".to_owned(),
    };
    let aws = BackendSettings::AwsSm {
        region: "us-east-1".to_owned(),
    };
    assert!(vault().check_template(&nested).is_ok());
    assert!(aws.check_template(&nested).is_ok());
    assert!(azure.check_template(&dashed).is_ok());
    assert!(gcp.check_template(&dashed).is_ok());
    assert!(gcp.check_template(&underscored).is_ok());
    for refused in [&nested, &underscored] {
        assert_eq!(
            azure.check_template(refused).unwrap_err(),
            TemplateError::NotAcceptedByBackend("azure_kv")
        );
    }
    assert_eq!(
        gcp.check_template(&nested).unwrap_err(),
        TemplateError::NotAcceptedByBackend("gcp_sm")
    );
}

#[rstest]
#[case(json!({"backend": "vault", "mount": "secret", "field": "api_key"}), "vault")]
#[case(json!({"backend": "vault", "mount": "kv", "field": "f", "namespace": "team-a"}), "vault")]
#[case(json!({"backend": "aws_sm", "region": "us-east-1"}), "aws_sm")]
#[case(json!({"backend": "azure_kv", "tenant_id": "t", "client_id": "c"}), "azure_kv")]
#[case(json!({"backend": "gcp_sm", "project": "p"}), "gcp_sm")]
fn the_four_writable_backends_parse_and_round_trip(
    #[case] value: serde_json::Value,
    #[case] name: &str,
) {
    let settings = BackendSettings::parse(&value).unwrap();
    assert_eq!(settings.name(), name);
    assert_eq!(
        BackendSettings::parse(&serde_json::to_value(&settings).unwrap()).unwrap(),
        settings
    );
}

#[rstest]
#[case("env")]
#[case("aws_kms")]
#[case("gcp_kms")]
#[case("cyberark")]
#[case("azure")]
fn backends_that_cannot_store_keys_are_refused_by_name(#[case] backend: &str) {
    let err = BackendSettings::parse(&json!({"backend": backend, "region": "r"})).unwrap_err();
    assert_eq!(err, SettingsError::UnsupportedBackend(backend.to_owned()));
}

#[rstest]
#[case(json!({}))]
#[case(json!({"backend": 3}))]
#[case(json!({"backend": "vault", "mount": "secret"}))]
#[case(json!({"backend": "vault", "mount": "a/b", "field": "f"}))]
#[case(json!({"backend": "vault", "mount": "", "field": "f"}))]
#[case(json!({"backend": "vault", "mount": "m", "field": " "}))]
#[case(json!({"backend": "aws_sm", "region": "us-east-1", "extra": 1}))]
#[case(json!({"backend": "gcp_sm", "project": "p\n"}))]
fn malformed_settings_are_refused(#[case] value: serde_json::Value) {
    assert!(matches!(
        BackendSettings::parse(&value).unwrap_err(),
        SettingsError::Invalid(_)
    ));
}
