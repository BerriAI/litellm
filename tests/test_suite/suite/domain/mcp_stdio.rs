use std::collections::BTreeMap;
use std::time::Duration;

use litellm_domain::ids::CredentialId;
use litellm_domain::mcp::stdio::{
    Ecosystem, EgressTarget, EnvItem, ImageRef, Isolation, Resources, Runtime, SpecContext,
    SpecInvalid, StdioSpec, validate_header_value, validate_spec,
};
use litellm_domain::mcp::variable::{
    McpVariable, Missing, Resolved, VarScope, has_unresolved, interpolate, merge, valid_name,
};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn resources() -> Resources {
    Resources {
        cpu_millis: 500,
        memory_mib: 256,
        pids: 64,
        tmp_disk_mib: 128,
        max_lifetime: Duration::from_secs(3_600),
        idle_ttl: Duration::from_secs(600),
    }
}

fn ctx() -> SpecContext {
    SpecContext {
        allowed_commands: ["npx", "uvx", "python", "python3", "node", "deno"]
            .iter()
            .map(|c| (*c).to_owned())
            .collect(),
        declared_variables: BTreeMap::from([
            ("TEAM_TOKEN".to_owned(), VarScope::Global),
            ("MY_TOKEN".to_owned(), VarScope::User),
        ]),
        max_resources: Resources {
            cpu_millis: 2_000,
            memory_mib: 1_024,
            pids: 256,
            tmp_disk_mib: 1_024,
            max_lifetime: Duration::from_secs(86_400),
            idle_ttl: Duration::from_secs(3_600),
        },
    }
}

fn spec() -> StdioSpec {
    StdioSpec {
        name: "files".into(),
        version: 1,
        runtime: Runtime::Package {
            ecosystem: Ecosystem::Npm,
            package: "@scope/files-mcp".into(),
            exact_version: "1.2.3".into(),
            integrity: "sha512-AAAA".into(),
        },
        command: "npx".into(),
        args: vec!["-y".into(), "@scope/files-mcp".into()],
        env: vec![EnvItem::Literal {
            name: "LOG_LEVEL".into(),
            value: "info".into(),
        }],
        isolation: Isolation::PerUser,
        resources: resources(),
        egress: vec![EgressTarget {
            host: "api.example.com".into(),
            port: 443,
        }],
    }
}

fn with_env(item: EnvItem) -> StdioSpec {
    StdioSpec {
        env: vec![item],
        ..spec()
    }
}

fn literal(name: &str) -> EnvItem {
    EnvItem::Literal {
        name: name.into(),
        value: "x".into(),
    }
}

#[test]
fn valid_spec_passes() {
    assert_eq!(validate_spec(&spec(), &ctx()), Ok(()));
    let image = StdioSpec {
        runtime: Runtime::Image {
            reference: ImageRef::parse(&format!("registry.example.com/team/mcp@sha256:{DIGEST}"))
                .unwrap(),
        },
        command: "python3".into(),
        ..spec()
    };
    assert_eq!(validate_spec(&image, &ctx()), Ok(()));
}

#[test]
fn stdio_spec_validation_rejects_injection_shapes() {
    let bad_command = |cmd: &str| StdioSpec {
        command: cmd.into(),
        ..spec()
    };
    for shell in [
        "sh -c 'id'",
        "npx --yes",
        "npx;id",
        "/usr/bin/npx",
        "../npx",
        "npx\n",
        "",
        "-npx",
    ] {
        assert_eq!(
            validate_spec(&bad_command(shell), &ctx()),
            Err(SpecInvalid::BadCommandShape),
            "`{shell:?}`"
        );
    }
    for off_list in ["sh", "bash", "docker", "curl", "NPX"] {
        assert_eq!(
            validate_spec(&bad_command(off_list), &ctx()),
            Err(SpecInvalid::CommandNotAllowed(off_list.into())),
            "`{off_list}`"
        );
    }
    let nul_arg = StdioSpec {
        args: vec!["ok".into(), "a\0b".into()],
        ..spec()
    };
    assert_eq!(
        validate_spec(&nul_arg, &ctx()),
        Err(SpecInvalid::ArgContainsNul)
    );

    for name in ["lower", "A=B", "1ABC", "A-B", "", "A B", "ÄB"] {
        assert_eq!(
            validate_spec(&with_env(literal(name)), &ctx()),
            Err(SpecInvalid::BadEnvName(name.into())),
            "`{name}`"
        );
    }
    for denied in [
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "NODE_OPTIONS",
        "PYTHONSTARTUP",
        "PYTHONPATH",
        "PATH",
        "PYTHONHOME",
        "NODE_PATH",
        "BASH_ENV",
    ] {
        assert_eq!(
            validate_spec(&with_env(literal(denied)), &ctx()),
            Err(SpecInvalid::DeniedEnvName(denied.into())),
            "`{denied}`"
        );
    }
    assert_eq!(
        validate_spec(&with_env(literal("LDAP_URL")), &ctx()),
        Ok(()),
        "LD_ is a prefix with underscore"
    );
    assert_eq!(
        validate_spec(&with_env(literal("NODE_ENV")), &ctx()),
        Ok(())
    );

    let twice = StdioSpec {
        env: vec![literal("A"), literal("A")],
        ..spec()
    };
    assert_eq!(
        validate_spec(&twice, &ctx()),
        Err(SpecInvalid::DuplicateEnvName("A".into()))
    );

    let big = EnvItem::Literal {
        name: "BIG".into(),
        value: "x".repeat(4_097),
    };
    assert_eq!(
        validate_spec(&with_env(big), &ctx()),
        Err(SpecInvalid::BadEnvValue("BIG".into()))
    );
    let nul = EnvItem::Literal {
        name: "NUL".into(),
        value: "a\0".into(),
    };
    assert_eq!(
        validate_spec(&with_env(nul), &ctx()),
        Err(SpecInvalid::BadEnvValue("NUL".into()))
    );
    let at_cap = EnvItem::Literal {
        name: "CAP".into(),
        value: "x".repeat(4_096),
    };
    assert_eq!(validate_spec(&with_env(at_cap), &ctx()), Ok(()));
    let name_cap = "A".repeat(129);
    assert!(validate_spec(&with_env(literal(&name_cap)), &ctx()).is_err());
    assert_eq!(
        validate_spec(&with_env(literal(&"A".repeat(128))), &ctx()),
        Ok(())
    );
}

#[test]
fn request_header_env_is_restricted_to_plain_x_headers() {
    let header = |h: &str| {
        with_env(EnvItem::RequestHeader {
            name: "FROM_HEADER".into(),
            header: h.into(),
        })
    };
    for bad in [
        "authorization",
        "Authorization",
        "x-litellm-api-key",
        "X-LiteLLM-Team",
        "x-api-key",
        "cookie",
        "host",
        "accept",
        "x-",
        "x-a b",
        "x-a\nb",
        "",
    ] {
        let got = validate_spec(&header(bad), &ctx());
        assert!(
            matches!(got, Err(SpecInvalid::BadRequestHeader(_, _))),
            "`{bad:?}` gave {got:?}"
        );
    }
    let ok = StdioSpec {
        isolation: Isolation::PerSession,
        ..header("X-Tenant-Id")
    };
    assert_eq!(validate_spec(&ok, &ctx()), Ok(()));
}

#[test]
fn undeclared_variable_reference_is_rejected() {
    let spec = with_env(EnvItem::Variable {
        name: "TOKEN".into(),
        variable: "NOPE".into(),
    });
    assert_eq!(
        validate_spec(&spec, &ctx()),
        Err(SpecInvalid::UndeclaredVariable(
            "TOKEN".into(),
            "NOPE".into()
        ))
    );
    let global = StdioSpec {
        isolation: Isolation::Shared,
        ..with_env(EnvItem::Variable {
            name: "TOKEN".into(),
            variable: "TEAM_TOKEN".into(),
        })
    };
    assert_eq!(
        validate_spec(&global, &ctx()),
        Ok(()),
        "a global variable is shareable"
    );
}

#[test]
fn image_requires_sha256_digest() {
    assert!(ImageRef::parse(&format!("registry.example.com/team/mcp@sha256:{DIGEST}")).is_some());
    assert!(ImageRef::parse(&format!("mcp:1.2@sha256:{DIGEST}")).is_some());
    for bad in [
        "registry.example.com/team/mcp:latest".to_owned(),
        "registry.example.com/team/mcp".to_owned(),
        "registry.example.com/team/mcp@sha256:abc".to_owned(),
        format!(
            "registry.example.com/team/mcp@sha256:{}",
            DIGEST.to_uppercase()
        ),
        format!("registry.example.com/team/mcp@sha256:{DIGEST}0"),
        format!("registry.example.com/team/mcp@sha256:{}", &DIGEST[..63]),
        format!("registry.example.com/team/mcp@sha512:{DIGEST}"),
        format!("@sha256:{DIGEST}"),
        format!("-x@sha256:{DIGEST}"),
        format!("/abs@sha256:{DIGEST}"),
        format!("bad name@sha256:{DIGEST}"),
        format!("name@sha256:{}g", &DIGEST[..63]),
    ] {
        assert!(ImageRef::parse(&bad).is_none(), "`{bad}`");
    }
}

#[test]
fn package_version_must_be_exact_with_integrity() {
    let package = |version: &str, integrity: &str| StdioSpec {
        runtime: Runtime::Package {
            ecosystem: Ecosystem::Pypi,
            package: "files-mcp".into(),
            exact_version: version.into(),
            integrity: integrity.into(),
        },
        ..spec()
    };
    for ok in [
        "1.2.3",
        "0.0.1",
        "2024.1",
        "1.0.0-beta.xyz",
        "1.0.0rc1",
        "1.2.3+build.5",
    ] {
        assert_eq!(
            validate_spec(&package(ok, "sha256:aa"), &ctx()),
            Ok(()),
            "`{ok}`"
        );
    }
    for bad in [
        "^1.2.3",
        "~1.2.3",
        "latest",
        "1.x",
        "1.2.X",
        "*",
        "",
        ">=1.0",
        "<2",
        "1.2.3 - 2.0.0",
        "1.2.3||2.0",
        "x",
        "1..2",
        "1.",
        "=1.2.3",
        "v1.2.3",
    ] {
        assert_eq!(
            validate_spec(&package(bad, "sha256:aa"), &ctx()),
            Err(SpecInvalid::InexactVersion),
            "`{bad}`"
        );
    }
    for bad in ["", "   ", "has space", "tab\t", "x".repeat(1_025).as_str()] {
        assert_eq!(
            validate_spec(&package("1.2.3", bad), &ctx()),
            Err(SpecInvalid::MissingIntegrity),
            "`{}`",
            bad.len()
        );
    }
    assert_eq!(
        validate_spec(&package("1.2.3", &"x".repeat(1_024)), &ctx()),
        Ok(())
    );

    let named = |pkg: &str| StdioSpec {
        runtime: Runtime::Package {
            ecosystem: Ecosystem::Npm,
            package: pkg.into(),
            exact_version: "1.0.0".into(),
            integrity: "sha512-AA".into(),
        },
        ..spec()
    };
    for bad in [
        "",
        "-y",
        "--registry=evil",
        ".hidden",
        "a..b",
        "a b",
        "a;b",
        "a\nb",
        "$(id)",
    ] {
        assert_eq!(
            validate_spec(&named(bad), &ctx()),
            Err(SpecInvalid::BadPackageName),
            "`{bad}`"
        );
    }
    assert_eq!(validate_spec(&named("@scope/pkg.name_1-x"), &ctx()), Ok(()));
}

#[test]
fn user_or_request_header_env_forces_non_shared_isolation() {
    let user_var = EnvItem::Variable {
        name: "TOKEN".into(),
        variable: "MY_TOKEN".into(),
    };
    let header = EnvItem::RequestHeader {
        name: "TENANT".into(),
        header: "x-tenant".into(),
    };
    for item in [user_var.clone(), header.clone()] {
        let shared = StdioSpec {
            isolation: Isolation::Shared,
            ..with_env(item.clone())
        };
        assert_eq!(
            validate_spec(&shared, &ctx()),
            Err(SpecInvalid::SharedWithPerCallerInput),
            "{item:?}"
        );
        for isolation in [Isolation::PerUser, Isolation::PerSession] {
            let spec = StdioSpec {
                isolation,
                ..with_env(item.clone())
            };
            assert_eq!(validate_spec(&spec, &ctx()), Ok(()));
        }
    }
    let mixed = StdioSpec {
        isolation: Isolation::Shared,
        env: vec![literal("A"), user_var],
        ..spec()
    };
    assert_eq!(
        validate_spec(&mixed, &ctx()),
        Err(SpecInvalid::SharedWithPerCallerInput),
        "one per-caller item among others still bars sharing"
    );
    let shared_literals = StdioSpec {
        isolation: Isolation::Shared,
        env: vec![
            literal("A"),
            EnvItem::CredentialRef {
                name: "KEY".into(),
                credential: CredentialId::new(Ulid::from_parts(1_793_491_200_000, 1)),
            },
        ],
        ..spec()
    };
    assert_eq!(validate_spec(&shared_literals, &ctx()), Ok(()));
}

#[test]
fn request_header_value_rejects_nul_newline_and_over_4kib() {
    assert!(validate_header_value("abc"));
    assert!(validate_header_value(""));
    assert!(validate_header_value(&"a".repeat(4_096)));
    assert!(!validate_header_value(&"a".repeat(4_097)));
    for bad in ["a\0b", "a\nb", "a\rb", "a\r\nX-Evil: 1"] {
        assert!(!validate_header_value(bad), "`{bad:?}`");
    }
}

#[test]
fn egress_literal_internal_and_metadata_targets_rejected() {
    let with_egress = |host: &str, port: u16| StdioSpec {
        egress: vec![EgressTarget {
            host: host.into(),
            port,
        }],
        ..spec()
    };
    for bad in [
        "127.0.0.1",
        "10.0.0.5",
        "192.168.1.1",
        "169.254.169.254",
        "[::1]",
        "::1",
        "fd00::1",
        "localhost",
        "LOCALHOST",
        "x.localhost",
        "metadata.google.internal",
        "metadata",
        "instance-data",
        "",
        "bad host",
        "-a.com",
        "a..com",
        "*.example.com",
        "evil.com/path",
        "100.64.0.1",
        "0.0.0.0",
        "localhost.",
    ] {
        assert!(
            matches!(
                validate_spec(&with_egress(bad, 443), &ctx()),
                Err(SpecInvalid::BadEgress(_))
            ),
            "`{bad}`"
        );
    }
    assert!(matches!(
        validate_spec(&with_egress("api.example.com", 0), &ctx()),
        Err(SpecInvalid::BadEgress(_))
    ));
    for bad in [
        "127.1",
        "0x7f000001",
        "2130706433",
        "017700000001",
        "0177.0.0.1",
        "0x7f.1",
        "10.1",
        "169.254.43518",
        "0xA9FEA9FE",
        "127.0.0.1.",
        "::ffff:127.0.0.1",
        "[::ffff:10.0.0.1]",
        "Metadata.Google.Internal",
        "1.2.3",
        "example.0x1",
    ] {
        assert!(
            matches!(
                validate_spec(&with_egress(bad, 443), &ctx()),
                Err(SpecInvalid::BadEgress(_))
            ),
            "`{bad}` must be refused"
        );
    }
    for ok in [
        "api2.example.com",
        "Api2.Example.COM",
        "a0x.example.com",
        "x1.example.org",
        "0x.example.com",
    ] {
        assert_eq!(
            validate_spec(&with_egress(ok, 443), &ctx()),
            Ok(()),
            "`{ok}`"
        );
    }
    for ok in [
        "api.example.com",
        "93.184.216.34",
        "a-b.example.org.",
        "2606:4700::1111",
    ] {
        assert_eq!(
            validate_spec(&with_egress(ok, 8443), &ctx()),
            Ok(()),
            "`{ok}`"
        );
    }
    let none = StdioSpec {
        egress: vec![],
        ..spec()
    };
    assert_eq!(
        validate_spec(&none, &ctx()),
        Ok(()),
        "no egress means deny all"
    );
}

#[test]
fn resources_are_bounded_by_the_platform_limits() {
    let with = |f: fn(&mut Resources)| {
        let mut spec = spec();
        f(&mut spec.resources);
        validate_spec(&spec, &ctx())
    };
    assert_eq!(
        with(|r| r.cpu_millis = 0),
        Err(SpecInvalid::ResourceOutOfRange("cpu_millis"))
    );
    assert_eq!(
        with(|r| r.cpu_millis = 2_001),
        Err(SpecInvalid::ResourceOutOfRange("cpu_millis"))
    );
    assert_eq!(with(|r| r.cpu_millis = 2_000), Ok(()));
    assert_eq!(
        with(|r| r.memory_mib = 0),
        Err(SpecInvalid::ResourceOutOfRange("memory_mib"))
    );
    assert_eq!(
        with(|r| r.memory_mib = 1_025),
        Err(SpecInvalid::ResourceOutOfRange("memory_mib"))
    );
    assert_eq!(
        with(|r| r.pids = 257),
        Err(SpecInvalid::ResourceOutOfRange("pids"))
    );
    assert_eq!(
        with(|r| r.pids = 0),
        Err(SpecInvalid::ResourceOutOfRange("pids"))
    );
    assert_eq!(
        with(|r| r.tmp_disk_mib = 1_025),
        Err(SpecInvalid::ResourceOutOfRange("tmp_disk_mib"))
    );
    assert_eq!(
        with(|r| r.tmp_disk_mib = 0),
        Err(SpecInvalid::ResourceOutOfRange("tmp_disk_mib"))
    );
    assert_eq!(
        with(|r| r.max_lifetime = Duration::from_secs(86_401)),
        Err(SpecInvalid::ResourceOutOfRange("max_lifetime"))
    );
    assert_eq!(
        with(|r| r.max_lifetime = Duration::ZERO),
        Err(SpecInvalid::ResourceOutOfRange("max_lifetime"))
    );
    assert_eq!(
        with(|r| r.idle_ttl = Duration::from_secs(3_601)),
        Err(SpecInvalid::ResourceOutOfRange("idle_ttl"))
    );
    assert_eq!(
        with(|r| r.idle_ttl = Duration::ZERO),
        Err(SpecInvalid::ResourceOutOfRange("idle_ttl"))
    );
}

#[test]
fn spec_identity_fields_are_checked() {
    let named = |name: &str| StdioSpec {
        name: name.into(),
        ..spec()
    };
    for bad in ["", "Upper", "a-b", "a b", &"a".repeat(65)] {
        assert_eq!(
            validate_spec(&named(bad), &ctx()),
            Err(SpecInvalid::BadName),
            "`{bad}`"
        );
    }
    let v0 = StdioSpec {
        version: 0,
        ..spec()
    };
    assert_eq!(validate_spec(&v0, &ctx()), Err(SpecInvalid::BadVersion));
    for e in [Ecosystem::Npm, Ecosystem::Pypi, Ecosystem::Deno] {
        assert_eq!(e.name().parse::<Ecosystem>().unwrap(), e);
    }
    for i in [Isolation::PerUser, Isolation::PerSession, Isolation::Shared] {
        assert_eq!(i.name().parse::<Isolation>().unwrap(), i);
    }
}

fn resolved(pairs: &[(&str, &str)]) -> Resolved {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
        .collect()
}

fn declared(pairs: &[(&str, VarScope)]) -> Vec<McpVariable> {
    pairs
        .iter()
        .map(|(name, scope)| McpVariable {
            name: (*name).to_owned(),
            scope: *scope,
            secret: true,
            description: None,
            reference: None,
        })
        .collect()
}

fn values(map: &Resolved) -> BTreeMap<&str, &str> {
    map.iter().map(|(k, v)| (k.as_str(), v.expose())).collect()
}

#[test]
fn variable_merge_global_wins_and_only_declared_user_vars_count() {
    let decl = declared(&[
        ("A", VarScope::User),
        ("B", VarScope::User),
        ("C", VarScope::Global),
        ("D", VarScope::User),
        ("E", VarScope::User),
    ]);
    let global = resolved(&[("A", "g-a"), ("C", "g-c"), ("E", ""), ("UNDECLARED", "g-u")]);
    let user = resolved(&[
        ("A", "u-a"),
        ("B", "u-b"),
        ("C", "u-c"),
        ("D", ""),
        ("E", "u-e"),
        ("UNDECLARED", "u-u"),
        ("F", "u-f"),
    ]);
    let merged = merge(&global, &user, &decl);
    assert_eq!(
        values(&merged),
        BTreeMap::from([("A", "g-a"), ("B", "u-b"), ("C", "g-c"), ("E", "u-e")]),
        "global wins, user fills user-scoped gaps, global-scoped ignore users, empty is unset, undeclared dropped"
    );
    let demoted = declared(&[("B", VarScope::Global)]);
    assert!(
        merge(&global, &user, &demoted).is_empty(),
        "a variable no longer declared as user takes no user value"
    );
}

#[test]
fn unresolved_placeholder_is_never_sent() {
    let vars = resolved(&[
        ("TOKEN", "s3cret"),
        ("TENANT", "acme"),
        ("TRAP", "${TOKEN}"),
    ]);
    assert_eq!(
        interpolate("Bearer ${TOKEN}", &vars).unwrap().expose(),
        "Bearer s3cret"
    );
    assert_eq!(
        interpolate("${TENANT}/${TENANT}-${TOKEN}", &vars)
            .unwrap()
            .expose(),
        "acme/acme-s3cret"
    );
    assert_eq!(interpolate("plain", &vars).unwrap().expose(), "plain");
    assert_eq!(interpolate("", &vars).unwrap().expose(), "");
    assert_eq!(
        interpolate("${MISSING} ${TOKEN} ${ALSO} ${MISSING}", &vars).unwrap_err(),
        Missing {
            names: vec!["ALSO".into(), "MISSING".into()]
        }
    );

    let trap = interpolate("x ${TRAP}", &vars).unwrap();
    assert_eq!(
        trap.expose(),
        "x ${TOKEN}",
        "a substituted value is not expanded again"
    );
    assert!(
        has_unresolved(trap.expose()),
        "so the header must not be sent"
    );

    for text in ["${A}", "x${A}y", "${A}${B}", "$${A}", "${_a1}"] {
        assert!(has_unresolved(text), "`{text}`");
    }
    for text in [
        "", "plain", "${", "${}", "${A", "$A", "{A}", "${1A}", "${a-b}", "$ {A}",
    ] {
        assert!(!has_unresolved(text), "`{text}`");
    }
    assert_eq!(interpolate("${1A} ${", &vars).unwrap().expose(), "${1A} ${");
}

#[test]
fn variable_names_follow_identifier_rules() {
    for ok in ["A", "_a", "Abc_1", &"a".repeat(64)] {
        assert!(valid_name(ok), "`{ok}`");
    }
    for bad in ["", "1a", "a-b", "a b", "a.b", &"a".repeat(65), "é"] {
        assert!(!valid_name(bad), "`{bad}`");
    }
    for s in [VarScope::Global, VarScope::User] {
        assert_eq!(s.name().parse::<VarScope>().unwrap(), s);
    }
}
