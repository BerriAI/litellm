use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use litellm_domain::secret_ref::SecretRef;
use serde_yaml::Value;

use super::{at, check_config_env, check_config_passes, read_text, read_yaml, require_live};

const COMPOSE: &str = "deploy/compose/compose.yaml";
const COMPOSE_README: &str = "deploy/compose/README.md";
const RETIRED_ENV_EXAMPLE: &str = "deploy/compose/.env.example";
const SECRETS_MOUNT: &str = "/run/secrets/";
/// The gateway image the stack names: the workspace version (Cargo.toml, Helm `appVersion`).
const GATEWAY_IMAGE: &str = "litellm-server:0.1.0";
/// The override the live case writes next to its copy of the stack to run the locally built image.
const OVERRIDE: &str = "override.yaml";
const GATEWAY_SERVICES: [&str; 2] = ["server", "db-init"];
/// Each bootstrap key that carries a secret and the Docker secret it must read.
const GATEWAY_SECRET_KEYS: [(&str, &str); 5] = [
    ("server.drain_token", "litellm_drain_token"),
    ("postgres.url", "litellm_pg_url"),
    ("postgres.listen_url", "litellm_pg_url"),
    ("kek.0.source", "litellm_kek_k1"),
    ("auth.master_key", "litellm_master_key"),
];
/// The environment variables that carried the secrets before they became files (ruling 54).
const RETIRED_SECRET_VARIABLES: [&str; 4] = [
    "LITELLM_MASTER_KEY",
    "LITELLM_KEK_K1",
    "LITELLM_DRAIN_TOKEN",
    "POSTGRES_PASSWORD",
];

fn services() -> Value {
    at(&read_yaml(COMPOSE), "services").clone()
}

#[test]
fn defaults_expose_only_the_gateway_port() {
    let services = services();
    let mapping = services.as_mapping().expect("services is a mapping");
    for (name, service) in mapping {
        let name = name.as_str().unwrap();
        let ports = at(service, "ports").as_sequence();
        if name != "server" {
            assert!(ports.is_none(), "{name} publishes ports");
            continue;
        }
        let ports = ports.expect("server publishes the gateway port");
        assert!(!ports.is_empty());
        for port in ports {
            let port = port.as_str().expect("ports are written as strings");
            assert_eq!(
                port.rsplit(':').next(),
                Some("4000"),
                "server publishes `{port}`"
            );
            assert!(
                port.starts_with("127.0.0.1:"),
                "server publishes `{port}` on every interface"
            );
        }
    }
}

#[test]
fn stop_grace_period_covers_the_documented_worst_case() {
    let compose = read_yaml(COMPOSE);
    let bootstrap = compose["configs"]["litellm.toml"]["content"]
        .as_str()
        .expect("the bootstrap is an inline config");
    let table: toml::Table = toml::from_str(bootstrap).unwrap();
    let seconds = |section: &str, key: &str| {
        super::parse_duration_seconds(table[section][key].as_str().expect(key))
    };
    let grace = seconds("server", "shutdown_grace");
    let drain = seconds("server", "drain_timeout");
    let close = table["postgres"]["pools"]["close_timeout"]
        .as_str()
        .map(super::parse_duration_seconds)
        .expect("postgres.pools.close_timeout");
    let stop = super::parse_duration_seconds(
        at(&compose, "services.server.stop_grace_period")
            .as_str()
            .expect("server sets stop_grace_period"),
    );
    assert!(stop >= super::worst_case_shutdown_seconds(grace, close, Some(drain)));
}

#[test]
fn server_is_readonly_nonroot_with_dropped_capabilities() {
    let services = services();
    for name in GATEWAY_SERVICES {
        let service = at(&services, name);
        assert_eq!(at(service, "read_only").as_bool(), Some(true), "{name}");
        let user = at(service, "user").as_str().expect("user is set");
        let uid: u32 = user.split(':').next().unwrap().parse().unwrap();
        assert_ne!(uid, 0, "{name} runs as root");
        let dropped = at(service, "cap_drop").as_sequence().unwrap();
        assert!(
            dropped.iter().any(|cap| cap.as_str() == Some("ALL")),
            "{name} keeps capabilities"
        );
        let options = at(service, "security_opt").as_sequence().unwrap();
        assert!(
            options
                .iter()
                .any(|opt| opt.as_str() == Some("no-new-privileges:true")),
            "{name} can gain privileges"
        );
    }
}

fn bootstrap_text(compose: &Value) -> &str {
    compose["configs"]["litellm.toml"]["content"]
        .as_str()
        .expect("the bootstrap is an inline config")
}

/// The value at a dotted `path` of the bootstrap TOML; a numeric segment indexes an array.
fn toml_at<'a>(table: &'a toml::Table, path: &str) -> &'a toml::Value {
    let mut segments = path.split('.');
    let first = segments.next().expect("a non-empty path");
    let start = table
        .get(first)
        .unwrap_or_else(|| panic!("bootstrap has no `{path}`"));
    segments.fold(start, |current, segment| {
        let next = match segment.parse::<usize>() {
            Ok(index) => current.get(index),
            Err(_) => current.get(segment),
        };
        next.unwrap_or_else(|| panic!("bootstrap has no `{path}`"))
    })
}

fn secret_names(list: &Value) -> Vec<&str> {
    list.as_sequence()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

#[test]
fn gateway_secrets_are_file_references_to_mounted_docker_secrets() {
    let compose = read_yaml(COMPOSE);
    let bootstrap = bootstrap_text(&compose);
    let table: toml::Table = toml::from_str(bootstrap).unwrap();
    let declared = at(&compose, "secrets")
        .as_mapping()
        .expect("compose declares top-level secrets");
    let services = services();
    for (key, secret) in GATEWAY_SECRET_KEYS {
        let reference = toml_at(&table, key)
            .as_str()
            .unwrap_or_else(|| panic!("`{key}` is not a string"));
        assert_eq!(
            reference,
            format!("secret://file{SECRETS_MOUNT}{secret}"),
            "{key}"
        );
        let parsed: SecretRef = reference.parse().unwrap();
        assert!(parsed.is_host_file(), "{key}");
        let file = at(&compose, &format!("secrets.{secret}.file"))
            .as_str()
            .unwrap_or_else(|| panic!("{secret} is not a file secret"));
        assert!(
            file.ends_with(&format!("/{secret}")),
            "{secret} reads `{file}`"
        );
        assert!(declared.contains_key(secret), "{secret} is not declared");
        for name in GATEWAY_SERVICES {
            assert!(
                secret_names(at(&services, &format!("{name}.secrets"))).contains(&secret),
                "{name} does not mount {secret}"
            );
        }
    }
    assert!(
        !bootstrap.contains("secret://env/"),
        "the bootstrap still reads a secret from the environment"
    );
}

#[test]
fn no_secret_reaches_a_container_through_the_environment() {
    let text = read_text(COMPOSE);
    for name in RETIRED_SECRET_VARIABLES {
        assert!(
            !text.contains(&format!("${{{name}")) && !text.contains(&format!("{name}:")),
            "compose still passes {name} through the environment"
        );
    }
    let services = services();
    for name in GATEWAY_SERVICES {
        assert!(
            at(&services, &format!("{name}.environment")).is_null(),
            "{name} has an environment"
        );
    }
    for (name, service) in services.as_mapping().unwrap() {
        let name = name.as_str().unwrap();
        let Some(environment) = at(service, "environment").as_mapping() else {
            continue;
        };
        for (key, value) in environment {
            let key = key.as_str().expect("environment keys are strings");
            if key.ends_with("_FILE") {
                let path = value.as_str().unwrap_or_default();
                assert!(path.starts_with(SECRETS_MOUNT), "{name}: {key}=`{path}`");
                continue;
            }
            assert!(
                !["PASSWORD", "SECRET", "TOKEN", "KEY"]
                    .iter()
                    .any(|word| key.contains(word)),
                "{name} passes {key} through the environment"
            );
        }
    }
    assert_eq!(
        at(&services, "postgres.environment.POSTGRES_PASSWORD_FILE").as_str(),
        Some("/run/secrets/postgres_password")
    );
    assert!(secret_names(at(&services, "postgres.secrets")).contains(&"postgres_password"));
}

#[test]
fn secret_files_are_generated_by_the_operator_and_never_checked_in() {
    let compose = read_yaml(COMPOSE);
    let declared = at(&compose, "secrets").as_mapping().unwrap();
    assert!(!declared.is_empty());
    for (name, secret) in declared {
        let name = name.as_str().unwrap();
        let file = at(secret, "file")
            .as_str()
            .unwrap_or_else(|| panic!("{name} is not a file"));
        assert_eq!(file, format!("./secrets/{name}"), "{name}");
    }
    // The secret files sit at a fixed path next to the compose file: no environment variable
    // chooses where a secret comes from.
    for line in read_text(COMPOSE).lines() {
        if line.contains("secrets/") || line.contains("secret://") || line.contains("_FILE:") {
            assert!(
                !line.contains("${"),
                "a secret path is interpolated: `{}`",
                line.trim()
            );
        }
    }
    assert!(
        read_text(".gitignore")
            .lines()
            .any(|line| line.trim() == "/deploy/compose/secrets/"),
        "the secrets directory is not git-ignored"
    );
    assert!(
        !super::repo_path(RETIRED_ENV_EXAMPLE).exists(),
        "{RETIRED_ENV_EXAMPLE} is back"
    );
    let readme = read_text(COMPOSE_README);
    assert!(!readme.contains(".env.example"), "{COMPOSE_README}");
    for (name, _) in declared {
        let name = name.as_str().unwrap();
        assert!(
            readme.contains(&format!("> secrets/{name}")),
            "{COMPOSE_README} does not say how to generate {name}"
        );
    }
}

#[test]
fn images_are_named_directly_and_pinned_to_exact_tags() {
    let services = services();
    for (name, service) in services.as_mapping().unwrap() {
        let name = name.as_str().expect("service names are strings");
        let image = at(service, "image")
            .as_str()
            .expect("every service has an image");
        let last = image.rsplit('/').next().unwrap();
        let pinned = image.contains("@sha256:");
        let tag = last.split_once(':').map(|(_, tag)| tag);
        assert!(
            pinned || tag.is_some_and(|tag| tag != "latest" && tag.contains('.')),
            "{name}: `{image}` is neither a digest nor an exact tag"
        );
    }
    assert_eq!(at(&services, "server.image").as_str(), Some(GATEWAY_IMAGE));
    assert_eq!(at(&services, "db-init.image").as_str(), Some(GATEWAY_IMAGE));
}

#[test]
fn server_waits_for_db_init_completion_and_db_init_has_no_restart() {
    let services = services();
    assert_eq!(
        at(&services, "server.depends_on.db-init.condition").as_str(),
        Some("service_completed_successfully")
    );
    assert_eq!(at(&services, "db-init.restart").as_str(), Some("no"));
    let command: Vec<&str> = at(&services, "db-init.command")
        .as_sequence()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(command.get(..2), Some(["db", "init"].as_slice()));
}

#[test]
fn bootstrap_config_in_compose_passes_check_config() {
    let compose = read_yaml(COMPOSE);
    let bootstrap = compose["configs"]["litellm.toml"]["content"]
        .as_str()
        .expect("the bootstrap is an inline config");
    check_config_passes("deploy_compose_bootstrap", bootstrap);
}

/// A copy of `deploy/compose` in a dist directory, with its `secrets/` written by the test, so the
/// fixed `./secrets` path of the compose file resolves without touching the repository.
struct ComposeProject {
    dir: PathBuf,
}

/// `docker compose` over the copied stack and the generated override: configuration comes only
/// from those two files, never from an env file.
fn compose_command(dir: &Path) -> Command {
    let mut command = Command::new("docker");
    command
        .args(["compose", "-f"])
        .arg(dir.join("compose.yaml"))
        .arg("-f")
        .arg(dir.join(OVERRIDE))
        .arg("--project-directory")
        .arg(dir)
        .args(["-p", "litellm_rust_test"]);
    command
}

#[test]
fn live_compose_command_reads_only_the_compose_and_override_files() {
    let dir = Path::new("/dist/test_suite/deploy_compose_live");
    let command = compose_command(dir);
    let args: Vec<&std::ffi::OsStr> = command.get_args().collect();
    assert!(
        !args.iter().any(|arg| arg
            .to_str()
            .is_some_and(|arg| arg.starts_with("--env-file"))),
        "{args:?}"
    );
    let files: Vec<&std::ffi::OsStr> = args
        .windows(2)
        .filter(|pair| pair[0] == "-f")
        .map(|pair| pair[1])
        .collect();
    assert_eq!(
        files,
        [
            dir.join("compose.yaml").as_os_str(),
            dir.join(OVERRIDE).as_os_str()
        ]
    );
}

impl ComposeProject {
    fn docker(&self, args: &[&str]) -> std::process::Output {
        compose_command(&self.dir)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }
}

impl Drop for ComposeProject {
    fn drop(&mut self) {
        self.docker(&["down", "--volumes", "--remove-orphans"]);
    }
}

fn ready_status() -> Option<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", 4000)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    stream
        .write_all(b"GET /health/ready HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    response.lines().next().map(str::to_owned)
}

#[test]
fn real_compose_up_serves_ready() {
    let test = "deploy::compose::real_compose_up_serves_ready";
    if !require_live(test, &["docker"], false) {
        return;
    }
    let Some(vars) =
        litellm_test_suite::live::require(test, &["LITELLM_TEST_SERVER_IMAGE"]).unwrap()
    else {
        return;
    };
    let secrets = check_config_env();
    let secret = |name: &str| {
        secrets
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.clone())
            .unwrap()
    };
    let dir = std::fs::canonicalize(litellm_test_suite::dist_dir("deploy_compose_live").unwrap())
        .unwrap();
    for name in ["compose.yaml", "otel-collector.yaml"] {
        std::fs::copy(
            super::repo_path(&format!("deploy/compose/{name}")),
            dir.join(name),
        )
        .unwrap();
    }
    let secrets_dir = dir.join("secrets");
    std::fs::create_dir(&secrets_dir).unwrap();
    let password = hex::encode([5u8; 16]);
    let files = [
        ("litellm_master_key", secret("LITELLM_MASTER_KEY")),
        ("litellm_kek_k1", secret("LITELLM_KEK_K1")),
        ("litellm_drain_token", secret("LITELLM_DRAIN_TOKEN")),
        ("postgres_password", password.clone()),
        (
            "litellm_pg_url",
            format!("postgres://litellm:{password}@postgres:5432/litellm"),
        ),
    ];
    for (name, value) in &files {
        let path = secrets_dir.join(name);
        std::fs::write(&path, format!("{value}\n")).unwrap();
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o444))
            .unwrap();
    }
    let image = &vars["LITELLM_TEST_SERVER_IMAGE"];
    std::fs::write(
        dir.join(OVERRIDE),
        format!(
            "services:\n  db-init:\n    image: \"{image}\"\n  server:\n    image: \"{image}\"\n"
        ),
    )
    .unwrap();
    let project = ComposeProject { dir };
    let rendered = project.docker(&["config"]);
    assert!(rendered.status.success(), "compose config failed");
    let rendered = String::from_utf8_lossy(&rendered.stdout);
    for (name, value) in &files {
        assert!(
            !rendered.contains(value.as_str()),
            "compose config shows {name}"
        );
    }
    let up = project.docker(&["up", "--detach", "--wait", "--wait-timeout", "180"]);
    assert!(
        up.status.success(),
        "compose up failed: {}",
        String::from_utf8_lossy(&up.stderr)
    );
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        let status = ready_status();
        if status.as_deref().is_some_and(|line| line.contains(" 200")) || Instant::now() > deadline
        {
            break status;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    assert!(
        status.as_deref().is_some_and(|line| line.contains(" 200")),
        "/health/ready answered {status:?}"
    );
}
