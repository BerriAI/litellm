use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_yaml::Value;

use super::{at, check_config_env, check_config_passes, read_text, read_yaml, require_live};

const COMPOSE: &str = "deploy/compose/compose.yaml";
const ENV_EXAMPLE: &str = "deploy/compose/.env.example";
const GATEWAY_SERVICES: [&str; 2] = ["server", "db-init"];
const SECRET_VARIABLES: [&str; 4] = [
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

fn env_example_values() -> Vec<(String, String)> {
    read_text(ENV_EXAMPLE)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (key, value) = line.split_once('=').expect("KEY=VALUE line");
            (key.to_owned(), value.trim().to_owned())
        })
        .collect()
}

#[test]
fn env_example_has_no_usable_default_secrets() {
    let values = env_example_values();
    let compose = read_text(COMPOSE);
    for name in SECRET_VARIABLES {
        let (_, value) = values
            .iter()
            .find(|(key, _)| key == name)
            .unwrap_or_else(|| panic!("{ENV_EXAMPLE} does not list {name}"));
        let decoded = STANDARD.decode(value).map(|bytes| bytes.len()).ok();
        assert!(
            value.is_empty() || (value.len() < 16 && decoded != Some(32)),
            "{name} has a usable-looking default"
        );
        assert!(
            compose.contains(&format!("${{{name}:?")),
            "compose does not refuse an empty {name}"
        );
    }
    let kek = values
        .iter()
        .find(|(key, _)| key == "LITELLM_KEK_K1")
        .unwrap();
    assert_ne!(
        STANDARD.decode(&kek.1).map(|bytes| bytes.len()).ok(),
        Some(32)
    );
}

fn default_image(image: &str) -> Option<String> {
    let Some(inner) = image
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
    else {
        return Some(image.to_owned());
    };
    inner
        .split_once(":-")
        .map(|(_, default)| default.to_owned())
}

#[test]
fn images_are_not_latest() {
    let services = services();
    for (name, service) in services.as_mapping().unwrap() {
        let name = name.as_str().expect("service names are strings");
        let image = at(service, "image")
            .as_str()
            .expect("every service has an image");
        let Some(resolved) = default_image(image) else {
            assert!(image.contains(":?"), "{name}: unresolvable image `{image}`");
            continue;
        };
        let last = resolved.rsplit('/').next().unwrap();
        let pinned = resolved.contains("@sha256:");
        let tag = last.split_once(':').map(|(_, tag)| tag);
        assert!(
            pinned || tag.is_some_and(|tag| tag != "latest"),
            "{name}: `{resolved}` is neither a digest nor a fixed tag"
        );
    }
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

struct ComposeProject {
    env_file: PathBuf,
}

impl ComposeProject {
    fn docker(&self, args: &[&str]) -> std::process::Output {
        Command::new("docker")
            .args(["compose", "--project-directory", "deploy/compose"])
            .args(["-p", "litellm_rust_test", "--env-file"])
            .arg(&self.env_file)
            .args(args)
            .current_dir(super::repo_path("."))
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
    let env_file = litellm_test_suite::dist_dir("deploy_compose_live")
        .unwrap()
        .join("compose.env");
    std::fs::write(
        &env_file,
        format!(
            "LITELLM_IMAGE={}\nLITELLM_MASTER_KEY={}\nLITELLM_KEK_K1={}\nLITELLM_DRAIN_TOKEN={}\nPOSTGRES_PASSWORD={}\n",
            vars["LITELLM_TEST_SERVER_IMAGE"],
            secret("LITELLM_MASTER_KEY"),
            secret("LITELLM_KEK_K1"),
            secret("LITELLM_DRAIN_TOKEN"),
            hex::encode([5u8; 16]),
        ),
    )
    .unwrap();
    let project = ComposeProject { env_file };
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
