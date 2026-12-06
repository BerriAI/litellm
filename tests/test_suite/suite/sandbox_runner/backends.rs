//! Hardened container manifests, the egress proxy and the gateway client (plan P7 Tasks 33, 35,
//! 36), the start refusal of the Docker and Kubernetes backends, and the live cases of container
//! creation (G18, G19) and of the Linux rlimits of the `exec-limited` helper (plan OD-3).

use std::net::IpAddr;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use ed25519_dalek::pkcs8::EncodePrivateKey;
use litellm_domain::ids::{InstanceId, McpStdioSpecId};
use litellm_domain::mcp::stdio::{EgressTarget, ImageRef, Isolation, Runtime};
use litellm_domain::sandbox::egress::EgressPolicy;
use litellm_domain::sandbox::token::{RequestClaims, instance_key_digest};
use litellm_domain::sandbox::wire::WireSpec;
use litellm_infra_sandbox_client::client::{ClientConfig, SandboxClient, SpecResolver};
use litellm_infra_sandbox_client::token::sign_request_token;
use litellm_ports::sandbox::{EnsureRequest, Purpose, RunnerError, SandboxRunner, SpecRef};
use litellm_sandbox_runner::backend::docker::{DockerPolicy, check_image, container_body};
use litellm_sandbox_runner::backend::kubernetes::{
    KubernetesPolicy, network_policy_manifest, pod_manifest, secret_manifest,
};
use litellm_sandbox_runner::backend::limits_helper::{LimitArgs, SUBCOMMAND, limit_flags};
use litellm_sandbox_runner::egress::serve_proxy;
use litellm_sandbox_runner::token::{JtiCache, RequestToken, TokenError};
use litellm_test_suite::live;
use litellm_test_suite::runner_harness::{
    RigOptions, RunnerRig, fixture_spec, image_spec, instance_key,
};
use litellm_util::envelope::{EnvelopeKey, open, seal};
use litellm_util::jws::{KeySet, SigningKey};
use litellm_util::secret::SecretValue;
use rsa::pkcs8::{EncodePublicKey, LineEnding};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::binary::binary;

const DIGEST: &str = "registry.example.com/team/server@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn docker_policy() -> DockerPolicy {
    DockerPolicy {
        network: "sandbox-egress".to_owned(),
        user: "65532:65532".to_owned(),
        allowed_registries: vec!["registry.example.com".to_owned()],
        package_base_image: Some(DIGEST.to_owned()),
        package_mirrors: vec!["https://mirror.example.com/npm".to_owned()],
        egress_proxy: Some("http://runner-egress:3128".to_owned()),
    }
}

fn k8s_policy() -> KubernetesPolicy {
    KubernetesPolicy {
        namespace: "sandboxes".to_owned(),
        allowed_registries: vec!["registry.example.com".to_owned()],
        package_base_image: Some(DIGEST.to_owned()),
    }
}

fn env_of(pairs: &[(&str, &str)]) -> Vec<(String, SecretValue)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
        .collect()
}

#[test]
fn docker_host_config_generation_is_hardened() {
    let instance = InstanceId::new(Ulid::new());
    let spec = image_spec(DIGEST);
    let body = container_body(
        instance,
        &spec,
        &env_of(&[("TOKEN", "abc")]),
        &docker_policy(),
    )
    .unwrap();
    let host = &body["HostConfig"];
    assert_eq!(host["CapDrop"], json!(["ALL"]));
    assert_eq!(host["ReadonlyRootfs"], true);
    assert_eq!(host["Privileged"], false);
    assert_eq!(host["SecurityOpt"], json!(["no-new-privileges:true"]));
    assert_eq!(
        host["NetworkMode"], "none",
        "no egress targets means no network"
    );
    assert_eq!(body["NetworkDisabled"], true);
    assert_eq!(body["User"], "65532:65532");
    assert_eq!(host["Memory"], 512u64 * 1024 * 1024);
    assert_eq!(host["PidsLimit"], 4096);
    assert_eq!(host["NanoCpus"], 500_000_000u64);
    assert_eq!(body["Env"], json!(["TOKEN=abc"]));
    let text = body.to_string();
    for forbidden in [
        "docker.sock",
        "\"Binds\"",
        "\"Mounts\"",
        "\"host\"",
        "\"Devices\"",
    ] {
        assert!(!text.contains(forbidden), "{forbidden}");
    }

    let mut with_egress = image_spec(DIGEST);
    with_egress.egress = vec![EgressTarget {
        host: "example.com".to_owned(),
        port: 443,
    }];
    let proxied = container_body(instance, &with_egress, &[], &docker_policy()).unwrap();
    assert_eq!(proxied["HostConfig"]["NetworkMode"], "sandbox-egress");
    let proxy_env = proxied["Env"].to_string();
    assert!(proxy_env.contains("HTTPS_PROXY=http://runner-egress:3128"));
}

#[test]
fn docker_image_from_other_registry_or_package_without_mirror_is_rejected() {
    let instance = InstanceId::new(Ulid::new());
    let foreign =
        ImageRef::parse(&DIGEST.replace("registry.example.com", "evil.example.org")).unwrap();
    assert!(check_image(&foreign, &docker_policy().allowed_registries).is_err());
    assert!(
        ImageRef::parse("registry.example.com/team/server:latest").is_none(),
        "a tag is not an identity"
    );
    let package = fixture_spec(Isolation::Shared, &[], Vec::new());
    assert!(matches!(package.runtime, Runtime::Package { .. }));
    let mut no_mirror = docker_policy();
    no_mirror.package_mirrors.clear();
    assert!(container_body(instance, &package, &[], &no_mirror).is_err());
    let mut no_base = docker_policy();
    no_base.package_base_image = None;
    assert!(container_body(instance, &package, &[], &no_base).is_err());
    let with_mirror = container_body(instance, &package, &[], &docker_policy()).unwrap();
    assert!(
        with_mirror["Env"]
            .to_string()
            .contains("NPM_CONFIG_REGISTRY=https://mirror.example.com/npm")
    );
}

#[test]
fn kubernetes_pod_spec_generation_is_hardened() {
    let instance = InstanceId::new(Ulid::new());
    let pod = pod_manifest(instance, &image_spec(DIGEST), &k8s_policy()).unwrap();
    let spec = &pod["spec"];
    assert_eq!(spec["automountServiceAccountToken"], false);
    assert_eq!(spec["hostNetwork"], false);
    assert_eq!(spec["hostPID"], false);
    assert_eq!(spec["securityContext"]["runAsNonRoot"], true);
    assert_eq!(
        spec["securityContext"]["seccompProfile"]["type"],
        "RuntimeDefault"
    );
    let container = &spec["containers"][0];
    assert_eq!(container["securityContext"]["readOnlyRootFilesystem"], true);
    assert_eq!(
        container["securityContext"]["allowPrivilegeEscalation"],
        false
    );
    assert_eq!(
        container["securityContext"]["capabilities"]["drop"],
        json!(["ALL"])
    );
    assert_eq!(container["resources"]["limits"]["memory"], "512Mi");
    assert!(container["resources"]["limits"]["ephemeral-storage"].is_string());
    let text = pod.to_string();
    for forbidden in ["hostPath", "\"privileged\":true", "USER_SECRET"] {
        assert!(!text.contains(forbidden), "{forbidden}");
    }

    let secret = secret_manifest(
        instance,
        &env_of(&[("USER_SECRET", "value")]),
        &k8s_policy(),
    );
    assert_eq!(secret["stringData"]["USER_SECRET"], "value");
    assert_eq!(
        container["envFrom"][0]["secretRef"]["name"], secret["metadata"]["name"],
        "secrets reach the pod through a Secret, never the pod manifest"
    );
}

#[test]
fn kubernetes_network_policy_is_default_deny_and_drops_metadata_and_cluster_addresses() {
    let instance = InstanceId::new(Ulid::new());
    let resolved: Vec<(IpAddr, u16)> = vec![
        ("93.184.216.34".parse().unwrap(), 443),
        ("169.254.169.254".parse().unwrap(), 80),
        ("10.96.0.10".parse().unwrap(), 53),
        ("127.0.0.1".parse().unwrap(), 8080),
    ];
    let policy = network_policy_manifest(instance, &resolved, &k8s_policy());
    assert_eq!(policy["spec"]["policyTypes"], json!(["Ingress", "Egress"]));
    assert_eq!(policy["spec"]["ingress"], json!([]));
    let egress = policy["spec"]["egress"].as_array().unwrap();
    assert_eq!(egress.len(), 1, "only the public address stays");
    assert_eq!(egress[0]["to"][0]["ipBlock"]["cidr"], "93.184.216.34/32");
    assert_eq!(egress[0]["ports"][0]["port"], 443);
    let none = network_policy_manifest(instance, &[], &k8s_policy());
    assert_eq!(
        none["spec"]["egress"],
        json!([]),
        "no targets means deny all"
    );
}

/// [用户裁定 2026-12-06：ruling 95] The Docker and Kubernetes backends are waived for this launch:
/// a runner configured with either one refuses to start (fail closed), never runs a nominal one.
#[tokio::test(flavor = "multi_thread")]
async fn docker_and_kubernetes_backends_are_refused_at_start() {
    for (case, backend) in [
        ("sbx_refused_docker", "docker"),
        ("sbx_refused_kubernetes", "kubernetes"),
    ] {
        let options = RigOptions {
            backend,
            ..RigOptions::default()
        };
        match RunnerRig::start(case, options).await {
            Ok(rig) => {
                rig.stop().await;
                panic!("the runner started with the `{backend}` backend");
            }
            Err(error) => {
                let refusal = format!("the backend `{backend}` is not available in this build");
                assert!(error.to_string().contains(&refusal), "{backend}: {error}");
            }
        }
    }
}

/// The live cases of the waived backends (register G18 Docker, G19 Kubernetes; ruling 95). They
/// skip without their environment (`local`) and fail without it in `release`. With it they fail on
/// the waiver: the runner refuses the backend at start, and the container assertions are written
/// together with the backend (follow-up task D8 of the 2026-12-06 audit), never before it.
fn waived_backend_case(test: &str, variable: &str, backend: &str) {
    if live::require(test, &[variable]).unwrap().is_none() {
        return;
    }
    panic!(
        "{test}: the {backend} sandbox backend is waived for launch (ruling 95) and refused at \
         start; follow-up task D8 builds it together with this case's assertions"
    );
}

#[test]
fn docker_container_has_limits_readonly_rootfs_no_caps_and_no_new_privileges() {
    waived_backend_case(
        "sandbox_runner::backends::docker_container_has_limits_readonly_rootfs_no_caps_and_no_new_privileges",
        "LITELLM_TEST_DOCKER",
        "docker",
    );
}

#[test]
fn docker_egress_default_denies_and_allowlist_connect_works_and_metadata_is_blocked() {
    waived_backend_case(
        "sandbox_runner::backends::docker_egress_default_denies_and_allowlist_connect_works_and_metadata_is_blocked",
        "LITELLM_TEST_DOCKER",
        "docker",
    );
}

#[test]
fn kubernetes_pod_security_context_and_network_policy_are_applied() {
    waived_backend_case(
        "sandbox_runner::backends::kubernetes_pod_security_context_and_network_policy_are_applied",
        "LITELLM_TEST_K8S_KUBECONFIG",
        "kubernetes",
    );
}

#[test]
fn kubernetes_egress_blocks_metadata_and_cluster_services_even_if_listed() {
    waived_backend_case(
        "sandbox_runner::backends::kubernetes_egress_blocks_metadata_and_cluster_services_even_if_listed",
        "LITELLM_TEST_K8S_KUBECONFIG",
        "kubernetes",
    );
}

const MIB: u64 = 1024 * 1024;

/// The soft and hard value of the `/proc/self/limits` row that starts with `row`.
fn proc_limit(limits: &str, row: &str) -> (String, String) {
    let rest = limits
        .lines()
        .find_map(|line| line.strip_prefix(row))
        .unwrap_or_else(|| panic!("no `{row}` row in:\n{limits}"));
    let mut fields = rest.split_whitespace();
    let soft = fields.next().unwrap_or_default().to_owned();
    let hard = fields.next().unwrap_or_default().to_owned();
    (soft, hard)
}

/// Plan OD-3: the `exec-limited` helper sets `RLIMIT_AS` and `RLIMIT_NPROC` on Linux only, so on
/// any other host the case records a skip in `local` mode and fails in `release`, never counting
/// as passed. On Linux the program the helper replaces itself with carries every limit in the
/// kernel's own table, and an address space below what a program maps keeps it from running.
#[test]
fn resource_limits_are_enforced_on_linux() {
    let test = "sandbox_runner::backends::resource_limits_are_enforced_on_linux";
    let missing: &[&str] = if cfg!(target_os = "linux") {
        &[]
    } else {
        &["a Linux host"]
    };
    if !live::evaluate(
        live::mode().unwrap(),
        test,
        missing,
        live::skip_log().unwrap(),
    )
    .unwrap()
    {
        return;
    }
    let runner = binary();
    assert!(
        runner.exists(),
        "build the runner first: cargo build --release -p litellm-sandbox-runner --bin sandbox-runner ({})",
        runner.display()
    );
    // A process limit above what the test account already runs: execve refuses an account that is
    // over its RLIMIT_NPROC.
    let limits = LimitArgs {
        cpu_secs: 7,
        address_space_bytes: 512 * MIB,
        nproc: 4096,
        nofile: 96,
        fsize_bytes: 2 * MIB,
    };
    let run = |limits: &LimitArgs| {
        Command::new(&runner)
            .arg(SUBCOMMAND)
            .args(limit_flags(limits))
            .args(["--", "/bin/cat", "/proc/self/limits"])
            .output()
            .unwrap()
    };
    let read = run(&limits);
    assert!(
        read.status.success(),
        "{}",
        String::from_utf8_lossy(&read.stderr)
    );
    let table = String::from_utf8_lossy(&read.stdout);
    for (row, value) in [
        ("Max cpu time", 7),
        ("Max file size", 2 * MIB),
        ("Max processes", 4096),
        ("Max open files", 96),
        ("Max address space", 512 * MIB),
    ] {
        let expected = value.to_string();
        assert_eq!(
            proc_limit(&table, row),
            (expected.clone(), expected),
            "{row}"
        );
    }
    let starved = run(&LimitArgs {
        address_space_bytes: MIB,
        ..limits
    });
    assert!(
        !starved.status.success(),
        "a 1 MiB address space must keep /bin/cat from running"
    );
}

async fn connect_via(proxy: std::net::SocketAddr, authority: &str) -> String {
    let mut stream = TcpStream::connect(proxy).await.unwrap();
    let request = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut reply = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(15), stream.read_to_end(&mut reply)).await;
    assert!(read.is_ok(), "the proxy must answer");
    String::from_utf8_lossy(&reply)
        .lines()
        .next()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn egress_proxy_connect_allowlist_is_exact_host_and_port() {
    let policy = Arc::new(EgressPolicy::new(
        &[
            EgressTarget {
                host: "allowed.invalid".to_owned(),
                port: 443,
            },
            EgressTarget {
                host: "127.0.0.1".to_owned(),
                port: 9,
            },
        ],
        &[],
    ));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = CancellationToken::new();
    let task = tokio::spawn(serve_proxy(listener, policy, stop.clone()));

    let allowed_but_unresolvable = connect_via(addr, "allowed.invalid:443").await;
    assert!(
        allowed_but_unresolvable.contains("502"),
        "{allowed_but_unresolvable}"
    );
    for refused in [
        "allowed.invalid:8443",
        "other.invalid:443",
        "allowed.invalid.evil.test:443",
        "127.0.0.1:9",
        "169.254.169.254:80",
    ] {
        let line = connect_via(addr, refused).await;
        assert!(line.contains("403"), "{refused}: {line}");
    }
    let malformed = connect_via(addr, "no-port").await;
    assert!(malformed.contains("400"), "{malformed}");
    stop.cancel();
    task.await.unwrap();
}

fn signing_pair() -> (SigningKey, KeySet) {
    let mut seed = [0u8; 32];
    rsa::rand_core::RngCore::fill_bytes(&mut rsa::rand_core::OsRng, &mut seed);
    let key = ed25519_dalek::SigningKey::from_bytes(&seed);
    let pem = key.to_pkcs8_pem(LineEnding::LF).unwrap();
    let jwks = json!({ "keys": [{
        "kty": "OKP", "crv": "Ed25519", "kid": "k1", "use": "sig", "alg": "EdDSA",
        "x": base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, key.verifying_key().to_bytes()),
    }] });
    (
        SigningKey::from_pem(&pem).unwrap(),
        KeySet::parse(jwks.to_string().as_bytes()).unwrap(),
    )
}

#[test]
fn token_signing_roundtrip_with_runner_verification() {
    let (signer, keys) = signing_pair();
    let key = instance_key("shared", 1, 1);
    let now = jiff::Timestamp::now().as_second();
    let claims = RequestClaims {
        org: litellm_domain::ids::OrgId::new(Ulid::new()),
        server_id: key.server,
        spec_version: 1,
        instance_key: instance_key_digest(&key),
        purpose: "tool_call".to_owned(),
        jti: Ulid::new().to_string(),
        issued_at: now,
        expires_at: now + 30,
    };
    let token = sign_request_token(&signer, Some("k1"), &claims).unwrap();
    let cache = JtiCache::new();
    assert_eq!(
        RequestToken::verify(&keys, token.expose(), now, &cache).unwrap(),
        claims
    );
    assert_eq!(
        RequestToken::verify(&keys, token.expose(), now, &cache).unwrap_err(),
        TokenError::Replayed
    );
    let (head, signature) = token.expose().rsplit_once('.').unwrap();
    let mut chars: Vec<char> = signature.chars().collect();
    chars[10] = if chars[10] == 'A' { 'B' } else { 'A' };
    let forged = format!("{head}.{}", chars.into_iter().collect::<String>());
    assert_eq!(
        RequestToken::verify(&keys, &forged, now, &JtiCache::new()).unwrap_err(),
        TokenError::Signature
    );
    let (other_signer, _) = signing_pair();
    let foreign = sign_request_token(&other_signer, Some("k1"), &claims).unwrap();
    assert_eq!(
        RequestToken::verify(&keys, foreign.expose(), now, &JtiCache::new()).unwrap_err(),
        TokenError::Signature,
        "only the gateway keys verify"
    );
}

#[test]
fn envelope_opens_only_with_the_matching_key_and_associated_data() {
    let private = rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048).unwrap();
    let public_pem = private
        .to_public_key()
        .to_public_key_pem(LineEnding::LF)
        .unwrap();
    let private_pem = private.to_pkcs8_pem(LineEnding::LF).unwrap();
    let key = EnvelopeKey::from_pem(&private_pem).unwrap();
    let sealed = seal(
        &public_pem,
        b"instance-a",
        &env_of(&[("A", "1"), ("B", "2")]),
    )
    .unwrap();
    let opened = open(&key, b"instance-a", &sealed).unwrap();
    let names: Vec<&str> = opened.entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["A", "B"]);
    assert!(
        open(&key, b"instance-b", &sealed).is_err(),
        "another instance cannot reuse it"
    );
    let mut tampered = sealed.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    assert!(open(&key, b"instance-a", &tampered).is_err());
    let again = seal(
        &public_pem,
        b"instance-a",
        &env_of(&[("A", "1"), ("B", "2")]),
    )
    .unwrap();
    assert_ne!(sealed, again, "every envelope is fresh");
    assert!(!String::from_utf8_lossy(&sealed).contains("\"A\""));
}

struct FixedSpec(WireSpec);

impl SpecResolver for FixedSpec {
    fn resolve(
        &self,
        _spec: SpecRef,
    ) -> futures_util::future::BoxFuture<'_, Result<WireSpec, RunnerError>> {
        Box::pin(async move { Ok(self.0.clone()) })
    }
}

pub(super) fn client_for(rig: &RunnerRig, base: &str, spec: WireSpec) -> SandboxClient {
    SandboxClient::new(
        ClientConfig {
            base_url: url::Url::parse(base).unwrap(),
            runner_ca_pem: rig.pki.ca_pem.clone().into_bytes(),
            identity_cert_pem: rig.pki.gateway.cert_pem.clone().into_bytes(),
            identity_key_pem: SecretValue::new(rig.pki.gateway.key_pem.clone()),
            signing_key: SigningKey::from_pem(&signing_pem(rig)).unwrap(),
            kid: Some("gw1".to_owned()),
            envelope_public_key_pem: rig.envelope_public_pem.clone(),
            timeout: Duration::from_secs(15),
        },
        Arc::new(FixedSpec(spec)),
    )
    .unwrap()
}

fn signing_pem(rig: &RunnerRig) -> String {
    std::fs::read_to_string(rig.dir.join("gateway-signing.pem")).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn client_ensure_list_bridge_delete_roundtrip_and_error_mapping() {
    let rig = RunnerRig::start(
        "sbx_client",
        RigOptions {
            per_org: 1,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    let wire = WireSpec::from_spec(&spec, &std::collections::BTreeMap::new());
    let client = client_for(&rig, &rig.base, wire.clone());
    let key = instance_key("shared", 1, 30);
    let request = |key: &litellm_domain::sandbox::spec::InstanceKey, sealed| EnsureRequest {
        key: key.clone(),
        spec: SpecRef {
            spec_id: McpStdioSpecId::new(Ulid::new()),
            version: 1,
        },
        secrets: sealed,
        org: rig.org,
        purpose: Purpose::ToolCall,
    };
    let sealed = client.seal(&key, &[]).unwrap();
    let ensured = client.ensure(&request(&key, sealed)).await.unwrap();
    assert!(ensured.bridge_url.path().ends_with("/mcp"));
    let listed = client.list_instances(Some(rig.org)).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].instance_id, ensured.instance_id);
    let endpoint = client.bridge_client(&ensured.instance_id).await.unwrap();
    assert_eq!(endpoint.url, ensured.bridge_url);
    assert!(!format!("{endpoint:?}").contains(endpoint.token.expose()));

    let second_key = instance_key("shared", 1, 31);
    let sealed = client.seal(&second_key, &[]).unwrap();
    match client.ensure(&request(&second_key, sealed)).await {
        Err(RunnerError::QuotaExceeded { retry_after }) => {
            assert_eq!(retry_after, Duration::from_secs(7));
        }
        other => panic!("expected quota error, got {other:?}"),
    }
    let restarted = client_for(&rig, &rig.base, wire.clone());
    assert!(
        restarted
            .delete_instance(&ensured.instance_id)
            .await
            .is_err(),
        "a client that never saw the instance cannot name its key"
    );
    restarted.list_instances(Some(rig.org)).await.unwrap();
    restarted
        .delete_instance(&ensured.instance_id)
        .await
        .unwrap();
    assert!(client.delete_instance(&ensured.instance_id).await.is_err());

    let down = client_for(&rig, "https://127.0.0.1:9", wire);
    let sealed = down.seal(&key, &[]).unwrap();
    assert_eq!(
        down.ensure(&request(&key, sealed)).await.unwrap_err(),
        RunnerError::Unavailable,
        "an unreachable runner is unavailable, never executed in process"
    );
    rig.stop().await;
}
