#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
//! A sandbox runner started in the test process with a real PostgreSQL schema, a private CA and
//! real mutual TLS (plan P7 Task 33).

use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use ed25519_dalek::pkcs8::EncodePrivateKey;
use litellm_domain::ids::{McpServerId, OrgId, UserId};
use litellm_domain::mcp::stdio::{
    EgressTarget, ImageRef, Isolation, Resources, Runtime, StdioSpec,
};
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_domain::sandbox::token::{RequestClaims, instance_key_digest};
use litellm_domain::sandbox::wire::{EnsureBody, WireKey, WireSpec};
use litellm_infra_sandbox_client::token::sign_request_token;
use litellm_sandbox_runner::config::RunnerConfig;
use litellm_sandbox_runner::server::{RunnerHandle, start};
use litellm_util::envelope::seal;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use rcgen::{
    BasicConstraints, CertificateParams, CertifiedIssuer, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    KeyUsagePurpose, SanType,
};
use rsa::pkcs8::{EncodePublicKey, LineEnding};
use serde_json::Value;
use ulid::Ulid;

use crate::pg::TestDb;
use crate::{SupportError, dist_dir};

pub const GATEWAY_SAN: &str = "spiffe://litellm.test/gateway";
pub const OTHER_SAN: &str = "spiffe://litellm.test/intruder";
/// The scripted stand-in for the harness CLIs (`fake_harness_cli`), next to this test executable.
pub fn fake_harness_cli() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent()
        .and_then(Path::parent)
        .map(|dir| dir.join("fake_harness_cli"))
        .unwrap_or_default()
}

/// Installs the stand-in as `name` in `bin` with `script` and resets its invocation count.
pub fn install_fake_cli(bin: &Path, name: &str, script: &Value) {
    std::fs::copy(fake_harness_cli(), bin.join(name)).unwrap();
    std::fs::write(bin.join(format!("{name}.script.json")), script.to_string()).unwrap();
    std::fs::remove_file(bin.join(format!("{name}.count"))).ok();
}

pub fn fixture() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent()
        .and_then(std::path::Path::parent)
        .map(|dir| dir.join("stdio_mcp_fixture"))
        .unwrap_or_default()
        .display()
        .to_string()
}

pub struct Leaf {
    pub cert_pem: String,
    pub key_pem: String,
}

pub struct Pki {
    pub ca_pem: String,
    pub server: Leaf,
    pub gateway: Leaf,
    pub wrong_san: Leaf,
    pub foreign_ca: Leaf,
}

fn leaf(
    ca: &CertifiedIssuer<'_, KeyPair>,
    sans: Vec<SanType>,
    eku: ExtendedKeyUsagePurpose,
) -> Result<Leaf, SupportError> {
    let fail = |e: rcgen::Error| SupportError::Fixture(e.to_string());
    let key = KeyPair::generate().map_err(fail)?;
    let mut params = CertificateParams::new(Vec::<String>::new()).map_err(fail)?;
    params.subject_alt_names = sans;
    params.extended_key_usages = vec![eku];
    let cert = params.signed_by(&key, ca).map_err(fail)?;
    Ok(Leaf {
        cert_pem: cert.pem(),
        key_pem: key.serialize_pem(),
    })
}

fn authority() -> Result<CertifiedIssuer<'static, KeyPair>, SupportError> {
    let fail = |e: rcgen::Error| SupportError::Fixture(e.to_string());
    let key = KeyPair::generate().map_err(fail)?;
    let mut params = CertificateParams::new(Vec::<String>::new()).map_err(fail)?;
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    CertifiedIssuer::self_signed(params, key).map_err(fail)
}

fn uri(text: &str) -> Result<SanType, SupportError> {
    text.to_owned()
        .try_into()
        .map(SanType::URI)
        .map_err(|e| SupportError::Fixture(e.to_string()))
}

impl Pki {
    pub fn generate() -> Result<Pki, SupportError> {
        let ca = authority()?;
        let foreign = authority()?;
        let loopback = SanType::IpAddress(std::net::IpAddr::from([127, 0, 0, 1]));
        Ok(Pki {
            ca_pem: ca.pem(),
            server: leaf(&ca, vec![loopback], ExtendedKeyUsagePurpose::ServerAuth)?,
            gateway: leaf(
                &ca,
                vec![uri(GATEWAY_SAN)?],
                ExtendedKeyUsagePurpose::ClientAuth,
            )?,
            wrong_san: leaf(
                &ca,
                vec![uri(OTHER_SAN)?],
                ExtendedKeyUsagePurpose::ClientAuth,
            )?,
            foreign_ca: leaf(
                &foreign,
                vec![uri(GATEWAY_SAN)?],
                ExtendedKeyUsagePurpose::ClientAuth,
            )?,
        })
    }

    pub fn client(&self, identity: Option<&Leaf>) -> reqwest::Client {
        let ca = reqwest::Certificate::from_pem(self.ca_pem.as_bytes()).unwrap();
        let mut builder = reqwest::Client::builder()
            .use_rustls_tls()
            .tls_built_in_root_certs(false)
            .add_root_certificate(ca)
            .timeout(Duration::from_secs(20));
        if let Some(leaf) = identity {
            let pem = format!("{}\n{}", leaf.cert_pem, leaf.key_pem);
            builder = builder.identity(reqwest::Identity::from_pem(pem.as_bytes()).unwrap());
        }
        builder.build().unwrap()
    }
}

#[derive(Clone)]
pub struct RigOptions {
    pub per_org: u32,
    pub per_user: u32,
    pub platform: u32,
    pub max_frame_bytes: usize,
    pub allow_unenforced_egress: bool,
    pub environment: &'static str,
    pub backend: &'static str,
    pub extra: String,
}

impl Default for RigOptions {
    fn default() -> RigOptions {
        RigOptions {
            per_org: 50,
            per_user: 50,
            platform: 200,
            max_frame_bytes: 1024 * 1024,
            allow_unenforced_egress: false,
            environment: "development",
            backend: "local",
            extra: String::new(),
        }
    }
}

pub struct RunnerRig {
    pub handle: Option<RunnerHandle>,
    pub db: TestDb,
    pub pki: Pki,
    pub dir: PathBuf,
    pub work_root: PathBuf,
    pub base: String,
    pub http: reqwest::Client,
    pub signing: SigningKey,
    pub envelope_public_pem: String,
    pub org: OrgId,
}

pub fn config_text(opts: &RigOptions, dir: &std::path::Path, db_url: &str, listen: &str) -> String {
    format!(
        r#"environment = "{env}"
listen = "{listen}"
public_base_url = "https://127.0.0.1"
database_url = "{db_url}"
holder = "runner-test"
gateway_keys_path = "{dir}/gateway-keys.json"
envelope_key_path = "{dir}/envelope-key.pem"
backend = "{backend}"
max_frame_bytes = {frame}
allowed_registries = ["registry.example.com"]
allowed_commands = ["stdio_mcp_fixture"]

[tls]
server_cert_path = "{dir}/server.pem"
server_key_path = "{dir}/server-key.pem"
client_ca_path = "{dir}/ca.pem"
allowed_client_sans = ["{san}"]

[quotas]
per_org = {per_org}
per_user = {per_user}
platform = {platform}
retry_after_secs = 7

[limits]
max_cpu_millis = 4000
max_memory_mib = 2048
max_pids = 8192
max_tmp_disk_mib = 1024
max_lifetime_secs = 3600
max_idle_ttl_secs = 3600

[local]
work_root = "{dir}/work"
command_dirs = ["{fixture_dir}"]
helper_path = "{fixture}"
allow_unenforced_egress = {unenforced}
{extra}
"#,
        env = opts.environment,
        backend = opts.backend,
        dir = dir.display(),
        frame = opts.max_frame_bytes,
        san = GATEWAY_SAN,
        per_org = opts.per_org,
        per_user = opts.per_user,
        platform = opts.platform,
        fixture = fixture(),
        fixture_dir = std::path::Path::new(&fixture())
            .parent()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        unenforced = opts.allow_unenforced_egress,
        extra = opts.extra,
    )
}

impl RunnerRig {
    pub async fn start(case: &str, opts: RigOptions) -> Result<RunnerRig, SupportError> {
        let dir = dist_dir(case)?;
        let pki = Pki::generate()?;
        let db = TestDb::fresh(case)?;
        let seed: [u8; 32] = rand_bytes();
        let ed = ed25519_dalek::SigningKey::from_bytes(&seed);
        let ed_pem = ed
            .to_pkcs8_pem(rsa::pkcs8::LineEnding::LF)
            .map_err(|e| SupportError::Fixture(e.to_string()))?;
        let signing = SigningKey::from_pem(&ed_pem)
            .ok_or_else(|| SupportError::Fixture("signing key".to_owned()))?;
        let jwks = serde_json::json!({ "keys": [{
            "kty": "OKP", "crv": "Ed25519", "kid": "gw1", "use": "sig", "alg": "EdDSA",
            "x": URL_SAFE_NO_PAD.encode(ed.verifying_key().to_bytes()),
        }] });
        let rsa_key = rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048)
            .map_err(|e| SupportError::Fixture(e.to_string()))?;
        let envelope_public_pem = rsa_key
            .to_public_key()
            .to_public_key_pem(LineEnding::LF)
            .map_err(|e| SupportError::Fixture(e.to_string()))?;
        let envelope_private = rsa::pkcs8::EncodePrivateKey::to_pkcs8_pem(&rsa_key, LineEnding::LF)
            .map_err(|e| SupportError::Fixture(e.to_string()))?;
        for (name, content) in [
            ("gateway-keys.json", jwks.to_string()),
            ("gateway-signing.pem", ed_pem.to_string()),
            ("envelope-key.pem", envelope_private.to_string()),
            ("server.pem", pki.server.cert_pem.clone()),
            ("server-key.pem", pki.server.key_pem.clone()),
            ("ca.pem", pki.ca_pem.clone()),
        ] {
            std::fs::write(dir.join(name), content)?;
        }
        let text = config_text(&opts, &dir, &db.url(), "127.0.0.1:0");
        let config =
            RunnerConfig::parse(&text).map_err(|e| SupportError::Fixture(e.to_string()))?;
        let handle = start(config)
            .await
            .map_err(|e| SupportError::Fixture(e.to_string()))?;
        let base = format!("https://127.0.0.1:{}", handle.addr.port());
        let http = pki.client(Some(&pki.gateway));
        Ok(RunnerRig {
            handle: Some(handle),
            db,
            work_root: dir.join("work"),
            dir,
            pki,
            base,
            http,
            signing,
            envelope_public_pem,
            org: OrgId::new(Ulid::new()),
        })
    }

    pub async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown().await;
        }
    }

    pub fn claims(&self, org: OrgId, key: &InstanceKey, purpose: &str) -> RequestClaims {
        let now = jiff::Timestamp::now().as_second();
        RequestClaims {
            org,
            server_id: key.server,
            spec_version: key.spec_version,
            instance_key: instance_key_digest(key),
            purpose: purpose.to_owned(),
            jti: Ulid::new().to_string(),
            issued_at: now,
            expires_at: now + 30,
        }
    }

    pub fn token(&self, claims: &RequestClaims) -> String {
        sign_request_token(&self.signing, Some("gw1"), claims)
            .unwrap()
            .expose()
            .to_owned()
    }

    pub fn fresh_token(&self, org: OrgId, key: &InstanceKey) -> String {
        self.token(&self.claims(org, key, "tool_call"))
    }

    pub fn ensure_body(
        &self,
        spec: &StdioSpec,
        key: &InstanceKey,
        secrets: &[(String, SecretValue)],
    ) -> EnsureBody {
        let sealed = seal(
            &self.envelope_public_pem,
            instance_key_digest(key).as_bytes(),
            secrets,
        )
        .unwrap();
        EnsureBody {
            key: WireKey::from_key(key),
            spec_id: litellm_domain::ids::McpStdioSpecId::new(Ulid::new()),
            org: self.org,
            purpose: "tool_call".to_owned(),
            secrets: STANDARD.encode(sealed),
            spec: WireSpec::from_spec(spec, &std::collections::BTreeMap::new()),
        }
    }

    pub async fn ensure_with(
        &self,
        http: &reqwest::Client,
        token: Option<&str>,
        body: &EnsureBody,
    ) -> Result<reqwest::Response, reqwest::Error> {
        let mut request = with_json(
            http.post(format!("{}/v1/instances:ensure", self.base)),
            body,
        );
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        request.send().await
    }

    pub async fn ensure(&self, spec: &StdioSpec, key: &InstanceKey) -> reqwest::Response {
        let body = self.ensure_body(spec, key, &[]);
        let token = self.fresh_token(self.org, key);
        self.ensure_with(&self.http, Some(&token), &body)
            .await
            .unwrap()
    }

    pub async fn ensure_ok(
        &self,
        spec: &StdioSpec,
        key: &InstanceKey,
    ) -> litellm_domain::ids::InstanceId {
        let response = self.ensure(spec, key).await;
        assert_eq!(response.status(), 200, "ensure failed");
        let body = json_of(response).await;
        body["instance_id"].as_str().unwrap().parse().unwrap()
    }

    pub async fn bridge(
        &self,
        id: litellm_domain::ids::InstanceId,
        key: &InstanceKey,
        session: Option<&str>,
        body: &Value,
    ) -> reqwest::Response {
        let mut request = with_json(
            self.http
                .post(format!("{}/v1/instances/{id}/mcp", self.base))
                .bearer_auth(self.fresh_token(self.org, key)),
            body,
        );
        if let Some(session) = session {
            request = request.header("mcp-session-id", session);
        }
        request.send().await.unwrap()
    }

    pub async fn initialize(
        &self,
        id: litellm_domain::ids::InstanceId,
        key: &InstanceKey,
    ) -> reqwest::Response {
        self.bridge(
            id,
            key,
            None,
            &serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        )
        .await
    }

    pub async fn call_tool(
        &self,
        id: litellm_domain::ids::InstanceId,
        key: &InstanceKey,
        session: &str,
        call_id: u64,
        tool: &str,
        arguments: Value,
    ) -> Value {
        let response = self
            .bridge(
                id,
                key,
                Some(session),
                &serde_json::json!({
                    "jsonrpc": "2.0", "id": call_id, "method": "tools/call",
                    "params": { "name": tool, "arguments": arguments },
                }),
            )
            .await;
        assert_eq!(response.status(), 200);
        json_of(response).await
    }
}

fn rand_bytes() -> [u8; 32] {
    let mut bytes = [0u8; 32];
    rsa::rand_core::RngCore::fill_bytes(&mut rsa::rand_core::OsRng, &mut bytes);
    bytes
}

pub fn resources() -> Resources {
    Resources {
        cpu_millis: 500,
        memory_mib: 512,
        pids: 4096,
        tmp_disk_mib: 64,
        max_lifetime: Duration::from_secs(300),
        idle_ttl: Duration::from_secs(300),
    }
}

pub fn fixture_spec(isolation: Isolation, args: &[&str], egress: Vec<EgressTarget>) -> StdioSpec {
    StdioSpec {
        name: "fixture".to_owned(),
        version: 1,
        runtime: Runtime::Package {
            ecosystem: litellm_domain::mcp::stdio::Ecosystem::Npm,
            package: "fixture".to_owned(),
            exact_version: "1.0.0".to_owned(),
            integrity: "sha512-fixture".to_owned(),
        },
        command: std::path::Path::new(&fixture())
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        args: args.iter().map(|a| (*a).to_owned()).collect(),
        env: Vec::new(),
        isolation,
        resources: resources(),
        egress,
    }
}

pub fn image_spec(reference: &str) -> StdioSpec {
    let mut spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    spec.runtime = Runtime::Image {
        reference: ImageRef::parse(reference).unwrap(),
    };
    spec
}

pub fn instance_key(isolation: &str, version: u32, fingerprint: u8) -> InstanceKey {
    InstanceKey {
        server: McpServerId::new(Ulid::new()),
        spec_version: version,
        isolation_key: isolation.to_owned(),
        env_fingerprint: [fingerprint; 32],
    }
}

pub fn user_isolation() -> String {
    format!("user:{}", UserId::new(Ulid::new()))
}

pub fn process_alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

pub async fn json_of(response: reqwest::Response) -> Value {
    serde_json::from_slice(&response.bytes().await.unwrap()).unwrap()
}

pub fn with_json(
    request: reqwest::RequestBuilder,
    body: &impl serde::Serialize,
) -> reqwest::RequestBuilder {
    request
        .header("content-type", "application/json")
        .body(serde_json::to_vec(body).unwrap())
}

#[derive(Clone, Default)]
pub struct LogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl LogCapture {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
}

impl std::io::Write for LogCapture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogCapture {
    type Writer = LogCapture;

    fn make_writer(&'a self) -> LogCapture {
        self.clone()
    }
}

/// Captures every log line of the current thread until the guard drops. Use it in a
/// current-thread test, where spawned tasks run on the same thread.
pub fn capture_logs() -> (LogCapture, tracing::subscriber::DefaultGuard) {
    let capture = LogCapture::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(capture.clone())
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .finish();
    (capture, tracing::subscriber::set_default(subscriber))
}
