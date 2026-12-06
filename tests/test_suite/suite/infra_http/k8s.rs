use std::io;
use std::net::{IpAddr, UdpSocket};
use std::num::{NonZeroU16, NonZeroU32};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use ipnet::IpNet;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{
    DeploymentParams, Endpoint, K8sEndpoint, K8sScheme, PodSelection,
};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::k8s::{HickoryResolver, K8sDiscovery, check_pinned, rendezvous_rank};
use litellm_infra_http::{
    ClientTimeouts, HttpClients, HttpConfig, HttpError, Lookup, NameResolver, PolicyViolation,
    SystemResolver, UrlPolicy,
};
use litellm_infra_providers_core::transport::{PodPick, PodRoute, Transport};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::DeploymentView;
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::{dist_dir, live};
use ulid::Ulid;
use url::Url;

const SERVICE: &str = "llm.models.svc.cluster.local";

/// DNS stand-in whose answer the test switches: `Ok(vec![])` is an authoritative NXDOMAIN or
/// NODATA, `Err` any other failure. Counts lookups and can delay each answer.
#[derive(Clone)]
pub(super) struct ScriptedResolver {
    answer: Arc<Mutex<Result<Vec<IpAddr>, io::ErrorKind>>>,
    delay: Duration,
    lookups: Arc<AtomicUsize>,
}

impl ScriptedResolver {
    pub(super) fn new(ips: &[IpAddr]) -> Self {
        Self {
            answer: Arc::new(Mutex::new(Ok(ips.to_vec()))),
            delay: Duration::ZERO,
            lookups: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(super) fn delayed(self, delay: Duration) -> Self {
        Self { delay, ..self }
    }

    pub(super) fn set(&self, answer: Result<Vec<IpAddr>, io::ErrorKind>) {
        *self.answer.lock().unwrap() = answer;
    }

    fn lookups(&self) -> usize {
        self.lookups.load(Ordering::SeqCst)
    }
}

impl NameResolver for ScriptedResolver {
    fn lookup(&self, host: &str) -> Lookup {
        assert_eq!(host, SERVICE);
        self.lookups.fetch_add(1, Ordering::SeqCst);
        let answer = self.answer.lock().unwrap().clone();
        let delay = self.delay;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            answer.map_err(|kind| io::Error::new(kind, "scripted failure"))
        })
    }
}

pub(super) fn ip(s: &str) -> IpAddr {
    IpAddr::from_str(s).unwrap()
}

fn nets(list: &[&str]) -> Vec<IpNet> {
    list.iter().map(|n| n.parse().unwrap()).collect()
}

pub(super) fn endpoint(port: u16, cidrs: &[&str]) -> K8sEndpoint {
    K8sEndpoint {
        scheme: K8sScheme::Http,
        service_host: SERVICE.to_owned(),
        port: NonZeroU16::new(port).unwrap(),
        path_prefix: String::new(),
        selection: PodSelection::RoundRobin,
        refresh_secs: NonZeroU32::new(1).unwrap(),
        idle_evict_secs: NonZeroU32::new(300).unwrap(),
        dns_timeout_ms: NonZeroU32::new(2000).unwrap(),
        allowed_cidrs: nets(cidrs),
    }
}

pub(super) fn deployment() -> DeploymentId {
    DeploymentId::new(Ulid::new())
}

fn discovery(resolver: &ScriptedResolver) -> K8sDiscovery {
    K8sDiscovery::new(Arc::new(resolver.clone()))
}

pub(super) const REFRESH_PASSED: Duration = Duration::from_millis(1100);

#[test]
fn rendezvous_matches_reference_vectors() {
    // blake2b with an 8-byte digest of `session || 0x00 || ip`, computed independently with
    // `printf '%s\0%s' <session> <ip> | b2sum -l 64` (GNU coreutils 9):
    //   session-a: 10.0.0.1 2a81e4e7a5313c17, 10.0.0.2 7c2f226237966074,
    //              10.0.0.3 7fb29622a628b015, fd00::1 6e4573ab25ddd68e
    //   user-42:   10.0.0.1 081cc7fcd4dda2a8, 10.0.0.2 296841be8ab9a790,
    //              10.0.0.3 bd8c1a6928c5648c, fd00::1 68439f3de858a368
    let ips = [
        ip("fd00::1"),
        ip("10.0.0.1"),
        ip("10.0.0.3"),
        ip("10.0.0.2"),
    ];
    assert_eq!(
        rendezvous_rank("session-a", &ips),
        vec![
            ip("10.0.0.3"),
            ip("10.0.0.2"),
            ip("fd00::1"),
            ip("10.0.0.1")
        ]
    );
    assert_eq!(
        rendezvous_rank("user-42", &ips),
        vec![
            ip("10.0.0.3"),
            ip("fd00::1"),
            ip("10.0.0.2"),
            ip("10.0.0.1")
        ]
    );
    let mut reversed = ips;
    reversed.reverse();
    assert_eq!(
        rendezvous_rank("user-42", &reversed),
        rendezvous_rank("user-42", &ips)
    );
    assert!(rendezvous_rank("session-a", &[]).is_empty());
}

#[test]
fn retry_uses_attempt_index() {
    let d = discovery(&ScriptedResolver::new(&[]));
    let pods = [
        ip("10.0.0.1"),
        ip("10.0.0.2"),
        ip("10.0.0.3"),
        ip("fd00::1"),
    ];
    let dep = deployment();
    let picks: Vec<_> = (0..6)
        .map(|attempt| d.select(dep, &pods, Some("session-a"), attempt))
        .collect();
    let ranked = [
        ip("10.0.0.3"),
        ip("10.0.0.2"),
        ip("fd00::1"),
        ip("10.0.0.1"),
    ];
    let expected: Vec<_> = (0..6).map(|i| Some(ranked[i % 4])).collect();
    assert_eq!(picks, expected);
    // Affinity is a pure function of (session, pods, attempt): repeating gives the same pod.
    assert_eq!(d.select(dep, &pods, Some("session-a"), 1), Some(ranked[1]));
    assert_eq!(
        d.select(deployment(), &pods, Some("session-a"), 0),
        Some(ranked[0])
    );
    assert_eq!(d.select(dep, &[], Some("session-a"), 0), None);
    assert_eq!(d.select(dep, &[], None, 0), None);
}

#[test]
fn round_robin_survives_set_change() {
    let d = discovery(&ScriptedResolver::new(&[]));
    let (a, b, c) = (ip("10.0.0.1"), ip("10.0.0.2"), ip("10.0.0.3"));
    let dep = deployment();
    let other = deployment();
    // Without a session the attempt index is ignored and the per-deployment cursor advances.
    let first: Vec<_> = (0..4).map(|_| d.select(dep, &[a, b, c], None, 7)).collect();
    assert_eq!(first, vec![Some(a), Some(b), Some(c), Some(a)]);
    assert_eq!(d.select(other, &[a, b, c], None, 0), Some(a));
    // The cursor (now 4) is kept and taken modulo the new set size.
    let shrunk: Vec<_> = (0..3).map(|_| d.select(dep, &[a, b], None, 0)).collect();
    assert_eq!(shrunk, vec![Some(a), Some(b), Some(a)]);
    // Cursor 7 on the regrown set: 7 % 3 = 1.
    assert_eq!(d.select(dep, &[a, b, c], None, 0), Some(b));
}

#[tokio::test]
async fn nxdomain_is_empty_other_errors_keep_old() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.2"), ip("10.0.0.1"), ip("10.0.0.2")]);
    let d = discovery(&resolver);
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    assert_eq!(
        d.pods(deployment(), &ep).await.unwrap(),
        vec![ip("10.0.0.1"), ip("10.0.0.2")]
    );
    assert_eq!(resolver.lookups(), 1);
    // Within the refresh interval the cached set is served without a lookup.
    resolver.set(Ok(vec![ip("10.0.0.9")]));
    assert_eq!(
        d.pods(deployment(), &ep).await.unwrap(),
        vec![ip("10.0.0.1"), ip("10.0.0.2")]
    );
    assert_eq!(resolver.lookups(), 1);

    resolver.set(Err(io::ErrorKind::TimedOut));
    tokio::time::sleep(REFRESH_PASSED).await;
    assert_eq!(
        d.pods(deployment(), &ep).await.unwrap(),
        vec![ip("10.0.0.1"), ip("10.0.0.2")]
    );
    assert_eq!(resolver.lookups(), 2);

    resolver.set(Ok(Vec::new()));
    tokio::time::sleep(REFRESH_PASSED).await;
    assert_eq!(
        d.pods(deployment(), &ep).await.unwrap(),
        Vec::<IpAddr>::new()
    );
    assert_eq!(resolver.lookups(), 3);

    // No earlier set: a failed lookup is an error, and so is a lookup slower than the timeout.
    let failing = ScriptedResolver::new(&[]);
    failing.set(Err(io::ErrorKind::ConnectionRefused));
    let err = discovery(&failing)
        .pods(deployment(), &ep)
        .await
        .unwrap_err();
    assert!(matches!(err, HttpError::Connect(_)), "{err:?}");
    let slow = ScriptedResolver::new(&[ip("10.0.0.1")]).delayed(Duration::from_millis(500));
    let quick = K8sEndpoint {
        dns_timeout_ms: NonZeroU32::new(50).unwrap(),
        ..ep.clone()
    };
    let err = discovery(&slow)
        .pods(deployment(), &quick)
        .await
        .unwrap_err();
    assert!(matches!(err, HttpError::Connect(_)), "{err:?}");
}

#[tokio::test]
async fn one_refresher_per_service() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]).delayed(Duration::from_millis(200));
    let d = Arc::new(discovery(&resolver));
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    let calls = (0..8).map(|_| {
        let d = Arc::clone(&d);
        let ep = ep.clone();
        tokio::spawn(async move { d.pods(deployment(), &ep).await })
    });
    for call in calls.collect::<Vec<_>>() {
        assert_eq!(call.await.unwrap().unwrap(), vec![ip("10.0.0.1")]);
    }
    assert_eq!(resolver.lookups(), 1);

    // A stale set is served to everyone while the single refresher looks up the new one.
    resolver.set(Ok(vec![ip("10.0.0.2")]));
    tokio::time::sleep(REFRESH_PASSED).await;
    let refresher = {
        let d = Arc::clone(&d);
        let ep = ep.clone();
        tokio::spawn(async move { d.pods(deployment(), &ep).await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        d.pods(deployment(), &ep).await.unwrap(),
        vec![ip("10.0.0.1")]
    );
    assert_eq!(refresher.await.unwrap().unwrap(), vec![ip("10.0.0.2")]);
    assert_eq!(resolver.lookups(), 2);
}

#[tokio::test]
async fn idle_service_is_evicted() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]);
    let d = discovery(&resolver);
    let ep = K8sEndpoint {
        idle_evict_secs: NonZeroU32::new(1).unwrap(),
        refresh_secs: NonZeroU32::new(60).unwrap(),
        ..endpoint(8000, &["10.0.0.0/8"])
    };
    d.pods(deployment(), &ep).await.unwrap();
    resolver.set(Err(io::ErrorKind::TimedOut));
    tokio::time::sleep(REFRESH_PASSED).await;
    // Not evicted, the 60 s refresh interval would still serve the cached set; evicted, the
    // entry starts over and the failed lookup has no earlier set to fall back to.
    let err = d.pods(deployment(), &ep).await.unwrap_err();
    assert!(matches!(err, HttpError::Connect(_)), "{err:?}");
    assert_eq!(resolver.lookups(), 2);
}

#[test]
fn metadata_and_loopback_always_refused() {
    let everything = K8sEndpoint {
        allowed_cidrs: nets(&["0.0.0.0/0", "::/0"]),
        ..endpoint(8000, &["10.0.0.0/8"])
    };
    let denied = [
        "127.0.0.1",
        "127.9.9.9",
        "::1",
        "::ffff:127.0.0.1",
        "169.254.169.254",
        "::ffff:169.254.169.254",
        "169.254.170.2",
        "fd00:ec2::254",
        "100.100.100.200",
        "0.0.0.0",
        "0.1.2.3",
        "::",
        "fd00:ec2::23",
        "::7f00:1",
        "::a9fe:a9fe",
        "::ffff:0:7f00:1",
        "::ffff:0:a9fe:a9fe",
        "64:ff9b::7f00:1",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::7f00:1",
        "64:ff9b:1::a9fe:a9fe",
        "2002:7f00:1::",
        "2002:a9fe:a9fe::",
    ];
    for addr in denied.map(ip) {
        assert_eq!(
            check_pinned(addr, &everything, &[addr]),
            Err(PolicyViolation::PodDenied(addr.to_canonical())),
            "{addr}"
        );
    }
    assert_eq!(
        check_pinned(ip("10.1.2.3"), &everything, &[ip("10.1.2.3")]),
        Ok(())
    );
    let narrow = endpoint(8000, &["10.1.0.0/16"]);
    assert_eq!(
        check_pinned(ip("10.1.2.3"), &narrow, &[ip("10.1.2.3")]),
        Ok(())
    );
    assert_eq!(
        check_pinned(ip("10.2.0.1"), &narrow, &[ip("10.2.0.1")]),
        Err(PolicyViolation::PodOutsideCidrs(ip("10.2.0.1")))
    );
    // An IPv4-mapped spelling is judged as its IPv4 address.
    assert_eq!(
        check_pinned(ip("::ffff:10.1.2.3"), &narrow, &[ip("10.1.2.3")]),
        Ok(())
    );
}

#[tokio::test]
async fn pinned_ip_must_be_resolved() {
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    assert_eq!(
        check_pinned(ip("10.0.0.7"), &ep, &[ip("10.0.0.1")]),
        Err(PolicyViolation::PodNotResolved(ip("10.0.0.7")))
    );
    assert_eq!(
        check_pinned(ip("10.0.0.7"), &ep, &[]),
        Err(PolicyViolation::PodNotResolved(ip("10.0.0.7")))
    );

    // At connect time the client of a pod outside the resolved set is refused before any
    // packet: the resolved set is the discovery's, not the caller's.
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]);
    let http =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver.clone())).unwrap();
    assert_eq!(
        http.k8s().pods(deployment(), &ep).await.unwrap(),
        vec![ip("10.0.0.1")]
    );
    let timeouts = ClientTimeouts {
        connect: Duration::from_secs(1),
        total: Some(Duration::from_secs(2)),
    };
    let client = http
        .k8s_client(&ep, deployment(), ip("10.0.0.7"), timeouts)
        .unwrap();
    let req = http::Request::get(format!("http://{SERVICE}:8000/"))
        .body(Bytes::new())
        .unwrap();
    let err = client.send(req).await.unwrap_err();
    assert!(
        matches!(
            err,
            HttpError::Policy(PolicyViolation::PodNotResolved(addr)) if addr == ip("10.0.0.7")
        ),
        "{err:?}"
    );
    // The pinned connection never resolves the Service name again.
    assert_eq!(resolver.lookups(), 1);
}

/// An address of a non-loopback interface: the source address the OS picks for a UDP socket
/// connected toward a documentation address (connecting a UDP socket sends no packet).
fn interface_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    let addr = socket.local_addr().ok()?.ip();
    let link_local = match addr {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => v6.is_unicast_link_local(),
    };
    (!addr.is_loopback() && !addr.is_unspecified() && !link_local).then_some(addr)
}

fn k8s_row(owner_org: Option<OrgId>, ep: K8sEndpoint) -> DeploymentRow {
    DeploymentRow {
        id: deployment(),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org,
        provider: "openai".to_owned(),
        endpoint: Endpoint::K8sService(ep),
        upstream_model: "llama".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

fn service_url(port: u16) -> Url {
    Url::parse(&format!("http://{SERVICE}:{port}/")).unwrap()
}

const NO_SESSION: PodRoute<'static> = PodRoute {
    session: None,
    attempt_index: 0,
};

#[tokio::test]
async fn connects_to_pinned_pod_with_service_host() {
    let Some(pod) = interface_ip() else {
        let missing = ["non-loopback interface address"];
        let mode = live::mode().unwrap();
        let skip_log = live::skip_log().unwrap();
        assert!(
            !live::evaluate(
                mode,
                "connects_to_pinned_pod_with_service_host",
                &missing,
                skip_log
            )
            .unwrap()
        );
        return;
    };
    let server = HttpFixture::start_on(pod, None).await.unwrap();
    let ep = endpoint(server.port(), &[&IpNet::from(pod).to_string()]);
    let resolver = ScriptedResolver::new(&[pod]);
    let http =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver.clone())).unwrap();
    let row = k8s_row(None, ep);
    let base = service_url(server.port());
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    // The global policy refuses every internal address: the K8s branch, not it, admits the pod.
    let transport = Transport::new(http, UrlPolicy::public_only(), &view, NO_SESSION).unwrap();
    for _ in 0..2 {
        let req = http::Request::get(base.join("host").unwrap().as_str())
            .body(Bytes::new())
            .unwrap();
        let sent = transport.send(req, &Timeouts::default()).await.unwrap();
        assert_eq!(sent.k8s, Some(PodPick { pod, pod_count: 1 }));
        let resp = sent.response;
        assert_eq!(resp.status, 200);
        let body = resp.bytes_limited(1024).await.unwrap();
        assert_eq!(body, format!("{SERVICE}:{}", server.port()).as_bytes());
    }
    // One DNS answer served both requests (no second lookup at connect) over one pooled
    // connection to the pod.
    assert_eq!(resolver.lookups(), 1);
    assert_eq!(server.connections(), 1);
}

#[tokio::test]
async fn k8s_endpoint_is_global_only() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]);
    let http =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver.clone())).unwrap();
    let row = k8s_row(
        Some(OrgId::new(Ulid::new())),
        endpoint(8000, &["10.0.0.0/8"]),
    );
    let base = service_url(8000);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let err = Transport::new(http, UrlPolicy::public_only(), &view, NO_SESSION).unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Server);
    assert!(!err.sent);
    assert_eq!(resolver.lookups(), 0);
}

#[tokio::test]
async fn no_pods_is_not_sent() {
    let resolver = ScriptedResolver::new(&[]);
    let http =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver.clone())).unwrap();
    let row = k8s_row(None, endpoint(8000, &["10.0.0.0/8"]));
    let base = service_url(8000);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let transport = Transport::new(http, UrlPolicy::public_only(), &view, NO_SESSION).unwrap();
    let req = http::Request::get(base.as_str())
        .body(Bytes::new())
        .unwrap();
    let err = transport.send(req, &Timeouts::default()).await.unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Connection);
    assert!(!err.sent);
}

#[tokio::test]
async fn unusable_k8s_dns_config_fails_only_k8s_calls() {
    let dir = dist_dir("infra_http_k8s_lazy_resolver").unwrap();
    // A file that is not there, and one that names no nameserver (only a search list).
    let no_server = dir.join("no-server-resolv.conf");
    std::fs::write(&no_server, "search svc.cluster.local\noptions ndots:5\n").unwrap();
    for conf in [dir.join("no-such-resolv.conf"), no_server] {
        let k8s_dns = Arc::new(HickoryResolver::from_resolv_conf(conf.clone()));
        let http =
            HttpClients::with_resolvers(HttpConfig::default(), Arc::new(SystemResolver), k8s_dns)
                .unwrap();
        let row = k8s_row(None, endpoint(8000, &["10.0.0.0/8"]));
        let base = service_url(8000);
        let view = DeploymentView {
            row: &row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        let transport = Transport::new(http, UrlPolicy::public_only(), &view, NO_SESSION).unwrap();
        // Not cached: every call retries building the resolver and fails the same way.
        for _ in 0..2 {
            let req = http::Request::get(base.as_str())
                .body(Bytes::new())
                .unwrap();
            let err = transport.send(req, &Timeouts::default()).await.unwrap_err();
            assert_eq!(err.class, UpstreamErrorClass::Connection, "{conf:?}");
            assert!(!err.sent, "{conf:?}");
        }
    }
}

#[tokio::test]
async fn services_on_default_ports_get_a_canonical_pool_origin() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]);
    let http =
        HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver.clone())).unwrap();
    let timeouts = ClientTimeouts {
        connect: Duration::from_secs(1),
        total: Some(Duration::from_secs(2)),
    };
    for (scheme, port) in [(K8sScheme::Http, 80), (K8sScheme::Https, 443)] {
        let mut ep = endpoint(port, &["10.0.0.0/8"]);
        ep.scheme = scheme;
        http.k8s().pods(deployment(), &ep).await.unwrap();

        let client = http
            .k8s_client(&ep, deployment(), ip("10.0.0.7"), timeouts)
            .unwrap();

        let url = ep.service_url().unwrap();
        let req = http::Request::get(url.to_string())
            .body(Bytes::new())
            .unwrap();
        let err = client.send(req).await.unwrap_err();
        assert!(
            matches!(err, HttpError::Policy(PolicyViolation::PodNotResolved(_))),
            "{err:?}"
        );
    }
}
