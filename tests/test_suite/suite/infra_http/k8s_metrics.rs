//! What K8s discovery reports to its observer (plan Task 33, §8.14.1): the pod count after each
//! successful lookup, and a DNS error only when the lookup failed without an authoritative
//! answer. The resolver is scripted: the classification of NXDOMAIN and NODATA as an empty set is
//! `HickoryResolver`'s and is covered with the resolver itself.

use std::io;
use std::net::IpAddr;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_http::k8s::{K8sDiscovery, K8sObserver};

use super::k8s::{REFRESH_PASSED, ScriptedResolver, deployment, endpoint, ip};

#[derive(Default)]
struct Recorder {
    pods: Mutex<Vec<(String, u32)>>,
    dns_errors: AtomicUsize,
}

impl K8sObserver for Recorder {
    fn pods(&self, deployment: &str, n: u32) {
        self.pods
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((deployment.to_owned(), n));
    }

    fn dns_error(&self) {
        self.dns_errors.fetch_add(1, Ordering::SeqCst);
    }
}

impl Recorder {
    fn seen(&self) -> Vec<(String, u32)> {
        self.pods
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn dns_errors(&self) -> usize {
        self.dns_errors.load(Ordering::SeqCst)
    }
}

fn observed(resolver: &ScriptedResolver) -> (K8sDiscovery, Arc<Recorder>) {
    let recorder = Arc::new(Recorder::default());
    let discovery = K8sDiscovery::new(Arc::new(resolver.clone())).with_observer(recorder.clone());
    (discovery, recorder)
}

#[tokio::test]
async fn pods_gauge_updates_on_refresh() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1"), ip("10.0.0.2"), ip("10.0.0.2")]);
    let (discovery, recorder) = observed(&resolver);
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    let d = deployment();

    discovery.pods(d, &ep).await.unwrap();
    assert_eq!(recorder.seen(), [(d.to_string(), 2)]);

    discovery.pods(d, &ep).await.unwrap();
    assert_eq!(
        recorder.seen().len(),
        1,
        "a fresh set is not looked up again"
    );

    resolver.set(Ok(vec![ip("10.0.0.1"), ip("10.0.0.2"), ip("10.0.0.3")]));
    tokio::time::sleep(REFRESH_PASSED).await;
    discovery.pods(d, &ep).await.unwrap();
    assert_eq!(recorder.seen().last(), Some(&(d.to_string(), 3)));
    assert_eq!(recorder.dns_errors(), 0);
}

#[tokio::test]
async fn nxdomain_is_not_counted_as_dns_error_but_timeout_is() {
    let resolver = ScriptedResolver::new(&[]);
    let (discovery, recorder) = observed(&resolver);
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    let d = deployment();

    assert_eq!(discovery.pods(d, &ep).await.unwrap(), Vec::<IpAddr>::new());
    assert_eq!(recorder.seen(), [(d.to_string(), 0)]);
    assert_eq!(recorder.dns_errors(), 0, "no pods is an answer");

    let slow = ScriptedResolver::new(&[ip("10.0.0.1")]).delayed(Duration::from_millis(500));
    let (slow_discovery, slow_recorder) = observed(&slow);
    let quick = K8sEndpoint {
        dns_timeout_ms: NonZeroU32::new(50).unwrap(),
        ..ep.clone()
    };
    slow_discovery.pods(d, &quick).await.unwrap_err();
    assert_eq!(slow_recorder.dns_errors(), 1);
    assert!(
        slow_recorder.seen().is_empty(),
        "a failed lookup reports no pod count"
    );

    let refusing = ScriptedResolver::new(&[]);
    refusing.set(Err(io::ErrorKind::ConnectionRefused));
    let (refusing_discovery, refusing_recorder) = observed(&refusing);
    refusing_discovery.pods(d, &ep).await.unwrap_err();
    assert_eq!(refusing_recorder.dns_errors(), 1);
}

#[tokio::test]
async fn a_failed_refresh_keeps_the_gauge_and_still_counts_the_error() {
    let resolver = ScriptedResolver::new(&[ip("10.0.0.1")]);
    let (discovery, recorder) = observed(&resolver);
    let ep = endpoint(8000, &["10.0.0.0/8"]);
    let d = deployment();

    discovery.pods(d, &ep).await.unwrap();
    resolver.set(Err(io::ErrorKind::TimedOut));
    tokio::time::sleep(REFRESH_PASSED).await;
    assert_eq!(discovery.pods(d, &ep).await.unwrap(), vec![ip("10.0.0.1")]);

    assert_eq!(recorder.seen(), [(d.to_string(), 1)]);
    assert_eq!(recorder.dns_errors(), 1);
}
