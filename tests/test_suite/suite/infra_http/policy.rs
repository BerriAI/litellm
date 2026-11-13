use std::net::{IpAddr, Ipv4Addr};

use ipnet::IpNet;
use litellm_infra_http::{PolicyViolation, UrlPolicy};
use url::Url;

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

fn url(s: &str) -> Url {
    Url::parse(s).unwrap()
}

#[test]
fn private_and_special_ranges_are_denied() {
    let policy = UrlPolicy::public_only();
    for s in [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fec0::1",
        "fd00:ec2::254",
        "::ffff:10.0.0.1",
        "64:ff9b::a9fe:a9fe",
        "2002:7f00:0001::",
        "2001:0:4136:e378::1",
        "::7f00:1",
    ] {
        assert!(
            matches!(
                policy.check_ip(ip(s)),
                Err(PolicyViolation::PrivateAddress(_))
            ),
            "{s} must be denied"
        );
    }
    for s in [
        "1.1.1.1",
        "8.8.8.8",
        "2606:4700:4700::1111",
        "2002:0808:0808::1",
    ] {
        assert_eq!(policy.check_ip(ip(s)), Ok(()), "{s} must pass");
    }
}

#[test]
fn ip_literal_encodings_are_normalized_and_denied() {
    let policy = UrlPolicy::public_only();
    for s in [
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://127.1/",
        "http://[::ffff:127.0.0.1]/",
    ] {
        match policy.check_url(&url(s)) {
            Err(PolicyViolation::PrivateAddress(addr)) => {
                assert_eq!(addr.to_canonical(), IpAddr::V4(Ipv4Addr::LOCALHOST), "{s}");
            }
            other => panic!("{s}: expected PrivateAddress, got {other:?}"),
        }
    }
}

#[test]
fn denied_hostnames_and_schemes() {
    let policy = UrlPolicy::public_only();
    for s in [
        "http://metadata.google.internal/",
        "http://METADATA.google.internal./computeMetadata/v1/",
        "http://metadata/",
        "https://instance-data/latest/",
    ] {
        assert!(
            matches!(
                policy.check_url(&url(s)),
                Err(PolicyViolation::DeniedHost(_))
            ),
            "{s} must be denied"
        );
    }
    assert_eq!(
        policy.check_url(&url("file:///etc/passwd")),
        Err(PolicyViolation::Scheme("file".to_owned()))
    );
    assert_eq!(
        policy.check_url(&url("gopher://x")),
        Err(PolicyViolation::Scheme("gopher".to_owned()))
    );
}

#[test]
fn userinfo_is_rejected() {
    let policy = UrlPolicy::public_only();
    for s in [
        "https://user:pw@example.com/",
        "https://user@example.com/",
        "https://:pw@example.com/",
    ] {
        assert_eq!(
            policy.check_url(&url(s)),
            Err(PolicyViolation::Userinfo),
            "{s}"
        );
    }
}

#[test]
fn public_urls_pass() {
    let policy = UrlPolicy::public_only();
    for s in [
        "https://example.com/",
        "http://8.8.8.8:8080/x",
        "https://[2606:4700:4700::1111]/",
    ] {
        assert_eq!(policy.check_url(&url(s)), Ok(()), "{s}");
    }
}

#[test]
fn allowlist_permits_only_listed_private_cidr() {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    let policy = UrlPolicy::with_allowed(vec![net]);
    assert_eq!(policy.check_ip(ip("127.0.0.1")), Ok(()));
    assert_eq!(policy.check_ip(ip("::ffff:127.0.0.1")), Ok(()));
    assert_eq!(
        policy.check_ip(ip("10.0.0.1")),
        Err(PolicyViolation::PrivateAddress(ip("10.0.0.1")))
    );
    assert_eq!(policy.check_url(&url("http://127.0.0.1:9/")), Ok(()));
    assert!(matches!(
        policy.check_url(&url("http://169.254.169.254/")),
        Err(PolicyViolation::PrivateAddress(_))
    ));
}

#[test]
fn allowlist_never_lifts_link_local_metadata_or_unspecified() {
    let everything: Vec<IpNet> = ["0.0.0.0/0", "::/0"]
        .iter()
        .map(|net| net.parse().unwrap())
        .collect();
    let policy = UrlPolicy::with_allowed(everything);
    for s in [
        "169.254.169.254",
        "169.254.1.1",
        "::ffff:169.254.169.254",
        "100.100.100.200",
        "0.0.0.0",
        "::",
        "fe80::1",
        "fd00:ec2::254",
        "224.0.0.1",
        "ff02::1",
    ] {
        assert_eq!(
            policy.check_ip(ip(s)),
            Err(PolicyViolation::PrivateAddress(ip(s).to_canonical())),
            "{s}"
        );
    }
    for s in ["127.0.0.1", "::ffff:127.0.0.1", "10.0.0.1", "192.168.1.1"] {
        assert_eq!(
            policy.check_ip(ip(s)),
            Ok(()),
            "{s} stays an operator choice"
        );
    }
}
