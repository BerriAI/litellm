use std::net::IpAddr;

use litellm_domain::net::{is_internal_ip, is_never_reachable};

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

#[test]
fn internal_ranges_are_classified() {
    for s in [
        "0.0.0.0",
        "0.1.2.3",
        "127.0.0.1",
        "127.255.255.254",
        "10.0.0.1",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "100.127.255.255",
        "224.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "fc00::1",
        "fd12:3456::1",
        "fe80::1",
        "ff02::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::127.0.0.1",
        "::10.0.0.1",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b::7f00:1",
        "2002:7f00:1::1",
        "2002:a9fe:a9fe::1",
        "64:ff9b:1::1",
        "2001::1",
        "fec0::1",
        "100::1",
        "2001:db8::1",
        // D20: IETF protocol assignments, documentation, benchmarking.
        "192.0.0.1",
        "192.0.2.1",
        "198.18.0.1",
        "198.19.255.255",
        "198.51.100.1",
        "203.0.113.1",
        // D20: the whole IPv4-compatible block ::/96 is denied, whatever it embeds.
        "::8.8.8.8",
        // SIIT IPv4-translated ::ffff:0:0:0/96 and the 6to4 relay anycast 192.88.99.0/24.
        "::ffff:0:8.8.8.8",
        "::ffff:0:7f00:1",
        "192.88.99.1",
    ] {
        assert!(is_internal_ip(ip(s)), "{s} must be internal");
    }
}

#[test]
fn public_addresses_pass() {
    for s in [
        "8.8.8.8",
        "1.1.1.1",
        "172.15.255.255",
        "172.32.0.1",
        "100.63.255.255",
        "100.128.0.1",
        "169.253.1.1",
        "2001:4860:4860::8888",
        "::ffff:8.8.8.8",
        "64:ff9b::808:808",
        "2606:4700::1111",
        "2606:4700:4700::1111",
        "2002:808:808::1",
        "192.0.1.1",
        "198.17.255.255",
        "198.20.0.1",
        "203.0.114.1",
        "192.88.98.1",
        "192.88.100.1",
    ] {
        assert!(!is_internal_ip(ip(s)), "{s} must be public");
    }
}

#[test]
fn never_reachable_floor() {
    for s in [
        "127.0.0.1",
        "127.255.255.254",
        "0.0.0.0",
        "0.1.2.3",
        "169.254.169.254",
        "169.254.170.2",
        "169.254.0.1",
        "100.100.100.200",
        "224.0.0.1",
        "239.255.255.250",
        "255.255.255.255",
        "::",
        "::1",
        "fe80::1",
        "febf::1",
        "ff02::1",
        "fd00:ec2::254",
        "fd00:ec2::23",
        // Embedded IPv4 forms of 127.0.0.1 and 169.254.169.254: mapped, IPv4-compatible,
        // SIIT, NAT64, local-use NAT64 and 6to4.
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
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
    ] {
        assert!(is_never_reachable(ip(s)), "{s} must be below the floor");
    }
    // Private networks are internal yet reachable once allow-listed (pod CIDRs, self-hosted).
    for s in [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "100.64.0.1",
        "100.100.100.201",
        "169.253.255.255",
        "169.255.0.1",
        "8.8.8.8",
        "fd00::1",
        "fd00:ec2::253",
        "fc00::1",
        "fec0::1",
        "2001:4860:4860::8888",
        "::ffff:10.0.0.1",
        "64:ff9b::a00:1",
        "2002:a00:1::",
    ] {
        assert!(!is_never_reachable(ip(s)), "{s} must be above the floor");
    }
}
