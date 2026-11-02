//! Client IP resolution through trusted proxies (design §8.21.9, plan D4).

use std::net::IpAddr;

use ipnet::IpNet;
use litellm_domain::net::{client_ip, is_trusted_proxy};

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

fn nets(list: &[&str]) -> Vec<IpNet> {
    list.iter().map(|n| n.parse().unwrap()).collect()
}

#[test]
fn client_ip_ignores_client_supplied_left_entries() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    assert_eq!(
        client_ip(peer, &["1.2.3.4, 203.0.113.9"], &trusted, 1),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(peer, &["1.2.3.4", "203.0.113.9, 10.0.0.3"], &trusted, 2),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(peer, &["[2001:db8::1]:443"], &trusted, 1),
        ip("2001:db8::1")
    );
    assert_eq!(
        client_ip(peer, &["garbage, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.3")
    );
    assert_eq!(
        client_ip(peer, &["203.0.113.9, 10.0.0.3"], &trusted, 1),
        ip("10.0.0.3")
    );
    let outside = ip("198.51.100.7");
    assert_eq!(client_ip(outside, &["203.0.113.9"], &trusted, 8), outside);
}

#[test]
fn client_ip_accepts_every_entry_form() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    for (entry, want) in [
        ("1.2.3.4", "1.2.3.4"),
        (" 1.2.3.4:443 ", "1.2.3.4"),
        ("2001:db8::1", "2001:db8::1"),
        ("[2001:db8::1]:443", "2001:db8::1"),
    ] {
        assert_eq!(client_ip(peer, &[entry], &trusted, 1), ip(want), "{entry}");
    }
}

#[test]
fn client_ip_stops_at_the_hop_limit_and_at_unparsable_entries() {
    let trusted = nets(&["10.0.0.0/8"]);
    let peer = ip("10.0.0.2");
    let chain = ["203.0.113.9, 10.0.0.5, 10.0.0.4, 10.0.0.3"];
    assert_eq!(client_ip(peer, &chain, &trusted, 3), ip("10.0.0.5"));
    assert_eq!(client_ip(peer, &chain, &trusted, 4), ip("203.0.113.9"));
    assert_eq!(client_ip(peer, &chain, &trusted, 8), ip("203.0.113.9"));
    // An empty entry is unparsable: nothing left of it is believed.
    assert_eq!(
        client_ip(peer, &["203.0.113.9,, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.3")
    );
    assert_eq!(client_ip(peer, &[""], &trusted, 8), peer);
    assert_eq!(client_ip(peer, &[], &trusted, 8), peer);
    // A chain of trusted proxies only: the leftmost one is the closest to the client.
    assert_eq!(
        client_ip(peer, &["10.0.0.4, 10.0.0.3"], &trusted, 8),
        ip("10.0.0.4")
    );
    assert_eq!(client_ip(peer, &["203.0.113.9"], &[], 8), peer);
}

#[test]
fn ipv4_mapped_addresses_match_ipv4_proxies() {
    let trusted = nets(&["10.0.0.0/8"]);
    let mapped = ip("::ffff:10.0.0.2");
    assert!(is_trusted_proxy(mapped, &trusted));
    assert!(!is_trusted_proxy(ip("::ffff:11.0.0.2"), &trusted));
    assert_eq!(
        client_ip(mapped, &["::ffff:203.0.113.9"], &trusted, 1),
        ip("203.0.113.9")
    );
    assert_eq!(
        client_ip(mapped, &["::ffff:10.0.0.3"], &trusted, 1),
        ip("10.0.0.3")
    );
}
