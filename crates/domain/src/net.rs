//! Pure network address rules: classification shared by credential validation and outbound URL
//! policy, and client IP resolution through trusted proxies.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use ipnet::IpNet;

/// True for addresses an outbound request must never reach on a tenant's behalf: unspecified and
/// "this network" (0.0.0.0/8), loopback, RFC1918 private, link-local (incl. the 169.254.169.254
/// metadata address), CGNAT 100.64.0.0/10, IETF protocol assignments 192.0.0.0/24, 6to4 relay
/// anycast 192.88.99.0/24, documentation 192.0.2.0/24, 198.51.100.0/24 and 203.0.113.0/24,
/// benchmarking 198.18.0.0/15, multicast, reserved 240.0.0.0/4 (incl. broadcast), IPv6
/// unique-local fc00::/7, link-local fe80::/10, deprecated site-local fec0::/10, multicast, Teredo
/// 2001::/32, documentation 2001:db8::/32, discard-only 100::/64, local-use NAT64 64:ff9b:1::/48,
/// the whole deprecated IPv4-compatible block ::/96 (incl. :: and ::1), SIIT IPv4-translated
/// ::ffff:0:0:0/96, plus IPv6 forms that embed an IPv4 address (IPv4-mapped ::ffff:0:0/96, NAT64
/// 64:ff9b::/96, 6to4 2002::/16), judged by the embedded IPv4 (D20).
pub fn is_internal_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_internal_v4(v4),
        IpAddr::V6(v6) => is_internal_v6(v6),
    }
}

fn is_internal_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    a == 0
        || a == 10
        || a == 127
        || (a == 100 && (64..=127).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 168)
        || (a == 192 && b == 0 && matches!(c, 0 | 2))
        || (a == 198 && matches!(b, 18 | 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || (a == 192 && b == 88 && c == 99)
        || a >= 224
}

fn is_internal_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_internal_v4(v4);
    }
    let s = ip.segments();
    if s[..6] == [0; 6] {
        // IPv4-compatible ::/96 (deprecated, includes :: and ::1): denied whole (D20).
        return true;
    }
    if s[..6] == [0, 0, 0, 0, 0xffff, 0] {
        // SIIT IPv4-translated ::ffff:0:0:0/96: denied whole.
        return true;
    }
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        let [a, b] = s[6].to_be_bytes();
        let [c, d] = s[7].to_be_bytes();
        return is_internal_v4(Ipv4Addr::new(a, b, c, d));
    }
    if s[0] == 0x2002 {
        // 6to4: the embedded IPv4 is what the packet reaches.
        let [a, b] = s[1].to_be_bytes();
        let [c, d] = s[2].to_be_bytes();
        return is_internal_v4(Ipv4Addr::new(a, b, c, d));
    }
    let local_use_nat64 = s[..3] == [0x64, 0xff9b, 1];
    let teredo = s[..2] == [0x2001, 0];
    let documentation = s[..2] == [0x2001, 0x0db8];
    let discard_only = s[..4] == [0x100, 0, 0, 0];
    local_use_nat64
        || teredo
        || documentation
        || discard_only
        || (s[0] & 0xffc0) == 0xfec0
        || (s[0] & 0xfe00) == 0xfc00
        || (s[0] & 0xffc0) == 0xfe80
        || (s[0] & 0xff00) == 0xff00
}

/// Whether `ip` (IPv4-mapped IPv6 judged as its IPv4 address) is inside a trusted proxy range.
pub fn is_trusted_proxy(ip: IpAddr, trusted: &[IpNet]) -> bool {
    let ip = ip.to_canonical();
    trusted.iter().any(|net| net.contains(&ip))
}

/// The client address behind `peer` (design §8.21.9, D4). An untrusted peer is the client.
/// Otherwise the `X-Forwarded-For` headers, in order of appearance, form one comma-separated list
/// read from the right: a trusted entry becomes the current hop, the first untrusted entry is the
/// client; reaching `max_hops` entries, an unparsable or empty entry, or the end of the list
/// returns the current hop, so nothing left of it is ever believed. Entries take the forms
/// `1.2.3.4`, `1.2.3.4:443`, `2001:db8::1` and `[2001:db8::1]:443`.
pub fn client_ip(peer: IpAddr, xff: &[&str], trusted: &[IpNet], max_hops: u8) -> IpAddr {
    let peer = peer.to_canonical();
    if !is_trusted_proxy(peer, trusted) {
        return peer;
    }
    let mut current = peer;
    let mut hops: u8 = 0;
    for entry in xff.iter().flat_map(|header| header.split(',')).rev() {
        if hops >= max_hops {
            return current;
        }
        let Some(ip) = forwarded_entry(entry.trim()) else {
            return current;
        };
        if !is_trusted_proxy(ip, trusted) {
            return ip;
        }
        current = ip;
        hops = hops.saturating_add(1);
    }
    current
}

fn forwarded_entry(entry: &str) -> Option<IpAddr> {
    entry
        .parse::<IpAddr>()
        .or_else(|_| entry.parse::<SocketAddr>().map(|addr| addr.ip()))
        .ok()
        .map(|ip| ip.to_canonical())
}
