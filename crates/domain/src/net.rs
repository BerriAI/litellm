//! Pure network address classification shared by credential validation and outbound URL policy.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// True for addresses an outbound request must never reach on a tenant's behalf: unspecified and
/// "this network" (0.0.0.0/8), loopback, RFC1918 private, link-local (incl. the 169.254.169.254
/// metadata address), CGNAT 100.64.0.0/10, multicast, reserved 240.0.0.0/4 (incl. broadcast),
/// IPv6 unique-local fc00::/7, link-local fe80::/10 and multicast, plus IPv6 forms that embed an
/// IPv4 address (IPv4-mapped, IPv4-compatible, NAT64 64:ff9b::/96), judged by the embedded IPv4.
pub fn is_internal_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_internal_v4(v4),
        IpAddr::V6(v6) => is_internal_v6(v6),
    }
}

fn is_internal_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    a == 0
        || a == 10
        || a == 127
        || (a == 100 && (64..=127).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 168)
        || a >= 224
}

fn is_internal_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4() {
        // Covers IPv4-mapped and IPv4-compatible (::a.b.c.d, which includes :: and ::1).
        return is_internal_v4(v4);
    }
    let s = ip.segments();
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        let [a, b] = s[6].to_be_bytes();
        let [c, d] = s[7].to_be_bytes();
        return is_internal_v4(Ipv4Addr::new(a, b, c, d));
    }
    (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80 || (s[0] & 0xff00) == 0xff00
}
