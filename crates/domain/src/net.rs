//! Pure network address rules: classification shared by credential validation and outbound URL
//! policy, and client IP resolution through trusted proxies.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use ipnet::IpNet;
use url::{Host, Url};

/// True when the URL host is an internal address literal or `localhost` (`*.localhost` resolves to
/// loopback, RFC 6761). Other names are not resolved here; connect-time policy enforces them.
pub fn is_internal_host_literal(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        Host::Ipv4(ip) => is_internal_ip(IpAddr::V4(ip)),
        Host::Ipv6(ip) => is_internal_ip(IpAddr::V6(ip)),
        Host::Domain(name) => {
            let name = name.trim_end_matches('.').to_ascii_lowercase();
            name == "localhost" || name.ends_with(".localhost")
        }
    })
}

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

/// Cloud metadata endpoints outside link-local (169.254.169.254 and its neighbours fall in the
/// link-local range): AWS IMDS over IPv6, EC2 IPv6 DNS, Alibaba Cloud.
const METADATA_V6: [Ipv6Addr; 2] = [
    Ipv6Addr::new(0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254),
    Ipv6Addr::new(0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x23),
];
const METADATA_V4: Ipv4Addr = Ipv4Addr::new(100, 100, 100, 200);

/// The floor no allow-list can lift (§8.14.1, E-T20-1): loopback, "this network" 0.0.0.0/8 and
/// `::`, link-local 169.254.0.0/16 and fe80::/10, cloud metadata addresses, multicast and
/// broadcast. An IPv6 form embedding an IPv4 address is judged by that address.
pub fn is_never_reachable(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_never_reachable_v4(v4),
        IpAddr::V6(v6) => match embedded_v4(v6) {
            Some((_, v4)) => is_never_reachable_v4(v4),
            None => {
                let s = v6.segments();
                (s[0] & 0xffc0) == 0xfe80 || v6.is_multicast() || METADATA_V6.contains(&v6)
            }
        },
    }
}

fn is_never_reachable_v4(ip: Ipv4Addr) -> bool {
    let [a, ..] = ip.octets();
    a == 0
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip == METADATA_V4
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

/// IPv6 forms that carry an IPv4 address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Embedding {
    /// `::ffff:0:0/96`.
    Mapped,
    /// IPv4-compatible `::/96` (deprecated, includes `::` and `::1`).
    Compatible,
    /// SIIT IPv4-translated `::ffff:0:0:0/96`.
    Translated,
    /// NAT64 `64:ff9b::/96`.
    Nat64,
    /// Local-use NAT64 `64:ff9b:1::/48` (IPv4 in the low 32 bits).
    LocalNat64,
    /// 6to4 `2002::/16`.
    SixToFour,
}

fn v4_of(hi: u16, lo: u16) -> Ipv4Addr {
    let [a, b] = hi.to_be_bytes();
    let [c, d] = lo.to_be_bytes();
    Ipv4Addr::new(a, b, c, d)
}

/// The IPv4 address an IPv6 address embeds, and how. The single decoder of both
/// `is_internal_ip` and `is_never_reachable`.
fn embedded_v4(ip: Ipv6Addr) -> Option<(Embedding, Ipv4Addr)> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return Some((Embedding::Mapped, v4));
    }
    let s = ip.segments();
    let low = v4_of(s[6], s[7]);
    if s[..6] == [0; 6] {
        Some((Embedding::Compatible, low))
    } else if s[..6] == [0, 0, 0, 0, 0xffff, 0] {
        Some((Embedding::Translated, low))
    } else if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        Some((Embedding::Nat64, low))
    } else if s[..3] == [0x64, 0xff9b, 1] {
        Some((Embedding::LocalNat64, low))
    } else if s[0] == 0x2002 {
        Some((Embedding::SixToFour, v4_of(s[1], s[2])))
    } else {
        None
    }
}

fn is_internal_v6(ip: Ipv6Addr) -> bool {
    match embedded_v4(ip) {
        // Denied whole (D20): no public address is ever written in these forms.
        Some((Embedding::Compatible | Embedding::Translated | Embedding::LocalNat64, _)) => {
            return true;
        }
        // The embedded IPv4 is what the packet reaches.
        Some((Embedding::Mapped | Embedding::Nat64 | Embedding::SixToFour, v4)) => {
            return is_internal_v4(v4);
        }
        None => {}
    }
    let s = ip.segments();
    let teredo = s[..2] == [0x2001, 0];
    let documentation = s[..2] == [0x2001, 0x0db8];
    let discard_only = s[..4] == [0x100, 0, 0, 0];
    teredo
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
