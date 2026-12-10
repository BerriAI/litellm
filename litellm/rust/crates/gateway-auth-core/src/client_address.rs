//! Which addresses may reach the proxy, decided before any credential is read. No host is asked
//! anything, so every host gets the same answer from the same settings.

use std::{
    net::{IpAddr, Ipv6Addr, SocketAddr},
    sync::Arc,
};

use ipnet::IpNet;
use litellm_config::{AddressList, GeneralSettings};

use crate::error::AddressNotAllowed;

/// The proxy's address allowlist and which of a request's addresses it reads.
#[derive(Clone, Debug, Default)]
pub struct ClientAddresses {
    /// [`general_settings.allowed_ips`](GeneralSettings::allowed_ips). Unset takes every address,
    /// and a value that is not a list of strings takes none.
    allowed: Option<Box<[String]>>,
    forwarded_for: ForwardedFor,
}

impl ClientAddresses {
    pub fn new(general: &GeneralSettings) -> Self {
        Self {
            allowed: general
                .allowed_ips
                .as_ref()
                .map(|allowed| AddressList::items(allowed).into()),
            forwarded_for: ForwardedFor::new(general),
        }
    }

    /// Whether a request's address decides anything, so a host reads it only then.
    pub fn reads_address(&self) -> bool {
        self.allowed.is_some()
    }

    /// `_check_valid_ip`: the address as written, with no range and no normalizing.
    pub fn permits(&self, origin: Origin<'_>) -> Result<(), AddressNotAllowed> {
        let Some(allowed) = &self.allowed else {
            return Ok(());
        };
        let address = origin.address(&self.forwarded_for);
        if allowed.iter().any(|entry| entry == address) {
            return Ok(());
        }
        Err(AddressNotAllowed {
            address: address.to_owned(),
        })
    }
}

/// Which `x-forwarded-for` entry names a request's client, as `get_request_ip_address` reads
/// `use_x_forwarded_for`, `x_forwarded_for_from_any_peer`, `trusted_proxy_ranges` and
/// `mcp_trusted_proxy_ranges`.
#[derive(Clone, Debug, Default)]
pub enum ForwardedFor {
    /// `use_x_forwarded_for` off: the peer.
    #[default]
    Unread,
    /// `x_forwarded_for_from_any_peer`: the first header as sent, from any peer.
    FromAnyPeer,
    /// From a peer inside these ranges, the rightmost entry outside them, else the peer. No ranges
    /// reads no header.
    FromTrustedProxies(Arc<[IpNet]>),
}

impl ForwardedFor {
    pub fn new(general: &GeneralSettings) -> Self {
        if !general.use_x_forwarded_for {
            return Self::Unread;
        }
        if general.x_forwarded_for_from_any_peer {
            return Self::FromAnyPeer;
        }
        Self::FromTrustedProxies(
            [
                &general.trusted_proxy_ranges,
                &general.mcp_trusted_proxy_ranges,
            ]
            .into_iter()
            .flatten()
            .flat_map(AddressList::items)
            .filter_map(|range| proxy_range(range.trim()))
            .collect(),
        )
    }

    /// Whether `use_x_forwarded_for` is on with no proxy named to read the header from, so every
    /// request is judged by its peer. Python warns about this at startup.
    pub fn names_no_proxy(general: &GeneralSettings) -> bool {
        general.use_x_forwarded_for
            && !general.x_forwarded_for_from_any_peer
            && general.trusted_proxy_ranges.is_none()
            && general.mcp_trusted_proxy_ranges.is_none()
    }
}

/// `ipaddress.ip_network(range, strict=False)`: a CIDR range or a single address. Anything else is
/// skipped, as Python skips an entry it cannot parse.
fn proxy_range(range: &str) -> Option<IpNet> {
    range
        .parse()
        .or_else(|_| range.parse::<IpAddr>().map(IpNet::from))
        .ok()
}

fn ip_in_proxies(address: IpAddr, proxies: &[IpNet]) -> bool {
    proxies
        .iter()
        .any(|proxy| proxy.contains(&address) || proxy.contains(&address.to_canonical()))
}

/// `ip_in_networks`, which also matches an IPv4-mapped IPv6 address against IPv4 ranges.
fn is_trusted_proxy(address: &str, proxies: &[IpNet]) -> bool {
    address
        .parse::<IpAddr>()
        .is_ok_and(|address| ip_in_proxies(address, proxies))
}

/// Like [`is_trusted_proxy`], but also strips a non-empty IPv6 scope id produced by
/// [`peer_address`] on a socket peer.
fn is_trusted_peer(peer: &str, proxies: &[IpNet]) -> bool {
    if is_trusted_proxy(peer, proxies) {
        return true;
    }
    peer.split_once('%').is_some_and(|(address, scope)| {
        !scope.is_empty()
            && address
                .parse::<Ipv6Addr>()
                .is_ok_and(|address| ip_in_proxies(IpAddr::V6(address), proxies))
    })
}

/// Where a request came from, as the host's server reports it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Origin<'a> {
    /// `request.client.host`
    pub peer: Option<&'a str>,
    /// Every `x-forwarded-for` header the request sent, in order.
    pub forwarded_for: &'a [String],
}

impl<'a> Origin<'a> {
    /// `get_request_ip_address`: the client [`ForwardedFor`] names when the request sent the
    /// header, else the peer.
    pub fn address(&self, forwarded_for: &ForwardedFor) -> &'a str {
        let peer = self.peer.unwrap_or_default();
        match (forwarded_for, self.forwarded_for) {
            (ForwardedFor::Unread, _) | (_, []) => peer,
            (ForwardedFor::FromAnyPeer, [first, ..]) => first,
            (ForwardedFor::FromTrustedProxies(proxies), lines) => {
                if !is_trusted_peer(peer, proxies) {
                    return peer;
                }
                lines
                    .iter()
                    .rev()
                    .flat_map(|line| line.rsplit(','))
                    .map(str::trim)
                    .filter(|hop| !hop.is_empty())
                    .find(|hop| !is_trusted_proxy(hop, proxies))
                    .unwrap_or(peer)
            }
        }
    }
}

/// The peer as Python's `_restore_peer` writes it: the address alone, and an IPv6 one with its
/// numeric scope.
pub fn peer_address(peer: SocketAddr) -> String {
    match peer {
        SocketAddr::V6(peer) if peer.scope_id() != 0 => {
            format!("{}%{}", peer.ip(), peer.scope_id())
        }
        _ => peer.ip().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn list(entries: &[&str]) -> AddressList {
        AddressList::Valid(entries.iter().map(|entry| (*entry).to_owned()).collect())
    }

    fn general(
        use_x_forwarded_for: bool,
        trusted_proxy_ranges: Option<&[&str]>,
        mcp_trusted_proxy_ranges: Option<&[&str]>,
    ) -> GeneralSettings {
        GeneralSettings {
            use_x_forwarded_for,
            trusted_proxy_ranges: trusted_proxy_ranges.map(list),
            mcp_trusted_proxy_ranges: mcp_trusted_proxy_ranges.map(list),
            ..GeneralSettings::default()
        }
    }

    fn addresses(allowed: Option<AddressList>, general: GeneralSettings) -> ClientAddresses {
        ClientAddresses::new(&GeneralSettings {
            allowed_ips: allowed,
            ..general
        })
    }

    fn lines(sent: &[&str]) -> Vec<String> {
        sent.iter().map(|line| (*line).to_owned()).collect()
    }

    fn refused(address: &str) -> Result<(), AddressNotAllowed> {
        Err(AddressNotAllowed {
            address: address.to_owned(),
        })
    }

    #[rstest]
    #[case::unset_takes_every_address(None, general(false, None, None), Some("10.0.0.9"), &[], Ok(()))]
    #[case::a_listed_peer(Some(list(&["10.0.0.1", "10.0.0.2"])), general(false, None, None), Some("10.0.0.2"), &[], Ok(()))]
    #[case::an_unlisted_peer(Some(list(&["10.0.0.1"])), general(false, None, None), Some("10.0.0.9"), &[], refused("10.0.0.9"))]
    #[case::an_empty_list_takes_none(Some(list(&[])), general(false, None, None), Some("10.0.0.1"), &[], refused("10.0.0.1"))]
    #[case::a_malformed_list_takes_none(
        Some(AddressList::Malformed),
        general(false, None, None),
        Some("10.0.0.1"),
        &[],
        refused("10.0.0.1")
    )]
    #[case::no_peer_is_the_empty_address(Some(list(&["10.0.0.1"])), general(false, None, None), None, &[], refused(""))]
    #[case::an_unread_forwarded_header_changes_nothing(Some(list(&["10.0.0.1"])), general(false, None, None), Some("10.0.0.1"), &["10.0.0.9"], Ok(()))]
    #[case::a_header_from_an_untrusted_peer_changes_nothing(Some(list(&["10.0.0.1"])), general(true, None, None), Some("10.0.0.1"), &["10.0.0.9"], Ok(()))]
    #[case::a_header_from_a_trusted_proxy_replaces_the_peer(Some(list(&["10.0.0.1"])), general(true, Some(&["10.0.0.1"]), None), Some("10.0.0.1"), &["10.0.0.9"], refused("10.0.0.9"))]
    #[case::a_resolved_client_that_is_listed(Some(list(&["203.0.113.9"])), general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["192.0.2.1, 203.0.113.9, 10.0.0.2"], Ok(()))]
    #[case::no_forwarded_header_falls_back_to_the_peer(Some(list(&["10.0.0.1"])), general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &[], Ok(()))]
    fn the_address_is_checked_against_allowed_ips(
        #[case] allowed: Option<AddressList>,
        #[case] general: GeneralSettings,
        #[case] peer: Option<&str>,
        #[case] sent: &[&str],
        #[case] expected: Result<(), AddressNotAllowed>,
    ) {
        let forwarded_for = lines(sent);
        let origin = Origin {
            peer,
            forwarded_for: &forwarded_for,
        };

        assert_eq!(addresses(allowed, general).permits(origin), expected);
    }

    #[rstest]
    #[case::off(general(false, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.9"], "10.0.0.1")]
    #[case::no_ranges(general(true, None, None), Some("10.0.0.1"), &["203.0.113.9"], "10.0.0.1")]
    #[case::empty_ranges(general(true, Some(&[]), None), Some("10.0.0.1"), &["203.0.113.9"], "10.0.0.1")]
    #[case::a_peer_outside_the_ranges(general(true, Some(&["10.0.0.0/8"]), None), Some("198.51.100.7"), &["203.0.113.9"], "198.51.100.7")]
    #[case::a_peer_inside_the_ranges(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.9"], "203.0.113.9")]
    #[case::a_peer_inside_the_mcp_ranges(general(true, None, Some(&["10.0.0.0/8"])), Some("10.0.0.1"), &["203.0.113.9"], "203.0.113.9")]
    #[case::trusted_hops_are_skipped_from_the_right(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["198.51.100.4, 10.1.1.1, 10.0.0.9"], "198.51.100.4")]
    #[case::entries_left_of_the_client_are_not_read(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.66, 198.51.100.4"], "198.51.100.4")]
    #[case::separate_header_lines_are_one_chain(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.66", "198.51.100.4"], "198.51.100.4")]
    #[case::every_hop_trusted_is_the_peer(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["10.1.1.1, 10.0.0.9"], "10.0.0.1")]
    #[case::an_empty_header_is_the_peer(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &[" , "], "10.0.0.1")]
    #[case::a_blank_header_is_the_peer(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &[""], "10.0.0.1")]
    #[case::a_trailing_empty_hop_is_skipped(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.4, "], "203.0.113.4")]
    #[case::a_hop_that_is_no_address_is_the_client(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.4, unknown"], "unknown")]
    #[case::a_malformed_hop_with_percent_stops_the_walk(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.4, garbage%x"], "garbage%x")]
    #[case::a_scoped_ipv4_hop_is_not_trusted_and_stops_the_walk(general(true, Some(&["10.0.0.0/8", "1.2.3.4/32"]), None), Some("10.0.0.1"), &["203.0.113.4, 1.2.3.4%3"], "1.2.3.4%3")]
    #[case::a_scoped_trusted_ipv4_hop_is_not_skipped(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.4, 10.0.0.2%3"], "10.0.0.2%3")]
    #[case::a_scoped_ipv6_hop_is_not_stripped(general(true, Some(&["fe80::/10"]), None), Some("fe80::1%3"), &["203.0.113.4, fe80::2%3"], "fe80::2%3")]
    #[case::a_range_with_host_bits(general(true, Some(&["10.9.9.9/8"]), None), Some("10.0.0.1"), &["203.0.113.9"], "203.0.113.9")]
    #[case::an_unparsable_range_is_skipped(general(true, Some(&["proxy", "10.0.0.0/8"]), None), Some("10.0.0.1"), &["203.0.113.9"], "203.0.113.9")]
    #[case::a_mapped_peer_matches_an_ipv4_range(general(true, Some(&["10.0.0.0/8"]), None), Some("::ffff:10.0.0.1"), &["203.0.113.9"], "203.0.113.9")]
    #[case::an_ipv6_range(general(true, Some(&["2001:db8::/32"]), None), Some("2001:db8::1"), &["203.0.113.9, 2001:db8::2"], "203.0.113.9")]
    #[case::a_scoped_peer_inside_the_ranges(general(true, Some(&["fe80::/10"]), None), Some("fe80::1%3"), &["203.0.113.9"], "203.0.113.9")]
    #[case::a_scoped_peer_outside_the_ranges(general(true, Some(&["10.0.0.0/8"]), None), Some("fe80::1%3"), &["203.0.113.9"], "fe80::1%3")]
    #[case::a_scoped_peer_with_empty_scope_is_not_trusted(general(true, Some(&["fe80::/10"]), None), Some("fe80::1%"), &["203.0.113.9"], "fe80::1%")]
    #[case::a_scoped_ipv4_peer_is_not_trusted(general(true, Some(&["10.0.0.0/8"]), None), Some("10.0.0.1%3"), &["203.0.113.9"], "10.0.0.1%3")]
    #[case::no_peer(general(true, Some(&["10.0.0.0/8"]), None), None, &["203.0.113.9"], "")]
    fn the_client_is_the_rightmost_forwarded_entry_outside_the_trusted_proxies(
        #[case] general: GeneralSettings,
        #[case] peer: Option<&str>,
        #[case] sent: &[&str],
        #[case] client: &str,
    ) {
        let forwarded_for = lines(sent);
        let origin = Origin {
            peer,
            forwarded_for: &forwarded_for,
        };

        assert_eq!(origin.address(&ForwardedFor::new(&general)), client);
    }

    #[rstest]
    #[case::the_first_header_whole_from_any_peer(true, &["203.0.113.9, 10.0.0.1", "192.0.2.1"], "203.0.113.9, 10.0.0.1")]
    #[case::the_peer_without_a_header(true, &[], "198.51.100.7")]
    #[case::the_peer_with_use_x_forwarded_for_off(false, &["203.0.113.9"], "198.51.100.7")]
    fn x_forwarded_for_from_any_peer_reads_the_header_as_sent(
        #[case] use_x_forwarded_for: bool,
        #[case] sent: &[&str],
        #[case] client: &str,
    ) {
        let forwarded_for = lines(sent);
        let origin = Origin {
            peer: Some("198.51.100.7"),
            forwarded_for: &forwarded_for,
        };
        let general = GeneralSettings {
            x_forwarded_for_from_any_peer: true,
            ..general(use_x_forwarded_for, Some(&["10.0.0.0/8"]), None)
        };

        assert_eq!(origin.address(&ForwardedFor::new(&general)), client);
    }

    #[rstest]
    #[case::no_ranges(general(true, None, None), true)]
    #[case::use_x_forwarded_for_off(general(false, None, None), false)]
    #[case::empty_ranges(general(true, Some(&[]), None), true)]
    #[case::empty_mcp_ranges(general(true, None, Some(&[])), true)]
    #[case::unparsable_ranges_only(general(true, Some(&["not-a-cidr"]), None), true)]
    #[case::trusted_ranges(general(true, Some(&["10.0.0.0/8"]), None), false)]
    #[case::mcp_ranges(general(true, None, Some(&["10.0.0.0/8"])), false)]
    #[case::any_peer(GeneralSettings { x_forwarded_for_from_any_peer: true, ..general(true, None, None) }, false)]
    fn only_forwarding_with_no_proxy_ranges_names_no_proxy(
        #[case] general: GeneralSettings,
        #[case] names_no_proxy: bool,
    ) {
        assert_eq!(ForwardedFor::names_no_proxy(&general), names_no_proxy);
    }

    #[rstest]
    #[case::unset(None, false)]
    #[case::a_list(Some(list(&["10.0.0.1"])), true)]
    #[case::an_empty_list(Some(list(&[])), true)]
    #[case::a_malformed_list(Some(AddressList::Malformed), true)]
    fn the_address_is_read_only_under_an_allowlist(
        #[case] allowed: Option<AddressList>,
        #[case] reads: bool,
    ) {
        assert_eq!(
            addresses(allowed, general(true, None, None)).reads_address(),
            reads
        );
    }
}
