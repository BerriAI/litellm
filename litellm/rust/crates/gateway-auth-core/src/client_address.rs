//! Which addresses may reach the proxy, decided before any credential is read. No host is asked
//! anything, so every host gets the same answer from the same settings.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use litellm_config::{AddressList, GeneralSettings};

use crate::error::AddressNotAllowed;

/// The proxy's address allowlist and which of a request's addresses it reads.
#[derive(Clone, Debug, Default)]
pub struct ClientAddresses {
    /// [`general_settings.allowed_ips`](GeneralSettings::allowed_ips). Unset takes every address,
    /// and a value that is not a list of strings takes none.
    allowed: Option<Box<[Entry]>>,
    /// [`general_settings.use_x_forwarded_for`](GeneralSettings::use_x_forwarded_for)
    use_x_forwarded_for: bool,
}

impl ClientAddresses {
    pub fn new(general: &GeneralSettings) -> Self {
        Self {
            allowed: general.allowed_ips.as_ref().map(|allowed| {
                AddressList::items(allowed)
                    .iter()
                    .map(|entry| Entry::new(entry))
                    .collect()
            }),
            use_x_forwarded_for: general.use_x_forwarded_for,
        }
    }

    /// Whether a request's address decides anything, so a host reads it only then.
    pub fn reads_address(&self) -> bool {
        self.allowed.is_some()
    }

    /// `_check_valid_ip`: an entry takes the address written the same way, and otherwise the
    /// addresses in its range.
    pub fn permits(&self, origin: Origin<'_>) -> Result<(), AddressNotAllowed> {
        let Some(allowed) = &self.allowed else {
            return Ok(());
        };
        let address = origin.address(self.use_x_forwarded_for);
        let parsed = address.parse().ok().map(unmapped);
        if allowed.iter().any(|entry| entry.takes(address, parsed)) {
            return Ok(());
        }
        Err(AddressNotAllowed {
            address: address.to_owned(),
        })
    }
}

/// One `allowed_ips` entry: an address or a CIDR range. An entry that is neither, or that names
/// an IPv6 zone, takes only the address written exactly as it is.
#[derive(Clone, Debug)]
struct Entry {
    written: String,
    range: Option<Range>,
}

impl Entry {
    fn new(written: &str) -> Self {
        Self {
            written: written.to_owned(),
            range: Range::parse(written),
        }
    }

    fn takes(&self, address: &str, parsed: Option<IpAddr>) -> bool {
        self.written == address
            || parsed
                .zip(self.range)
                .is_some_and(|(parsed, range)| range.contains(parsed))
    }
}

/// An IPv4-mapped IPv6 address as the IPv4 address it carries, so a dual-stack listener's
/// IPv4 peers match IPv4 entries.
fn unmapped(address: IpAddr) -> IpAddr {
    match address {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(address, IpAddr::V4),
        IpAddr::V4(_) => address,
    }
}

/// The addresses a CIDR range holds. A range inside `::ffff:0:0/96` is the IPv4 range it maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Range {
    V4 { network: u32, mask: u32 },
    V6 { network: u128, mask: u128 },
}

impl Range {
    fn parse(entry: &str) -> Option<Self> {
        let (address, prefix) = match entry.split_once('/') {
            Some((address, prefix)) => (address, Some(prefix)),
            None => (entry, None),
        };
        let address: IpAddr = address.parse().ok()?;
        let width = if address.is_ipv4() { 32 } else { 128 };
        let prefix = match prefix {
            Some(prefix) if prefix.bytes().all(|digit| digit.is_ascii_digit()) => {
                prefix.parse().ok().filter(|prefix| *prefix <= width)?
            }
            Some(_) => return None,
            None => width,
        };
        Some(match address {
            IpAddr::V4(v4) => Self::v4(v4, prefix),
            IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
                Some(mapped) if prefix >= 96 => Self::v4(mapped, prefix - 96),
                _ => {
                    let mask = u128::MAX.checked_shl(128 - prefix).unwrap_or(0);
                    Self::V6 {
                        network: v6.to_bits() & mask,
                        mask,
                    }
                }
            },
        })
    }

    fn v4(address: Ipv4Addr, prefix: u32) -> Self {
        let mask = u32::MAX.checked_shl(32 - prefix).unwrap_or(0);
        Self::V4 {
            network: address.to_bits() & mask,
            mask,
        }
    }

    fn contains(self, address: IpAddr) -> bool {
        match (self, address) {
            (Self::V4 { network, mask }, IpAddr::V4(address)) => {
                address.to_bits() & mask == network
            }
            (Self::V6 { network, mask }, IpAddr::V6(address)) => {
                address.to_bits() & mask == network
            }
            _ => false,
        }
    }
}

/// Where a request came from, as the host's server reports it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Origin<'a> {
    /// `request.client.host`
    pub peer: Option<&'a str>,
    /// The `x-forwarded-for` header as the request sent it.
    pub forwarded_for: Option<&'a str>,
}

impl<'a> Origin<'a> {
    /// `get_request_ip_address`: the forwarded header whole when the operator reads it and the
    /// request sent one, else the peer.
    pub fn address(&self, use_x_forwarded_for: bool) -> &'a str {
        match self.forwarded_for {
            Some(forwarded) if use_x_forwarded_for => forwarded,
            _ => self.peer.unwrap_or_default(),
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

    fn addresses(allowed: Option<AddressList>, use_x_forwarded_for: bool) -> ClientAddresses {
        ClientAddresses::new(&GeneralSettings {
            allowed_ips: allowed,
            use_x_forwarded_for,
            ..GeneralSettings::default()
        })
    }

    fn refused(address: &str) -> Result<(), AddressNotAllowed> {
        Err(AddressNotAllowed {
            address: address.to_owned(),
        })
    }

    #[rstest]
    #[case::unset_takes_every_address(None, false, Some("10.0.0.9"), None, Ok(()))]
    #[case::a_listed_peer(Some(list(&["10.0.0.1", "10.0.0.2"])), false, Some("10.0.0.2"), None, Ok(()))]
    #[case::an_unlisted_peer(Some(list(&["10.0.0.1"])), false, Some("10.0.0.9"), None, refused("10.0.0.9"))]
    #[case::an_empty_list_takes_none(Some(list(&[])), false, Some("10.0.0.1"), None, refused("10.0.0.1"))]
    #[case::a_malformed_list_takes_none(
        Some(AddressList::Malformed),
        false,
        Some("10.0.0.1"),
        None,
        refused("10.0.0.1")
    )]
    #[case::no_peer_is_the_empty_address(Some(list(&["10.0.0.1"])), false, None, None, refused(""))]
    #[case::an_unread_forwarded_header_changes_nothing(Some(list(&["10.0.0.1"])), false, Some("10.0.0.1"), Some("10.0.0.9"), Ok(()))]
    #[case::a_read_forwarded_header_replaces_the_peer(Some(list(&["10.0.0.1"])), true, Some("10.0.0.1"), Some("10.0.0.9"), refused("10.0.0.9"))]
    #[case::a_read_forwarded_header_that_is_listed(Some(list(&["10.0.0.9"])), true, Some("10.0.0.1"), Some("10.0.0.9"), Ok(()))]
    #[case::the_forwarded_header_is_compared_whole(Some(list(&["10.0.0.9"])), true, Some("10.0.0.1"), Some("10.0.0.9, 10.0.0.1"), refused("10.0.0.9, 10.0.0.1"))]
    #[case::a_mapped_peer_of_a_listed_address(Some(list(&["192.0.2.7"])), false, Some("::ffff:192.0.2.7"), None, Ok(()))]
    #[case::a_peer_of_a_listed_mapped_address(Some(list(&["::ffff:192.0.2.7"])), false, Some("192.0.2.7"), None, Ok(()))]
    #[case::a_mapped_peer_of_another_address(Some(list(&["192.0.2.7"])), false, Some("::ffff:192.0.2.8"), None, refused("::ffff:192.0.2.8"))]
    #[case::a_peer_in_a_listed_range(Some(list(&["192.0.2.0/24"])), false, Some("192.0.2.255"), None, Ok(()))]
    #[case::a_mapped_peer_in_a_listed_range(Some(list(&["192.0.2.0/24"])), false, Some("::ffff:192.0.2.7"), None, Ok(()))]
    #[case::a_peer_in_a_range_written_with_host_bits(Some(list(&["192.0.2.9/24"])), false, Some("192.0.2.7"), None, Ok(()))]
    #[case::a_peer_in_a_mapped_range(Some(list(&["::ffff:192.0.2.0/120"])), false, Some("192.0.2.7"), None, Ok(()))]
    #[case::a_peer_outside_a_listed_range(Some(list(&["192.0.2.0/24"])), false, Some("192.0.3.0"), None, refused("192.0.3.0"))]
    #[case::an_ipv6_peer_in_a_listed_range(Some(list(&["2001:db8::/32"])), false, Some("2001:db8::7"), None, Ok(()))]
    #[case::an_ipv6_peer_outside_a_listed_range(Some(list(&["2001:db8::/32"])), false, Some("2001:db9::7"), None, refused("2001:db9::7"))]
    #[case::an_ipv6_peer_written_another_way(Some(list(&["2001:db8::7"])), false, Some("2001:0db8:0:0:0:0:0:7"), None, Ok(()))]
    #[case::a_mapped_peer_is_not_in_an_ipv6_range(Some(list(&["::/0"])), false, Some("::ffff:192.0.2.7"), None, refused("::ffff:192.0.2.7"))]
    #[case::the_whole_ipv4_range(Some(list(&["0.0.0.0/0"])), false, Some("192.0.2.7"), None, Ok(()))]
    #[case::an_entry_that_is_no_range_takes_nothing_else(Some(list(&["not-an-address", "192.0.2.0/33", "192.0.2.0/+24"])), false, Some("192.0.2.7"), None, refused("192.0.2.7"))]
    #[case::a_range_written_with_a_netmask_takes_nothing(Some(list(&["192.0.2.0/255.255.255.0", "192.0.2.7/0.0.0.0"])), false, Some("192.0.2.7"), None, refused("192.0.2.7"))]
    #[case::an_entry_that_is_no_range_leaves_the_others(Some(list(&["not-an-address", "192.0.2.0/24"])), false, Some("192.0.2.7"), None, Ok(()))]
    #[case::a_zoned_entry_takes_only_its_zone(Some(list(&["fe80::1%3"])), false, Some("fe80::1"), None, refused("fe80::1"))]
    #[case::a_zoned_peer_is_in_no_range(Some(list(&["fe80::/10"])), false, Some("fe80::1%3"), None, refused("fe80::1%3"))]
    #[case::a_read_forwarded_header_in_a_listed_range(Some(list(&["192.0.2.0/24"])), true, Some("198.51.100.1"), Some("192.0.2.7"), Ok(()))]
    #[case::a_forwarded_list_is_in_no_range(Some(list(&["192.0.2.0/24"])), true, Some("192.0.2.7"), Some("192.0.2.7, 192.0.2.8"), refused("192.0.2.7, 192.0.2.8"))]
    #[case::no_peer_is_in_no_range(Some(list(&["0.0.0.0/0"])), false, None, None, refused(""))]
    #[case::no_forwarded_header_falls_back_to_the_peer(Some(list(&["10.0.0.1"])), true, Some("10.0.0.1"), None, Ok(()))]
    fn the_address_is_checked_against_allowed_ips(
        #[case] allowed: Option<AddressList>,
        #[case] use_x_forwarded_for: bool,
        #[case] peer: Option<&str>,
        #[case] forwarded_for: Option<&str>,
        #[case] expected: Result<(), AddressNotAllowed>,
    ) {
        let origin = Origin {
            peer,
            forwarded_for,
        };

        assert_eq!(
            addresses(allowed, use_x_forwarded_for).permits(origin),
            expected
        );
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
        assert_eq!(addresses(allowed, true).reads_address(), reads);
    }
}
