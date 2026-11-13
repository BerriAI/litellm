//! PII entity detection (email, phone, payment card, national ids, IP address) with the
//! checksums that separate real identifiers from look-alike digit runs.

use std::net::{Ipv4Addr, Ipv6Addr};
use std::ops::Range;
use std::str::FromStr;
use std::sync::LazyLock;

use regex::Regex;

use super::{Finding, Normalized, resolve};

/// Bump when a pattern or validator changes; recorded with redacted content.
pub const PATTERNS_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PiiEntity {
    Email,
    Phone,
    CreditCard,
    UsSsn,
    CnIdCard,
    IpAddress,
}

persisted_names!(PiiEntity, as_str, {
    Email => "email",
    Phone => "phone",
    CreditCard => "credit_card",
    UsSsn => "us_ssn",
    CnIdCard => "cn_id_card",
    IpAddress => "ip_address",
});

impl PiiEntity {
    pub const ALL: [PiiEntity; 6] = [
        PiiEntity::Email,
        PiiEntity::Phone,
        PiiEntity::CreditCard,
        PiiEntity::UsSsn,
        PiiEntity::CnIdCard,
        PiiEntity::IpAddress,
    ];
}

/// How a regex match is turned into findings: validated as a whole, or split into the
/// validated sub-ranges it contains (offsets relative to the match).
#[derive(Clone, Copy)]
enum Check {
    Whole(fn(&str) -> bool),
    Parts(fn(&str) -> Vec<Range<usize>>),
}

struct Rule {
    entity: PiiEntity,
    pattern: &'static str,
    check: Check,
}

static RULES: [Rule; 7] = [
    Rule {
        entity: PiiEntity::Email,
        pattern: r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}",
        check: Check::Whole(always),
    },
    Rule {
        entity: PiiEntity::Phone,
        pattern: r"\+[1-9][0-9]{6,14}(?-u:\b)|(?:\([0-9]{3}\)|(?-u:\b)[0-9]{3})[\s.\-][0-9]{3}[\s.\-][0-9]{4}(?-u:\b)|(?-u:\b)1[3-9][0-9]{9}(?-u:\b)",
        check: Check::Whole(always),
    },
    Rule {
        entity: PiiEntity::CreditCard,
        pattern: r"(?-u:\b)[0-9]+(?:[ \-][0-9]+)*(?-u:\b)",
        check: Check::Parts(card_parts),
    },
    Rule {
        entity: PiiEntity::UsSsn,
        pattern: r"(?-u:\b)[0-9]{3}-[0-9]{2}-[0-9]{4}(?-u:\b)",
        check: Check::Whole(us_ssn),
    },
    Rule {
        entity: PiiEntity::CnIdCard,
        pattern: r"(?-u:\b)[1-9][0-9]{5}(?:19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?-u:\b)",
        check: Check::Whole(cn_id_card),
    },
    Rule {
        entity: PiiEntity::IpAddress,
        pattern: r"(?-u:\b)(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?-u:\b)",
        check: Check::Whole(ipv4),
    },
    Rule {
        entity: PiiEntity::IpAddress,
        pattern: r"(?i)(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}",
        check: Check::Whole(ipv6),
    },
];

fn always(_: &str) -> bool {
    true
}

fn digits(s: &str) -> Vec<u32> {
    s.chars().filter_map(|c| c.to_digit(10)).collect()
}

const CARD_DIGITS: std::ops::RangeInclusive<usize> = 13..=19;

fn doubled(d: u32) -> u32 {
    let twice = d * 2;
    if twice > 9 { twice - 9 } else { twice }
}

/// Every Luhn-valid run of 13 to 19 digits that starts and ends on a separator boundary of
/// `run` (digit groups split by spaces or dashes). Noise groups before or after a real card
/// number cannot hide it, and overlapping candidates are all reported.
fn card_parts(run: &str) -> Vec<Range<usize>> {
    let mut groups: Vec<(Range<usize>, usize, usize)> = Vec::new();
    let mut digits: Vec<u32> = Vec::new();
    let mut open: Option<usize> = None;
    for (i, c) in run.char_indices().chain(std::iter::once((run.len(), ' '))) {
        match (c.to_digit(10), open) {
            (Some(d), None) => {
                open = Some(i);
                groups.push((i..i, digits.len(), 0));
                digits.push(d);
            }
            (Some(d), Some(_)) => digits.push(d),
            (None, Some(start)) => {
                open = None;
                if let Some(g) = groups.last_mut() {
                    g.0 = start..i;
                    g.2 = digits.len() - g.1;
                }
            }
            (None, None) => {}
        }
    }
    let mut dbl_even = vec![0u32];
    let mut dbl_odd = vec![0u32];
    for (j, d) in digits.iter().enumerate() {
        let (even, odd) = if j % 2 == 0 {
            (doubled(*d), *d)
        } else {
            (*d, doubled(*d))
        };
        dbl_even.push(dbl_even.last().copied().unwrap_or(0) + even);
        dbl_odd.push(dbl_odd.last().copied().unwrap_or(0) + odd);
    }
    let luhn = |from: usize, to: usize| {
        let table = if (to - 1).is_multiple_of(2) {
            &dbl_odd
        } else {
            &dbl_even
        };
        match (table.get(to), table.get(from)) {
            (Some(hi), Some(lo)) => (hi - lo) % 10 == 0,
            _ => false,
        }
    };
    let mut parts = Vec::new();
    for (a, (first, from, _)) in groups.iter().enumerate() {
        let mut count = 0;
        for (last, _, n) in groups.get(a..).into_iter().flatten() {
            count += n;
            if count > *CARD_DIGITS.end() {
                break;
            }
            if CARD_DIGITS.contains(&count) && luhn(*from, from + count) {
                parts.push(first.start..last.end);
            }
        }
    }
    parts
}

fn us_ssn(s: &str) -> bool {
    let mut parts = s.split('-');
    let (Some(area), Some(group), Some(serial)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    area != "000" && area != "666" && !area.starts_with('9') && group != "00" && serial != "0000"
}

fn cn_id_card(s: &str) -> bool {
    const WEIGHTS: [u32; 17] = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2];
    const CHECK: &[u8; 11] = b"10X98765432";
    let d = digits(s.get(..17).unwrap_or_default());
    if d.len() != 17 {
        return false;
    }
    let sum: u32 = d.iter().zip(WEIGHTS).map(|(v, w)| v * w).sum();
    let expected = CHECK.get((sum % 11) as usize).copied();
    let last = s.bytes().last().map(|b| b.to_ascii_uppercase());
    expected.is_some() && expected == last
}

fn ipv4(s: &str) -> bool {
    Ipv4Addr::from_str(s).is_ok()
}

/// At least two hex groups, so `::`, `::1` and the `d::` of `std::vector` are not addresses.
fn ipv6(s: &str) -> bool {
    Ipv6Addr::from_str(s).is_ok() && s.split(':').filter(|g| !g.is_empty()).count() >= 2
}

struct Compiled {
    entity: PiiEntity,
    re: Regex,
    check: Check,
}

static COMPILED: LazyLock<Result<Vec<Compiled>, regex::Error>> = LazyLock::new(|| {
    RULES
        .iter()
        .map(|r| {
            Regex::new(r.pattern).map(|re| Compiled {
                entity: r.entity,
                re,
                check: r.check,
            })
        })
        .collect()
});

/// Findings for the requested entities, mapped to byte offsets of `text`. When the pattern
/// set cannot compile, every requested entity is reported over the whole text.
pub fn scan(text: &str, entities: &[PiiEntity]) -> Vec<Finding<PiiEntity>> {
    let Ok(rules) = &*COMPILED else {
        return unavailable(text, entities);
    };
    let normalized = Normalized::new(text, false);
    let found = rules
        .iter()
        .filter(|r| entities.contains(&r.entity))
        .flat_map(|r| {
            r.re.find_iter(&normalized.text).flat_map(move |m| {
                let ranges = match r.check {
                    Check::Whole(valid) if valid(m.as_str()) => vec![m.range()],
                    Check::Whole(_) => Vec::new(),
                    Check::Parts(split) => split(m.as_str())
                        .into_iter()
                        .map(|p| m.start() + p.start..m.start() + p.end)
                        .collect(),
                };
                ranges.into_iter().map(move |range| Finding {
                    kind: r.entity,
                    range,
                })
            })
        })
        .collect();
    resolve(found)
        .into_iter()
        .map(|f| Finding {
            kind: f.kind,
            range: normalized.original(f.range),
        })
        .collect()
}

fn unavailable(text: &str, entities: &[PiiEntity]) -> Vec<Finding<PiiEntity>> {
    if text.is_empty() {
        return Vec::new();
    }
    entities
        .iter()
        .map(|e| Finding {
            kind: *e,
            range: 0..text.len(),
        })
        .collect()
}
