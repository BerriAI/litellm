//! PII entity detection (email, phone, payment card, national ids, IP address) with the
//! checksums that separate real identifiers from look-alike digit runs.

use std::net::{Ipv4Addr, Ipv6Addr};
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

struct Rule {
    entity: PiiEntity,
    pattern: &'static str,
    valid: fn(&str) -> bool,
}

static RULES: [Rule; 7] = [
    Rule {
        entity: PiiEntity::Email,
        pattern: r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}",
        valid: always,
    },
    Rule {
        entity: PiiEntity::Phone,
        pattern: r"\+[1-9][0-9]{6,14}(?-u:\b)|(?:\([0-9]{3}\)|(?-u:\b)[0-9]{3})[\s.\-][0-9]{3}[\s.\-][0-9]{4}(?-u:\b)|(?-u:\b)1[3-9][0-9]{9}(?-u:\b)",
        valid: always,
    },
    Rule {
        entity: PiiEntity::CreditCard,
        pattern: r"(?-u:\b)[0-9](?:[ \-]?[0-9]){12,18}(?-u:\b)",
        valid: payment_card,
    },
    Rule {
        entity: PiiEntity::UsSsn,
        pattern: r"(?-u:\b)[0-9]{3}-[0-9]{2}-[0-9]{4}(?-u:\b)",
        valid: us_ssn,
    },
    Rule {
        entity: PiiEntity::CnIdCard,
        pattern: r"(?-u:\b)[1-9][0-9]{5}(?:19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?-u:\b)",
        valid: cn_id_card,
    },
    Rule {
        entity: PiiEntity::IpAddress,
        pattern: r"(?-u:\b)(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?-u:\b)",
        valid: ipv4,
    },
    Rule {
        entity: PiiEntity::IpAddress,
        pattern: r"(?i)(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}",
        valid: ipv6,
    },
];

fn always(_: &str) -> bool {
    true
}

fn digits(s: &str) -> Vec<u32> {
    s.chars().filter_map(|c| c.to_digit(10)).collect()
}

fn payment_card(s: &str) -> bool {
    let d = digits(s);
    if !(13..=19).contains(&d.len()) {
        return false;
    }
    let sum: u32 = d
        .iter()
        .rev()
        .enumerate()
        .map(|(i, v)| {
            if i % 2 == 1 {
                let doubled = v * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            } else {
                *v
            }
        })
        .sum();
    sum % 10 == 0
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
    valid: fn(&str) -> bool,
}

static COMPILED: LazyLock<Result<Vec<Compiled>, regex::Error>> = LazyLock::new(|| {
    RULES
        .iter()
        .map(|r| {
            Regex::new(r.pattern).map(|re| Compiled {
                entity: r.entity,
                re,
                valid: r.valid,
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
            r.re.find_iter(&normalized.text)
                .filter(move |m| (r.valid)(m.as_str()))
                .map(move |m| Finding {
                    kind: r.entity,
                    range: m.range(),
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
