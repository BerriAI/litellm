//! Which groups an operator turned on, and the gate that strips every field outside them before a
//! record is aggregated.

use std::collections::BTreeSet;

use strum::VariantArray;

use crate::records::{
    ALLOWED_HEADER_KEYS, OTHER_HEADER_KEY, RequestRecord, TelemetryGroup, TokenCounts,
};

/// A set of groups whose requirements are all met. [`Consent::default`] turns everything off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Consent(BTreeSet<TelemetryGroup>);

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConsentError {
    #[error("telemetry group {:?} needs {:?} turned on too", <&str>::from(*group), <&str>::from(*requires))]
    MissingRequirement {
        group: TelemetryGroup,
        requires: TelemetryGroup,
    },
    #[error("unknown telemetry group {0:?}")]
    UnknownGroup(String),
}

impl Consent {
    pub fn of(groups: impl IntoIterator<Item = TelemetryGroup>) -> Result<Self, ConsentError> {
        let chosen: BTreeSet<TelemetryGroup> = groups.into_iter().collect();
        let missing = chosen.iter().find_map(|&group| {
            group
                .requires()
                .filter(|requires| !chosen.contains(requires))
                .map(|requires| ConsentError::MissingRequirement { group, requires })
        });
        match missing {
            Some(error) => Err(error),
            None => Ok(Self(chosen)),
        }
    }

    /// Comma-separated names as `LITELLM_TELEMETRY_GROUPS` spells them, blanks ignored.
    pub fn parse(names: &str) -> Result<Self, ConsentError> {
        let groups = names
            .split(',')
            .map(|name| name.trim().to_ascii_lowercase())
            .filter(|name| !name.is_empty())
            .map(|name| name.parse().map_err(|_| ConsentError::UnknownGroup(name)))
            .collect::<Result<Vec<TelemetryGroup>, _>>()?;
        Self::of(groups)
    }

    pub fn allows(&self, group: TelemetryGroup) -> bool {
        std::iter::successors(Some(group), |link| link.requires())
            .all(|link| self.0.contains(&link))
    }

    pub fn is_off(&self) -> bool {
        !self.allows(TelemetryGroup::Heartbeat)
    }

    pub fn groups(&self) -> BTreeSet<TelemetryGroup> {
        TelemetryGroup::VARIANTS
            .iter()
            .copied()
            .filter(|group| self.allows(*group))
            .collect()
    }

    /// `record` with every field the groups do not allow emptied.
    pub(crate) fn gate(&self, record: RequestRecord) -> RequestRecord {
        let tokens = self.allows(TelemetryGroup::TokenInfo);
        let taxonomy = self.allows(TelemetryGroup::RequestTaxonomy);
        let details = self.allows(TelemetryGroup::EventDetails);
        RequestRecord {
            tokens: if tokens {
                record.tokens
            } else {
                TokenCounts::default()
            },
            provider_cache_hit: record.provider_cache_hit && tokens,
            provider: record.provider.filter(|_| taxonomy),
            deployment_hash: record.deployment_hash.filter(|_| taxonomy),
            blocks: record.blocks.filter(|_| details),
            header_keys: match details {
                true => allowlisted(&record.header_keys),
                false => BTreeSet::new(),
            },
            ..record
        }
    }
}

fn allowlisted(header_keys: &BTreeSet<String>) -> BTreeSet<String> {
    let lowered = header_keys.iter().map(|key| key.to_ascii_lowercase());
    lowered
        .map(|key| match ALLOWED_HEADER_KEYS.contains(&key.as_str()) {
            true => key,
            false => OTHER_HEADER_KEY.to_owned(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::records::{BlockCounts, BlockType, StatusClass};

    #[rstest]
    #[case::empty("", Ok(&[][..]))]
    #[case::heartbeat_only(" Heartbeat ,", Ok(&[TelemetryGroup::Heartbeat][..]))]
    #[case::full_chain(
        "heartbeat,request_success,request_taxonomy,event_details",
        Ok(&[
            TelemetryGroup::Heartbeat,
            TelemetryGroup::RequestSuccess,
            TelemetryGroup::RequestTaxonomy,
            TelemetryGroup::EventDetails,
        ][..])
    )]
    #[case::missing_parent(
        "heartbeat,token_info",
        Err(ConsentError::MissingRequirement {
            group: TelemetryGroup::TokenInfo,
            requires: TelemetryGroup::RequestSuccess,
        })
    )]
    #[case::unknown("heartbeat,prompts", Err(ConsentError::UnknownGroup("prompts".to_owned())))]
    fn groups_parse_only_with_their_requirements(
        #[case] names: &str,
        #[case] expected: Result<&[TelemetryGroup], ConsentError>,
    ) {
        assert_eq!(
            Consent::parse(names).map(|consent| consent.groups().into_iter().collect::<Vec<_>>()),
            expected.map(<[TelemetryGroup]>::to_vec)
        );
    }

    fn full_record() -> RequestRecord {
        RequestRecord {
            endpoint: "/v1/messages".to_owned(),
            litellm_status: StatusClass::Success,
            provider: Some("anthropic".to_owned()),
            deployment_hash: Some("3f9a1c0d2b7e4a61".to_owned()),
            provider_cache_hit: true,
            tokens: TokenCounts {
                input: 10,
                output: 5,
                cache_read: 4,
            },
            blocks: Some(BlockCounts {
                total: 1,
                by_type: vec![(BlockType::Text, 1)],
            }),
            header_keys: ["Anthropic-Version", "x-request-id"]
                .map(str::to_owned)
                .into(),
            ..RequestRecord::default()
        }
    }

    #[rstest]
    fn request_success_alone_keeps_only_the_outcome() {
        let consent = Consent::parse("heartbeat,request_success").unwrap();
        assert_eq!(
            consent.gate(full_record()),
            RequestRecord {
                endpoint: "/v1/messages".to_owned(),
                litellm_status: StatusClass::Success,
                ..RequestRecord::default()
            }
        );
    }

    #[rstest]
    fn event_details_keeps_allowlisted_header_names_and_folds_the_rest() {
        let consent =
            Consent::parse("heartbeat,request_success,token_info,request_taxonomy,event_details")
                .unwrap();
        assert_eq!(
            consent.gate(full_record()).header_keys,
            ["anthropic-version", "other"].map(str::to_owned).into()
        );
    }
}
