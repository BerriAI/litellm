use litellm_config::UserIdAffix;

pub fn canonical_user_id(affixes: &[UserIdAffix], user_id: String) -> String {
    affixes
        .iter()
        .find_map(|affix| match affix {
            UserIdAffix::Prefix(prefix) => user_id.strip_prefix(prefix.as_str()),
            UserIdAffix::Suffix(suffix) => user_id.strip_suffix(suffix.as_str()),
        })
        .filter(|stripped| !stripped.is_empty())
        .map(str::to_owned)
        .unwrap_or(user_id)
}

#[cfg(test)]
mod tests {
    use litellm_config::{Affix, UserIdAffix};
    use rstest::rstest;

    use super::canonical_user_id;

    fn prefix(text: &str) -> UserIdAffix {
        UserIdAffix::Prefix(Affix::try_from(text.to_owned()).unwrap())
    }

    fn suffix(text: &str) -> UserIdAffix {
        UserIdAffix::Suffix(Affix::try_from(text.to_owned()).unwrap())
    }

    #[rstest]
    #[case::suffix(vec![suffix("_example")], "a1_example", "a1")]
    #[case::prefix(vec![prefix("ext-")], "ext-a1", "a1")]
    #[case::first_matching_rule_wins(vec![suffix("_example"), prefix("ext-")], "ext-a1_example", "ext-a1")]
    #[case::later_rule_applies_when_earlier_misses(vec![suffix("_example"), prefix("ext-")], "ext-a1", "a1")]
    #[case::strips_once(vec![suffix("_s")], "x_s_s", "x_s")]
    #[case::id_that_is_only_the_affix_is_kept(vec![suffix("_example")], "_example", "_example")]
    #[case::case_sensitive(vec![suffix("_example")], "a1_EXAMPLE", "a1_EXAMPLE")]
    #[case::affix_in_the_middle_is_kept(vec![suffix("_example")], "a1_example_b", "a1_example_b")]
    #[case::no_match(vec![suffix("_example")], "a1", "a1")]
    #[case::no_rules(vec![], "a1_example", "a1_example")]
    fn canonical_user_id_strips_the_first_matching_affix_once(
        #[case] affixes: Vec<UserIdAffix>,
        #[case] user_id: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(canonical_user_id(&affixes, user_id.to_owned()), expected);
    }
}
