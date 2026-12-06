use std::str::FromStr;

use litellm_python_compat::flags::str_to_bool;

pub trait Lookup {
    fn get(&self, name: &str) -> Option<String>;

    fn truthy(&self, name: &str) -> Option<String> {
        self.get(name).filter(|value| !value.is_empty())
    }

    fn is_enabled(&self, name: &str) -> Option<bool> {
        self.get(name)
            .is_some_and(|value| str_to_bool(&value) == Some(true))
            .then_some(true)
    }

    fn get_parsed<T: FromStr>(&self, name: &str) -> Option<T>
    where
        Self: Sized,
    {
        self.get(name).and_then(|value| value.trim().parse().ok())
    }
}

impl<F: Fn(&str) -> Option<String>> Lookup for F {
    fn get(&self, name: &str) -> Option<String> {
        self(name)
    }
}

pub struct ProcessEnvironment;

impl Lookup for ProcessEnvironment {
    fn get(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// The process environment captured once, as `(name, value)` pairs in the order `os.environ`
/// lists them, for code that reads several variables and must see them all as of one moment.
pub type Environment = [(String, String)];

/// The process environment, as `os.environ` holds it: every variable whose name and value are
/// valid Unicode.
pub fn process_environment() -> Vec<(String, String)> {
    std::env::vars_os()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)))
        .collect()
}

/// The value `environment` holds for `name`, the first one when it is listed twice.
pub fn variable<'a>(environment: &'a Environment, name: &str) -> Option<&'a str> {
    environment
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

pub fn resolve_non_empty(
    value: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    names: &[&str],
) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| {
            names
                .iter()
                .find_map(|name| env_lookup(name).filter(|value| !value.trim().is_empty()))
        })
}

pub trait Layer: Default {
    fn or(self, lower: Self) -> Self;
}

pub fn merge<L: Layer>(highest_precedence_first: impl IntoIterator<Item = L>) -> L {
    highest_precedence_first
        .into_iter()
        .reduce(L::or)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn env_of(values: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[test]
    fn get_keeps_a_present_empty_value_like_os_getenv_with_a_fallback() {
        let env = env_of(&[("EMPTY", "")]);
        assert_eq!(env.get("EMPTY"), Some(String::new()));
        assert_eq!(env.get("ABSENT"), None);
    }

    #[test]
    fn truthy_drops_an_empty_value_like_a_python_or_chain() {
        let env = env_of(&[("EMPTY", ""), ("SET", "value")]);
        assert_eq!(env.truthy("EMPTY"), None);
        assert_eq!(env.truthy("SET").as_deref(), Some("value"));
    }

    #[test]
    fn enabled_switches_on_for_true_words_and_never_forces_off() {
        let env = env_of(&[
            ("LOWER", "true"),
            ("PADDED", " True "),
            ("ONE", "1"),
            ("YES", "yes"),
            ("ON", "ON"),
            ("FALSE", "false"),
            ("ZERO", "0"),
            ("OFF", "off"),
            ("WORD", "enabled"),
        ]);
        assert_eq!(env.is_enabled("LOWER"), Some(true));
        assert_eq!(env.is_enabled("PADDED"), Some(true));
        assert_eq!(env.is_enabled("ONE"), Some(true));
        assert_eq!(env.is_enabled("YES"), Some(true));
        assert_eq!(env.is_enabled("ON"), Some(true));
        assert_eq!(env.is_enabled("FALSE"), None);
        assert_eq!(env.is_enabled("ZERO"), None);
        assert_eq!(env.is_enabled("OFF"), None);
        assert_eq!(env.is_enabled("WORD"), None);
        assert_eq!(env.is_enabled("ABSENT"), None);
    }

    #[test]
    fn parsed_trims_and_skips_values_that_do_not_parse() {
        let env = env_of(&[("PADDED", " 45 "), ("WORD", "soon"), ("FRACTION", "0.5")]);
        assert_eq!(env.get_parsed::<u32>("PADDED"), Some(45));
        assert_eq!(env.get_parsed::<u32>("WORD"), None);
        assert_eq!(env.get_parsed::<f64>("FRACTION"), Some(0.5));
        assert_eq!(env.get_parsed::<u32>("ABSENT"), None);
    }

    #[derive(Debug, Default, PartialEq)]
    struct Pair {
        first: Option<u8>,
        second: Option<u8>,
    }

    impl Layer for Pair {
        fn or(self, lower: Self) -> Self {
            Self {
                first: self.first.or(lower.first),
                second: self.second.or(lower.second),
            }
        }
    }

    #[test]
    fn merge_takes_each_field_from_the_highest_layer_that_sets_it() {
        let merged = merge([
            Pair {
                first: Some(1),
                second: None,
            },
            Pair {
                first: Some(2),
                second: Some(2),
            },
            Pair {
                first: Some(3),
                second: Some(3),
            },
        ]);
        assert_eq!(
            merged,
            Pair {
                first: Some(1),
                second: Some(2),
            }
        );
    }

    #[test]
    fn merging_no_layers_yields_the_empty_layer() {
        assert_eq!(merge(Vec::<Pair>::new()), Pair::default());
    }

    #[rstest]
    #[case::explicit_wins(Some("  explicit "), &["FIRST", "SECOND"], Some("explicit"))]
    #[case::absent_falls_back(None, &["FIRST", "SECOND"], Some(" first "))]
    #[case::blank_falls_back(Some(" \t "), &["BLANK", "SECOND"], Some("second"))]
    #[case::skips_missing_and_blank(None, &["MISSING", "BLANK", "SECOND"], Some("second"))]
    #[case::environment_order(None, &["SECOND", "FIRST"], Some("second"))]
    #[case::missing(None, &["MISSING", "BLANK"], None)]
    #[case::no_environment(None, &[], None)]
    fn resolves_explicit_value_then_first_nonblank_environment_value(
        #[case] value: Option<&str>,
        #[case] names: &[&str],
        #[case] expected: Option<&str>,
    ) {
        let env = |name: &str| match name {
            "FIRST" => Some(" first ".to_string()),
            "SECOND" => Some("second".to_string()),
            "BLANK" => Some(" \t ".to_string()),
            _ => None,
        };
        assert_eq!(resolve_non_empty(value, &env, names).as_deref(), expected);
    }

    #[rstest]
    #[case::present("SET", Some("value"))]
    #[case::empty_is_kept("EMPTY", Some(""))]
    #[case::first_of_two("TWICE", Some("first"))]
    #[case::absent("ABSENT", None)]
    fn variable_reads_a_captured_environment(#[case] name: &str, #[case] expected: Option<&str>) {
        let environment = [
            ("SET".to_owned(), "value".to_owned()),
            ("EMPTY".to_owned(), String::new()),
            ("TWICE".to_owned(), "first".to_owned()),
            ("TWICE".to_owned(), "second".to_owned()),
        ];
        assert_eq!(variable(&environment, name), expected);
    }

    #[rstest]
    fn explicit_value_does_not_read_the_environment() {
        let env = |_: &str| panic!("an explicit value must short-circuit environment lookup");
        assert_eq!(
            resolve_non_empty(Some("key"), &env, &["KEY"]).as_deref(),
            Some("key")
        );
    }
}
