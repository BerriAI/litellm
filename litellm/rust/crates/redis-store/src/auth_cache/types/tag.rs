use litellm_python_compat::Value;

use crate::{DecodeError, FromValue, IntoValue};

/// `TAG_REGISTRY_OVERFLOW_SENTINEL`.
const OVERFLOW: &str = "__tag_registry_overflow__";

/// What `_load_tag_registry` caches under
/// [`AuthObject::TagRegistry`](crate::auth_cache::AuthObject::TagRegistry): the name of every tag
/// that has a row, or `Overflow` when it could not list them all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TagNames {
    Names(Vec<String>),
    Overflow,
}

/// `_cached_registry` keeps only the text items of a cached list.
impl FromValue for TagNames {
    fn from_value(value: &Value) -> Result<Self, DecodeError> {
        match value {
            Value::Str(word) if word == OVERFLOW => Ok(Self::Overflow),
            Value::List(names) => Ok(Self::Names(
                names
                    .iter()
                    .filter_map(|name| match name {
                        Value::Str(name) => Some(name.clone()),
                        _ => None,
                    })
                    .collect(),
            )),
            _ => Err(DecodeError::Shape(
                "a list of tag names or the overflow word",
            )),
        }
    }
}

impl IntoValue for TagNames {
    fn into_value(self) -> Value {
        match self {
            Self::Names(names) => Value::List(names.into_iter().map(Value::Str).collect()),
            Self::Overflow => Value::Str(OVERFLOW.to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::names(TagNames::Names(vec!["prod".to_owned()]))]
    #[case::none(TagNames::Names(Vec::new()))]
    #[case::overflow(TagNames::Overflow)]
    fn the_tag_names_read_back_as_written(#[case] written: TagNames) {
        let value = written.clone().into_value();

        assert_eq!(TagNames::from_value(&value).ok(), Some(written));
    }

    #[rstest]
    fn a_cached_list_keeps_only_its_text_names() {
        let cached = Value::List(vec![Value::Str("prod".to_owned()), Value::Bool(true)]);

        assert_eq!(
            TagNames::from_value(&cached).ok(),
            Some(TagNames::Names(vec!["prod".to_owned()]))
        );
    }

    #[rstest]
    #[case::other_text(Value::Str("prod".to_owned()))]
    #[case::nothing(Value::None)]
    fn any_other_value_does_not_decode(#[case] cached: Value) {
        assert!(TagNames::from_value(&cached).is_err());
    }
}
