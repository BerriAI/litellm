//! The ids `/v1/models` lists for Claude Code, and the route name each one is read back as.
//!
//! Claude Code's `/model` picker only offers ids that name Claude, so a route named otherwise is
//! listed under its name in hex behind `claude-router-`, and a route with a million-token window
//! carries the mark `[1m]`. Reading an id back is defined as the inverse of listing: a reading counts only
//! when listing it again spells the same id, so a route that owns an id outright always keeps it.
//!
//! The two conversions are [`convert_litellm_name_to_claude_code`] and
//! [`convert_claude_code_name_to_litellm`]:
//!
//! ```
//! use std::convert::Infallible;
//!
//! use litellm_claude::listing::{
//!     Routes, convert_claude_code_name_to_litellm, convert_litellm_name_to_claude_code,
//! };
//!
//! struct Named(&'static [&'static str]);
//!
//! impl Routes for Named {
//!     type Error = Infallible;
//!
//!     fn owns(&self, name: &str) -> Result<bool, Infallible> {
//!         Ok(self.0.contains(&name))
//!     }
//! }
//!
//! let routes = Named(&["gpt-fast", "claude-opus-5"]);
//!
//! let id = convert_litellm_name_to_claude_code("gpt-fast", Some(1_000_000), &routes)?;
//! assert_eq!(id, "claude-router-6770742d66617374[1m]");
//! assert_eq!(
//!     convert_claude_code_name_to_litellm(&id, &routes)?.as_deref(),
//!     Some("gpt-fast")
//! );
//!
//! let id = convert_litellm_name_to_claude_code("claude-opus-5", None, &routes)?;
//! assert_eq!(id, "claude-opus-5");
//! assert_eq!(convert_claude_code_name_to_litellm(&id, &routes)?, None);
//! # Ok::<(), Infallible>(())
//! ```

use std::fmt;

const ENCODED: &str = "claude-router-";

/// The words Claude Code's picker looks for in an id, in any case.
const PICKER_WORDS: [&str; 2] = ["claude", "anthropic"];

/// Which route names a caller can reach, as the host sees them.
pub trait Routes {
    type Error;

    fn owns(&self, name: &str) -> Result<bool, Self::Error>;
}

#[derive(Clone, Copy)]
enum Spelling {
    AsNamed,
    Hex,
}

/// The context window an id is listed with, which Claude Code reads from the id's mark.
#[derive(Clone, Copy)]
enum Window {
    Standard,
    OneMillion,
}

impl Window {
    const fn of(max_input_tokens: Option<u64>) -> Self {
        match max_input_tokens {
            Some(1_000_000..) => Self::OneMillion,
            _ => Self::Standard,
        }
    }

    const fn mark(self) -> &'static str {
        match self {
            Self::Standard => "",
            Self::OneMillion => "[1m]",
        }
    }
}

/// One way of listing a route name. Its [`fmt::Display`] is the only encoder.
struct ListedId<'a> {
    name: &'a str,
    spelling: Spelling,
    window: Window,
}

impl fmt::Display for ListedId<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.spelling {
            Spelling::AsNamed => f.write_str(self.name)?,
            Spelling::Hex => write!(f, "{ENCODED}{}", hex::encode(self.name))?,
        }
        f.write_str(self.window.mark())
    }
}

/// Whether Claude Code's picker offers `name` as it is.
pub fn picker_accepts(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    PICKER_WORDS.iter().any(|word| name.contains(word))
}

/// Whether `id` has the shape of a listed id. [`convert_claude_code_name_to_litellm`] checks it
/// itself, so this is for a host
/// that has to build its [`Routes`] first and can skip that for any other id.
pub fn looks_listed(id: &str) -> bool {
    id.starts_with(ENCODED) || strip_window_mark(id).is_some()
}

/// The id Claude Code lists route `name` under: the first spelling that reads back as `name`, or
/// `name` itself when none does. A wildcard route is listed as written.
pub fn convert_litellm_name_to_claude_code<R: Routes>(
    name: &str,
    max_input_tokens: Option<u64>,
    routes: &R,
) -> Result<String, R::Error> {
    if name.contains('*') {
        return Ok(name.to_owned());
    }
    let spelling = if picker_accepts(name) {
        Spelling::AsNamed
    } else {
        Spelling::Hex
    };
    let already_marked = matches!(spelling, Spelling::AsNamed) && strip_window_mark(name).is_some();
    let window = if already_marked {
        Window::Standard
    } else {
        Window::of(max_input_tokens)
    };
    for window in [window, Window::Standard] {
        let id = ListedId {
            name,
            spelling,
            window,
        }
        .to_string();
        if id == name || convert_claude_code_name_to_litellm(&id, routes)?.as_deref() == Some(name)
        {
            return Ok(id);
        }
    }
    Ok(name.to_owned())
}

/// The route name a listed `id` stands for, or `None` when `id` is not shaped like a listed id, a
/// route owns it as sent or no reading of it names a route.
pub fn convert_claude_code_name_to_litellm<R: Routes>(
    id: &str,
    routes: &R,
) -> Result<Option<String>, R::Error> {
    if !looks_listed(id) || routes.owns(id)? {
        return Ok(None);
    }
    let unmarked = strip_window_mark(id);
    let readings = unmarked
        .map(str::to_owned)
        .into_iter()
        .chain(decode_hex_name(unmarked.unwrap_or(id)));
    for name in readings {
        if routes.owns(&name)? {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

fn strip_window_mark(id: &str) -> Option<&str> {
    let mark = Window::OneMillion.mark();
    let cut = id.len().checked_sub(mark.len())?;
    (id.is_char_boundary(cut) && id[cut..].eq_ignore_ascii_case(mark)).then(|| &id[..cut])
}

fn decode_hex_name(unmarked: &str) -> Option<String> {
    let name = String::from_utf8(hex::decode(unmarked.strip_prefix(ENCODED)?).ok()?).ok()?;
    let canonical = ListedId {
        name: &name,
        spelling: Spelling::Hex,
        window: Window::Standard,
    }
    .to_string()
        == unmarked;
    (canonical && !name.is_empty()).then_some(name)
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use rstest::rstest;

    use super::*;

    struct Named<'a>(&'a [&'a str]);

    impl Routes for Named<'_> {
        type Error = Infallible;

        fn owns(&self, name: &str) -> Result<bool, Infallible> {
            Ok(self.0.contains(&name))
        }
    }

    fn to_claude_code_in(routes: &[&str], name: &str, max_input_tokens: Option<u64>) -> String {
        convert_litellm_name_to_claude_code(name, max_input_tokens, &Named(routes)).unwrap()
    }

    fn to_litellm_in(routes: &[&str], id: &str) -> Option<String> {
        convert_claude_code_name_to_litellm(id, &Named(routes)).unwrap()
    }

    #[rstest]
    #[case::a_plain_name("gpt-fast", None, "claude-router-6770742d66617374")]
    #[case::a_plain_name_with_a_million_tokens(
        "gpt-fast",
        Some(1_000_000),
        "claude-router-6770742d66617374[1m]"
    )]
    #[case::just_under_a_million_tokens(
        "gpt-fast",
        Some(999_999),
        "claude-router-6770742d66617374"
    )]
    #[case::a_claude_name("claude-opus-5", None, "claude-opus-5")]
    #[case::a_claude_name_with_a_million_tokens(
        "claude-opus-5",
        Some(1_000_000),
        "claude-opus-5[1m]"
    )]
    #[case::a_claude_name_already_marked("claude-opus-5[1m]", Some(1_000_000), "claude-opus-5[1m]")]
    #[case::a_picker_word_in_capitals("ANTHROPIC-fast", None, "ANTHROPIC-fast")]
    #[case::a_marked_plain_name_in_hex(
        "foo[1M]",
        Some(1_000_000),
        "claude-router-666f6f5b314d5d[1m]"
    )]
    #[case::a_wildcard_route("openai/*", Some(1_000_000), "openai/*")]
    fn a_route_is_listed_under_the_id_claude_code_picks(
        #[case] name: &str,
        #[case] max_input_tokens: Option<u64>,
        #[case] id: &str,
    ) {
        assert_eq!(to_claude_code_in(&[name], name, max_input_tokens), id);
    }

    #[rstest]
    fn every_listed_id_reads_back_as_its_own_route_and_no_two_collide(
        #[values(
            "foo",
            "foo[1m]",
            "claude-router-foo",
            "claude-router-666f6f",
            "claude-router-666f6f[1m]",
            "claude-opus-5",
            "claude-opus-5[1m]",
            "a/b: 世界"
        )]
        first: &str,
        #[values(
            "foo",
            "claude-router-666f6f",
            "claude-router-666f6f[1m]",
            "claude-opus-5"
        )]
        second: &str,
        #[values(None, Some(1_000_000))] max_input_tokens: Option<u64>,
    ) {
        let routes = [first, second];
        let ids = routes.map(|name| to_claude_code_in(&routes, name, max_input_tokens));

        let read = ids
            .clone()
            .map(|id| to_litellm_in(&routes, &id).unwrap_or(id));
        assert_eq!(read, routes);
        assert_eq!(ids[0] == ids[1], first == second);
    }

    #[rstest]
    #[case::a_route_in_hex("claude-router-6770742d66617374", Some("gpt-fast"))]
    #[case::a_route_in_hex_marked("claude-router-6770742d66617374[1m]", Some("gpt-fast"))]
    #[case::a_marked_route("claude[1m]", Some("claude"))]
    #[case::a_marked_route_in_capitals("claude[1M]", Some("claude"))]
    #[case::a_route_named_with_the_mark("big[1m]", None)]
    #[case::a_marked_name_no_route_owns("nope[1m]", None)]
    #[case::a_name_no_route_owns_in_hex("claude-router-6e6f7065", None)]
    #[case::hex_in_capitals("claude-router-6770742D66617374", None)]
    #[case::hex_with_a_space("claude-router-67 70742d66617374", None)]
    #[case::no_hex("claude-router-gpt-fast", None)]
    #[case::odd_hex("claude-router-ff", None)]
    #[case::nothing_after_the_prefix("claude-router-", None)]
    #[case::a_plain_route("gpt-fast", None)]
    fn a_listed_id_reads_back_as_the_route_it_stands_for(
        #[case] id: &str,
        #[case] route: Option<&str>,
    ) {
        assert_eq!(
            to_litellm_in(&["claude", "gpt-fast", "big[1m]"], id).as_deref(),
            route
        );
    }

    #[rstest]
    #[case::the_prefix("claude-router-anything", true)]
    #[case::the_mark("anything[1M]", true)]
    #[case::neither("claude-opus-5", false)]
    #[case::the_prefix_later("x-claude-router-", false)]
    #[case::a_multibyte_tail("世界", false)]
    fn only_a_listed_shape_needs_reading_back(#[case] id: &str, #[case] listed: bool) {
        assert_eq!(looks_listed(id), listed);
    }
}
