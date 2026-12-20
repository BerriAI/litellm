//! Character classes from Python's `str` methods.

/// `c.isspace()` for one character: Unicode `White_Space` plus the four separators
/// `\x1c`..`\x1f`, which Python counts and `char::is_whitespace` does not.
pub fn isspace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'..='\u{d}'
            | '\u{1c}'..='\u{20}'
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Whether `text.encode("latin-1")` succeeds: every character is below U+0100.
pub fn is_latin1(text: &str) -> bool {
    text.chars().all(|character| u32::from(character) < 0x100)
}

/// `bytes.decode("latin-1")`, which maps each byte to the character with its value, as Starlette
/// decodes a header.
pub fn decode_latin1(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

/// `text` with each Unicode decimal digit (category `Nd`) replaced by its ASCII digit, as
/// CPython's `int()` and `float()` read their argument before parsing it.
pub fn ascii_digits(text: &str) -> String {
    text.chars()
        .map(|c| match decimal(c) {
            Some(digit) if !c.is_ascii() => char::from(b'0' + digit),
            _ => c,
        })
        .collect()
}

/// `unicodedata.decimal(c)`: the digit a decimal digit character stands for. Each block of
/// `Nd` characters runs from zero to nine, so the digit is the character's place in its block.
fn decimal(c: char) -> Option<u8> {
    if !is_decimal_digit(c) {
        return None;
    }
    let mut place: u8 = 0;
    let mut code = u32::from(c);
    while let Some(previous) = code.checked_sub(1).and_then(char::from_u32) {
        if !is_decimal_digit(previous) {
            break;
        }
        place = (place + 1) % 10;
        code -= 1;
    }
    Some(place)
}

fn is_decimal_digit(c: char) -> bool {
    use unicode_general_category::{GeneralCategory, get_general_category};
    get_general_category(c) == GeneralCategory::DecimalNumber
}

/// `unicodedata.category(c)`: the two-letter Unicode general category of a character, from the
/// Unicode tables this crate is built with, which may be newer or older than the host Python's.
pub fn category(c: char) -> &'static str {
    use unicode_general_category::{GeneralCategory, get_general_category};
    match get_general_category(c) {
        GeneralCategory::UppercaseLetter => "Lu",
        GeneralCategory::LowercaseLetter => "Ll",
        GeneralCategory::TitlecaseLetter => "Lt",
        GeneralCategory::ModifierLetter => "Lm",
        GeneralCategory::OtherLetter => "Lo",
        GeneralCategory::NonspacingMark => "Mn",
        GeneralCategory::SpacingMark => "Mc",
        GeneralCategory::EnclosingMark => "Me",
        GeneralCategory::DecimalNumber => "Nd",
        GeneralCategory::LetterNumber => "Nl",
        GeneralCategory::OtherNumber => "No",
        GeneralCategory::ConnectorPunctuation => "Pc",
        GeneralCategory::DashPunctuation => "Pd",
        GeneralCategory::OpenPunctuation => "Ps",
        GeneralCategory::ClosePunctuation => "Pe",
        GeneralCategory::InitialPunctuation => "Pi",
        GeneralCategory::FinalPunctuation => "Pf",
        GeneralCategory::OtherPunctuation => "Po",
        GeneralCategory::MathSymbol => "Sm",
        GeneralCategory::CurrencySymbol => "Sc",
        GeneralCategory::ModifierSymbol => "Sk",
        GeneralCategory::OtherSymbol => "So",
        GeneralCategory::SpaceSeparator => "Zs",
        GeneralCategory::LineSeparator => "Zl",
        GeneralCategory::ParagraphSeparator => "Zp",
        GeneralCategory::Control => "Cc",
        GeneralCategory::Format => "Cf",
        GeneralCategory::Surrogate => "Cs",
        GeneralCategory::PrivateUse => "Co",
        _ => "Cn",
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{ascii_digits, category};

    #[rstest]
    #[case::lowercase('a', "Ll")]
    #[case::uppercase('A', "Lu")]
    #[case::other_letter('東', "Lo")]
    #[case::digit('7', "Nd")]
    #[case::roman_numeral('Ⅻ', "Nl")]
    #[case::superscript('²', "No")]
    #[case::underscore('_', "Pc")]
    #[case::space(' ', "Zs")]
    fn category_names_the_general_category(#[case] c: char, #[case] expected: &str) {
        assert_eq!(category(c), expected);
    }

    #[rstest]
    #[case::ascii("12.5", "12.5")]
    #[case::arabic_indic("\u{0661}\u{0662}.\u{0665}", "12.5")]
    #[case::mixed_scripts("\u{06F9}\u{0966}", "90")]
    #[case::mathematical_bold("\u{1D7CE}\u{1D7D8}\u{1D7E2}", "000")]
    #[case::superscript_is_no_decimal_digit("\u{00B2}", "\u{00B2}")]
    fn decimal_digits_read_as_their_ascii_digit(#[case] text: &str, #[case] expected: &str) {
        assert_eq!(ascii_digits(text), expected);
    }
}
