use std::num::NonZeroU64;

/// What a price counts. A variation only one meter has, such as cache TTL or image size, lives inside its variant
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Meter {
    Input(InputUnit),
    Output(OutputUnit),
    CacheRead {
        kind: TokenKind,
        mode: CacheReadMode,
    },
    CacheWrite {
        kind: TokenKind,
        ttl: CacheTtl,
    },
    Feature(Feature),
    WallClockSecond,
    WebSearch(SearchContextSize),
    Guardrail(GuardrailUnit),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TokenKind {
    Text,
    Audio,
    Image,
    Video,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputUnit {
    Token(TokenKind),
    Character,
    Image,
    Pixel,
    Query { over_results: Option<NonZeroU64> },
    Request,
    Second,
    TextMessage,
    AudioSecond,
    VideoSecond { over_seconds: Option<NonZeroU64> },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OutputUnit {
    Token(TokenKind),
    ReasoningToken,
    Character,
    Image(Option<ImageSize>),
    /// One image at a resolution tier, `provider_specific_entry.runwayml_image.output_cost_per_image_720p`
    ImageAt(Resolution),
    /// One image of a size tier listed under `provider_specific_entry.volcengine_image`, where `layer` is the
    /// `layer_output_cost_per_image_<size>` price of a layer decomposition
    EntryImage {
        size: ImageSize,
        layer: bool,
    },
    Pixel,
    Second(Option<Resolution>),
    VideoSecond,
    Video,
    /// One clip of a listed length and resolution, `output_cost_per_video_clip`
    VideoClip {
        seconds: u64,
        resolution: Resolution,
    },
    BillableUnit,
}

/// `Explicit` is a cache the caller created ahead of time, spelled `explicit_cache_read_*`. `Implicit` is every other read
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheReadMode {
    Implicit,
    Explicit,
}

/// How long a cache write lives. `OneHour` and `TwelveHours` are spelled `_above_1hr` and `_above_12hr`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheTtl {
    Default,
    OneHour,
    TwelveHours,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Feature {
    AnnotationPage,
    CitationToken,
    CodeInterpreterSession,
    GoogleMapsGroundingQuery,
    OcrCredit,
    OcrPage,
    /// `browser_open_cost_per_request`, Groq `browser.open`
    BrowserOpen,
    /// `cost_per_additional_result`, Parallel AI results past the ones the query price includes
    AdditionalResult,
    /// `vector_store_cost_per_gb_per_day`, Azure Assistants storage
    VectorStoreGbDay,
    /// `computer_use_input_cost_per_1k_tokens`, a price per thousand tokens
    ComputerUseInputKiloToken,
    /// `computer_use_output_cost_per_1k_tokens`, a price per thousand tokens
    ComputerUseOutputKiloToken,
    /// `file_search_cost_per_1k_calls`, which main bills once for a call that searched files
    FileSearch,
    /// `file_search_cost_per_gb_per_day`, Azure file search storage
    FileSearchGbDay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(rename_all = "lowercase")
)]
pub enum SearchContextSize {
    Low,
    Medium,
    High,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuardrailUnit(Box<str>);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageSize(Box<str>);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Resolution(Box<str>);

impl Meter {
    pub(crate) const TEXT_INPUT: Self = Self::Input(InputUnit::Token(TokenKind::Text));
    pub(crate) const TEXT_OUTPUT: Self = Self::Output(OutputUnit::Token(TokenKind::Text));
    pub(crate) const REASONING: Self = Self::Output(OutputUnit::ReasoningToken);
    pub(crate) const CACHE_READ: Self = Self::CacheRead {
        kind: TokenKind::Text,
        mode: CacheReadMode::Implicit,
    };
    pub(crate) const EXPLICIT_CACHE_READ: Self = Self::CacheRead {
        kind: TokenKind::Text,
        mode: CacheReadMode::Explicit,
    };
    pub(crate) const CACHE_WRITE: Self = Self::CacheWrite {
        kind: TokenKind::Text,
        ttl: CacheTtl::Default,
    };
}

impl GuardrailUnit {
    pub fn new(counter: &str) -> Self {
        Self(counter.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl ImageSize {
    pub fn new(label: &str) -> Option<Self> {
        let number = label.strip_suffix('K').unwrap_or(label);
        let (whole, fraction) = number.split_once('.').unwrap_or((number, "0"));
        (is_digits(whole) && is_digits(fraction)).then(|| Self(label.into()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Resolution {
    pub fn new(label: &str) -> Option<Self> {
        let digits = label.strip_suffix(['p', 'k'])?;
        is_digits(digits).then(|| Self(label.into()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn is_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::kilo("1K", true)]
    #[case::half_kilo("0.5K", true)]
    #[case::pixels("1024", true)]
    #[case::word("big", false)]
    #[case::bare_suffix("K", false)]
    #[case::trailing_dot("1.K", false)]
    fn image_size_labels_are_numbers_with_an_optional_k(#[case] label: &str, #[case] valid: bool) {
        assert_eq!(ImageSize::new(label).is_some(), valid);
    }

    #[rstest]
    #[case::progressive("720p", true)]
    #[case::kilo("4k", true)]
    #[case::bare("720", false)]
    #[case::word("hd", false)]
    fn resolution_labels_are_numbers_with_p_or_k(#[case] label: &str, #[case] valid: bool) {
        assert_eq!(Resolution::new(label).is_some(), valid);
    }
}
