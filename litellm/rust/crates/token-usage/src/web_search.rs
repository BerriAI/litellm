#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct WebSearchUse {
    pub requests: u64,
    /// `web_search_options.search_context_size` of the request, read only by providers that price per call
    #[cfg_attr(feature = "serde", serde(default))]
    pub context: Option<SearchContextSize>,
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
