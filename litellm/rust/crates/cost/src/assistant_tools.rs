//! The Azure Assistants add-ons a call bills beside its tokens, a port of `_handle_azure_assistant_costs` in
//! `litellm/cost/shared/tool_call_cost_tracking.py`: vector store storage, computer use tokens, and code interpreter
//! sessions. Only Azure bills them, so the same usage on any other provider is free. A response that searched files
//! bills the file search alone (`_handle_file_search_cost`), on any provider
//!
//! A price the first candidate's row lists wins. Without one, storage and computer use fall back to the defaults
//! the host reads from `litellm.constants`, and a session falls back to the provider's container row

use crate::metered;
use crate::money::{UnitPrice, Usd};
use crate::price::{Feature, Meter, Price, SearchContextSize, When};
use crate::priced::Quantity;
use crate::query::{Candidate, Header, Kind, PriceSource, Provider, WebSearchUse};
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::{LoweredRow, RowSource};

const STORAGE: Meter = Meter::Feature(Feature::VectorStoreGbDay);
const COMPUTER_USE_INPUT: Meter = Meter::Feature(Feature::ComputerUseInputKiloToken);
const COMPUTER_USE_OUTPUT: Meter = Meter::Feature(Feature::ComputerUseOutputKiloToken);
const FILE_SEARCH: Meter = Meter::Feature(Feature::FileSearch);
const FILE_SEARCH_STORAGE: Meter = Meter::Feature(Feature::FileSearchGbDay);
const SESSION: Meter = Meter::Feature(Feature::CodeInterpreterSession);
const TOKENS_PER_PRICED_UNIT: f64 = 1000.0;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct AssistantToolsQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `standard_built_in_tools_params.vector_store_usage`
    #[cfg_attr(feature = "serde", serde(default))]
    pub vector_store: Option<Storage>,
    /// `standard_built_in_tools_params.computer_use_usage`
    #[cfg_attr(feature = "serde", serde(default))]
    pub computer_use: ComputerUse,
    /// `standard_built_in_tools_params.code_interpreter_sessions`
    #[cfg_attr(feature = "serde", serde(default))]
    pub code_interpreter_sessions: u64,
    /// The provider's container row, `<provider>/container`, which prices a session the call's own row does not
    #[cfg_attr(feature = "serde", serde(default))]
    pub container: Option<Candidate>,
    /// The response holds a file search call. Main then bills the file search and none of the add-ons
    #[cfg_attr(feature = "serde", serde(default))]
    pub file_search: Option<FileSearch>,
    /// The web searches a response made that no provider rule bills. Main bills each at the row's price for the
    /// requested context size, medium when the request names none, and bills nothing else on this query
    #[cfg_attr(feature = "serde", serde(default))]
    pub web_search: Option<WebSearchUse>,
    pub defaults: Defaults,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Storage {
    pub gigabytes: f64,
    pub days: f64,
}

/// `standard_built_in_tools_params.file_search`
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct FileSearch {
    /// The request named a file search tool, without which the search is free
    #[cfg_attr(feature = "serde", serde(default))]
    pub requested: bool,
    /// `storage_gb` and `days` of the tool, which only Azure bills
    #[cfg_attr(feature = "serde", serde(default))]
    pub storage: Option<Storage>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ComputerUse {
    #[cfg_attr(feature = "serde", serde(default))]
    pub input_tokens: u64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub output_tokens: u64,
}

/// The `AZURE_*` prices of `litellm.constants`, which an environment variable can change
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Defaults {
    pub vector_store_per_gb_per_day: UnitPrice,
    pub computer_use_input_per_1k_tokens: UnitPrice,
    pub computer_use_output_per_1k_tokens: UnitPrice,
    /// `AZURE_FILE_SEARCH_COST_PER_GB_PER_DAY`
    pub file_search_per_gb_per_day: UnitPrice,
    /// `OPENAI_FILE_SEARCH_COST_PER_1K_CALLS`
    pub file_search: UnitPrice,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &AssistantToolsQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some()
        || matches!(
            header.source,
            PriceSource::FlatPerToken(_) | PriceSource::PerSecond { .. }
        )
    {
        return Unpriced::NotPorted(Kind::AssistantTools).into();
    }
    if let Some(used) = query.web_search {
        let size = used.context.unwrap_or(SearchContextSize::Medium);
        let fee = header
            .candidates
            .first()
            .and_then(|candidate| call_row(source, header, candidate))
            .and_then(|row| {
                row.prices()
                    .flat()
                    .get(&Price::online(Meter::WebSearch(size), When::default()))
            })
            .map_or(Usd::ZERO, |rate| rate * Quantity::Count(used.requests));
        return metered::stated(source, header, fee);
    }
    if let Some(file_search) = query.file_search {
        return match file_search_cost(source, query, file_search) {
            Some(cost) => metered::stated(source, header, cost),
            None => Unpriced::NotPorted(Kind::AssistantTools).into(),
        };
    }
    let Some(candidate) = header.candidates.first() else {
        return metered::stated(source, header, Usd::ZERO);
    };
    if candidate.provider != Provider::Other("azure".into()) {
        return metered::stated(source, header, Usd::ZERO);
    }
    let listed_on = |candidate: &Candidate, meter: &Meter| {
        let row = source.row(&source.resolve(candidate)?)?;
        row.prices()
            .flat()
            .get(&Price::online(meter.clone(), When::default()))
    };
    let listed = |meter: &Meter| {
        call_row(source, header, candidate)?
            .prices()
            .flat()
            .get(&Price::online(meter.clone(), When::default()))
    };

    let storage = query.vector_store.map_or(Some(Usd::ZERO), |used| {
        let rate = listed(&STORAGE).unwrap_or(query.defaults.vector_store_per_gb_per_day);
        Usd::new(used.gigabytes * used.days * rate.get())
    });
    let computer_use = computer_use(
        query.computer_use,
        listed(&COMPUTER_USE_INPUT),
        listed(&COMPUTER_USE_OUTPUT),
        &query.defaults,
    );
    let sessions = listed(&SESSION)
        .or_else(|| listed_on(query.container.as_ref()?, &SESSION))
        .map_or(Usd::ZERO, |rate| {
            rate * Quantity::Count(query.code_interpreter_sessions)
        });
    match (storage, computer_use) {
        (Some(storage), Some(computer_use)) => {
            metered::stated(source, header, storage + computer_use + sessions)
        }
        _ => Unpriced::NotPorted(Kind::AssistantTools).into(),
    }
}

/// The row that prices the call: the deployment's own row when the host passes one, else the candidate's catalog row
fn call_row<'a, S: RowSource>(
    source: &'a S,
    header: &Header,
    candidate: &Candidate,
) -> Option<&'a S::Row> {
    match &header.source {
        PriceSource::Row { row: at, .. } => source.row(at),
        _ => source.row(&source.resolve(candidate)?),
    }
}

/// `get_cost_for_file_search`: Azure bills the stored gigabyte days at the row's price or the default and nothing
/// without both counts. Any other provider bills the row's flat price or the OpenAI default
fn file_search_cost<S: RowSource>(
    source: &S,
    query: &AssistantToolsQuery,
    file_search: FileSearch,
) -> Option<Usd> {
    if !file_search.requested {
        return Some(Usd::ZERO);
    }
    let candidate = query.header.candidates.first();
    let listed = |meter: Meter| {
        call_row(source, &query.header, candidate?)?
            .prices()
            .flat()
            .get(&Price::online(meter, When::default()))
    };
    let azure =
        candidate.is_some_and(|candidate| candidate.provider == Provider::Other("azure".into()));
    let storage_rate = listed(FILE_SEARCH_STORAGE).filter(|_| azure);
    if (!azure || storage_rate.is_none())
        && let Some(rate) = listed(FILE_SEARCH)
    {
        return Some(rate * Quantity::Count(1));
    }
    if !azure {
        return Some(query.defaults.file_search * Quantity::Count(1));
    }
    let rate = storage_rate.unwrap_or(query.defaults.file_search_per_gb_per_day);
    match file_search.storage {
        Some(used) if used.gigabytes != 0.0 && used.days != 0.0 => {
            Usd::new(used.gigabytes * used.days * rate.get())
        }
        _ => Some(Usd::ZERO),
    }
}

/// The row's two prices replace both defaults as soon as either is above zero, so a row listing one side bills the
/// other side free
fn computer_use(
    used: ComputerUse,
    listed_input: Option<UnitPrice>,
    listed_output: Option<UnitPrice>,
    defaults: &Defaults,
) -> Option<Usd> {
    let above_zero = |rate: Option<UnitPrice>| rate.is_some_and(|rate| rate.get() != 0.0);
    let (input, output) = if above_zero(listed_input) || above_zero(listed_output) {
        (
            listed_input.unwrap_or(UnitPrice::FREE),
            listed_output.unwrap_or(UnitPrice::FREE),
        )
    } else {
        (
            defaults.computer_use_input_per_1k_tokens,
            defaults.computer_use_output_per_1k_tokens,
        )
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "Python divides the token count as a float"
    )]
    let side = |tokens: u64, rate: UnitPrice| {
        Usd::new((tokens as f64 / TOKENS_PER_PRICED_UNIT) * rate.get())
    };
    Some(side(used.input_tokens, input)? + side(used.output_tokens, output)?)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn azure() -> Provider {
        Provider::Other("azure".into())
    }

    fn tools(provider: Provider, model: &str) -> AssistantToolsQuery {
        AssistantToolsQuery {
            header: header(vec![candidate(provider, model)]),
            vector_store: None,
            computer_use: ComputerUse::default(),
            code_interpreter_sessions: 0,
            container: Some(candidate(azure(), "container")),
            defaults: Defaults {
                vector_store_per_gb_per_day: UnitPrice::new(0.25).expect("a finite price"),
                computer_use_input_per_1k_tokens: UnitPrice::new(2.0).expect("a finite price"),
                computer_use_output_per_1k_tokens: UnitPrice::new(8.0).expect("a finite price"),
                file_search_per_gb_per_day: UnitPrice::new(0.5).expect("a finite price"),
                file_search: UnitPrice::new(0.125).expect("a finite price"),
            },
            file_search: None,
            web_search: None,
        }
    }

    fn source() -> TestSource {
        TestSource::with_row("plain", unit_row(&[]))
            .and_row("container", unit_row(&[(SESSION, 0.5)]))
            .and_row(
                "listed",
                unit_row(&[(STORAGE, 1.0), (COMPUTER_USE_INPUT, 4.0), (SESSION, 3.0)]),
            )
    }

    const STORED: Option<Storage> = Some(Storage {
        gigabytes: 2.0,
        days: 4.0,
    });
    const USED: ComputerUse = ComputerUse {
        input_tokens: 500,
        output_tokens: 250,
    };

    #[rstest]
    #[case::storage_at_the_default(AssistantToolsQuery { vector_store: STORED, ..tools(azure(), "plain") }, 2.0)]
    #[case::storage_at_the_listed_price(AssistantToolsQuery { vector_store: STORED, ..tools(azure(), "listed") }, 8.0)]
    #[case::storage_without_a_row(AssistantToolsQuery { vector_store: STORED, ..tools(azure(), "missing") }, 2.0)]
    #[case::computer_use_at_the_defaults(
        AssistantToolsQuery { computer_use: USED, ..tools(azure(), "plain") },
        3.0
    )]
    #[case::a_listed_input_price_bills_output_free(
        AssistantToolsQuery { computer_use: USED, ..tools(azure(), "listed") },
        2.0
    )]
    #[case::sessions_at_the_container_price(
        AssistantToolsQuery { code_interpreter_sessions: 3, ..tools(azure(), "plain") },
        1.5
    )]
    #[case::sessions_at_the_listed_price(
        AssistantToolsQuery { code_interpreter_sessions: 3, ..tools(azure(), "listed") },
        9.0
    )]
    #[case::sessions_without_a_container_row_are_free(
        AssistantToolsQuery { code_interpreter_sessions: 3, container: None, ..tools(azure(), "plain") },
        0.0
    )]
    #[case::every_add_on_sums(
        AssistantToolsQuery {
            vector_store: STORED,
            computer_use: USED,
            code_interpreter_sessions: 3,
            ..tools(azure(), "plain")
        },
        6.5
    )]
    #[case::another_provider_is_free(
        AssistantToolsQuery {
            vector_store: STORED,
            computer_use: USED,
            code_interpreter_sessions: 3,
            ..tools(Provider::Other("openai".into()), "listed")
        },
        0.0
    )]
    fn an_assistant_call_bills_its_add_ons(
        #[case] query: AssistantToolsQuery,
        #[case] expected: f64,
    ) {
        assert_eq!(total_of(price(&source(), &query)), expected);
    }

    #[rstest]
    #[case::the_requested_size(Some(SearchContextSize::High), 6.0)]
    #[case::medium_when_the_request_names_none(None, 3.0)]
    #[case::a_size_the_row_does_not_price_is_free(Some(SearchContextSize::Low), 0.0)]
    fn web_searches_bill_at_the_price_of_their_context_size(
        #[case] context: Option<SearchContextSize>,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row(
            "searcher",
            unit_row(&[
                (Meter::WebSearch(SearchContextSize::Medium), 1.5),
                (Meter::WebSearch(SearchContextSize::High), 3.0),
            ]),
        );
        let query = AssistantToolsQuery {
            web_search: Some(WebSearchUse {
                requests: 2,
                context,
            }),
            ..tools(Provider::Other("openai".into()), "searcher")
        };
        assert_eq!(total_of(price(&source, &query)), expected);
    }

    fn on_the_deployment_row(key: &str, query: AssistantToolsQuery) -> AssistantToolsQuery {
        let mut query = query;
        query.header.source = PriceSource::Row {
            row: crate::testing::row_ref(key),
            breakdown_by_name: false,
        };
        query
    }

    #[rstest]
    #[case::add_ons_at_the_deployment_prices(
        AssistantToolsQuery {
            vector_store: STORED,
            computer_use: USED,
            code_interpreter_sessions: 3,
            ..tools(azure(), "plain")
        },
        19.0
    )]
    #[case::file_search_storage_at_the_default(
        AssistantToolsQuery {
            file_search: Some(FileSearch { requested: true, storage: STORED }),
            ..tools(azure(), "plain")
        },
        4.0
    )]
    fn a_deployment_row_prices_the_call_ahead_of_the_catalog_row(
        #[case] query: AssistantToolsQuery,
        #[case] expected: f64,
    ) {
        let query = on_the_deployment_row("listed", query);
        assert_eq!(total_of(price(&source(), &query)), expected);
    }
}
