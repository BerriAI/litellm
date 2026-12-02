//! The query engine: `price` hands each query to the handler of its `CallKind`, the way router-core runs
//! one step per module. A case inside a kind that is not ported answers `NotPorted`, so its caller keeps pricing it the
//! old way until it moves

use crate::price::Channel;
use crate::query::{CallKind, PriceQuery};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;
use crate::{ocr, tokens};

pub fn price(source: &impl RowSource, query: &PriceQuery) -> PriceOutcome {
    match &query.kind {
        CallKind::Tokens {
            requested_model,
            usage,
        } => tokens::price(
            source,
            &tokens::TokensQuery {
                header: &query.header,
                usage,
                requested_model: requested_model.as_deref(),
            },
        ),
        CallKind::Ocr {
            pages,
            annotation_pages,
            credits,
        } => ocr::price(
            source,
            &query.header,
            &ocr::OcrUsed {
                pages: *pages,
                annotation_pages: *annotation_pages,
                credits: *credits,
                channel: Channel::Online,
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::query::Provider;
    use crate::testing::{TestSource, text_row, tokens_query, usage};

    #[rstest]
    fn the_tokens_kind_is_priced() {
        let source = TestSource::with_row("claude", text_row(1.0, 2.0));
        let query = tokens_query(Provider::Anthropic, "claude", usage(3, 4));
        let PriceOutcome::Priced(receipt) = price(&source, &query) else {
            panic!("a priced row prices");
        };
        assert_eq!(receipt.total, 11.0);
    }
}
