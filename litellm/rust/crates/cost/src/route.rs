//! Which kind prices a call type, a port of `cost_route` (`litellm/cost/routes.py`). A call type no kind claims,
//! including one LiteLLM has never seen, is priced from its token counts

use crate::query::Kind;

/// The kind that prices `call_type`, with `Kind::Tokens` as the fallthrough
pub fn kind_of(call_type: &str) -> Kind {
    match call_type {
        "asend_message" | "send_message" => Kind::A2a,
        "call_mcp_tool" => Kind::Mcp,
        "search" | "asearch" => Kind::Search,
        "rerank" | "arerank" => Kind::Rerank,
        "speech" | "aspeech" => Kind::Speech,
        "transcription" | "atranscription" => Kind::Transcription,
        "image_generation"
        | "aimage_generation"
        | "passthrough-image-generation"
        | "image_edit"
        | "aimage_edit" => Kind::Image,
        "create_video" | "acreate_video" | "video_edit" | "avideo_edit" | "video_remix"
        | "avideo_remix" => Kind::Video,
        "_arealtime" => Kind::Session,
        _ => Kind::Tokens,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::kind_of;
    use crate::query::Kind;

    #[rstest]
    #[case::a2a("asend_message", Kind::A2a)]
    #[case::mcp("call_mcp_tool", Kind::Mcp)]
    #[case::search("asearch", Kind::Search)]
    #[case::rerank("rerank", Kind::Rerank)]
    #[case::speech("aspeech", Kind::Speech)]
    #[case::transcription("transcription", Kind::Transcription)]
    #[case::passthrough_image("passthrough-image-generation", Kind::Image)]
    #[case::image_edit("aimage_edit", Kind::Image)]
    #[case::video_remix("video_remix", Kind::Video)]
    #[case::realtime("_arealtime", Kind::Session)]
    #[case::completion("acompletion", Kind::Tokens)]
    #[case::ocr_has_no_route("ocr", Kind::Tokens)]
    #[case::never_seen("a_call_type_from_the_future", Kind::Tokens)]
    fn call_type_picks_its_kind(#[case] call_type: &str, #[case] kind: Kind) {
        assert_eq!(kind_of(call_type), kind);
    }
}
