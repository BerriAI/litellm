//! The Decisions format's own rules, which Python's pydantic models check when they read a
//! request

use std::collections::HashSet;

use litellm_llms::base_llm::decisions::{error::RequestFault, transformation::InputImage};
use litellm_llms_types::formats::decisions::{
    DecisionsAsset, DecisionsBase64Media, DecisionsMedia, OpenAIDecisionContent,
    OpenAIDecisionContentPart, OpenAIDecisionInput, OpenAIDecisionInputFile,
    OpenAIDecisionInputMessage, OpenAIDecisionPromptCacheOptions, OpenAIDecisionQuestion,
    OpenAIDecisionRequest, SystemOneQuestion, SystemOneRequest,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::types::DecisionsBody;

const MAX_QUESTIONS: usize = 128;
const MAX_ASSET_REFERENCE_BYTES: usize = 1024;
const MAX_AUDIO: usize = 4;
const MAX_VIDEOS: usize = 2;
const MAX_PROMPT_CACHE_KEY_CHARS: usize = 64;
const IMAGE_DATA_URL_PREFIX: &str = "data:image/";
const PDF_DATA_URL_PREFIX: &str = "data:application/pdf";
const PDF_MEDIA_TYPE: &str = "application/pdf";
pub(crate) const BASE64_MARKER: &str = ";base64,";

/// A value that breaks a rule is left out under `drop_params` and refused otherwise
pub(crate) fn unless_dropped<T>(
    checked: Result<T, RequestFault>,
    drop_params: bool,
) -> Result<Option<T>, RequestFault> {
    match checked {
        Ok(value) => Ok(Some(value)),
        Err(_) if drop_params => Ok(None),
        Err(fault) => Err(fault),
    }
}

/// Whether `body` keeps the rules its format sets every request, whatever the deployment takes
pub fn keeps_its_formats_rules(body: &DecisionsBody) -> bool {
    match body {
        DecisionsBody::SystemOne(body) => systemone_request(body).is_ok(),
        DecisionsBody::OpenAi(body) => openai_request(body).is_ok(),
    }
}

pub(crate) fn systemone_request(request: &SystemOneRequest) -> Result<(), RequestFault> {
    if request.questions.is_empty() {
        return Err(RequestFault::NoQuestions);
    }
    for (name, question) in &request.questions {
        systemone_question(name, question)?;
    }
    clips(&request.audio, "audio", "audio", MAX_AUDIO)?;
    clips(&request.videos, "videos", "video", MAX_VIDEOS)
}

pub(crate) fn openai_request(request: &OpenAIDecisionRequest) -> Result<(), RequestFault> {
    if request.questions.is_empty() {
        return Err(RequestFault::NoQuestions);
    }
    if request.questions.len() > MAX_QUESTIONS {
        return Err(RequestFault::TooManyQuestions { max: MAX_QUESTIONS });
    }
    for (index, question) in request.questions.iter().enumerate() {
        openai_question(index, question)?;
    }
    if let OpenAIDecisionInput::Messages(messages) = &request.input {
        for message in messages {
            openai_message(message)?;
        }
    }
    clips(&request.audio, "audio", "audio", MAX_AUDIO)?;
    clips(&request.videos, "videos", "video", MAX_VIDEOS)
}

/// The PDFs `documents` names, unless one of them breaks a rule
pub(crate) fn documents(documents: &Value) -> Result<Vec<DecisionsMedia>, RequestFault> {
    Vec::<DecisionsMedia>::deserialize(documents)
        .ok()
        .filter(|documents| documents.iter().all(is_well_formed_document))
        .ok_or(RequestFault::Document)
}

/// A data URL of an image, an `http(s)` URL, or a media type with base64 bytes
pub(crate) fn is_well_formed_image(image: InputImage<'_>) -> bool {
    match image {
        InputImage::Url(url) => is_image_data_url(url) || is_http_url(url),
        InputImage::Base64(media) => is_base64_media(media, "image"),
    }
}

pub(crate) fn asset(reference: &str, asset: &DecisionsAsset) -> Result<(), RequestFault> {
    if reference.trim().is_empty() || reference.len() > MAX_ASSET_REFERENCE_BYTES {
        return Err(RequestFault::AssetReference {
            max: MAX_ASSET_REFERENCE_BYTES,
        });
    }
    if !is_padded_base64(&asset.data_base64, false) {
        return Err(RequestFault::AssetData {
            reference: reference.to_owned(),
        });
    }
    Ok(())
}

/// The request with only the prompt cache settings the API lists, as Python trims them under
/// `drop_params`. Without it they are sent as written
pub(crate) fn with_known_prompt_cache_settings(
    mut request: OpenAIDecisionRequest,
) -> OpenAIDecisionRequest {
    let is_listed_ttl = |ttl: &String| is_known_ttl(Some(ttl));
    if let OpenAIDecisionInput::Messages(messages) = &mut request.input {
        for message in messages {
            let OpenAIDecisionContent::Parts(parts) = &mut message.content else {
                continue;
            };
            for part in parts {
                let breakpoint = match part {
                    OpenAIDecisionContentPart::InputText(text) => &mut text.prompt_cache_breakpoint,
                    OpenAIDecisionContentPart::InputImage(image) => {
                        &mut image.prompt_cache_breakpoint
                    }
                    OpenAIDecisionContentPart::InputFile(_)
                    | OpenAIDecisionContentPart::InputJson(_) => continue,
                };
                if let Some(breakpoint) = breakpoint {
                    breakpoint.ttl = breakpoint.ttl.take().filter(is_listed_ttl);
                    breakpoint.extra.clear();
                }
            }
        }
    }
    OpenAIDecisionRequest {
        prompt_cache_key: request
            .prompt_cache_key
            .filter(|key| is_prompt_cache_key(key)),
        prompt_cache_options: request.prompt_cache_options.map(|options| {
            OpenAIDecisionPromptCacheOptions {
                mode: options
                    .mode
                    .filter(|mode| matches!(mode.as_str(), "implicit" | "explicit")),
                ttl: options.ttl.filter(is_listed_ttl),
                extra: Map::new(),
            }
        }),
        ..request
    }
}

pub(crate) fn is_prompt_cache_key(key: &str) -> bool {
    key.chars().count() <= MAX_PROMPT_CACHE_KEY_CHARS
}

/// Whether every breakpoint and option holds only what the API lists. `drop_params` trims the rest
pub(crate) fn has_known_prompt_cache_fields(request: &OpenAIDecisionRequest) -> bool {
    let options = request.prompt_cache_options.as_ref().is_none_or(|options| {
        matches!(
            options.mode.as_deref(),
            None | Some("implicit" | "explicit")
        ) && is_known_ttl(options.ttl.as_deref())
            && options.extra.is_empty()
    });
    let OpenAIDecisionInput::Messages(messages) = &request.input else {
        return options;
    };
    options
        && messages
            .iter()
            .filter_map(|message| match &message.content {
                OpenAIDecisionContent::Parts(parts) => Some(parts),
                OpenAIDecisionContent::Text(_) => None,
            })
            .flatten()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputText(text) => text.prompt_cache_breakpoint.as_ref(),
                OpenAIDecisionContentPart::InputImage(image) => {
                    image.prompt_cache_breakpoint.as_ref()
                }
                OpenAIDecisionContentPart::InputFile(_)
                | OpenAIDecisionContentPart::InputJson(_) => None,
            })
            .all(|breakpoint| {
                is_known_ttl(breakpoint.ttl.as_deref()) && breakpoint.extra.is_empty()
            })
}

fn is_known_ttl(ttl: Option<&str>) -> bool {
    matches!(ttl, None | Some("30m" | "12h"))
}

/// An RFC 9110 token name and a visible-ASCII value, the value's surrounding spaces and tabs
/// trimmed. A header that would frame the body otherwise than the client sends it is refused, since
/// Python's client fails the same call
pub(crate) fn header(name: &str, value: &str) -> Result<(String, String), RequestFault> {
    let is_token_char =
        |char: char| char.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(char);
    let is_value_char = |char: char| char == '\t' || (' '..='~').contains(&char);
    let trimmed = value.trim_matches([' ', '\t']);
    let reframes = name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("transfer-encoding")
            && !trimmed.eq_ignore_ascii_case("chunked");
    if !name.is_empty()
        && name.chars().all(is_token_char)
        && value.chars().all(is_value_char)
        && !reframes
    {
        return Ok((name.to_owned(), trimmed.to_owned()));
    }
    let label = name
        .split(|char: char| char.is_whitespace() || char == ':')
        .next()
        .unwrap_or(name);
    Err(RequestFault::Header {
        name: label.to_owned(),
    })
}

fn systemone_question(name: &str, question: &SystemOneQuestion) -> Result<(), RequestFault> {
    if name.is_empty() {
        return Err(RequestFault::EmptyQuestionName);
    }
    match question {
        SystemOneQuestion::Noul(question)
            if question.instructions.is_none() && question.criteria.is_none() =>
        {
            Err(RequestFault::NoulWithoutInstructions {
                name: name.to_owned(),
            })
        }
        SystemOneQuestion::Choice(question) => {
            option_count(name, "criteria", question.criteria.len(), 1, 255)
        }
        SystemOneQuestion::Score(question) => {
            option_count(name, "criteria", question.criteria.len(), 1, 10)
        }
        SystemOneQuestion::Noul(_) | SystemOneQuestion::Box(_) => Ok(()),
    }
}

fn openai_question(index: usize, question: &OpenAIDecisionQuestion) -> Result<(), RequestFault> {
    let name = index.to_string();
    match question {
        OpenAIDecisionQuestion::Choice(question) => {
            option_count(&name, "choices", question.choices.len(), 2, 255)?;
            let keys: HashSet<&str> = question
                .choices
                .iter()
                .map(|option| option.value.systemone_key())
                .collect();
            if keys.len() != question.choices.len() {
                return Err(RequestFault::DuplicateChoice { name });
            }
            Ok(())
        }
        OpenAIDecisionQuestion::Score(question) => {
            option_count(&name, "levels", question.levels.len(), 2, 10)
        }
        OpenAIDecisionQuestion::Predicate(_) | OpenAIDecisionQuestion::Box(_) => Ok(()),
    }
}

fn openai_message(message: &OpenAIDecisionInputMessage) -> Result<(), RequestFault> {
    if !message.has_only_text_where_required() {
        return Err(RequestFault::TextOnlyRole {
            role: message.role.into(),
        });
    }
    let OpenAIDecisionContent::Parts(parts) = &message.content else {
        return Ok(());
    };
    let well_formed = parts.iter().all(|part| match part {
        OpenAIDecisionContentPart::InputFile(file) => is_well_formed_file(file),
        _ => true,
    });
    if well_formed {
        Ok(())
    } else {
        Err(RequestFault::InputFile)
    }
}

fn is_well_formed_file(file: &OpenAIDecisionInputFile) -> bool {
    match (&file.file_data, &file.file_url) {
        (Some(data), None) => is_pdf_data_url(data),
        (None, Some(url)) => is_http_url(url),
        _ => false,
    }
}

fn is_well_formed_document(document: &DecisionsMedia) -> bool {
    match document {
        DecisionsMedia::Url(url) => is_pdf_data_url(url) || is_http_url(url),
        DecisionsMedia::Base64(media) => {
            media.content_type == PDF_MEDIA_TYPE && !media.base64.is_empty()
        }
    }
}

fn option_count(
    name: &str,
    field: &'static str,
    got: usize,
    min: usize,
    max: usize,
) -> Result<(), RequestFault> {
    if (min..=max).contains(&got) {
        return Ok(());
    }
    Err(RequestFault::OptionCount {
        name: name.to_owned(),
        field,
        min,
        max,
        got,
    })
}

fn clips(
    clips: &[DecisionsMedia],
    field: &'static str,
    kind: &'static str,
    max: usize,
) -> Result<(), RequestFault> {
    if clips.len() > max {
        return Err(RequestFault::TooManyClips { field, max });
    }
    let well_formed = |clip: &DecisionsMedia| match clip {
        DecisionsMedia::Url(url) => is_clip_data_url(url, kind),
        DecisionsMedia::Base64(media) => is_base64_media(media, kind),
    };
    if clips.iter().all(well_formed) {
        return Ok(());
    }
    Err(RequestFault::Clip { field, kind })
}

fn is_media_type_of(content_type: &str, kind: &str) -> bool {
    content_type
        .strip_prefix(kind)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|subtype| !subtype.is_empty() && !subtype.contains(char::is_whitespace))
}

fn is_base64_media(media: &DecisionsBase64Media, kind: &str) -> bool {
    is_media_type_of(&media.content_type, kind) && !media.base64.is_empty()
}

fn strip_prefix_ignore_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .map(|_| &text[prefix.len()..])
}

fn is_http_url(url: &str) -> bool {
    ["https://", "http://"]
        .iter()
        .find_map(|scheme| strip_prefix_ignore_case(url, scheme))
        .is_some_and(|rest| !rest.is_empty() && !rest.contains(char::is_whitespace))
}

fn is_image_data_url(url: &str) -> bool {
    base64_data_url_params(url, IMAGE_DATA_URL_PREFIX)
        .is_some_and(|params| params.split(';').all(is_data_url_param))
}

fn is_pdf_data_url(url: &str) -> bool {
    base64_data_url_params(url, PDF_DATA_URL_PREFIX).is_some_and(|params| {
        params.is_empty()
            || params
                .strip_prefix(';')
                .is_some_and(|params| params.split(';').all(is_data_url_param))
    })
}

/// What a data URL whose data is base64 has between `prefix` and that data
fn base64_data_url_params<'a>(url: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = strip_prefix_ignore_case(url, prefix)?;
    let marker = rest.to_ascii_lowercase().find(BASE64_MARKER)?;
    is_padded_base64(&rest[marker + BASE64_MARKER.len()..], true).then(|| &rest[..marker])
}

fn is_data_url_param(param: &str) -> bool {
    !param.is_empty() && !param.contains(|char: char| char == ',' || char.is_whitespace())
}

fn is_clip_data_url(url: &str, kind: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.strip_prefix(kind))
        .and_then(|rest| rest.strip_prefix('/'))
    else {
        return false;
    };
    let Some((subtype, data)) = rest.split_once(BASE64_MARKER) else {
        return false;
    };
    !subtype.is_empty()
        && !subtype.contains(|char: char| char == ';' || char == ',' || char.is_whitespace())
        && !data.is_empty()
}

pub(crate) fn is_padded_base64(data: &str, url_safe: bool) -> bool {
    let body = data.trim_end_matches('=');
    let padding = data.len() - body.len();
    let is_alphabet = |char: char| {
        char.is_ascii_alphanumeric()
            || matches!(char, '+' | '/')
            || (url_safe && matches!(char, '_' | '-'))
    };
    !body.is_empty() && padding <= 2 && body.chars().all(is_alphabet)
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::{Value, json};

    #[rstest]
    #[case::data_url("data:image/png;base64,AAAA", true)]
    #[case::data_url_any_case("DATA:IMAGE/PNG;charset=x;BASE64,AA-_==", true)]
    #[case::https("https://example.com/a.png", true)]
    #[case::http_upper("HTTP://example.com/a.png", true)]
    #[case::ftp("ftp://example.com/a.png", false)]
    #[case::not_an_image("data:text/plain;base64,AAAA", false)]
    #[case::no_data("data:image/png;base64,", false)]
    #[case::space_in_url("https://example.com/a b.png", false)]
    fn an_image_url_is_a_data_url_or_http(#[case] url: &str, #[case] well_formed: bool) {
        assert_eq!(is_well_formed_image(InputImage::Url(url)), well_formed);
    }

    #[rstest]
    #[case::data_url(json!("data:application/pdf;base64,JVBERi0="), true)]
    #[case::data_url_any_case(json!("DATA:Application/PDF;name=a;BASE64,JV-_"), true)]
    #[case::http_upper(json!("HTTPS://example.com/a.pdf"), true)]
    #[case::object(json!({"content_type": "application/pdf", "base64": "?"}), true)]
    #[case::another_type(json!("data:text/plain;base64,YQ=="), false)]
    #[case::longer_type(json!("data:application/pdfx;base64,YQ=="), false)]
    #[case::empty_param(json!("data:application/pdf;;base64,YQ=="), false)]
    #[case::no_data(json!("data:application/pdf;base64,"), false)]
    #[case::not_base64(json!("data:application/pdf,abc"), false)]
    #[case::object_with_a_parameter(json!({"content_type": "application/pdf;a=b", "base64": "YQ=="}), false)]
    #[case::object_without_data(json!({"content_type": "application/pdf", "base64": ""}), false)]
    #[case::object_with_another_key(json!({"content_type": "application/pdf", "base64": "YQ==", "name": "a"}), false)]
    fn a_document_is_a_pdf(#[case] document: Value, #[case] well_formed: bool) {
        assert_eq!(documents(&json!([document])).is_ok(), well_formed);
    }

    #[rstest]
    #[case::data(json!({"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "a.pdf"}), Ok(()))]
    #[case::url(json!({"file_url": "https://example.com/a.pdf", "file_data": null}), Ok(()))]
    #[case::neither(json!({"filename": "a.pdf"}), Err(RequestFault::InputFile))]
    #[case::both(
        json!({"file_url": "https://example.com/a.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}),
        Err(RequestFault::InputFile)
    )]
    #[case::text(json!({"file_data": "data:text/plain;base64,YQ=="}), Err(RequestFault::InputFile))]
    #[case::url_as_data(json!({"file_data": "https://example.com/a.pdf"}), Err(RequestFault::InputFile))]
    #[case::data_as_url(json!({"file_url": "data:application/pdf;base64,JVBERi0="}), Err(RequestFault::InputFile))]
    fn an_input_file_names_one_pdf(
        #[case] mut file: Value,
        #[case] expected: Result<(), RequestFault>,
    ) {
        file["type"] = json!("input_file");
        let request = openai(
            json!([{"type": "predicate", "instructions": "?"}]),
            json!([{"content": [file]}]),
        );

        assert_eq!(openai_request(&request), expected);
    }

    fn systemone(body: Value) -> SystemOneRequest {
        serde_json::from_value(body).unwrap()
    }

    #[rstest]
    #[case::no_questions(json!({}), RequestFault::NoQuestions)]
    #[case::noul_without_instructions(
        json!({"q": {"type": "noul"}}),
        RequestFault::NoulWithoutInstructions { name: "q".to_owned() }
    )]
    #[case::too_many_levels(
        json!({"q": {"type": "score", "criteria": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]}}),
        RequestFault::OptionCount { name: "q".to_owned(), field: "criteria", min: 1, max: 10, got: 11 }
    )]
    #[case::empty_name(json!({"": {"type": "box", "instructions": "x"}}), RequestFault::EmptyQuestionName)]
    fn a_system_one_question_must_be_answerable(
        #[case] questions: Value,
        #[case] fault: RequestFault,
    ) {
        let request = systemone(json!({"model": "m", "state": "s", "questions": questions}));

        assert_eq!(systemone_request(&request), Err(fault));
    }

    #[rstest]
    #[case::too_many(
        json!(["data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A"]),
        Err(RequestFault::TooManyClips { field: "audio", max: 4 })
    )]
    #[case::video_as_audio(
        json!(["data:video/mp4;base64,A"]),
        Err(RequestFault::Clip { field: "audio", kind: "audio" })
    )]
    #[case::wrong_media_type(
        json!([{"content_type": "video/mp4", "base64": "A"}]),
        Err(RequestFault::Clip { field: "audio", kind: "audio" })
    )]
    #[case::well_formed(json!(["data:audio/wav;base64,A", {"content_type": "audio/mpeg", "base64": "A"}]), Ok(()))]
    fn audio_clips_must_be_audio(#[case] audio: Value, #[case] expected: Result<(), RequestFault>) {
        let request = systemone(json!({
            "model": "m",
            "state": "s",
            "questions": {"q": {"type": "box", "instructions": "x"}},
            "audio": audio,
        }));

        assert_eq!(systemone_request(&request), expected);
    }

    fn openai(questions: Value, input: Value) -> OpenAIDecisionRequest {
        serde_json::from_value(json!({"model": "m", "input": input, "questions": questions}))
            .unwrap()
    }

    #[rstest]
    #[case::one_choice(
        json!([{"type": "choice", "instructions": "?", "choices": [{"value": "a"}]}]),
        Err(RequestFault::OptionCount { name: "0".to_owned(), field: "choices", min: 2, max: 255, got: 1 })
    )]
    #[case::bool_and_text_clash(
        json!([{"type": "choice", "instructions": "?", "choices": [{"value": true}, {"value": "true"}]}]),
        Err(RequestFault::DuplicateChoice { name: "0".to_owned() })
    )]
    #[case::two_choices(json!([{"type": "choice", "instructions": "?", "choices": [{"value": true}, {"value": "maybe"}]}]), Ok(()))]
    #[case::one_level(
        json!([{"type": "score", "instructions": "?", "levels": [{"label": "a"}]}]),
        Err(RequestFault::OptionCount { name: "0".to_owned(), field: "levels", min: 2, max: 10, got: 1 })
    )]
    #[case::none(json!([]), Err(RequestFault::NoQuestions))]
    fn openai_questions_follow_the_format(
        #[case] questions: Value,
        #[case] expected: Result<(), RequestFault>,
    ) {
        assert_eq!(openai_request(&openai(questions, json!("x"))), expected);
    }

    #[rstest]
    fn a_system_message_with_an_image_is_refused() {
        let request = openai(
            json!([{"type": "predicate", "instructions": "?"}]),
            json!([{"role": "system", "content": [{"type": "input_image", "image_url": "https://a/b.png"}]}]),
        );

        assert_eq!(
            openai_request(&request),
            Err(RequestFault::TextOnlyRole { role: "system" })
        );
    }

    #[rstest]
    #[case::trimmed("x-trace", " 1\t", Ok(("x-trace", "1")))]
    #[case::space_in_name("x trace", "1", Err("x"))]
    #[case::colon_in_name("x-trace: 1", "1", Err("x-trace"))]
    #[case::newline_in_value("x-trace", "1\n2", Err("x-trace"))]
    #[case::body_length("Content-Length", "3", Err("Content-Length"))]
    #[case::body_encoding("transfer-encoding", "gzip", Err("transfer-encoding"))]
    #[case::the_clients_own_encoding("Transfer-Encoding", "chunked", Ok(("Transfer-Encoding", "chunked")))]
    fn a_header_needs_a_token_name_and_a_visible_value(
        #[case] name: &str,
        #[case] value: &str,
        #[case] kept: Result<(&str, &str), &str>,
    ) {
        assert_eq!(
            header(name, value),
            kept.map(|(name, value)| (name.to_owned(), value.to_owned()))
                .map_err(|label| RequestFault::Header {
                    name: label.to_owned()
                })
        );
    }

    #[rstest]
    #[case::kept(Ok(1), false, Ok(Some(1)))]
    #[case::dropped(Err(RequestFault::NoQuestions), true, Ok(None))]
    #[case::refused(Err(RequestFault::NoQuestions), false, Err(RequestFault::NoQuestions))]
    fn a_broken_value_is_dropped_only_under_drop_params(
        #[case] checked: Result<u8, RequestFault>,
        #[case] drop_params: bool,
        #[case] expected: Result<Option<u8>, RequestFault>,
    ) {
        assert_eq!(unless_dropped(checked, drop_params), expected);
    }

    #[rstest]
    #[case::well_formed("photo", "AAAA", Ok(()))]
    #[case::blank_reference(" ", "AAAA", Err(RequestFault::AssetReference { max: 1024 }))]
    #[case::data_url(
        "photo",
        "data:image/png;base64,AAAA",
        Err(RequestFault::AssetData { reference: "photo".to_owned() })
    )]
    fn an_asset_needs_a_reference_and_bare_base64(
        #[case] reference: &str,
        #[case] data: &str,
        #[case] expected: Result<(), RequestFault>,
    ) {
        let asset: DecisionsAsset =
            serde_json::from_value(json!({"format": "png", "data_base64": data})).unwrap();

        assert_eq!(super::asset(reference, &asset), expected);
    }
}
