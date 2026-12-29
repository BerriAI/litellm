//! Images as named assets, for the System One providers that take them that way. Every image is
//! named by its position, so a question can name one, and a repeated image keeps its first name.
//! When the caller's text already holds one of those names, every image gets a name found nowhere in
//! the request, the state says which position each one stands for, and the questions name it

use std::borrow::Cow;
use std::collections::HashMap;

use indexmap::IndexMap;
use litellm_python_compat::unicode::category;
use serde_json::{Map, Value};

use litellm_llms_types::formats::decisions::{
    DecisionsAsset, DecisionsAssetFormat, DecisionsAssetKind, DecisionsIRInput,
    DecisionsIRQuestion, DecisionsIRRequest, DecisionsJson, DecisionsMedia, OpenAIDecisionContent,
    OpenAIDecisionContentPart, OpenAIDecisionInputMessage,
};

use super::transformation::{image_media_type, input_images, kept_image_positions};

pub const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg"];
const IMAGE_NAME_PREFIX: &str = "litellm_image_";

#[derive(Clone)]
struct NamedImage {
    position_name: String,
    name: String,
    asset: DecisionsAsset,
}

impl NamedImage {
    fn reference(&self) -> String {
        if self.name == self.position_name {
            self.name.clone()
        } else {
            format!("{}: {}", self.position_name, self.name)
        }
    }
}

/// The request with its messages as one text state, where each PNG or JPEG image is named and
/// sent as an asset
pub fn with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest {
    let DecisionsIRInput::Messages(messages) = &request.input else {
        return request;
    };
    let parts: Vec<Part<'_>> = messages.iter().flat_map(message_parts).collect();
    let caller_texts = parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) => Some(Cow::Borrowed(*text)),
            Part::Image(_) => None,
        })
        .collect();
    let named = named_images(&request, caller_texts);
    let mut images = named.iter();
    let texts: Vec<Cow<'_, str>> = parts
        .iter()
        .map(|part| match part {
            Part::Text(text) => Cow::Borrowed(*text),
            Part::Image(image_url) => match images.next() {
                Some(Some(image)) => Cow::Owned(image.reference()),
                Some(None) | None => Cow::Borrowed(*image_url),
            },
        })
        .collect();
    let state = DecisionsJson::Text(texts.join("\n\n"));
    let questions = named_questions(request.questions, &request.assets, &named);
    DecisionsIRRequest {
        input: DecisionsIRInput::State {
            state,
            images: Vec::new(),
        },
        assets: with_named_assets(request.assets, named),
        questions,
        ..request
    }
}

/// The request with each PNG or JPEG image beside its state named at the end of the state and
/// sent as an asset
pub fn with_state_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest {
    let DecisionsIRInput::State { state, images } = &request.input else {
        return request;
    };
    let state_json = serde_json::to_string(state).expect("JSON values serialize");
    let named = named_images(&request, vec![state_json.into()]);
    let references: Vec<String> = named.iter().flatten().map(NamedImage::reference).collect();
    if references.is_empty() {
        return request;
    }
    let input = DecisionsIRInput::State {
        state: state_naming(state.clone(), references.join("\n\n")),
        images: images
            .iter()
            .zip(&named)
            .filter(|(_, named)| named.is_none())
            .map(|(image, _)| image.clone())
            .collect(),
    };
    let questions = named_questions(request.questions, &request.assets, &named);
    DecisionsIRRequest {
        input,
        assets: with_named_assets(request.assets, named),
        questions,
        ..request
    }
}

enum Part<'a> {
    Text(&'a str),
    Image(&'a str),
}

fn message_parts(message: &OpenAIDecisionInputMessage) -> Vec<Part<'_>> {
    match &message.content {
        OpenAIDecisionContent::Text(text) => vec![Part::Text(text)],
        OpenAIDecisionContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                OpenAIDecisionContentPart::InputText(part) => Some(Part::Text(&part.text)),
                OpenAIDecisionContentPart::InputImage(part) => Some(Part::Image(&part.image_url)),
                OpenAIDecisionContentPart::InputFile(_)
                | OpenAIDecisionContentPart::InputJson(_) => None,
            })
            .collect(),
    }
}

/// The names and asset of each image, `None` for one that is no embedded PNG or JPEG
fn named_images(
    request: &DecisionsIRRequest,
    caller_texts: Vec<Cow<'_, str>>,
) -> Vec<Option<NamedImage>> {
    let images = input_images(&request.input);
    let assets: Vec<_> = images.iter().map(image_asset).collect();
    let positions = kept_image_positions(request);
    let total = positions.len() + request.dropped_image_positions.len();
    let position_names = free_names(total, &request.assets, &[]);
    let texts: Vec<Cow<'_, str>> = caller_texts
        .into_iter()
        .chain(
            images
                .iter()
                .zip(&assets)
                .filter(|(_, asset)| asset.is_none())
                .map(|(image, _)| Cow::Borrowed(image_text(image))),
        )
        .collect();
    let held = assets
        .iter()
        .zip(&positions)
        .filter(|(asset, _)| asset.is_some())
        .any(|(_, position)| holds(&texts, &position_names[position - 1]));
    let names = if held {
        let questions = Cow::Owned(format!("{:?}", request.questions));
        let texts: Vec<Cow<'_, str>> = texts
            .into_iter()
            .chain(position_names.iter().map(|name| name.as_str().into()))
            .chain([questions])
            .collect();
        free_names(total, &request.assets, &texts)
    } else {
        position_names.clone()
    };
    let mut first: HashMap<DecisionsAsset, NamedImage> = HashMap::new();
    assets
        .into_iter()
        .zip(positions)
        .map(|(asset, position)| {
            let asset = asset?;
            let image = first.entry(asset.clone()).or_insert_with(|| NamedImage {
                position_name: position_names[position - 1].clone(),
                name: names[position - 1].clone(),
                asset,
            });
            Some(image.clone())
        })
        .collect()
}

fn image_text(image: &DecisionsMedia) -> &str {
    match image {
        DecisionsMedia::Url(url) => url,
        DecisionsMedia::Base64(media) => &media.base64,
    }
}

fn holds(texts: &[Cow<'_, str>], name: &str) -> bool {
    texts.iter().any(|text| text.contains(name))
}

/// A name for each position, all of one width so none starts another, leaving out any that
/// starts the name of an asset the caller gave or that one of `texts` holds
fn free_names(
    positions: usize,
    taken: &IndexMap<String, DecisionsAsset>,
    texts: &[Cow<'_, str>],
) -> Vec<String> {
    let mut width = positions.to_string().len();
    loop {
        let names: Vec<String> = (1_usize..)
            .take_while(|index| index.to_string().len() <= width)
            .map(|index| format!("{IMAGE_NAME_PREFIX}{index:0width$}"))
            .filter(|name| !taken.keys().any(|other| other.starts_with(name)))
            .filter(|name| !holds(texts, name))
            .take(positions)
            .collect();
        if names.len() == positions {
            return names;
        }
        width += 1;
    }
}

/// The questions with each renamed image named by its new name. A name of an asset the caller gave
/// and a file name that holds an image name stay as written
fn named_questions(
    questions: Vec<DecisionsIRQuestion>,
    taken: &IndexMap<String, DecisionsAsset>,
    named: &[Option<NamedImage>],
) -> Vec<DecisionsIRQuestion> {
    let renamed: Vec<(&str, &str)> = named
        .iter()
        .flatten()
        .filter(|image| image.name != image.position_name)
        .map(|image| (image.position_name.as_str(), image.name.as_str()))
        .collect();
    if renamed.is_empty() {
        return questions;
    }
    let mut kept: Vec<String> = taken
        .keys()
        .filter(|name| !name.is_empty())
        .map(|name| json_text(name))
        .collect();
    kept.sort_by_key(|name| std::cmp::Reverse(name.chars().count()));
    let names = Names { kept, renamed };
    questions
        .into_iter()
        .map(|mut question| {
            let instructions = match &mut question {
                DecisionsIRQuestion::Predicate(question) => question.instructions.as_mut(),
                DecisionsIRQuestion::Choice(question) => question.instructions.as_mut(),
                DecisionsIRQuestion::Score(question) => question.instructions.as_mut(),
                DecisionsIRQuestion::Box(question) => Some(&mut question.instructions),
            };
            if let Some(instructions) = instructions {
                *instructions = match std::mem::replace(instructions, DecisionsJson::Array(vec![]))
                {
                    DecisionsJson::Text(text) => DecisionsJson::Text(names.in_text(&text)),
                    DecisionsJson::Object(fields) => DecisionsJson::Object(names.in_object(fields)),
                    DecisionsJson::Array(items) => DecisionsJson::Array(names.in_array(items)),
                };
            }
            question
        })
        .collect()
}

struct Names<'a> {
    /// Written as in JSON, the longest first
    kept: Vec<String>,
    renamed: Vec<(&'a str, &'a str)>,
}

impl Names<'_> {
    fn in_value(&self, value: Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.in_text(&text)),
            Value::Object(fields) => Value::Object(self.in_object(fields)),
            Value::Array(items) => Value::Array(self.in_array(items)),
            other => other,
        }
    }

    fn in_object(&self, fields: Map<String, Value>) -> Map<String, Value> {
        fields
            .into_iter()
            .map(|(key, value)| (self.in_text(&key), self.in_value(value)))
            .collect()
    }

    fn in_array(&self, items: Vec<Value>) -> Vec<Value> {
        items.into_iter().map(|item| self.in_value(item)).collect()
    }

    /// Python replaces the names in the JSON of the instructions, where the letter of an escape such
    /// as `\n` counts as no part of a name and the last digit of `\u0001` does
    fn in_text(&self, text: &str) -> String {
        if !text.contains(IMAGE_NAME_PREFIX) {
            return text.to_owned();
        }
        let json = json_text(text);
        let mut replaced = String::with_capacity(json.len());
        let mut at = 0;
        while let Some(next) = json[at..].chars().next() {
            let rest = &json[at..];
            let (length, written) =
                if let Some(name) = self.kept.iter().find(|name| rest.starts_with(*name)) {
                    (name.len(), &rest[..name.len()])
                } else if let Some((name, new)) = self.renamed.iter().find(|(name, _)| {
                    rest.starts_with(name)
                        && !ends_inside_a_name(&json[..at])
                        && !goes_on_as_a_name(&rest[name.len()..])
                }) {
                    (name.len(), *new)
                } else {
                    (next.len_utf8(), &rest[..next.len_utf8()])
                };
            replaced.push_str(written);
            at += length;
        }
        serde_json::from_str(&format!("\"{replaced}\"")).unwrap_or_else(|_| text.to_owned())
    }
}

fn json_text(text: &str) -> String {
    let quoted = serde_json::to_string(text).expect("text serializes");
    quoted[1..quoted.len() - 1].to_owned()
}

fn ends_inside_a_name(before: &str) -> bool {
    let mut before = before.chars().rev();
    before
        .next()
        .is_some_and(|c| is_name_character(c) || matches!(c, '.' | '/' | '-'))
        && before.next() != Some('\\')
}

fn goes_on_as_a_name(after: &str) -> bool {
    let mut after = after.chars();
    match after.next() {
        Some('.' | '-') => after.next().is_some_and(is_name_character),
        Some(c) => is_name_character(c),
        None => false,
    }
}

/// A letter, digit or underscore as Python's `\w` reads one, outside the scripts written without
/// spaces, whose letters may follow a name directly
fn is_name_character(c: char) -> bool {
    let kind = category(c);
    kind == "Nd" || ((c == '_' || kind.starts_with(['L', 'N'])) && !is_written_without_spaces(c))
}

fn is_written_without_spaces(c: char) -> bool {
    matches!(c,
        '\u{0e00}'..='\u{0eff}'
        | '\u{1000}'..='\u{109f}'
        | '\u{1100}'..='\u{11ff}'
        | '\u{1780}'..='\u{17ff}'
        | '\u{2e80}'..='\u{9fff}'
        | '\u{a960}'..='\u{a97f}'
        | '\u{ac00}'..='\u{d7ff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{ff66}'..='\u{ffdc}'
        | '\u{20000}'..='\u{3ffff}')
}

fn image_asset(image: &DecisionsMedia) -> Option<DecisionsAsset> {
    let format = match image_media_type(image)?.as_str() {
        "image/png" => DecisionsAssetFormat::Png,
        "image/jpeg" | "image/jpg" => DecisionsAssetFormat::Jpg,
        _ => return None,
    };
    let data = match image {
        DecisionsMedia::Base64(media) => media.base64.as_str(),
        DecisionsMedia::Url(url) => url.split_once(',').map_or("", |(_, data)| data),
    };
    Some(DecisionsAsset {
        kind: Some(DecisionsAssetKind::Image),
        format,
        data_base64: padded_standard_base64(data),
    })
}

/// A length no base64 text can have is left for the provider to refuse
fn padded_standard_base64(data: &str) -> String {
    let standard = data
        .trim_end_matches('=')
        .replace('-', "+")
        .replace('_', "/");
    let padding = match standard.len() % 4 {
        2 => "==",
        3 => "=",
        _ => "",
    };
    standard + padding
}

fn with_named_assets(
    assets: IndexMap<String, DecisionsAsset>,
    named: Vec<Option<NamedImage>>,
) -> IndexMap<String, DecisionsAsset> {
    assets
        .into_iter()
        .chain(
            named
                .into_iter()
                .flatten()
                .map(|image| (image.name, image.asset)),
        )
        .collect()
}

fn state_naming(state: DecisionsJson, names: String) -> DecisionsJson {
    match state {
        DecisionsJson::Text(text) => DecisionsJson::Text(format!("{text}\n\n{names}")),
        DecisionsJson::Object(mut fields) => {
            let key = std::iter::once("images".to_owned())
                .chain((1..=fields.len()).map(|index| format!("images_{index}")))
                .find(|key| !fields.contains_key(key))
                .unwrap_or_default();
            fields.insert(key, Value::String(names));
            DecisionsJson::Object(fields)
        }
        DecisionsJson::Array(mut items) => {
            items.push(Value::String(names));
            DecisionsJson::Array(items)
        }
    }
}
