//! Images as named assets, for the System One providers that take them that way. Every image is
//! named by its position, so a question can name one, and a repeated image keeps its first name

use std::collections::HashMap;

use indexmap::IndexMap;
use serde_json::Value;

use litellm_llms_types::formats::decisions::{
    DecisionsAsset, DecisionsAssetFormat, DecisionsAssetKind, DecisionsIRInput, DecisionsIRRequest,
    DecisionsJson, DecisionsMedia, OpenAIDecisionContent, OpenAIDecisionContentPart,
};

use super::transformation::{image_media_type, input_images, kept_image_positions};

pub const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg"];
const IMAGE_NAME_PREFIX: &str = "litellm_image_";

/// The request with its messages as one text state, where each PNG or JPEG image is named and
/// sent as an asset
pub fn with_message_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest {
    let DecisionsIRInput::Messages(messages) = &request.input else {
        return request;
    };
    let named = named_images(&request);
    let mut names = named
        .iter()
        .map(|image| image.as_ref().map(|(name, _)| name));
    let mut texts: Vec<&str> = Vec::new();
    for message in messages {
        match &message.content {
            OpenAIDecisionContent::Text(text) => texts.push(text),
            OpenAIDecisionContent::Parts(parts) => {
                texts.extend(parts.iter().filter_map(|part| match part {
                    OpenAIDecisionContentPart::InputText(part) => Some(part.text.as_str()),
                    OpenAIDecisionContentPart::InputImage(part) => {
                        Some(names.next().flatten().unwrap_or(&part.image_url))
                    }
                    OpenAIDecisionContentPart::InputFile(_)
                    | OpenAIDecisionContentPart::InputJson(_) => None,
                }));
            }
        }
    }
    let state = DecisionsJson::Text(texts.join("\n\n"));
    DecisionsIRRequest {
        input: DecisionsIRInput::State {
            state,
            images: Vec::new(),
        },
        assets: with_named_assets(request.assets, named),
        ..request
    }
}

/// The request with each PNG or JPEG image beside its state named at the end of the state and
/// sent as an asset
pub fn with_state_images_as_assets(request: DecisionsIRRequest) -> DecisionsIRRequest {
    let DecisionsIRInput::State { state, images } = &request.input else {
        return request;
    };
    let named = named_images(&request);
    let names: Vec<&str> = named
        .iter()
        .flatten()
        .map(|(name, _)| name.as_str())
        .collect();
    if names.is_empty() {
        return request;
    }
    let input = DecisionsIRInput::State {
        state: state_naming(state.clone(), names.join("\n\n")),
        images: images
            .iter()
            .zip(&named)
            .filter(|(_, named)| named.is_none())
            .map(|(image, _)| image.clone())
            .collect(),
    };
    DecisionsIRRequest {
        input,
        assets: with_named_assets(request.assets, named),
        ..request
    }
}

/// The name and asset of each image, `None` for one that is no embedded PNG or JPEG
fn named_images(request: &DecisionsIRRequest) -> Vec<Option<(String, DecisionsAsset)>> {
    let positions = kept_image_positions(request);
    let total = positions.len() + request.dropped_image_positions.len();
    let names = position_names(total, &request.assets);
    let assets: Vec<_> = input_images(&request.input)
        .iter()
        .map(image_asset)
        .collect();
    let mut first_names: HashMap<&DecisionsAsset, &String> = HashMap::new();
    let used: Vec<Option<String>> = assets
        .iter()
        .zip(positions)
        .map(|(asset, position)| {
            let name = first_names
                .entry(asset.as_ref()?)
                .or_insert(&names[position - 1]);
            Some((*name).clone())
        })
        .collect();
    used.into_iter()
        .zip(assets)
        .map(|(name, asset)| name.zip(asset))
        .collect()
}

/// A name for each position, all of one width so none starts another, leaving out any that
/// starts the name of an asset the caller gave
fn position_names(positions: usize, taken: &IndexMap<String, DecisionsAsset>) -> Vec<String> {
    let mut width = positions.to_string().len();
    loop {
        let names: Vec<String> = (1_usize..)
            .take_while(|index| index.to_string().len() <= width)
            .map(|index| format!("{IMAGE_NAME_PREFIX}{index:0width$}"))
            .filter(|name| !taken.keys().any(|other| other.starts_with(name)))
            .take(positions)
            .collect();
        if names.len() == positions {
            return names;
        }
        width += 1;
    }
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
    named: Vec<Option<(String, DecisionsAsset)>>,
) -> IndexMap<String, DecisionsAsset> {
    assets
        .into_iter()
        .chain(named.into_iter().flatten())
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
