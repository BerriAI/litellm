//! The decisions and extraction ports (design §8.23.3). A decisions adapter takes the questions
//! the caller asked in the format-neutral form of `litellm_domain::decisions` and answers in it;
//! the wire format it speaks to its upstream (OpenAI Decisions or SystemOne) is its own. What a
//! deployment can take is declared in [`DecisionsCaps`], so that a request it cannot serve is
//! refused before anything is sent, never trimmed.

use std::collections::BTreeSet;

use litellm_domain::decisions::extraction::ExtractionRequest as ExtractionInput;
use litellm_domain::decisions::ir::{IrRequest, IrResponse};
use litellm_protocol::decisions::ExtractionResponse;

use crate::provider::{Call, DeploymentView, Provider, UnaryResult};

/// The questions of one decisions call, as the caller asked them.
#[derive(Clone, Debug)]
pub struct DecisionsCall {
    pub request: IrRequest,
}

/// One extraction call.
#[derive(Clone, Debug)]
pub struct ExtractionCall {
    pub request: ExtractionInput,
}

/// What a deployment takes of the images of a request. Every limit that is `None` is the
/// adapter declaring none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageLimits {
    pub max_images: Option<usize>,
    /// The most bytes one image may decode to.
    pub max_image_bytes: Option<u64>,
    /// The most bytes all images of a request may decode to.
    pub max_total_bytes: Option<u64>,
    /// The media types taken, lowercase (`image/png`); `None` takes every type.
    pub media_types: Option<BTreeSet<String>>,
}

/// What one deployment takes of a decisions request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecisionsCaps {
    /// `None`: the deployment takes no image.
    pub images: Option<ImageLimits>,
    pub assets: bool,
    pub box_questions: bool,
    pub audio: bool,
    pub video: bool,
    pub safety_identifier: bool,
}

pub trait DecisionsProvider: Provider {
    fn caps(&self, d: &DeploymentView<'_>) -> DecisionsCaps;

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse>;
}

/// Only some providers read fields out of a text or an image; the others hold no such port.
pub trait ExtractionProvider: Provider {
    fn extract<'a>(&'a self, call: Call<'a, ExtractionCall>)
    -> UnaryResult<'a, ExtractionResponse>;
}
