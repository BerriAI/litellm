//! Decisions, SystemOne and extraction (design §8.23.3). The three requests are held as the model
//! they name and the rest of the body, read and judged by `litellm_domain::decisions`; the
//! responses are the JSON the gateway answers with.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Extra;

macro_rules! body_types {
    ($(($request:ident, $response:ident, $doc:literal)),+ $(,)?) => {$(
        #[doc = $doc]
        #[derive(Clone, Debug, Serialize, Deserialize)]
        pub struct $request {
            pub model: String,
            #[serde(flatten)]
            pub body: Extra,
        }

        #[doc = concat!("The answer to a ", $doc)]
        #[derive(Clone, Debug, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $response(pub Value);
    )+};
}

body_types!(
    (
        DecisionsRequest,
        DecisionsResponse,
        "request in the OpenAI Decisions form."
    ),
    (
        SystemOneRequest,
        SystemOneResponse,
        "request in the SystemOne form."
    ),
    (ExtractionRequest, ExtractionResponse, "extraction request."),
);
