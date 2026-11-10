//! The media families against real providers (plan P4 Task 21, E-LIVE-1): images, audio,
//! moderations, rerank and OCR settled on the upstream's own usage bytes. Without the variables
//! the cases are skipped and recorded in `skipped.tsv`; the acceptance rows stay "implementing"
//! until they run.

use litellm_test_suite::live;

macro_rules! live_case {
    ($name:ident, $test:literal, [$($var:literal),+], $arrives:literal) => {
        #[tokio::test]
        async fn $name() {
            let Some(env) = live::require($test, &[$($var),+]).unwrap() else {
                return;
            };
            assert!(
                env.values().all(|value| !value.is_empty()),
                "{}: a variable is set but empty",
                $test
            );
            panic!(concat!($test, ": the live provider path is not wired yet (", $arrives, ")"));
        }
    };
}

live_case!(
    image_generation_openai,
    "e2e::p4_media_live::image_generation_openai",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_IMAGE_MODEL"
    ],
    "Task 21d, Task 27"
);

live_case!(
    transcription_openai,
    "e2e::p4_media_live::transcription_openai",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_TRANSCRIPTION_MODEL",
        "LITELLM_TEST_OPENAI_AUDIO_FILE"
    ],
    "Task 21d, Task 27"
);

live_case!(
    speech_openai,
    "e2e::p4_media_live::speech_openai",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_SPEECH_MODEL"
    ],
    "Task 21d, Task 27"
);

live_case!(
    moderations_openai,
    "e2e::p4_media_live::moderations_openai",
    [
        "LITELLM_TEST_OPENAI_API_KEY",
        "LITELLM_TEST_OPENAI_MODERATION_MODEL"
    ],
    "Task 21d, Task 27"
);

live_case!(
    rerank_cohere,
    "e2e::p4_media_live::rerank_cohere",
    [
        "LITELLM_TEST_COHERE_API_KEY",
        "LITELLM_TEST_COHERE_RERANK_MODEL"
    ],
    "Task 27"
);

live_case!(
    ocr_mistral,
    "e2e::p4_media_live::ocr_mistral",
    [
        "LITELLM_TEST_MISTRAL_API_KEY",
        "LITELLM_TEST_MISTRAL_OCR_MODEL"
    ],
    "Task 27"
);
