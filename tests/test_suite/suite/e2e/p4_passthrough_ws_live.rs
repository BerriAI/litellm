//! WebSocket passthrough sessions against real providers (plan P4 Task 26, E-LIVE-1): the
//! window billing of an OpenAI Realtime and a Deepgram live session through the gateway, and the
//! `wss` egress with certificate checking. Without the variables the cases are skipped and
//! recorded in `skipped.tsv`; the acceptance rows stay "implementing" until they run.

use litellm_test_suite::live;

const OPENAI_TEST: &str = "e2e::p4_passthrough_ws_live::openai_realtime_turn_usage";

#[tokio::test]
async fn openai_realtime_turn_usage() {
    let Some(env) = live::require(
        OPENAI_TEST,
        &[
            "LITELLM_TEST_OPENAI_API_KEY",
            "LITELLM_TEST_OPENAI_REALTIME_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_OPENAI_API_KEY"),
        "the built-in provider routes and the server wiring this case drives arrive with plan Task 27"
    );
    panic!("{OPENAI_TEST}: the live provider path is not wired yet (Task 27)");
}

const DEEPGRAM_TEST: &str = "e2e::p4_passthrough_ws_live::deepgram_listen_window_billing";

#[tokio::test]
async fn deepgram_listen_window_billing() {
    let Some(env) = live::require(
        DEEPGRAM_TEST,
        &[
            "LITELLM_TEST_DEEPGRAM_API_KEY",
            "LITELLM_TEST_DEEPGRAM_AUDIO_FILE",
        ],
    )
    .unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_DEEPGRAM_API_KEY"),
        "the built-in provider routes and the server wiring this case drives arrive with plan Task 27"
    );
    panic!("{DEEPGRAM_TEST}: the live provider path is not wired yet (Task 27)");
}

const WSS_TEST: &str = "e2e::p4_passthrough_ws_live::wss_egress_checks_the_certificate";

#[tokio::test]
async fn wss_egress_checks_the_certificate() {
    let Some(env) = live::require(WSS_TEST, &["LITELLM_TEST_WSS_ECHO_URL"]).unwrap() else {
        return;
    };
    assert!(
        env.contains_key("LITELLM_TEST_WSS_ECHO_URL"),
        "a public wss echo endpoint the egress connects to over TLS with the platform roots"
    );
    panic!("{WSS_TEST}: the wss egress is exercised through the server wiring of plan Task 27");
}
