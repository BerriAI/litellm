use std::num::NonZeroU32;

use litellm_domain::router::policy::{
    DeploymentParams, FailedJobBilling, PolicyError, check_failed_job_billing,
    check_transcription_models,
};
use rust_decimal::Decimal;
use serde_json::json;

use super::policy::full_deployment_params;

fn nz(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

#[test]
fn p4_fields_round_trip_and_unknown_key_is_rejected() {
    let params = DeploymentParams {
        webrtc_allowed: true,
        max_call_seconds: Some(nz(1800)),
        compact: true,
        conversation_store: true,
        max_response_output_tokens: Some(nz(4096)),
        agent_max_cost: Some(Decimal::new(125, 2)),
        failed_job_billing: Some(FailedJobBilling::Free),
        ..full_deployment_params()
    };
    assert!(params.validate().is_ok());
    let stored = serde_json::to_value(&params).unwrap();
    assert_eq!(stored["webrtc_allowed"], json!(true));
    assert_eq!(stored["max_call_seconds"], json!(1800));
    assert_eq!(stored["max_response_output_tokens"], json!(4096));
    assert_eq!(stored["failed_job_billing"], json!("free"));
    let decoded: DeploymentParams = serde_json::from_value(stored).unwrap();
    assert_eq!(decoded, params);
    assert_eq!(decoded.agent_max_cost, Some(Decimal::new(125, 2)));

    for bad in [
        json!({"webrtc": true}),
        json!({"max_call_seconds": 0, "webrtc_allowed": true}),
        json!({"max_response_output_tokens": 0}),
        json!({"agent_max_cost": "not a number"}),
    ] {
        assert!(
            serde_json::from_value::<DeploymentParams>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

/// Ruling 132: realtime transcription models are named plainly and each must be priced; none is
/// declared by default, so a session can name none.
#[test]
fn realtime_transcription_models_must_be_named_and_priced() {
    let declaring = |models: &[&str]| DeploymentParams {
        realtime_transcription_models: models.iter().map(|m| (*m).to_owned()).collect(),
        ..DeploymentParams::default()
    };
    assert!(DeploymentParams::default().realtime_transcription_models.is_empty());
    assert!(declaring(&["gpt-4o-transcribe", "whisper-1"]).validate().is_ok());
    for bad in ["", " ", " whisper-1", "whisper-1 "] {
        assert_eq!(
            declaring(&[bad]).validate(),
            Err(PolicyError::TranscriptionModelName),
            "{bad:?}"
        );
    }
    let params = declaring(&["gpt-4o-transcribe", "whisper-1"]);
    assert_eq!(
        check_transcription_models(&params, &|model| model == "whisper-1"),
        Err(PolicyError::TranscriptionModelUnpriced(
            "gpt-4o-transcribe".to_owned()
        ))
    );
    assert_eq!(check_transcription_models(&params, &|_| true), Ok(()));
    let decoded: DeploymentParams =
        serde_json::from_value(json!({"realtime_transcription_models": ["whisper-1"]})).unwrap();
    assert_eq!(decoded, declaring(&["whisper-1"]));
}

#[test]
fn defaults_are_closed_off() {
    let params: DeploymentParams = serde_json::from_value(json!({})).unwrap();
    assert!(!params.webrtc_allowed);
    assert!(!params.compact);
    assert!(!params.conversation_store);
    assert_eq!(params.max_call_seconds, None);
    assert_eq!(params.max_response_output_tokens, None);
    assert_eq!(params.agent_max_cost, None);
    assert_eq!(params.failed_job_billing, None);
    assert_eq!(params, DeploymentParams::default());
    assert!(params.validate().is_ok());

    let legacy: DeploymentParams = serde_json::from_value(json!({
        "unsupported_params": "drop",
        "embeddings_max_batch": 8,
        "provider": {"region": "eastus2"}
    }))
    .unwrap();
    assert!(!legacy.webrtc_allowed && !legacy.compact && !legacy.conversation_store);
    assert!(legacy.validate().is_ok());
}

#[test]
fn max_call_seconds_without_webrtc_is_rejected() {
    let call = |webrtc_allowed| DeploymentParams {
        webrtc_allowed,
        max_call_seconds: Some(nz(600)),
        ..DeploymentParams::default()
    };
    assert_eq!(
        call(false).validate(),
        Err(PolicyError::CallSecondsWithoutWebrtc)
    );
    assert_eq!(call(true).validate(), Ok(()));
    let open_without_cap = DeploymentParams {
        webrtc_allowed: true,
        ..DeploymentParams::default()
    };
    assert_eq!(open_without_cap.validate(), Ok(()));
}

#[test]
fn agent_max_cost_must_be_positive() {
    let cost = |c: Decimal| DeploymentParams {
        agent_max_cost: Some(c),
        ..DeploymentParams::default()
    };
    for bad in [Decimal::ZERO, Decimal::new(-1, 6), Decimal::new(-5, 0)] {
        assert_eq!(
            cost(bad).validate(),
            Err(PolicyError::AgentMaxCost),
            "{bad}"
        );
    }
    for ok in [Decimal::new(1, 28), Decimal::ONE, Decimal::new(5_000, 0)] {
        assert_eq!(cost(ok).validate(), Ok(()), "{ok}");
    }
}

#[test]
fn failed_job_billing_parses_charged_and_free_and_rejects_other() {
    let parse = |v: serde_json::Value| {
        serde_json::from_value::<DeploymentParams>(json!({"failed_job_billing": v}))
    };
    assert_eq!(
        parse(json!("charged")).unwrap().failed_job_billing,
        Some(FailedJobBilling::Charged)
    );
    assert_eq!(
        parse(json!("free")).unwrap().failed_job_billing,
        Some(FailedJobBilling::Free)
    );
    for bad in [json!("Charged"), json!("refund"), json!(""), json!(true)] {
        assert!(parse(bad.clone()).is_err(), "{bad}");
    }
    assert_eq!(
        parse(json!(null)).unwrap().failed_job_billing,
        None,
        "null means undeclared"
    );
}

#[test]
fn video_deployment_without_failed_job_billing_is_refused_and_any_other_passes() {
    let undeclared = DeploymentParams::default();
    assert_eq!(
        check_failed_job_billing(&undeclared, true),
        Err(PolicyError::FailedJobBillingUndeclared)
    );
    assert_eq!(check_failed_job_billing(&undeclared, false), Ok(()));
    for declared in [FailedJobBilling::Charged, FailedJobBilling::Free] {
        let params = DeploymentParams {
            failed_job_billing: Some(declared),
            ..DeploymentParams::default()
        };
        assert_eq!(check_failed_job_billing(&params, true), Ok(()));
    }
}
