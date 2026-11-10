//! Moderations through `CallPipeline` (plan Task 21; design §8.18.3 A table): what an input may
//! hold, the model a request without one is served by, and the operation every call is even when
//! the catalog prices its tokens at zero. The upstream is the typed [`StubMedia`] (plan E-T21-1).

use litellm_app::error::AppError;
use litellm_app::inference::ModerationsEndpoint;
use litellm_app::inference::moderations::{DEFAULT_MODERATION_MODEL, Inputs, inputs_of};
use litellm_domain::money::Money;
use litellm_ports::media::MediaBody;
use serde_json::{Value, json, value::RawValue};

use super::images::{MODERATION_MODEL, complete, locked, media_group, run};
use super::rig::Rig;
use super::stream::{settled_operations, usage_of, written};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn raw(value: Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).unwrap()
}

#[test]
fn a_moderation_input_is_text_or_inline_images_only() {
    assert_eq!(
        inputs_of(&raw(json!("hello"))),
        Ok(Inputs {
            text: "hello".to_owned(),
            images: 0
        })
    );
    assert_eq!(
        inputs_of(&raw(json!(["a", "b"]))),
        Ok(Inputs {
            text: "ab".to_owned(),
            images: 0
        })
    );
    let parts = json!([
        { "type": "text", "text": "look" },
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
        { "type": "image_url", "image_url": { "url": " DATA:image/jpeg;base64,AAAA" } },
    ]);
    assert_eq!(
        inputs_of(&raw(parts)),
        Ok(Inputs {
            text: "look".to_owned(),
            images: 2
        }),
        "an inline image is counted, whatever the case of its scheme"
    );

    let refused = [
        json!([{ "type": "image_url", "image_url": { "url": "https://169.254.169.254/latest" } }]),
        json!([{ "type": "image_url", "image_url": { "url": "file:///etc/passwd" } }]),
        json!([{ "type": "image_url", "image_url": {} }]),
        json!([{ "type": "text" }]),
        json!([{ "type": "audio", "audio": "x" }]),
        json!([{ "type": "text", "text": "a", "file_id": "file-other" }]),
        json!([7]),
        json!([]),
        json!(7),
        json!({ "type": "text", "text": "a" }),
    ];
    for input in refused {
        assert!(inputs_of(&raw(input.clone())).is_err(), "{input}");
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn moderations_zero_priced_still_creates_operation() {
    bounded(async {
        let mut rig = Rig::open("moderations_op", Setup::default()).await;
        media_group(&mut rig, "mod", MODERATION_MODEL, 1).await;
        let response = complete(
            run::<ModerationsEndpoint>(&rig, json!({ "model": "mod", "input": "hello there" }))
                .await
                .unwrap(),
        );
        assert_eq!(response.results.len(), 1);
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(items.len(), 1, "the call is an operation of its own");
        assert_eq!(items[0].cost.total, Money::ZERO, "no token was priced");
        assert_eq!(
            usage_of(&items[0]).requests,
            1,
            "the request is what the call is counted by"
        );

        locked(&rig.stub_media.usage).requests = 3;
        run::<ModerationsEndpoint>(&rig, json!({ "model": "mod", "input": "again" }))
            .await
            .unwrap();
        assert_eq!(
            usage_of(&written(&rig)[1]).requests,
            3,
            "a count the upstream gave is kept"
        );
        assert!(matches!(
            rig.stub_media.last_media(),
            MediaBody::Moderations(_)
        ));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_moderation_without_a_model_is_served_by_the_default() {
    bounded(async {
        let mut rig = Rig::open("moderations_default", Setup::default()).await;
        media_group(&mut rig, DEFAULT_MODERATION_MODEL, MODERATION_MODEL, 1).await;
        run::<ModerationsEndpoint>(&rig, json!({ "input": "hello" }))
            .await
            .unwrap();
        assert_eq!(rig.stub_media.calls(), 1);

        let refused = run::<ModerationsEndpoint>(&rig, json!({ "input": [{ "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }] })).await;
        assert!(matches!(refused, Err(AppError::InvalidRequest { .. })), "an address would be fetched by the upstream with the gateway's account");
        assert_eq!(rig.stub_media.calls(), 1);
        rig.close().await;
    })
    .await;
}
