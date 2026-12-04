use std::time::Duration;

use litellm_cli::exit::{CliExit, exit_for};
use litellm_client::{ApiError, ClientError};

fn api(status: u16) -> ApiError {
    ApiError {
        status,
        code: "c".into(),
        message: "m".into(),
        request_id: None,
    }
}

#[test]
fn each_client_error_maps_to_its_documented_exit_code() {
    let cases: Vec<(ClientError, CliExit, u8)> = vec![
        (
            ClientError::Unauthenticated(api(401)),
            CliExit::NotLoggedIn,
            3,
        ),
        (ClientError::Forbidden(api(403)), CliExit::Forbidden, 4),
        (ClientError::NotFound(api(404)), CliExit::NotFound, 5),
        (ClientError::VersionConflict(api(409)), CliExit::Conflict, 6),
        (
            ClientError::PreconditionFailed(api(412)),
            CliExit::Conflict,
            6,
        ),
        (ClientError::Api(api(409)), CliExit::Conflict, 6),
        (ClientError::Api(api(428)), CliExit::Conflict, 6),
        (
            ClientError::RateLimited {
                retry_after: Some(Duration::from_secs(1)),
            },
            CliExit::Unavailable,
            7,
        ),
        (ClientError::Server { status: 503 }, CliExit::Unavailable, 7),
        (ClientError::Transport("x".into()), CliExit::Unavailable, 7),
        (
            ClientError::InsecureTransport { host: "h".into() },
            CliExit::Usage,
            2,
        ),
        (ClientError::InvalidPath("p".into()), CliExit::Usage, 2),
        (ClientError::Api(api(422)), CliExit::Other, 1),
        (ClientError::Decode { path: "a".into() }, CliExit::Other, 1),
    ];
    for (error, exit, code) in cases {
        assert_eq!(exit_for(&error), exit, "{error:?}");
        assert_eq!(exit as u8, code);
    }
    assert_eq!(CliExit::Ok as u8, 0);
}
