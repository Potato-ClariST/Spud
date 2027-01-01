use super::*;
pub(super) fn error_body(status: StatusCode, message: &str) -> Value {
    let kind = if status == StatusCode::UNAUTHORIZED {
        "authentication_error"
    } else if status.is_server_error() {
        "server_error"
    } else if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else {
        "invalid_request_error"
    };
    json!({"error":{"message":message,"type":kind,"code":null,"param":null}})
}

pub(super) fn error(status: StatusCode, message: &str) -> Response {
    let mut response = (status, Json(error_body(status, message))).into_response();
    if status == StatusCode::UNAUTHORIZED {
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            header::HeaderValue::from_static("Bearer"),
        );
    }
    response
}

pub(super) fn unavailable() -> Response {
    error(
        StatusCode::SERVICE_UNAVAILABLE,
        "inference worker unavailable",
    )
}
