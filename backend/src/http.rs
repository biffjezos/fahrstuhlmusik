//! Errors, authentication and origins shared by every route.
use anyhow::{anyhow, Result};
use axum::{
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use subtle::ConstantTimeEq;

/// Largest request body a handler reads.
pub(crate) const MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

/// Return 401 unless the request carries the server token.
macro_rules! require_token {
    ($state:ident, $headers:ident) => {
        if !$crate::http::authorized(&$headers, &$state.token) {
            return $crate::http::unauthorized();
        }
    };
}
pub(crate) use require_token;

#[derive(Serialize)]
pub(crate) struct ApiErrorBody {
    error: ApiErrorDetail,
}

#[derive(Serialize)]
pub(crate) struct ApiErrorDetail {
    name: &'static str,
    code: &'static str,
    message: String,
}

pub(crate) fn api_error(
    status: StatusCode,
    code: &'static str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(ApiErrorBody {
            error: ApiErrorDetail {
                name: "Error",
                code,
                message: message.into(),
            },
        }),
    )
        .into_response()
}

pub(crate) const MIN_API_TOKEN_CHARS: usize = 32;

/// Values published in this repository or its history. They are long enough to
/// pass the length check, so anyone could use them: never accept them.
pub(crate) const PUBLISHED_API_TOKENS: [&str; 3] = [
    "REPLACE_WITH_A_LONG_RANDOM_SECRET",
    "REPLACE_WITH_A_LONG_RANDOM_APPLICATION_TOKEN",
    "0123456789abcdef0123456789abcdef",
];

/// The server never runs without authentication.
pub(crate) fn require_api_token(value: Option<String>) -> Result<String> {
    value
        .filter(|token| token.chars().count() >= MIN_API_TOKEN_CHARS)
        .filter(|token| !PUBLISHED_API_TOKENS.contains(&token.as_str()))
        .ok_or_else(|| anyhow!("API_TOKEN must be a secret of your own with at least {MIN_API_TOKEN_CHARS} characters."))
}

pub(crate) fn authorized(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|supplied| supplied.as_bytes().ct_eq(token.as_bytes()).into())
}

/// The origin of `ALLOWED_ORIGIN`, so that a page address works too: browsers
/// send scheme, host and port only.
pub(crate) fn origin_of(address: &str) -> Result<String> {
    let address = address.trim();
    let (scheme, rest) = address
        .split_once("://")
        .filter(|(scheme, _)| matches!(*scheme, "http" | "https"))
        .ok_or_else(|| anyhow!("ALLOWED_ORIGIN must start with http:// or https://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if host.is_empty() || host.contains(['@', '*', ' ']) {
        return Err(anyhow!("ALLOWED_ORIGIN names no host."));
    }
    Ok(format!("{scheme}://{}", host.to_ascii_lowercase()))
}

#[cfg(test)]
mod origin_tests {
    use super::origin_of;

    #[test]
    fn keeps_scheme_host_and_port_only() {
        assert_eq!(
            origin_of("https://Someone.github.io/app/").unwrap(),
            "https://someone.github.io"
        );
        assert_eq!(
            origin_of("http://localhost:8000").unwrap(),
            "http://localhost:8000"
        );
        for refused in [
            "*",
            "someone.github.io",
            "https://",
            "https://*.github.io",
            "https://a@b",
        ] {
            assert!(origin_of(refused).is_err(), "{refused}");
        }
    }
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    /// Generated per run, so no accepted token is written in the repository.
    fn test_token() -> String {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        format!("{nanos:032x}")
    }

    fn headers(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", value.parse().unwrap());
        headers
    }

    #[test]
    fn refuses_missing_or_short_tokens() {
        let token = test_token();
        assert!(require_api_token(None).is_err());
        assert!(require_api_token(Some(String::new())).is_err());
        assert!(require_api_token(Some(token[1..].into())).is_err());
        assert_eq!(require_api_token(Some(token.clone())).unwrap(), token);
    }

    #[test]
    fn refuses_published_tokens() {
        for token in PUBLISHED_API_TOKENS {
            assert!(require_api_token(Some(token.into())).is_err(), "{token}");
        }
    }

    #[test]
    fn accepts_only_the_matching_bearer_token() {
        let token = test_token();
        assert!(authorized(&headers(&format!("Bearer {token}")), &token));
        assert!(!authorized(&HeaderMap::new(), &token));
        assert!(!authorized(&headers(&token), &token));
        assert!(!authorized(&headers(&format!("bearer {token}")), &token));
        assert!(!authorized(&headers(&format!("Bearer {token}x")), &token));
        assert!(!authorized(
            &headers(&format!("Bearer {}", &token[1..])),
            &token
        ));
    }
}

pub(crate) fn unauthorized() -> Response {
    api_error(
        StatusCode::UNAUTHORIZED,
        "UNAUTHORIZED",
        "Missing or invalid bearer token",
    )
}
