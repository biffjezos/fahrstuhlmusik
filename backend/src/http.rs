//! Errors, authentication and origins shared by every route.
use crate::jobs::{self, Jobs, Kind};
use anyhow::{anyhow, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{FromRequest, Request},
    http::{header, HeaderValue, Method, StatusCode},
    middleware::{from_fn, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use hmmly_ml_server::{require_bearer, Authenticator, Principal, PrincipalKind};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::json;
use std::{path::PathBuf, sync::Arc};

/// Largest request body a handler reads.
pub(crate) const MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

/// `GET …?from=N` answers 206 with the file from byte N on, so that a download
/// that broke off can go on. The handler still makes the whole answer.
pub(crate) async fn resume(request: Request, next: Next) -> Response {
    let from = request
        .uri()
        .query()
        .and_then(|query| query.strip_prefix("from="))
        .and_then(|from| from.parse::<usize>().ok())
        .filter(|_| request.method() == Method::GET);
    let response = next.run(request).await;
    let Some(from) = from.filter(|_| response.status() == StatusCode::OK) else {
        return response;
    };
    let (mut head, body) = response.into_parts();
    let Ok(bytes) = to_bytes(body, MAX_BODY_BYTES).await else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    if from > bytes.len() {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    head.status = StatusCode::PARTIAL_CONTENT;
    head.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(head, Body::from(bytes.slice(from..)))
}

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

/// A JSON body, refused as every other request is.
pub(crate) struct ApiJson<T>(pub(crate) T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for ApiJson<T> {
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Response> {
        match Json::<T>::from_request(request, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(error) => Err(api_error(
                StatusCode::BAD_REQUEST,
                "INVALID_JSON",
                error.to_string(),
            )),
        }
    }
}

pub(crate) fn invalid_id() -> Response {
    api_error(
        StatusCode::BAD_REQUEST,
        "INVALID_ID",
        "IDs use letters, digits, '-' and '_' only.",
    )
}

pub(crate) async fn file_response(path: PathBuf, content_type: &'static str) -> Response {
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            let headers = response.headers_mut();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            response
        }
        Err(_) => api_error(
            StatusCode::NOT_FOUND,
            "FILE_NOT_FOUND",
            "That file does not exist (yet).",
        ),
    }
}

/// Answer with what the newest run of `name` last reported.
pub(crate) fn job_status(jobs: &Jobs, kind: Kind, name: &str) -> Response {
    match jobs.status(kind, name) {
        Ok(Some(status)) => Json(status).into_response(),
        Ok(None) => job_not_found(),
        Err(error) => store_failed(&error),
    }
}

pub(crate) fn cancel_job(jobs: &Jobs, kind: Kind, name: &str) -> Response {
    match jobs.cancel(kind, name) {
        Ok(jobs::Cancel::Requested) => Json(json!({"cancel_requested": true})).into_response(),
        Ok(jobs::Cancel::Ended) => api_error(
            StatusCode::CONFLICT,
            "JOB_NOT_ACTIVE",
            "The job has already ended.",
        ),
        Ok(jobs::Cancel::Missing) => job_not_found(),
        Err(error) => store_failed(&error),
    }
}

pub(crate) fn job_not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "JOB_NOT_FOUND",
        "Job does not exist.",
    )
}

fn store_failed(error: &anyhow::Error) -> Response {
    api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "JOB_STORE_FAILED",
        format!("{error:#}"),
    )
}

/// Lets only a user past. `require_bearer` says who is calling, not what kind.
async fn users_only(request: Request, next: Next) -> Response {
    match request.extensions().get::<Principal>() {
        Some(principal) if principal.kind == PrincipalKind::User => next.run(request).await,
        _ => api_error(
            StatusCode::FORBIDDEN,
            "FORBIDDEN",
            "These routes are for users.",
        ),
    }
}

/// Every route of `routes` answers only to a user whom `auth` lets in.
pub(crate) fn protected<S: Clone + Send + Sync + 'static>(
    routes: Router<S>,
    auth: Arc<dyn Authenticator>,
) -> Router<S> {
    require_bearer(routes.layer(from_fn(users_only)), auth)
}

/// The pages that may call the server: `ALLOWED_ORIGINS`, addresses separated
/// by commas. One bad entry refuses them all.
pub(crate) fn origins_of(list: &str) -> Result<Vec<HeaderValue>> {
    list.split(',')
        .map(|address| {
            HeaderValue::from_str(&origin_of(address)?)
                .map_err(|e| anyhow!("Invalid ALLOWED_ORIGINS: {e}"))
        })
        .collect()
}

/// The origin of one address, so that a page address works too: browsers send
/// scheme, host and port only.
fn origin_of(address: &str) -> Result<String> {
    let address = address.trim();
    let (scheme, rest) = address
        .split_once("://")
        .filter(|(scheme, _)| matches!(*scheme, "http" | "https"))
        .ok_or_else(|| anyhow!("ALLOWED_ORIGINS entries must start with http:// or https://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if host.is_empty() || host.contains(['@', '*', ' ']) {
        return Err(anyhow!("An ALLOWED_ORIGINS entry names no host."));
    }
    Ok(format!("{scheme}://{}", host.to_ascii_lowercase()))
}

#[cfg(test)]
mod origin_tests {
    use super::{origin_of, origins_of};

    #[test]
    fn takes_a_list_and_refuses_it_whole() {
        let origins = origins_of("https://a.github.io/app/, http://localhost:8000").unwrap();
        assert_eq!(origins, ["https://a.github.io", "http://localhost:8000"]);
        for refused in ["", "https://a.github.io,", "https://a.github.io,*"] {
            assert!(origins_of(refused).is_err(), "{refused}");
        }
    }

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
    use crate::auth::ServerToken;
    use async_trait::async_trait;
    use axum::{body::Body, http::header::AUTHORIZATION, routing::get};
    use tower::ServiceExt;

    /// Generated per run, so no accepted token is written in the repository.
    fn test_token() -> String {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        format!("{nanos:032x}")
    }

    #[tokio::test]
    async fn only_the_matching_bearer_token_reaches_a_route() {
        let token = test_token();
        let auth = Arc::new(ServerToken::new(Some(token.clone())).unwrap());
        let app: Router = protected(Router::new().route("/x", get(|| async {})), auth);
        let status = |values: Vec<String>| {
            let app = app.clone();
            async move {
                let mut request = axum::http::Request::get("/x");
                for value in values {
                    request = request.header(AUTHORIZATION, value);
                }
                let request = request.body(Body::empty()).unwrap();
                app.oneshot(request).await.unwrap().status()
            }
        };
        let good = format!("Bearer {token}");
        assert_eq!(status(vec![good.clone()]).await, StatusCode::OK);
        for refused in [
            vec![],
            vec![token.clone()],
            vec![format!("bearer {token}")],
            vec![format!("{good}x")],
            vec![format!("Bearer {}", &token[1..])],
            vec![good.clone(), good.clone()],
        ] {
            assert_eq!(status(refused).await, StatusCode::UNAUTHORIZED);
        }
    }

    /// Lets every token in, as a kind of caller that is not a user.
    struct Service;

    #[async_trait]
    impl Authenticator for Service {
        async fn authenticate(&self, _bearer: &str) -> Option<Principal> {
            Some(Principal {
                subject: "worker".to_owned(),
                kind: PrincipalKind::Service,
            })
        }
    }

    #[tokio::test]
    async fn a_caller_that_is_not_a_user_is_refused() {
        let app: Router = protected(
            Router::new().route("/x", get(|| async {})),
            Arc::new(Service),
        );
        let request = axum::http::Request::get("/x")
            .header(AUTHORIZATION, "Bearer any")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }
}
