//! Errors, authentication and origins shared by every route.
use anyhow::{anyhow, Result};
use axum::{
    extract::Request,
    http::{HeaderValue, StatusCode},
    middleware::{from_fn, Next},
    response::{IntoResponse, Response},
    Json, Router,
};
use hmmly_ml_server::{require_bearer, Authenticator, Principal, PrincipalKind};
use serde::Serialize;
use std::sync::Arc;

/// Largest request body a handler reads.
pub(crate) const MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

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
