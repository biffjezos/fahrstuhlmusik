//! The server token and the limit on wrong ones, both from `hmmly-security`.
use crate::http::api_error;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use axum::{
    extract::{ConnectInfo, Request, State},
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue, StatusCode},
    middleware::{from_fn_with_state, Next},
    response::Response,
    Router,
};
use hmmly_auth_core::{
    ip_key, Decision, Limit, Limits, MemoryAttempts, StaticToken, Throttle, TrustedProxies,
    MAX_STATIC_TOKEN_BYTES, MIN_STATIC_TOKEN_CHARS,
};
use hmmly_ml_server::{Authenticator, Principal, PrincipalKind, MAX_TOKEN_BYTES};
use std::{
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

// Every token the server starts with has to fit in a request.
const _: () = assert!(MAX_STATIC_TOKEN_BYTES <= MAX_TOKEN_BYTES);

/// Values published in this repository or its history. They are long enough to
/// pass the length check, so anyone could use them: never accept them.
const PUBLISHED_API_TOKENS: [&str; 3] = [
    "REPLACE_WITH_A_LONG_RANDOM_SECRET",
    "REPLACE_WITH_A_LONG_RANDOM_APPLICATION_TOKEN",
    "0123456789abcdef0123456789abcdef",
];

/// The one holder of the server token, as the job library sees it.
pub(crate) const SUBJECT: &str = "api";

/// Wrong tokens one address may send before it has to wait.
const WRONG_TOKENS: Limit = Limit {
    max: 20,
    window: Duration::from_secs(5 * 60),
};

/// When a client that holds the token was last heard from.
#[derive(Clone)]
pub(crate) struct Seen(Arc<Mutex<Instant>>);

impl Default for Seen {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(Instant::now())))
    }
}

impl Seen {
    fn now(&self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Instant::now();
    }

    /// How long no request with the token has arrived.
    pub(crate) fn idle(&self) -> Duration {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .elapsed()
    }
}

/// The server token. The server never runs without authentication.
pub(crate) struct ServerToken(StaticToken, Seen);

impl ServerToken {
    pub(crate) fn new(value: Option<String>) -> Result<Self> {
        StaticToken::new(value, &PUBLISHED_API_TOKENS)
            .map(|token| Self(token, Seen::default()))
            .map_err(|_| anyhow!("API_TOKEN must be a secret of your own with at least {MIN_STATIC_TOKEN_CHARS} characters, without spaces."))
    }
}

impl ServerToken {
    /// Told of every request that carries the token.
    pub(crate) fn seen(&self) -> Seen {
        self.1.clone()
    }
}

#[async_trait]
impl Authenticator for ServerToken {
    async fn authenticate(&self, bearer: &str) -> Option<Principal> {
        self.0.matches(bearer).then(|| {
            self.1.now();
            Principal {
                subject: SUBJECT.to_owned(),
                kind: PrincipalKind::User,
            }
        })
    }
}

/// How many proxies in front of the server add the client's address to
/// `X-Forwarded-For`: `TRUSTED_PROXY_HOPS`, none if unset.
pub(crate) fn proxies(value: Option<&str>) -> Result<TrustedProxies> {
    match value.map(str::trim).filter(|value| !value.is_empty()) {
        None => Ok(TrustedProxies::none()),
        Some(value) => value
            .parse()
            .map(TrustedProxies::hops)
            .map_err(|_| anyhow!("TRUSTED_PROXY_HOPS must be a number, not '{value}'.")),
    }
}

type Guard = Arc<Throttle<MemoryAttempts>>;

fn client(guard: &Throttle<MemoryAttempts>, peer: IpAddr, headers: &HeaderMap) -> IpAddr {
    // Every header line: a proxy's entry is the last one, whichever line it is on.
    let forwarded = headers
        .get_all("x-forwarded-for")
        .iter()
        .filter_map(|line| line.to_str().ok())
        .collect::<Vec<_>>()
        .join(",");
    guard.proxies().client_ip(peer, Some(&forwarded))
}

async fn limit_wrong_tokens(
    State(guard): State<Guard>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
    next: Next,
) -> Response {
    let key = ip_key(client(&guard, peer.ip(), request.headers()));
    match guard.check_account(&key).await {
        Ok(Decision::Allowed) => {}
        Ok(Decision::Limited { retry_after }) => {
            let seconds = retry_after.as_secs().max(1);
            let mut response = api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "TOO_MANY_WRONG_TOKENS",
                format!("Too many wrong tokens from your address. Try again in {seconds} s."),
            );
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(seconds));
            return response;
        }
        Err(_) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "UNAVAILABLE",
                "The limit on wrong tokens cannot be checked.",
            )
        }
    }
    let response = next.run(request).await;
    // Only failures count: an answer that needed no token must not clear them.
    if response.status() == StatusCode::UNAUTHORIZED {
        // A full store refuses new addresses; the request was answered all the same.
        let _ = guard.record_failure(&key).await;
    }
    response
}

/// Every route of `routes` turns away an address that sent too many wrong tokens,
/// before its token is looked at.
pub(crate) fn throttled<S: Clone + Send + Sync + 'static>(
    routes: Router<S>,
    proxies: TrustedProxies,
) -> Router<S> {
    let limits = Limits {
        per_account: Some(WRONG_TOKENS),
        ..Limits::default()
    };
    let guard: Guard = Arc::new(Throttle::new(MemoryAttempts::default(), limits, proxies));
    routes.layer(from_fn_with_state(guard, limit_wrong_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, extract::connect_info::MockConnectInfo, http::header, routing::get};
    use tower::ServiceExt;

    /// Generated per run, so no accepted token is written in the repository.
    fn test_token() -> String {
        let nanos = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        format!("{nanos:032x}")
    }

    #[test]
    fn refuses_missing_short_and_published_tokens() {
        let token = test_token();
        assert!(ServerToken::new(None).is_err());
        assert!(ServerToken::new(Some(token[1..].into())).is_err());
        assert!(ServerToken::new(Some(format!("{token} x"))).is_err());
        for published in PUBLISHED_API_TOKENS {
            assert!(
                ServerToken::new(Some(published.into())).is_err(),
                "{published}"
            );
        }
        assert!(ServerToken::new(Some(token)).is_ok());
    }

    #[test]
    fn believes_the_forwarded_address_only_behind_a_proxy() {
        let peer: IpAddr = "127.0.0.1".parse().unwrap();
        let mut headers = HeaderMap::new();
        headers.append("x-forwarded-for", HeaderValue::from_static("203.0.113.1"));
        headers.append("x-forwarded-for", HeaderValue::from_static("203.0.113.2"));
        let seen = |hops| {
            let guard = Throttle::new(MemoryAttempts::default(), Limits::default(), hops);
            client(&guard, peer, &headers).to_string()
        };
        assert_eq!(seen(proxies(None).unwrap()), "127.0.0.1");
        assert_eq!(seen(proxies(Some("1")).unwrap()), "203.0.113.2");
        assert!(proxies(Some("yes")).is_err());
    }

    #[tokio::test]
    async fn an_answer_that_needed_no_token_does_not_clear_the_count() {
        let token = test_token();
        let auth = Arc::new(ServerToken::new(Some(token)).unwrap());
        let routes = crate::http::protected(Router::new().route("/x", get(|| async {})), auth)
            .route("/open", get(|| async {}));
        let app = throttled(routes, TrustedProxies::none())
            .layer(MockConnectInfo(SocketAddr::from(([127, 0, 0, 1], 1))));
        let ask = |path: &'static str| {
            let request = Request::get(path)
                .header(header::AUTHORIZATION, "Bearer wrong")
                .body(Body::empty())
                .unwrap();
            app.clone().oneshot(request)
        };
        for _ in 1..WRONG_TOKENS.max {
            assert_eq!(ask("/x").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        }
        assert_eq!(ask("/open").await.unwrap().status(), StatusCode::OK);
        assert_eq!(ask("/x").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            ask("/x").await.unwrap().status(),
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[tokio::test]
    async fn an_address_with_too_many_wrong_tokens_waits() {
        let token = test_token();
        let auth = Arc::new(ServerToken::new(Some(token.clone())).unwrap());
        let routes = crate::http::protected(Router::new().route("/x", get(|| async {})), auth);
        let app = throttled(routes, TrustedProxies::hops(1))
            .layer(MockConnectInfo(SocketAddr::from(([127, 0, 0, 1], 1))));
        let ask = |token: String, from: &'static str| {
            let request = Request::get("/x")
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .header("x-forwarded-for", from)
                .body(Body::empty())
                .unwrap();
            app.clone().oneshot(request)
        };
        for _ in 0..WRONG_TOKENS.max {
            let response = ask("wrong".to_owned(), "203.0.113.1").await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        }
        // Even the right token is not looked at.
        let response = ask(token.clone(), "203.0.113.1").await.unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(response.headers().contains_key(RETRY_AFTER));
        let response = ask(token, "203.0.113.2").await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
}
