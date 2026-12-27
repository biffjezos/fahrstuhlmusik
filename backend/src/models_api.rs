//! The server's model routes. None of them knows a model type.
use crate::{
    capabilities::{self, Work},
    claims::{self, Claim, Lease},
    compute::{self, Backend},
    http::{api_error, ApiJson, MAX_BODY_BYTES},
    model_store::{self, Added},
    AppState,
};
use anyhow::Result;
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::JsonRejection, Path, RawPathParams, Request, State},
    http::{Method, StatusCode},
    middleware::{from_fn, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use fahrstuhlmusik_song::models::{self, NewModel};
use hmmly_ml_audio::config::GeneratorConfig;
use serde::Deserialize;
use serde_json::json;
use std::io::Write;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/models", get(list).post(import))
        .route("/models/initialize", post(initialize))
        .route("/models/{id}/copy", post(copy))
}

/// The library's artifact routes, where a delete holds what a job that writes
/// or uses the artifact would clash with.
pub(crate) fn claimed(artifacts: Router) -> Router {
    artifacts.route_layer(from_fn(claim_delete))
}

async fn claim_delete(params: RawPathParams, request: Request, next: Next) -> Response {
    if request.method() != Method::DELETE {
        return next.run(request).await;
    }
    let id = params.iter().find(|(name, _)| *name == "id");
    let id = id.map(|(_, id)| id.to_owned()).unwrap_or_default();
    let _lease = match Lease::acquire([Claim::EveryCard, Claim::Model(id)]) {
        Ok(lease) => lease,
        Err(taken) => return claims::busy_response(taken),
    };
    next.run(request).await
}

/// Run file work off the request threads; its failure answers `code`.
async fn blocking<T: Send + 'static>(
    code: &'static str,
    status: StatusCode,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> std::result::Result<T, Response> {
    match tokio::task::spawn_blocking(work).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(api_error(status, code, format!("{error:#}"))),
        Err(error) => Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            code,
            format!("{error:#}"),
        )),
    }
}

fn taken() -> Response {
    api_error(
        StatusCode::CONFLICT,
        "MODEL_EXISTS",
        "A model with this name already exists. Delete it first or choose another name.",
    )
}

async fn list(State(s): State<AppState>) -> Response {
    let store = s.jobs.artifacts();
    let listed = blocking(
        "MODEL_LIST_FAILED",
        StatusCode::INTERNAL_SERVER_ERROR,
        move || model_store::list(store.as_ref()),
    );
    match listed.await {
        Ok(models) => Json(models).into_response(),
        Err(response) => response,
    }
}

async fn import(State(s): State<AppState>, body: Body) -> Response {
    // Read after the token check: model files are far over axum's JSON limit.
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "UPLOAD_FAILED", format!("{error}"))
        }
    };
    let store = s.jobs.artifacts();
    let added = blocking(
        "INVALID_MODEL",
        StatusCode::UNPROCESSABLE_ENTITY,
        move || model_store::add(store.as_ref(), &bytes),
    );
    match added.await {
        Ok(Added::Stored(id)) => {
            (StatusCode::CREATED, Json(json!({"model_id": id}))).into_response()
        }
        Ok(Added::Taken) => taken(),
        Ok(Added::Busy(claim)) => claims::busy_response(claim),
        Err(response) => response,
    }
}

#[derive(Deserialize)]
struct InitializeRequest {
    model_id: String,
    #[serde(flatten)]
    model: NewModel,
    /// What will train it, as the training request names it.
    backend: Backend,
    cards: Vec<u32>,
}

async fn initialize(
    State(s): State<AppState>,
    ApiJson(request): ApiJson<InitializeRequest>,
) -> Response {
    let chosen = match compute::chosen(compute::offers(), request.backend, &request.cards) {
        Ok(chosen) => chosen,
        Err(message) => return compute::invalid(message),
    };
    let precision =
        match compute::new_model_precision(compute::offers(), request.backend, &request.cards) {
            Ok(precision) => precision,
            Err(error) => return compute::invalid(format!("{error:#}")),
        };
    let store = s.jobs.artifacts();
    let name = request.model_id.clone();
    let made = blocking(
        "MODEL_INITIALIZATION_FAILED",
        StatusCode::BAD_REQUEST,
        move || {
            if let NewModel::Transformer { shape, .. } = &request.model {
                let config = GeneratorConfig::new(*shape, precision);
                capabilities::check_fits_all(&chosen, &config, Work::Train)?;
            }
            let bytes = models::new_file(&request.model_id, &request.model, precision)?;
            model_store::create(store.as_ref(), &request.model_id, |sink| {
                Ok(sink.write_all(&bytes)?)
            })
        },
    );
    match made.await {
        Ok(Added::Stored(_)) => {
            (StatusCode::CREATED, Json(json!({"model_id": name}))).into_response()
        }
        Ok(Added::Taken) => taken(),
        Ok(Added::Busy(claim)) => claims::busy_response(claim),
        Err(response) => response,
    }
}

#[derive(Deserialize)]
struct CopyRequest {
    model_id: String,
}

async fn copy(
    State(s): State<AppState>,
    Path(id): Path<String>,
    payload: std::result::Result<Json<CopyRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match payload {
        Ok(value) => value,
        Err(error) => {
            return api_error(StatusCode::BAD_REQUEST, "INVALID_JSON", format!("{error}"))
        }
    };
    let store = s.jobs.artifacts();
    let to = request.model_id.clone();
    let copied = blocking("MODEL_COPY_FAILED", StatusCode::BAD_REQUEST, move || {
        model_store::copy(store.as_ref(), &id, &to)
    });
    match copied.await {
        Ok(Added::Stored(_)) => (
            StatusCode::CREATED,
            Json(json!({"model_id": request.model_id})),
        )
            .into_response(),
        Ok(Added::Taken) => taken(),
        Ok(Added::Busy(claim)) => claims::busy_response(claim),
        Err(response) => response,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{http::protected, jobs::test_jobs};
    use async_trait::async_trait;
    use hmmly_ml_server::{Authenticator, Principal, PrincipalKind};
    use std::{io::Write, sync::Arc};
    use tower::ServiceExt;

    struct Is(PrincipalKind);

    #[async_trait]
    impl Authenticator for Is {
        async fn authenticate(&self, _: &str) -> Option<Principal> {
            Some(Principal {
                subject: crate::auth::SUBJECT.to_owned(),
                kind: self.0,
            })
        }
    }

    #[test]
    fn artifact_routes_answer_users_only_and_keep_a_claimed_model() {
        let _serial = claims::GPU_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("artifact-routes-{}", std::process::id()));
        let jobs = test_jobs(&root);
        let store = jobs.artifacts();
        let id = model_store::model_id("kept").unwrap();
        model_store::put(store.as_ref(), &id, 1, |sink| Ok(sink.write_all(b"x")?)).unwrap();
        let call = |kind, method: Method, path: &str| {
            let auth: Arc<dyn Authenticator> = Arc::new(Is(kind));
            let routes = protected(claimed(jobs.artifact_routes(auth.clone()).unwrap()), auth);
            let request = Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", "Bearer token")
                .body(Body::empty())
                .unwrap();
            let runtime = tokio::runtime::Runtime::new().unwrap();
            runtime.block_on(routes.oneshot(request)).unwrap().status()
        };
        let user = PrincipalKind::User;
        for path in [
            "/v1/artifacts",
            "/v1/artifacts/kept",
            "/v1/artifacts/kept/1",
        ] {
            assert_eq!(call(user, Method::GET, path), StatusCode::OK);
            let service = call(PrincipalKind::Service, Method::GET, path);
            assert_eq!(service, StatusCode::FORBIDDEN, "{path}");
        }
        // Nothing is written through them.
        assert_eq!(
            call(user, Method::PUT, "/v1/artifacts/new/1"),
            StatusCode::METHOD_NOT_ALLOWED
        );
        let path = "/v1/artifacts/kept";
        let writing = Lease::acquire([Claim::Model("kept".to_owned())]).unwrap();
        assert_eq!(call(user, Method::DELETE, path), StatusCode::CONFLICT);
        drop(writing);
        let training = Lease::acquire([Claim::Card(0)]).unwrap();
        assert_eq!(call(user, Method::DELETE, path), StatusCode::CONFLICT);
        drop(training);
        assert_eq!(call(user, Method::DELETE, path), StatusCode::NO_CONTENT);
        std::fs::remove_dir_all(root).unwrap();
    }
}
