//! Training and generation jobs, on the library's job state machine and its
//! `SQLite` store. What a status says beyond the state travels as the detail of
//! the job's progress events.
use crate::auth::SUBJECT;
use anyhow::{anyhow, Context, Result};
use axum::Router;
use hmmly_ml_server::{
    artifact_router, read_router, scope, Authenticator, Config, Services, SystemClock,
};
use hmmly_ml_session::{
    Action, ArtifactStore, EventKind, Job, JobId, JobKind, JobState, SessionError, SessionId,
    SessionStore, WorkerId, MAX_DETAIL_BYTES, MAX_LEASE_TTL_MS,
};
use hmmly_ml_store_sqlite::{Limits, SqliteStore};
use pollster::block_on;
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    time::{SystemTime, UNIX_EPOCH},
};

/// Events kept for each job name; older ones are deleted.
const EVENT_CAPACITY: usize = 256;
/// The longest job name. With the owner prefix and a run number it still fits
/// the library's identifier limit.
pub(crate) const MAX_NAME_BYTES: usize = 80;

/// The largest model, checkpoint or optimizer state the store takes. The
/// optimizer state of the largest model is about 1 GiB.
const MAX_ARTIFACT_BYTES: u64 = 3 * 512 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Training,
    Song,
}

impl Kind {
    fn job(self) -> JobKind {
        match self {
            Self::Training => JobKind::Training,
            Self::Song => JobKind::Inference,
        }
    }

    /// Training and songs never share a session.
    fn session(self, name: &str) -> String {
        match self {
            Self::Training => format!("train.{name}"),
            Self::Song => format!("song.{name}"),
        }
    }
}

/// An ID that no earlier job or song of this server has.
pub(crate) fn new_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{prefix}-{now}-{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

pub(crate) enum Cancel {
    Requested,
    Ended,
    Missing,
}

struct Store {
    sqlite: Arc<SqliteStore>,
    /// This server process. A lease held by another one was cut off.
    worker: WorkerId,
    /// Held while a job is being created, and while its state is judged.
    gate: Mutex<()>,
}

#[derive(Clone)]
pub(crate) struct Jobs(Arc<Store>);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Shorten the longest text in `value` until it fits one event.
fn fit(mut value: Value) -> String {
    fn longest(value: &mut Value) -> Option<&mut String> {
        match value {
            Value::String(text) => Some(text),
            Value::Object(fields) => fields
                .values_mut()
                .filter_map(longest)
                .max_by_key(|text| text.len()),
            _ => None,
        }
    }
    loop {
        let detail = value.to_string();
        if detail.len() <= MAX_DETAIL_BYTES {
            return detail;
        }
        let Some(text) = longest(&mut value).filter(|text| !text.is_empty()) else {
            return "{}".to_owned();
        };
        let mut end = text.len() / 2;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
}

impl Jobs {
    pub(crate) fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir).context("Cannot create the data directory.")?;
        let limits = Limits {
            event_capacity: EVENT_CAPACITY,
            max_artifact_bytes: MAX_ARTIFACT_BYTES,
        };
        let sqlite = SqliteStore::open(
            &data_dir.join("jobs.db"),
            &data_dir.join("artifacts"),
            limits,
        )
        .context("Cannot open the job store.")?;
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let worker = WorkerId::parse(&format!("server-{started}-{}", std::process::id()))?;
        Ok(Self(Arc::new(Store {
            sqlite: Arc::new(sqlite),
            worker,
            gate: Mutex::new(()),
        })))
    }

    /// The store of models and checkpoints.
    pub(crate) fn artifacts(&self) -> Arc<dyn ArtifactStore> {
        self.0.sqlite.clone()
    }

    fn library(&self, auth: Arc<dyn Authenticator>) -> (Services, Config) {
        let services = Services {
            sessions: self.0.sqlite.clone(),
            artifacts: self.0.sqlite.clone(),
            auth,
            clock: Arc::new(SystemClock),
        };
        let config = Config {
            // Nothing that is served has a body.
            max_body_bytes: 1,
            max_events_per_request: EVENT_CAPACITY,
        };
        (services, config)
    }

    /// The library's routes to read a job and its events. Only this server's
    /// own routes start and cancel work.
    pub(crate) fn routes(&self, auth: Arc<dyn Authenticator>) -> Result<Router> {
        let (services, config) = self.library(auth);
        Ok(read_router(services, config)?)
    }

    /// The library's routes to list, read and delete artifacts. Only this
    /// server's own routes write them, after checking them.
    pub(crate) fn artifact_routes(&self, auth: Arc<dyn Authenticator>) -> Result<Router> {
        let (services, config) = self.library(auth);
        Ok(artifact_router(services, config)?)
    }

    fn gate(&self) -> MutexGuard<'_, ()> {
        self.0.gate.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn load(&self, id: &JobId) -> Result<Option<Job>> {
        match block_on(self.0.sqlite.load_job(id)) {
            Ok(job) => Ok(Some(job)),
            Err(SessionError::NotFound) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// The newest run of a job name, and the number the next one would get.
    fn latest(&self, session: &str) -> Result<(Option<Job>, u32)> {
        let session = SessionId::parse(&scope(SUBJECT, session))?;
        match block_on(self.0.sqlite.newest_job(&session)) {
            Ok(job) => {
                let number: u32 = job
                    .id()
                    .as_str()
                    .rsplit_once('.')
                    .context("A job has no run number.")?
                    .1
                    .parse()?;
                Ok((Some(job), number + 1))
            }
            Err(SessionError::NotFound) => Ok((None, 1)),
            Err(error) => Err(error.into()),
        }
    }

    /// Apply `change` to the stored job and record what happened, again if
    /// someone else changed the job in between.
    fn update(
        &self,
        id: &JobId,
        change: impl Fn(&Job) -> Result<(Job, EventKind), SessionError>,
    ) -> Result<Job, SessionError> {
        loop {
            let before = block_on(self.0.sqlite.load_job(id))?;
            let (after, event) = change(&before)?;
            match block_on(self.0.sqlite.commit(&after, event)) {
                Ok(_) => return Ok(after),
                Err(SessionError::Conflict) => {}
                Err(error) => return Err(error),
            }
        }
    }

    fn apply(&self, id: &JobId, action: Action) -> Result<Job, SessionError> {
        self.update(id, |job| {
            let after = if action.needs_lease() {
                job.apply_as_worker(action, &self.0.worker, job.last_token(), now_ms())?
            } else {
                job.apply(action)?
            };
            let event = EventKind::StateChanged {
                from: job.state(),
                to: after.state(),
            };
            Ok((after, event))
        })
    }

    /// Record `detail` and keep the lease.
    fn progress(&self, id: &JobId, step: u64, detail: &str) -> Result<(), SessionError> {
        self.update(id, |job| {
            let after =
                job.renew_lease(&self.0.worker, job.last_token(), now_ms(), MAX_LEASE_TTL_MS)?;
            let event = EventKind::Progress {
                step,
                detail: detail.to_owned(),
            };
            Ok((after, event))
        })
        .map(|_| ())
    }

    /// The job if it is still active, after ending one that a server restart
    /// cut off.
    fn settle(&self, job: Job) -> Result<Job> {
        let cut_off = !job.state().is_terminal()
            && job
                .lease()
                .is_none_or(|lease| lease.holder != self.0.worker);
        if cut_off {
            return Ok(self.apply(job.id(), Action::Fail)?);
        }
        Ok(job)
    }

    /// Queue a new run of `name`. The caller must hold the GPU.
    pub(crate) fn start(&self, kind: Kind, name: &str, detail: Value) -> Result<Run> {
        if name.len() > MAX_NAME_BYTES {
            return Err(anyhow!("A job ID has at most {MAX_NAME_BYTES} characters."));
        }
        let _gate = self.gate();
        let session = kind.session(name);
        let (latest, number) = self.latest(&session)?;
        if let Some(job) = latest {
            self.settle(job)?;
        }
        let id = JobId::parse(&scope(SUBJECT, &format!("{session}.{number}")))?;
        let session = SessionId::parse(&scope(SUBJECT, &session))?;
        block_on(
            self.0
                .sqlite
                .create_job(&Job::new(id.clone(), session, kind.job())),
        )?;
        self.update(&id, |job| {
            let after = job.grant_lease(&self.0.worker, now_ms(), MAX_LEASE_TTL_MS)?;
            let event = EventKind::LeaseGranted {
                worker: self.0.worker.clone(),
            };
            Ok((after, event))
        })?;
        self.progress(&id, 0, &fit(detail))?;
        self.apply(&id, Action::Enqueue)?;
        Ok(Run {
            jobs: self.clone(),
            id,
        })
    }

    /// The detail of the newest progress event of `job`.
    fn detail(&self, job: &Job) -> Result<Value> {
        let since = |after| {
            block_on(
                self.0
                    .sqlite
                    .events_since(job.session(), after, EVENT_CAPACITY),
            )
        };
        let events = match since(0) {
            Err(SessionError::EventsGone { oldest }) => since(oldest.saturating_sub(1))?,
            events => events?,
        };
        let newest = events.iter().rev().find_map(|event| match &event.kind {
            EventKind::Progress { detail, .. } if event.job == *job.id() => Some(detail),
            _ => None,
        });
        Ok(match newest {
            Some(detail) => serde_json::from_str(detail)?,
            None => json!({}),
        })
    }

    /// What the newest run of `name` last reported, with its state.
    pub(crate) fn status(&self, kind: Kind, name: &str) -> Result<Option<Value>> {
        let _gate = self.gate();
        let Some(job) = self.latest(&kind.session(name))?.0 else {
            return Ok(None);
        };
        let job = self.settle(job)?;
        let mut status = self.detail(&job)?;
        let fields = status
            .as_object_mut()
            .context("A job report is not an object.")?;
        let state = match job.state() {
            JobState::Created | JobState::Queued => "queued",
            // While it runs, the report says which part of the work it is in.
            JobState::Running | JobState::Checkpointing | JobState::Paused => fields
                .get("state")
                .and_then(Value::as_str)
                .map_or("running", |phase| match phase {
                    "preparing" => "preparing",
                    "validating" => "validating",
                    "paused" => "paused",
                    _ => "running",
                }),
            JobState::Completed => "completed",
            JobState::Cancelled => "cancelled",
            JobState::Failed if fields.get("error").is_some_and(Value::is_string) => "failed",
            JobState::Failed => "interrupted",
        };
        fields.insert("state".to_owned(), json!(state));
        Ok(Some(status))
    }

    /// Whether the newest job of this name is still to end.
    pub(crate) fn active(&self, kind: Kind, name: &str) -> Result<bool> {
        let _gate = self.gate();
        let Some(job) = self.latest(&kind.session(name))?.0 else {
            return Ok(false);
        };
        Ok(!self.settle(job)?.state().is_terminal())
    }

    pub(crate) fn cancel(&self, kind: Kind, name: &str) -> Result<Cancel> {
        let _gate = self.gate();
        let Some(job) = self.latest(&kind.session(name))?.0 else {
            return Ok(Cancel::Missing);
        };
        let job = self.settle(job)?;
        if job.state().is_terminal() {
            return Ok(Cancel::Ended);
        }
        match self.apply(job.id(), Action::Cancel) {
            Ok(_) => Ok(Cancel::Requested),
            Err(SessionError::IllegalTransition { .. }) => Ok(Cancel::Ended),
            Err(error) => Err(error.into()),
        }
    }
}

/// Whether a run was cancelled, for whoever only needs to know that.
pub(crate) struct Watch {
    jobs: Jobs,
    id: JobId,
}

impl Watch {
    fn state(&self) -> Option<JobState> {
        self.jobs
            .load(&self.id)
            .ok()
            .flatten()
            .map(|job| job.state())
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.state() == Some(JobState::Cancelled)
    }
}

/// One run, held by the thread that does its work. Dropping it before it was
/// finished records a failure.
pub(crate) struct Run {
    jobs: Jobs,
    id: JobId,
}

impl Run {
    pub(crate) fn watch(&self) -> Watch {
        Watch {
            jobs: self.jobs.clone(),
            id: self.id.clone(),
        }
    }

    fn state(&self) -> Option<JobState> {
        self.watch().state()
    }

    pub(crate) fn begin(&self) -> Result<()> {
        self.jobs.apply(&self.id, Action::Start)?;
        Ok(())
    }

    pub(crate) fn cancel(&self) -> Result<()> {
        self.end(Action::Cancel)
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.state() == Some(JobState::Cancelled)
    }

    /// Record what the run says now. A run that has ended keeps its last report.
    pub(crate) fn report(&self, step: u64, detail: Value) -> Result<()> {
        match self.jobs.progress(&self.id, step, &fit(detail)) {
            Err(SessionError::NotLeaseHolder)
                if self.state().is_some_and(JobState::is_terminal) =>
            {
                Ok(())
            }
            other => Ok(other?),
        }
    }

    fn end(&self, action: Action) -> Result<()> {
        match self.jobs.apply(&self.id, action) {
            // Cancelled meanwhile.
            Err(_) if self.state().is_some_and(JobState::is_terminal) => Ok(()),
            other => {
                other?;
                Ok(())
            }
        }
    }

    pub(crate) fn complete(&self) -> Result<()> {
        self.end(Action::Complete)
    }

    /// `detail` carries the error.
    pub(crate) fn fail(&self, detail: Value) -> Result<()> {
        self.report(0, detail)?;
        self.end(Action::Fail)
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        if self.state().is_some_and(|state| !state.is_terminal()) {
            if let Err(error) = self.fail(json!({"error": "The job stopped unexpectedly."})) {
                eprintln!("Cannot record the end of a job: {error:#}");
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn test_jobs(directory: &Path) -> Jobs {
    let _ = fs::remove_dir_all(directory);
    Jobs::open(directory).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        extract::Request,
        http::{Method, StatusCode},
    };
    use tower::ServiceExt;

    fn state(jobs: &Jobs, name: &str) -> String {
        let status = jobs.status(Kind::Training, name).unwrap().unwrap();
        status["state"].as_str().unwrap().to_owned()
    }

    #[tokio::test]
    async fn library_routes_only_read() {
        let directory = std::env::temp_dir().join(format!("job-routes-{}", std::process::id()));
        let jobs = test_jobs(&directory);
        let run = jobs.start(Kind::Training, "a", json!({})).unwrap();
        let token = "x".repeat(32);
        let auth = Arc::new(crate::auth::ServerToken::new(Some(token.clone())).unwrap());
        let app = jobs.routes(auth).unwrap();
        let status = |method: Method, path: &str, authorization: Option<String>| {
            let mut request = Request::builder().method(method).uri(path);
            if let Some(value) = authorization {
                request = request.header("authorization", value);
            }
            let request = request.body(Body::from("{}")).unwrap();
            let app = app.clone();
            async move { app.oneshot(request).await.unwrap().status() }
        };
        let bearer = || Some(format!("Bearer {token}"));
        for path in ["/v1/jobs/train.a.1", "/v1/sessions/train.a/events"] {
            assert_eq!(status(Method::GET, path, bearer()).await, StatusCode::OK);
            assert_eq!(
                status(Method::GET, path, None).await,
                StatusCode::UNAUTHORIZED
            );
        }
        for (method, path) in [
            (Method::POST, "/v1/sessions/train.a/jobs"),
            (Method::POST, "/v1/jobs/train.a.1/actions"),
            (Method::POST, "/v1/worker/jobs/train.a.1/lease"),
            (Method::POST, "/v1/worker/jobs/train.a.1/actions"),
            (Method::POST, "/v1/worker/jobs/train.a.1/progress"),
            (Method::PUT, "/v1/artifacts/a/1"),
            (Method::GET, "/v1/artifacts/a/1"),
            (Method::GET, "/health"),
            (Method::PUT, "/v1/worker/jobs/train.a.1/artifacts/a/1"),
        ] {
            assert_eq!(
                status(method, path, bearer()).await,
                StatusCode::NOT_FOUND,
                "{path}"
            );
        }
        drop(run);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn runs_are_followed_cancelled_and_cut_off() {
        let directory = std::env::temp_dir().join(format!("jobs-{}", std::process::id()));
        let jobs = test_jobs(&directory);
        assert!(jobs.status(Kind::Training, "a").unwrap().is_none());

        let run = jobs
            .start(Kind::Training, "a", json!({"model_id": "m"}))
            .unwrap();
        assert_eq!(state(&jobs, "a"), "queued");
        run.begin().unwrap();
        run.report(1, json!({"state": "preparing", "model_id": "m"}))
            .unwrap();
        assert_eq!(state(&jobs, "a"), "preparing");
        // More reports than one session keeps.
        for step in 0..EVENT_CAPACITY as u64 + 2 {
            run.report(step, json!({"state": "running", "completed_steps": step}))
                .unwrap();
        }
        let status = jobs.status(Kind::Training, "a").unwrap().unwrap();
        assert_eq!(status["completed_steps"], EVENT_CAPACITY + 1);
        assert!(jobs.status(Kind::Song, "a").unwrap().is_none());

        assert!(matches!(
            jobs.cancel(Kind::Training, "a"),
            Ok(Cancel::Requested)
        ));
        assert!(run.cancelled());
        run.report(9, json!({})).unwrap();
        run.complete().unwrap();
        assert_eq!(state(&jobs, "a"), "cancelled");
        assert!(matches!(
            jobs.cancel(Kind::Training, "a"),
            Ok(Cancel::Ended)
        ));
        assert!(matches!(
            jobs.cancel(Kind::Training, "b"),
            Ok(Cancel::Missing)
        ));
        drop(run);

        // The next run of the same name, with a long error.
        let run = jobs.start(Kind::Training, "a", json!({})).unwrap();
        run.begin().unwrap();
        run.fail(json!({"error": "é".repeat(MAX_DETAIL_BYTES)}))
            .unwrap();
        assert_eq!(state(&jobs, "a"), "failed");

        // A thread that dies, and a server that restarts.
        drop(jobs.start(Kind::Training, "a", json!({})).unwrap());
        assert_eq!(state(&jobs, "a"), "failed");
        let run = jobs.start(Kind::Training, "c", json!({})).unwrap();
        run.begin().unwrap();
        std::mem::forget(run);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let restarted = Jobs::open(&directory).unwrap();
        assert_eq!(state(&restarted, "c"), "interrupted");
        assert!(jobs
            .start(Kind::Training, &"x".repeat(MAX_NAME_BYTES + 1), json!({}))
            .is_err());
        fs::remove_dir_all(directory).unwrap();
    }
}
