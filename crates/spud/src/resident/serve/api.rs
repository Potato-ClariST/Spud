pub(super) mod console;
mod queue;
use super::ModelRegistry;
#[cfg(test)]
mod tests;

use super::access::{Connection, Trusted};
use super::{output::Delta, sample::Sampling};
use crate::chat;
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::FromRequest,
    extract::{DefaultBodyLimit, Request, State, rejection::JsonRejection},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use futures_util::stream;
use queue::{Queue, Ticket, Workspace};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    cell::Cell,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::sync::mpsc;

#[derive(Deserialize)]
pub(super) struct Completion {
    // Keep the reservation until the queued request is dropped, even on disconnect.
    #[serde(skip)]
    _body_slot: Option<tokio::sync::OwnedSemaphorePermit>,
    pub(super) model: String,
    #[serde(flatten)]
    pub chat: chat::Request,
    #[serde(flatten)]
    pub sampling: Sampling,
    #[serde(default, deserialize_with = "nullable_bool")]
    pub stream: bool,
    request_id: Option<Value>,
    stream_options: Option<StreamOptions>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    /// Opt in to clipping the output budget after prompt tokenization.
    #[serde(default)]
    fit_context: bool,
    // Older clients sent a per-request switch. The server owns MTP now.
    #[serde(default, rename = "mtp_sampling")]
    _mtp_sampling: bool,
    #[serde(default)]
    stop: Value,
    n: Option<u32>,
    logprobs: Option<bool>,
    store: Option<bool>,
    #[serde(rename = "parallel_tool_calls")]
    _parallel_tool_calls: Option<bool>,
    include_reasoning: Option<bool>,
    service_tier: Option<String>,
    logit_bias: Option<Value>,
    response_format: Option<Value>,
    // Serde also passes fields of nested flattened structs to this map.
    // Keep only nullness. Request and Sampling validate typed values.
    #[serde(flatten)]
    extra: std::collections::BTreeMap<String, Option<serde::de::IgnoredAny>>,
}

fn nullable_bool<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(d)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
    #[serde(default)]
    include_timings: bool,
    #[serde(default)]
    live_timings: bool,
}

mod validation;

pub(super) struct Job {
    pub request: Completion,
    pub reply: Reply,
    pub queued_at: Instant,
}

#[derive(Clone)]
struct Api {
    registry: ModelRegistry,
    sender: mpsc::Sender<Job>,
    bodies: Option<Arc<tokio::sync::Semaphore>>,
    body_limit: usize,
    queue: Arc<Queue>,
    desktop_key: Option<Arc<str>>,
    monitor: Option<mpsc::Sender<console::Event>>,
    queue_size: u8,
    idle_limit: Option<Duration>,
}

impl Api {
    fn new(
        registry: ModelRegistry,
        sender: mpsc::Sender<Job>,
        (queue_size, output_limit): (u8, Option<usize>),
    ) -> Self {
        Self {
            body_limit: 0,
            bodies: registry
                .has_vision()
                .then(|| Arc::new(tokio::sync::Semaphore::new(256 << 20))),
            registry,
            sender,
            queue: Arc::new(Queue::new(output_limit)),
            desktop_key: None,
            monitor: None,
            idle_limit: None,
            queue_size,
        }
    }
}

mod errors;
use errors::*;

async fn health(State(api): State<Api>) -> Response {
    if api.sender.is_closed() {
        return unavailable();
    }
    Json(api.queue.health(api.queue_size, Instant::now())).into_response()
}

async fn protect(
    axum::extract::ConnectInfo(conn): axum::extract::ConnectInfo<Connection>,
    req: Request,
    next: Next,
) -> Response {
    let mut res = if conn.valid_origin(&req) {
        next.run(req).await
    } else {
        error(StatusCode::FORBIDDEN, "invalid host or browser origin")
    };
    res.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    res.headers_mut().insert(
        header::REFERRER_POLICY,
        header::HeaderValue::from_static("no-referrer"),
    );
    res
}

async fn authorize(
    State((key, trusted)): State<(Option<String>, Trusted)>,
    axum::extract::ConnectInfo(conn): axum::extract::ConnectInfo<Connection>,
    req: Request,
    next: Next,
) -> Response {
    if trusted.bind_trusted
        && !conn.loopback()
        && (!trusted.allows(conn) || req.headers().contains_key("x-spud-workspace"))
    {
        return error(StatusCode::FORBIDDEN, "outside shared API scope");
    }
    if let Some(key) = key
        && !trusted.allows(conn)
    {
        let token = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|s| s.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .unwrap_or("");
        if !bool::from(key.as_bytes().ct_eq(token.as_bytes())) {
            return error(StatusCode::UNAUTHORIZED, "bearer authentication required");
        }
    }
    next.run(req).await
}

// Keep the original 2 MiB allowance for small contexts. Long code prompts
// can exceed it before tokenization. The token budget is still checked separately.
fn request_bytes(context_length: usize) -> usize {
    (context_length * 8).clamp(2 << 20, 8 << 20)
}

pub(super) fn router(
    registry: ModelRegistry,
    sender: mpsc::Sender<Job>,
    keys: (Option<String>, Option<String>),
    trusted: Trusted,
    queue: (u8, Option<usize>),
    port: u16,
    vision_request_mib: u16,
) -> Router {
    let (key, desktop_key) = keys;
    let context_length = registry.max_context();
    let body_limit = if registry.has_vision() {
        usize::from(vision_request_mib) << 20
    } else {
        request_bytes(context_length)
    };
    let mut api = Api::new(registry, sender, queue);
    api.body_limit = body_limit;
    api.monitor = console::start(&api, port);
    // Console serves a preloaded model. CLI registries can legitimately spend
    // minutes verifying a model switch before the first response.
    api.idle_limit = api.monitor.as_ref().map(|_| Duration::from_secs(120));
    api.desktop_key = desktop_key.map(Into::into);
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(move |State(api):State<Api>| async move {
            if api.sender.is_closed(){return unavailable();}
            let data=api.registry.list(api.desktop_key.is_some() && api.queue_size>0);
            Json(json!({"object":"list","data":data,"max_request_bytes":body_limit})).into_response()
        }))
        .route("/v1/models/{id}",get(|State(api):State<Api>, axum::extract::Path(id):axum::extract::Path<String>| async move {
            if api.sender.is_closed(){return unavailable();}
            match api.registry.detail(&id, api.desktop_key.is_some() && api.queue_size>0) {
                Some(model)=>Json(model).into_response(),
                None=>error(StatusCode::NOT_FOUND,"unknown model"),
            }
        }))
        .route("/v1/chat/completions",post(read_completion).layer(DefaultBodyLimit::max(body_limit)))
        .layer(middleware::from_fn_with_state((key, trusted), authorize))
        // Only the static shell is public. API routes enforce the access policy.
        .route("/", get(|| async {
            let html = include_str!("chat.html").replace(
                r#"<link rel="stylesheet" href="/chat.css">"#,
                concat!("<style>", include_str!("chat.css"), "</style>"),
            );
            ([
                (header::CACHE_CONTROL, "no-store"),
                (header::CONTENT_SECURITY_POLICY, "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; img-src data:; media-src blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            ], axum::response::Html(html))
        }))
        .route("/chat.js", get(|| async {
            ([(header::CACHE_CONTROL, "no-store"), (header::CONTENT_TYPE, "text/javascript; charset=utf-8")], include_str!("chat.js"))
        }))
        .layer(middleware::from_fn(protect))
        .with_state(api)
}

enum Frame {
    Data(Value),
    Done,
    Error(StatusCode, String),
}

// Public clients always share the ordinary FIFO. Only a locally launched
// desktop worker has a second credential. Never use client JSON as an identity.
fn workspace(key: Option<&str>, headers: &axum::http::HeaderMap) -> Option<Workspace> {
    let mut values = headers.get_all("x-spud-workspace").iter();
    let (Some(key), Some(value)) = (key, values.next()) else {
        return Some(None);
    };
    let (token, id) = value.to_str().ok()?.split_once('.')?;
    if values.next().is_some()
        || !bool::from(key.as_bytes().ct_eq(token.as_bytes()))
        || id.len() != 32
        || !id.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return None;
    }
    Some(Some(u128::from_str_radix(id, 16).ok()?))
}

async fn read_completion(State(api): State<Api>, req: Request) -> Response {
    let Some(owner) = workspace(api.desktop_key.as_deref(), req.headers()) else {
        return error(StatusCode::FORBIDDEN, "invalid workspace credentials");
    };
    if api.sender.is_closed() {
        return unavailable();
    }
    if api.queue.full(owner, api.queue_size) {
        return error(StatusCode::TOO_MANY_REQUESTS, "inference queue full");
    }
    // Bound concurrent and queued JSON payloads. Without an exact length
    // reserve the entire per-request allowance before buffering any bytes.
    let slot = if let Some(pool) = &api.bodies {
        use axum::body::HttpBody;
        let limit = api.body_limit;
        let size = req.body().size_hint().exact().unwrap_or(limit as u64);
        if size > limit as u64 {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request exceeds vision body limit",
            );
        }
        let Ok(slot) = pool.clone().try_acquire_many_owned(size as u32) else {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "vision request byte budget busy",
            );
        };
        Some(slot)
    } else {
        None
    };
    let Ok(mut body) = tokio::time::timeout(
        Duration::from_secs(30),
        Json::<Completion>::from_request(req, &()),
    )
    .await
    else {
        return error(StatusCode::REQUEST_TIMEOUT, "request body timeout");
    };
    if let Ok(Json(request)) = &mut body {
        request._body_slot = slot;
    }
    completions(State(api), owner, body).await
}

async fn completions(
    State(api): State<Api>,
    owner: Workspace,
    body: Result<Json<Completion>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(rejection) => {
            return error(
                match rejection.status() {
                    s @ (StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE) => s,
                    _ => StatusCode::BAD_REQUEST,
                },
                "invalid or oversized Chat Completions request",
            );
        }
    };
    // Refuse unknown controls before waiting behind a generation or
    // beginning an SSE response. Keep common client identifiers opaque.
    if let Some(key) = request
        .extra
        .iter()
        .filter_map(|(k, v)| v.as_ref().map(|_| k))
        .find(|key| {
            !matches!(
                key.as_str(),
                "messages"
                    | "tools"
                    | "tool_choice"
                    | "current_date"
                    | "cutoff_date"
                    | "enable_thinking"
                    | "reasoning_effort"
                    | "preserve_thinking"
                    | "chat_template_kwargs"
                    | "temperature"
                    | "top_k"
                    | "top_p"
                    | "min_p"
                    | "presence_penalty"
                    | "frequency_penalty"
                    | "seed"
                    | "metadata"
                    | "user"
                    | "request_id"
                    | "safety_identifier"
                    | "prompt_cache_key"
                    | "client_request_id"
            )
        })
    {
        return error(
            StatusCode::BAD_REQUEST,
            &format!("unsupported generation control: {key}"),
        );
    }
    let Some(context) = api.registry.context(&request.model) else {
        return error(StatusCode::BAD_REQUEST, "unknown model, see /v1/models");
    };
    if let Err(e) = request.validate(&request.model) {
        return error(StatusCode::BAD_REQUEST, &e.to_string());
    }
    let queued_at = Instant::now();
    if api.sender.is_closed() {
        return unavailable();
    }
    // Reject an impossible output budget before allocating a waiting slot.
    // The worker checks exact limits again with the tokenized prompt.
    let Ok(output) = request.limit(context, 0) else {
        return error(
            StatusCode::BAD_REQUEST,
            "requested output must fit model context",
        );
    };
    let permit = match api.queue.reserve(owner, api.queue_size, queued_at, output) {
        Ok(ticket) => ticket,
        Err(message) => return error(StatusCode::TOO_MANY_REQUESTS, message),
    };
    let mut watchdog = Box::pin(api.queue.clone().watch(api.idle_limit));
    tokio::select! {
        biased;
        _ = permit.ready() => (),
        _ = api.sender.closed() => return unavailable(),
        reason = &mut watchdog => return error(StatusCode::SERVICE_UNAVAILABLE, &reason),
    }
    let stream = request.stream;
    // A verified window can enqueue both text and a progress frame per
    // token before the HTTP task wakes up. Keep progress non-blocking.
    let capacity = if super::benchmark_token_events() {
        64
    } else {
        8
    };
    let (tx, mut rx) = mpsc::channel(capacity);
    let mut reply = Reply::new(&request, tx);
    // Only worker cleanup releases the turn. An unread response body must
    // never retain the ticket after a send timeout.
    reply.ticket = Some(permit);
    reply.reporter = api.monitor.as_ref().map(console::Reporter::new);
    let job = Job {
        request,
        reply,
        queued_at,
    };
    if api.sender.send(job).await.is_err() {
        return unavailable();
    }
    // Wait for validation before committing SSE headers. The receiver
    // moves into the body. Disconnect closes the worker response channel.
    let first = tokio::select! {
        biased;
        frame = rx.recv() => frame,
        reason = &mut watchdog => return error(StatusCode::SERVICE_UNAVAILABLE, &reason),
    };
    let first = match first {
        Some(Frame::Error(status, message)) => return error(status, &message),
        Some(Frame::Data(v)) => v,
        None if api.sender.is_closed() => return unavailable(),
        _ => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "worker ended unexpectedly",
            );
        }
    };
    if !stream {
        return Json(first).into_response();
    }
    let events = stream::unfold(
        Some((Some(Frame::Data(first)), rx, watchdog)),
        |state| async move {
            let (first, mut rx, mut watchdog) = state?;
            let frame = match first {
                Some(v) => v,
                None => tokio::select! {
                    biased;
                    frame = rx.recv() => frame?,
                    reason = &mut watchdog => Frame::Error(StatusCode::SERVICE_UNAVAILABLE, reason),
                },
            };
            let next = matches!(frame, Frame::Data(_)).then_some((None, rx, watchdog));
            let data = match frame {
                Frame::Data(v) => v.to_string(),
                Frame::Done => "[DONE]".into(),
                Frame::Error(status, message) => error_body(status, &message).to_string(),
            };
            Some((Ok::<_, Infallible>(Event::default().data(data)), next))
        },
    );
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

mod reply;
pub(super) use reply::Reply;
