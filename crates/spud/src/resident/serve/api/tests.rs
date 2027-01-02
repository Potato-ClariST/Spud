use super::*;
use axum::body::to_bytes;
use futures_util::FutureExt;
use std::pin::{Pin, pin};

#[test]
#[cfg(feature = "hip")]
fn completion_disconnect_is_request_local_and_timings_do_not_require_usage() {
    let request: Completion = serde_json::from_value(json!({
        "model":"spud", "messages":[{"role":"user","content":"hi"}],
        "stream":true,"stream_options":{"include_timings":true}
    }))
    .unwrap();
    let (tx, rx) = mpsc::channel(1);
    let reply = Reply::new(&request, tx);
    reply.start().unwrap();
    drop(rx);
    super::super::dense::complete(&reply, 0, Ok((8, 1, true, 0.5, None)));
    assert!(reply.closed());
    let (tx, mut rx) = mpsc::channel(4);
    let reply = Reply::new(&request, tx);
    reply.start().unwrap();
    super::super::dense::complete(&reply, 0, Ok((8, 1, true, 0.5, None)));
    let _ = rx.try_recv().unwrap();
    let _ = rx.try_recv().unwrap();
    let Frame::Data(trailer) = rx.try_recv().unwrap() else {
        panic!()
    };
    assert_eq!(trailer["timings"]["prefill_tps"], 16.0);
    assert!(trailer.get("usage").is_none());
    assert!(matches!(rx.try_recv().unwrap(), Frame::Done));
}

// Poll each handler explicitly so ordering and cancellation need no sleeps.
fn request(api: &Api, model: &str, stream: bool) -> Pin<Box<impl Future<Output = Response>>> {
    let req = serde_json::from_value(json!({
        "model": model, "messages":[{"role":"user","content":"hi"}], "stream": stream,
    }))
    .unwrap();
    Box::pin(completions(State(api.clone()), None, Ok(Json(req))))
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
}

async fn read_json(response: Response) -> Value {
    let bytes = to_bytes(response.into_body(), 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn unsupported_generation_controls_never_enter_the_queue() {
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (0, None));
    runtime().block_on(async {
        for stream in [true, false] {
            for key in [
                "ignore_eos",
                "top_logprobs",
                "grammar",
                "unknown_sampler",
            ] {
                let body = json!({"model":"spud","messages":[{"role":"user","content":"hi"}],"stream":stream,(key):{}});
                let req = serde_json::from_value(body).unwrap();
                let res = completions(State(api.clone()), None, Ok(Json(req))).await;
                assert_eq!(res.status(), StatusCode::BAD_REQUEST);
                let data = read_json(res).await;
                assert!(data["error"]["message"].as_str().unwrap().contains(key));
                assert!(jobs.try_recv().is_err());
            }
        }
        let body = json!({
            "model":"spud", "messages":[{"role":"user","content":"hi"}], "metadata":{"tag":"client"}, "user":"test",
            "temperature":0.7, "tools":[], "reasoning_effort":"high",
            "chat_template_kwargs":{"preserve_thinking":true}, "max_completion_tokens":128
        });
        let req = serde_json::from_value(body).unwrap();
        let mut job = std::pin::pin!(completions(State(api), None, Ok(Json(req))));
        assert!(job.as_mut().now_or_never().is_none());
        assert!(jobs.try_recv().is_ok());
    });
}

#[test]
fn fifo_waits_for_stream_drop_and_validates_before_headers() {
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (2, None));
    let http = runtime();
    let mut first = request(&api, "spud", true);
    assert!(first.as_mut().now_or_never().is_none());
    let active = jobs.try_recv().unwrap();
    active.reply.start().unwrap();
    let body = http.block_on(first);
    assert_eq!(body.status(), StatusCode::OK);

    let mut second = request(&api, "spud", true);
    let mut third = request(&api, "spud", false);
    assert!(second.as_mut().now_or_never().is_none());
    assert!(third.as_mut().now_or_never().is_none());
    let status = || http.block_on(async { read_json(health(State(api.clone())).await).await });
    let snapshot = status();
    assert_eq!(snapshot["status"], "ok");
    assert_eq!(snapshot["busy"], true);
    assert_eq!(snapshot["active"], 1);
    assert_eq!(snapshot["queued"], 2);
    assert_eq!(snapshot["queue_size"], 2);
    assert_eq!(snapshot["waiting_queues"], 1);
    let overflow = request(&api, "spud", false).now_or_never().unwrap();
    assert_eq!(overflow.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(body);
    assert!(active.reply.closed());
    assert!(second.as_mut().now_or_never().is_none());
    assert!(jobs.try_recv().is_err(), "must wait for worker cleanup");
    drop(active);
    // Even polling the last waiter first cannot let it jump the queue.
    assert!(third.as_mut().now_or_never().is_none());
    assert!(jobs.try_recv().is_err());
    assert!(second.as_mut().now_or_never().is_none());
    let invalid = jobs.try_recv().unwrap();
    assert_eq!(invalid.request.model, "spud");
    invalid.reply.invalid(anyhow::anyhow!("invalid prompt"));
    drop(invalid);
    assert_eq!(
        second.now_or_never().unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    assert!(third.as_mut().now_or_never().is_none());
    let last = jobs.try_recv().unwrap();
    last.reply.finish(1, 0, 1, true, 0.1, None).unwrap();
    drop(last);
    assert_eq!(third.now_or_never().unwrap().status(), StatusCode::OK);
    let idle = status();
    assert_eq!(idle["queued"], 0);
    assert_eq!(idle["busy"], false);
}

#[test]
fn cancelled_waiter_frees_slot_and_worker_exit_wakes_queue() {
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (1, None));
    let _active = api
        .queue
        .enter(None, api.queue_size, Instant::now())
        .unwrap();
    let mut cancelled = request(&api, "spud", true);
    assert!(cancelled.as_mut().now_or_never().is_none());
    assert_eq!(api.queue.health(1, Instant::now())["queued"], 1);
    drop(cancelled);
    assert_eq!(api.queue.health(1, Instant::now())["queued"], 0);
    let mut next = request(&api, "spud", false);
    assert!(next.as_mut().now_or_never().is_none());
    assert!(jobs.try_recv().is_err());
    drop(jobs);
    assert_eq!(
        next.now_or_never().unwrap().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(api.queue.health(1, Instant::now())["queued"], 0);
}

#[test]
fn zero_waiting_slots_rejects_overlap_immediately() {
    let (tx, _jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (0, None));
    let _active = api
        .queue
        .enter(None, api.queue_size, Instant::now())
        .unwrap();
    let response = request(&api, "spud", true).now_or_never().unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[test]
fn memory_errors_are_503_before_headers_and_structured_after_stream_start() {
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (1, None));
    let http = runtime();
    let expected = json!({"error":{"code":null,"param":null,"type":"server_error","message":"insufficient memory"}});
    for stream in [false, true] {
        let mut pending = request(&api, "spud", stream);
        assert!(pending.as_mut().now_or_never().is_none());
        let job = jobs.try_recv().unwrap();
        job.reply.resource_exhausted("insufficient memory");
        let response = pending.now_or_never().unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(http.block_on(read_json(response)), expected);
    }

    let mut pending = request(&api, "spud", true);
    assert!(pending.as_mut().now_or_never().is_none());
    let job = jobs.try_recv().unwrap();
    job.reply.start().unwrap();
    let response = http.block_on(pending);
    assert_eq!(response.status(), StatusCode::OK);
    job.reply.resource_exhausted("insufficient memory");
    drop(job);
    let body = http.block_on(to_bytes(response.into_body(), 2048)).unwrap();
    let stream = std::str::from_utf8(&body).unwrap();
    let failure = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .nth(1)
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(failure).unwrap(), expected);
    assert!(!stream.contains("[DONE]"));
}

#[test]
fn stream_timings_are_opt_in_and_count_only_uncached_tokens() {
    for (enabled, cached, decode) in [
        (false, 4, Some(42.0)),
        (true, 4, Some(42.0)),
        (true, 6, None),
    ] {
        let req = serde_json::from_value(json!({
            "model":"spud", "messages":[{"role":"user","content":"hi"}], "stream":true,
            "stream_options":{"include_usage":true, "include_timings":enabled}
        }))
        .unwrap();
        let (tx, mut rx) = mpsc::channel(8);
        let reply = Reply::new(&req, tx);
        reply
            .finish(
                6,
                cached,
                if decode.is_some() { 3 } else { 1 },
                true,
                0.5,
                decode,
            )
            .unwrap();
        let Frame::Data(stop) = rx.try_recv().unwrap() else {
            panic!()
        };
        assert!(stop.get("timings").is_none());
        let Frame::Data(usage) = rx.try_recv().unwrap() else {
            panic!()
        };
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"],
            cached
        );
        if !enabled {
            assert!(usage.get("timings").is_none());
        } else if cached == 6 {
            assert_eq!(
                usage["timings"],
                json!({"prefill_tps":null,"decode_tps":null,"speculation":"off"})
            );
        } else {
            assert_eq!(
                usage["timings"],
                json!({"prefill_tps":4.0,"decode_tps":42.0,"speculation":"off"})
            );
        }
        assert!(matches!(rx.try_recv(), Ok(Frame::Done)));
    }
}

#[test]
fn output_budget_uses_tokenized_prompt_and_preserves_strict_api_limits() {
    let mut req: Completion = serde_json::from_value(json!({
        "model":"spud", "messages":[{"role":"user","content":"hi"}], "max_tokens":32768, "fit_context":true
    }))
    .unwrap();
    assert_eq!(req.limit(262144, 47).unwrap(), 32768);
    assert_eq!(req.limit(8192, 8000).unwrap(), 192);
    assert!(req.limit(8192, 8192).is_err());
    req.fit_context = false;
    assert!(req.limit(8192, 8000).is_err());
    req.max_tokens = None;
    assert_eq!(req.limit(262144, 47).unwrap(), 4096);
    req.fit_context = true;
    assert_eq!(req.limit(262144, 47).unwrap(), 262097);
}

#[test]
fn progress_is_opt_in_and_nonblocking() {
    for enabled in [false, true] {
        let req = serde_json::from_value(json!({
            "model":"spud","messages":[{"role":"user","content":"hi"}],"stream":true,
            "stream_options":{"live_timings":enabled}
        }))
        .unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        let reply = Reply::new(&req, tx);
        reply.progress(100, 0.5, 0, 0.);
        reply.progress(100, 0.5, 1, 0.);
        if !enabled {
            assert!(rx.try_recv().is_err());
            continue;
        }
        let Frame::Data(data) = rx.try_recv().unwrap() else {
            panic!()
        };
        assert_eq!(data["progress"]["prefill_tps"], 200.);
        assert!(data["progress"]["decode_tps"].is_null());
        reply.progress(100, 0.5, 21, 0.25);
        let Frame::Data(data) = rx.try_recv().unwrap() else {
            panic!()
        };
        assert_eq!(data["progress"]["decode_tps"], 80.);
    }
}

#[test]
fn long_context_json_budgets_are_bounded() {
    assert_eq!(request_bytes(8192), 2 << 20);
    assert_eq!(request_bytes(262144), 2 << 20);
    assert_eq!(request_bytes(524288), 4 << 20);
    assert_eq!(request_bytes(1048576), 8 << 20);
}

// Use the actual single-worker request path without timing network or
// process startup. Always clear both the prefix and projected-image cache.
#[test]
#[cfg(feature = "hip")]
#[ignore = "requires gfx1201, a verified vision pack and the status screenshot"]
fn paired_vision_turns() -> anyhow::Result<()> {
    use crate::{Cli, Command, resident::vision::Device};
    use base64::{Engine, engine::general_purpose::STANDARD};
    use clap::{CommandFactory, FromArgMatches};
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let path = std::env::var("SPUD_TEST_IMAGE")?;
    let args = Cli::command().try_get_matches_from([
        "spud",
        "serve",
        "--model",
        &model,
        "--no-profile",
        "--trust-verified",
        "--threads",
        "8",
        "--ctx",
        "262144",
        "--gpu-experts",
        "2850",
        "--prefill-chunk",
        "4096",
        "--rdna4",
        "--stream-experts",
        "--gpu-prompt-groups",
        "--fused-decode",
        "--packed-kv",
        "--device-routing",
        "--elastic-experts",
        "--mtp-2",
        "--mtp-adaptive-vocab",
    ])?;
    let Command::Serve(opts) = Cli::from_arg_matches(&args)?.command else {
        unreachable!()
    };
    let mut worker = super::super::Worker::load(opts, args.subcommand().unwrap().1)?;
    let bytes = worker.rt.gpu.bytes;
    let color = |w, h, rgb| -> image::ImageResult<Vec<u8>> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(w, h, image::Rgb(rgb))
            .write_to(&mut out, image::ImageFormat::Png)?;
        Ok(out.into_inner())
    };
    let question = "What is the dominant color of the image? One word only.";
    for (label, png, q, want) in [
        ("red", color(160, 96, [255, 0, 0])?, question, "red"),
        (
            "status",
            std::fs::read(path)?,
            "Read all text shown in this image. Output only the text.",
            "open 42",
        ),
        ("blue", color(512, 512, [0, 0, 255])?, question, "blue"),
    ] {
        let url = format!("data:image/png;base64,{}", STANDARD.encode(png));
        let mut baseline = None;
        for pair in 0..=5 {
            let mut order = [Device::Cpu, Device::Gpu];
            if pair % 2 == 0 {
                order.reverse();
            }
            for device in order {
                worker.rt.gpu.images.clear();
                worker.prefix = None;
                worker.vision_device = device;
                let request = serde_json::from_value(json!({
                    "model":"spud","temperature":0,"reasoning_effort":"off","max_tokens":48,
                    "messages":[{"role":"user","content":[
                        {"type":"image_url","image_url":{"url":url}},
                        {"type":"text","text":q}
                    ]}]
                }))?;
                let (tx, mut rx) = mpsc::channel(4);
                let reply = Reply::new(&request, tx);
                eprintln!("Trial {label} {pair} {device:?}");
                worker.handle(Job {
                    request,
                    reply,
                    queued_at: Instant::now(),
                })?;
                let Frame::Data(data) = rx.try_recv()? else {
                    anyhow::bail!("worker failed")
                };
                let answer = data["choices"][0]["message"]["content"].as_str().unwrap();
                eprintln!("Answer {answer:?}");
                assert!(answer.to_lowercase().contains(want));
                assert_eq!(data["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
                assert_eq!(baseline.get_or_insert_with(|| answer.to_string()), answer);
                assert_eq!(worker.rt.gpu.bytes, bytes);
            }
        }
    }
    Ok(())
}

#[test]
fn only_private_credentials_select_a_workspace() {
    use axum::http::HeaderMap;
    let mut headers = HeaderMap::new();
    assert_eq!(workspace(Some("private"), &headers), Some(None));
    let name = "x-spud-workspace";
    for bad in [
        "public.00000000000000000000000000000001",
        "private.1",
        "private.0000000000000000000000000000000x",
    ] {
        headers.insert(name, bad.parse().unwrap());
        assert_eq!(workspace(None, &headers), Some(None));
        assert_eq!(workspace(Some("private"), &headers), None);
    }
    let valid = "private.0000000000000000000000000000000f";
    headers.insert(name, valid.parse().unwrap());
    assert_eq!(workspace(Some("private"), &headers), Some(Some(15)));
    headers.append(name, valid.parse().unwrap());
    assert_eq!(workspace(Some("private"), &headers), None);
}

#[test]
fn queued_output_excludes_active_and_refunds_on_cancel_or_promotion() {
    let now = Instant::now();
    let q = Arc::new(Queue::new(Some(8)));
    let active = q.reserve(None, 4, now, 100).unwrap();
    let a = q.reserve(Some(1), 4, now, 6).unwrap();
    let b = q.reserve(None, 4, now, 2).unwrap();
    assert!(q.reserve(Some(2), 4, now, 1).is_err());
    assert_eq!(q.health(4, now)["queued_output_tokens"], 8);
    drop(b);
    let c = q.reserve(Some(2), 4, now, 2).unwrap();
    active.disconnected(now - Duration::from_millis(100));
    active.disconnected(now);
    drop(active);
    let status = q.health(4, now);
    assert!(status["last_cancel_drain_ms"].as_u64().unwrap() >= 100);
    assert_eq!(status["cancelled_active"], 1);
    assert_eq!(status["queued_output_tokens"], 2);
    drop(a);
    assert_eq!(q.health(4, now)["queued_output_tokens"], 0);
    drop(c);
    let zero = Arc::new(Queue::new(Some(0)));
    let _active = zero.reserve(None, 1, now, 1).unwrap();
    assert!(zero.reserve(None, 1, now, 1).is_err());
}

#[test]
fn workspace_rotation_keeps_fifo_and_survives_cancel_after_handoff() {
    let queue = Arc::new(Queue::default());
    let now = Instant::now();
    let submit = |id| queue.enter(id, 6, now).unwrap();
    let active = submit(Some(1));
    let retry = submit(Some(1));
    let other = submit(Some(2));
    let public1 = submit(None);
    let public2 = submit(None);
    let third = submit(Some(3));
    assert!(queue.enter(Some(3), 6, now).is_err());
    let status = queue.health(6, now + Duration::from_millis(345));
    assert_eq!(status["waiting_queues"], 4);
    assert_eq!(status["queued"], 5);
    assert_eq!(status["oldest_wait_ms"], 345);
    assert_eq!(status["queue_rejections"], 1);
    assert!(retry.ready().now_or_never().is_none());
    drop(active);
    assert!(public1.ready().now_or_never().is_none());
    assert!(other.ready().now_or_never().is_some());
    drop(other);
    // public1 owns the turn but its future has not polled again.
    drop(public1);
    assert!(public2.ready().now_or_never().is_none());
    assert!(third.ready().now_or_never().is_some());
    drop(third);
    assert!(retry.ready().now_or_never().is_some());
    drop(retry);
    assert!(public2.ready().now_or_never().is_some());
    drop(public2);
    let status = queue.health(6, now);
    assert_eq!(status["active"], 0);
    assert_eq!(status["queued"], 0);
    assert_eq!(status["oldest_wait_ms"], 0);
}

#[test]
fn private_request_route_scopes_cache_and_checks_output_before_queueing() {
    let rt = runtime();
    let _entered = rt.enter();
    let (tx, mut jobs) = mpsc::channel(1);
    let mut api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (1, None));
    api.desktop_key = Some("local".into());
    let send = |header: Option<&str>, limit: usize| {
        let mut headers = axum::http::HeaderMap::new();
        if let Some(value) = header {
            headers.insert("x-spud-workspace", value.parse().unwrap());
        }
        let mut req = Request::new(axum::body::Body::from(
            json!({"model":"spud","messages":[{"role":"user","content":"hi"}],"max_tokens":limit,
            "metadata":{"workspace":42},"prompt_cache_key":"42"})
            .to_string(),
        ));
        headers.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        *req.headers_mut() = headers;
        Box::pin(read_completion(State(api.clone()), req))
    };
    let mut first = send(Some("local.0000000000000000000000000000002a"), 8);
    assert!(first.as_mut().now_or_never().is_none());
    let active = jobs.try_recv().unwrap();
    assert_eq!(active.reply.workspace(), Some(42));
    assert_eq!(
        send(Some("forged"), 8).now_or_never().unwrap().status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        send(None, 4097).now_or_never().unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    let mut public = send(None, 9);
    assert!(public.as_mut().now_or_never().is_none());
    drop(first);
    assert!(active.reply.closed());
    assert!(public.as_mut().now_or_never().is_none());
    drop(active);
    assert!(public.as_mut().now_or_never().is_none());
    assert_eq!(jobs.try_recv().unwrap().reply.workspace(), None);
}

// Run a real HTTP/1 connection against Axum with a fake worker. No weights,
// model, network service or GPU required.
#[test]
fn loopback_queue_removes_disconnected_client_and_waits_for_drain() {
    use std::{
        io::{Read, Write},
        net::TcpStream,
        thread,
    };
    let http = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = http
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, mut jobs) = mpsc::channel(1);
    let app = router(
        ModelRegistry::fixture(&["spud", "next"], 4096),
        tx,
        (Some("api".into()), Some("private".into())),
        Trusted::default(),
        (2, Some(2)),
        0,
        64,
    );
    let (stop, done) = tokio::sync::oneshot::channel::<()>();
    let server = thread::spawn(move || {
        http.block_on(async move {
            let serve = super::super::access::serve(
                listener,
                app,
                Arc::new(tokio::sync::Semaphore::new(16)),
            );
            futures_util::future::select(
                pin!(std::future::IntoFuture::into_future(serve)),
                pin!(done),
            )
            .await;
        })
    });
    fn until<T>(mut poll: impl FnMut() -> Option<T>) -> T {
        let end = Instant::now() + Duration::from_secs(4);
        loop {
            if let Some(value) = poll() {
                return value;
            }
            assert!(Instant::now() < end, "loopback queue timed out");
            thread::sleep(Duration::from_millis(5));
        }
    }
    let connect = |line: &str, workspace: &str, body: &str| {
        let mut s = TcpStream::connect(address).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(s,"{line} HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer api\r\n{workspace}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        s
    };
    let read = |mut s: TcpStream| {
        let mut text = String::new();
        s.read_to_string(&mut text).unwrap();
        assert!(text.starts_with("HTTP/1.1 200"), "{text}");
        serde_json::from_str::<Value>(text.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    let health = || read(connect("GET /health", "", ""));
    let submit = |id: u128| {
        connect(
            "POST /v1/chat/completions",
            &format!("X-Spud-Workspace: private.{id:032x}\r\n"),
            r#"{"model":"spud","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
        )
    };
    assert_eq!(
        read(connect("GET /v1/models", "", ""))["data"][0]["workspace_queue"],
        true
    );
    assert_eq!(
        read(connect("GET /v1/models/next", "", ""))["loaded"],
        false
    );
    assert_eq!(read(connect("GET /v1/models/spud", "", ""))["loaded"], true);
    let mut response = String::new();
    connect(
        "POST /v1/chat/completions",
        "",
        r#"{"model":"absent","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .read_to_string(&mut response)
    .unwrap();
    assert!(response.starts_with("HTTP/1.1 400"));
    assert!(jobs.try_recv().is_err());
    for extra in [
        "Origin: https://invalid.test\r\n",
        "Sec-Fetch-Site: cross-site\r\n",
        "Host: invalid.test\r\n",
    ] {
        let mut text = String::new();
        connect("GET /health", extra, "")
            .read_to_string(&mut text)
            .unwrap();
        assert!(
            text.starts_with("HTTP/1.1 403") || text.starts_with("HTTP/1.1 400"),
            "{text}"
        );
    }
    let mut page = String::new();
    connect("GET /", "", "").read_to_string(&mut page).unwrap();
    assert!(
        page.to_lowercase()
            .contains("x-content-type-options: nosniff")
    );
    assert!(page.to_lowercase().contains("referrer-policy: no-referrer"));
    let first = submit(1);
    let active = until(|| jobs.try_recv().ok());
    assert_eq!(active.reply.workspace(), Some(1));
    let queued = submit(2);
    until(|| (health()["queued"] == 1).then_some(()));
    assert_eq!(health()["queued_output_tokens"], 2);
    let mut refused = String::new();
    submit(4).read_to_string(&mut refused).unwrap();
    assert!(refused.starts_with("HTTP/1.1 429"), "{refused}");
    drop(queued);
    until(|| (health()["cancelled_waits"] == 1).then_some(()));
    let third = submit(3);
    until(|| (health()["queued"] == 1).then_some(()));
    drop(first);
    until(|| active.reply.closed().then_some(()));
    assert_eq!(health()["queued"], 1);
    assert!(jobs.try_recv().is_err());
    drop(active);
    let next = until(|| jobs.try_recv().ok());
    assert_eq!(next.reply.workspace(), Some(3));
    assert_eq!(health()["queued_output_tokens"], 0);
    assert_eq!(health()["cancelled_active"], 1);
    assert!(health()["last_cancel_drain_ms"].is_number());
    next.reply.finish(1, 0, 1, true, 0.1, None).unwrap();
    drop(next);
    assert_eq!(read(third)["usage"]["completion_tokens"], 1);
    assert_eq!(health()["busy"], false);
    drop(jobs);
    for path in ["GET /v1/models", "GET /v1/models/spud"] {
        let mut response = String::new();
        connect(path, "", "").read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 503"), "{response}");
    }
    stop.send(()).unwrap();
    server.join().unwrap();
}

#[test]
fn metrics_ids_are_private() {
    let req = serde_json::from_value(json!({"request_id":"00112233445566778899aabbccddeeff",
        "messages":[{"role":"user","content":"hi"}],"model":"spud"}))
    .unwrap();
    let (tx, _) = mpsc::channel(1);
    let mut reply = Reply::new(&req, tx);
    assert_eq!(reply.desktop_request(), None);
    let queue = Arc::new(Queue::new(None));
    reply.ticket = Some(queue.enter(Some(22), 1, Instant::now()).unwrap());
    assert_eq!(
        reply.desktop_request(),
        Some("00112233445566778899aabbccddeeff")
    );
}

#[test]
fn validation_before_admission_and_nullable_controls() {
    let auth = error(StatusCode::UNAUTHORIZED, "bad key");
    assert_eq!(auth.headers()[header::WWW_AUTHENTICATE], "Bearer");
    let details = runtime().block_on(read_json(auth));
    assert_eq!(
        details["error"],
        json!({"message":"bad key","type":"authentication_error","param":null,"code":null})
    );
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (0, None));
    let mut body = json!({"model":"spud","messages":[{"role":"user","content":"hi"}],
        "store":false, "parallel_tool_calls":true,"stream":null,"top_logprobs":null,
        "include_reasoning":false, "service_tier":"auto","logit_bias":{},"current_date":"2026-01-01",
        "tools":[{"type":"function","function":{"name":"run"}}],
        "tool_choice":{"type":"function","function":{"name":"run"}}});
    let submit = |value| {
        Box::pin(completions(
            State(api.clone()),
            None,
            Ok(Json(serde_json::from_value(value).unwrap())),
        ))
    };
    let mut valid = submit(body.clone());
    assert!(valid.as_mut().now_or_never().is_none());
    let _active = jobs.try_recv().unwrap();
    for (key, value) in [
        ("messages", json!([])),
        ("messages", json!([{"role":"bogus","content":"hi"}])),
        ("messages", json!([{"role":"user","content":42}])),
        ("logit_bias", json!({"1":5})),
        ("service_tier", json!("unsupported")),
        ("n", json!(2)),
        ("model", json!("unknown")),
        ("temperature", json!(-1)),
        ("response_format", json!({})),
        ("logprobs", json!(true)),
        ("stop", json!("")),
        (
            "tool_choice",
            json!({"type":"function","function":{"name":"missing"}}),
        ),
    ] {
        let mut invalid = body.clone();
        invalid[key] = value;
        assert_eq!(
            submit(invalid).now_or_never().unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }
    body["store"] = json!(true);
    assert_eq!(
        submit(body).now_or_never().unwrap().status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn stalled_console_request_times_out_without_releasing_a_busy_worker() {
    runtime().block_on(async {
        let (tx, mut jobs) = mpsc::channel(1);
        let mut api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (2, None));
        api.idle_limit = Some(Duration::from_millis(40));
        let mut first = request(&api, "spud", true);
        assert!(first.as_mut().now_or_never().is_none());
        let job = jobs.try_recv().unwrap();
        job.reply.stage("preparing");
        let mut waiting = request(&api, "spud", false);
        assert!(waiting.as_mut().now_or_never().is_none());
        let (one, two) = tokio::join!(first, waiting);
        for response in [one, two] {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(
                read_json(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("preparing")
            );
        }
        assert!(job.reply.closed());
        assert!(jobs.try_recv().is_err());
        let status = api.queue.health(2, Instant::now());
        assert_eq!(status["active"], 1);
        assert_eq!(status["queued"], 0);
        drop(job);
        let mut next = request(&api, "spud", true);
        assert!(next.as_mut().now_or_never().is_none());
        let worker = jobs.try_recv().unwrap();
        worker.reply.start().unwrap();
        let response = next.await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 2048).await.unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        assert!(body.contains("server_error") && body.contains("prefill"));
        assert!(!body.contains("[DONE]"));
        assert!(worker.reply.closed());
        drop(worker);
        assert!(api.queue.health(2, Instant::now())["active_stage"].is_null());
    });
}

#[test]
fn long_active_turns_refresh_the_idle_clock_even_without_client_timings() {
    runtime().block_on(async {
        let (tx, mut jobs) = mpsc::channel(1);
        let mut api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (2, None));
        api.idle_limit = Some(Duration::from_millis(200));
        let mut first = request(&api, "spud", false);
        assert!(first.as_mut().now_or_never().is_none());
        let job = jobs.try_recv().unwrap();
        let work = async {
            job.reply.start().unwrap();
            for i in 1..=5 {
                tokio::time::sleep(Duration::from_millis(60)).await;
                job.reply.progress(i, 0.1, 0, 0.);
            }
            job.reply.progress(5, 0.3, 1, 0.);
            let data = api.queue.health(2, Instant::now());
            assert_eq!(data["active_stage"], "decode");
            assert!(data["active_ms"].as_u64().unwrap() >= 200);
            job.reply.finish(5, 0, 1, true, 0.3, None).unwrap();
        };
        let (response, ()) = tokio::join!(first, work);
        assert_eq!(response.status(), StatusCode::OK);
    });
}

#[test]
fn stalled_sse_body_does_not_hold_worker_or_ticket() {
    let (tx, mut jobs) = mpsc::channel(1);
    let api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (1, None));
    let mut first = request(&api, "spud", true);
    assert!(first.as_mut().now_or_never().is_none());
    let job = jobs.try_recv().unwrap();
    job.reply.start().unwrap();
    let unread = runtime().block_on(first);
    let mut next = request(&api, "spud", false);
    assert!(next.as_mut().now_or_never().is_none());
    let (done, wait) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        for _ in 0..8 {
            job.reply.start().unwrap();
        }
        assert!(job.reply.start().is_err());
        assert!(job.reply.closed());
        job.reply.failed();
        drop(job);
        done.send(()).unwrap();
    });
    wait.recv_timeout(Duration::from_secs(15)).unwrap();
    worker.join().unwrap();
    assert!(next.as_mut().now_or_never().is_none());
    assert!(jobs.try_recv().is_ok());
    drop(unread);
}

#[test]
#[cfg(feature = "hip")]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn auxiliary_restore_precedes_done() -> Result<()> {
    use super::super::{bench, tests::elastic_worker};
    let mut w = elastic_worker(&["--mtp-2", "--map-embedding", "--mtp-refresh", "async"])?;
    let main = json!({"model":"spud","max_tokens":3,"temperature":0,
        "tools":[{"type":"function","function":{"name":"run"}}],
        "messages":[{"role":"user","content":" blue".repeat(1200)}]});
    bench::turn(&mut w, &main)?;
    for fail in [false, true] {
        let request = serde_json::from_value(
            json!({"model":"spud","stream":true,"temperature":0,"max_tokens":4,
            "messages":[{"role":"user","content":" orange".repeat(200)}]}),
        )?;
        let (tx, mut rx) = mpsc::channel(64);
        let reply = Reply::new(&request, tx);
        w.fail_restore = fail;
        let outcome = w.handle(Job {
            request,
            reply,
            queued_at: Instant::now(),
        });
        let mut done = false;
        let mut error = false;
        while let Ok(frame) = rx.try_recv() {
            match frame {
                Frame::Done => done = true,
                Frame::Error(..) => error = true,
                _ => (),
            }
        }
        assert_eq!(
            (done, error, outcome.is_err(), w.moving),
            (!fail, fail, fail, fail)
        );
        if !fail {
            assert!(w.prefix.is_some());
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "hip")]
fn dense_pressure_is_503_and_cancel_does_not_flush() {
    use super::super::{dense, output::Parser};
    let req: Completion = serde_json::from_value(
        json!({"model":"dense","messages":[{"role":"user","content":"hi"}],"stream":true}),
    )
    .unwrap();
    let (tx, mut rx) = mpsc::channel(8);
    let mut reply = Reply::new(&req, tx);
    dense::report_error(
        &reply,
        crate::resident::run::MemoryPressure::Host.into(),
        false,
    );
    assert!(matches!(
        rx.try_recv(),
        Ok(Frame::Error(StatusCode::SERVICE_UNAVAILABLE, _))
    ));
    let mut parser = Parser::new(true, vec![]);
    assert!(matches!(
        parser.text(b"think").as_slice(),
        [Delta::Reasoning(_)]
    ));
    assert!(parser.text(&[0xe2]).is_empty());
    reply.stalled.set(true);
    assert!(!dense::flush(&mut reply, &mut parser).unwrap());
    assert!(rx.try_recv().is_err());
    assert!(!parser.finish().is_empty());
}

#[test]
fn vision_request_bytes_are_reserved_before_parsing_and_released() {
    runtime().block_on(async {
        let (tx, _rx) = mpsc::channel(1);
        let mut api = Api::new(ModelRegistry::fixture(&["spud"], 4096), tx, (2, None));
        let pool = Arc::new(tokio::sync::Semaphore::new(16));
        api.bodies = Some(pool.clone());
        api.body_limit = 16;
        let post = |len| {
            Request::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(vec![b' '; len]))
                .unwrap()
        };
        let read = |len| read_completion(State(api.clone()), post(len));
        assert_eq!(read(17).await.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let held = pool.clone().try_acquire_many_owned(1).unwrap();
        assert_eq!(read(16).await.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(held);
        assert_eq!(read(16).await.status(), StatusCode::BAD_REQUEST);
        assert_eq!(pool.available_permits(), 16);
    });
}
