use super::*;
pub(in crate::resident::serve) struct Reply {
    pub(super) ticket: Option<Arc<Ticket>>,
    pub(super) request_id: Option<String>,
    pub vision: Option<crate::resident::vision::Report>,
    pub(super) tx: mpsc::Sender<Frame>,
    pub(super) stalled: Cell<bool>,
    pub(super) send_time: Cell<Duration>,
    pub(super) base: Value,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
    pub(super) include_timings: bool,
    pub(super) live_timings: bool,
    pub speculation: &'static str,
    pub(super) content: String,
    pub(super) reasoning: String,
    include_reasoning: bool,
    pub(super) calls: Vec<Value>,
    tuning: bool,
    pub(super) reporter: Option<console::Reporter>,
}
impl Reply {
    pub(in crate::resident::serve) fn desktop_request(&self) -> Option<&str> {
        self.workspace()?;
        self.request_id.as_deref()
    }
    pub(in crate::resident::serve) fn publish_report(&self, report: &mut Value) {
        if let Some(id) = self.desktop_request() {
            report["request_id"] = id.into();
        }
        self.publish_result(report, None);
    }
    pub(in crate::resident::serve) fn workspace(&self) -> Option<u128> {
        self.ticket.as_ref().and_then(|t| t.owner())
    }
    pub(in crate::resident::serve) fn benchmark(
        request: &Completion,
        run: impl FnOnce(&mut Self) -> Result<Value>,
    ) -> Result<(Value, Value)> {
        let (tx, mut rx) = mpsc::channel(2);
        let mut reply = Self::new(request, tx);
        let metrics = run(&mut reply)?;
        let Frame::Data(data) = rx.try_recv()? else {
            anyhow::bail!("missing benchmark completion")
        };
        Ok((data, metrics))
    }
    /// The in-process tuning receiver never serves an HTTP client.
    pub(in crate::resident::serve) fn tune_direct(
        request: Completion,
        run: impl FnOnce(Job) -> Result<()>,
    ) -> Result<(Value, Value)> {
        ensure!(!request.stream);
        let (tx, mut rx) = mpsc::channel(2);
        let mut reply = Self::new(&request, tx);
        reply.tuning = true;
        run(Job {
            request,
            reply,
            queued_at: Instant::now(),
        })?;
        match rx.try_recv()? {
            Frame::Data(mut data) => {
                let metrics = data["metrics"].take();
                Ok((data, metrics))
            }
            Frame::Error(_, e) => anyhow::bail!("{e}"),
            _ => anyhow::bail!("missing direct benchmark completion"),
        }
    }

    pub(in crate::resident::serve) fn direct_metrics(&mut self, name: &str, metrics: Value) {
        if self.tuning {
            self.base["metrics"] = metrics;
        } else {
            self.publish_result(&metrics, None);
            eprintln!("{name} metrics {metrics}");
        }
    }

    pub(super) fn new(req: &Completion, tx: mpsc::Sender<Frame>) -> Self {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = format!(
            "chatcmpl-{:x}-{}",
            time.as_micros(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        );
        let object = if req.stream {
            "chat.completion.chunk"
        } else {
            "chat.completion"
        };
        Self {
            ticket: None,
            request_id: req
                .request_id
                .as_ref()
                .and_then(Value::as_str)
                .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(str::to_owned),
            tx,
            stalled: Cell::default(),
            send_time: Cell::default(),
            base: json!({"id":id,"model":req.model,"created":time.as_secs(),"object":object}),
            stream: req.stream,
            include_usage: req.stream_options.as_ref().is_some_and(|o| o.include_usage),
            include_timings: req
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_timings),
            live_timings: req.stream && req.stream_options.as_ref().is_some_and(|o| o.live_timings),
            speculation: "off",
            vision: None,
            content: String::new(),
            reasoning: String::new(),
            include_reasoning: req.include_reasoning.unwrap_or(true),
            calls: vec![],
            tuning: false,
            reporter: None,
        }
    }
    pub(super) fn disconnected(&self) {
        if let Some(ticket) = &self.ticket {
            ticket.disconnected(Instant::now());
        }
    }
    pub fn closed(&self) -> bool {
        let closed = self.stalled.get() || self.tx.is_closed();
        if closed {
            self.disconnected();
        }
        closed
    }
    pub fn sse_send_s(&self) -> Option<f64> {
        self.stream.then(|| self.send_time.get().as_secs_f64())
    }
    pub fn invalid(&self, e: anyhow::Error) {
        let _ = self
            .tx
            .try_send(Frame::Error(StatusCode::BAD_REQUEST, e.to_string()));
    }
    pub fn resource_exhausted(&self, reason: &'static str) {
        let _ = self
            .tx
            .try_send(Frame::Error(StatusCode::SERVICE_UNAVAILABLE, reason.into()));
    }
    pub fn failed(&self) {
        let _ = self.tx.try_send(Frame::Error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference failed".into(),
        ));
    }
    pub(super) fn send_frame(&self, frame: Frame) -> Result<()> {
        let start = Instant::now();
        let mut next = frame;
        loop {
            match self.tx.try_send(next) {
                Ok(()) => return Ok(()),
                Err(mpsc::error::TrySendError::Full(frame))
                    if start.elapsed() < Duration::from_secs(10) =>
                {
                    next = frame;
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(_) => {
                    self.stalled.set(true);
                    self.disconnected();
                    anyhow::bail!("client disconnected or not reading stream")
                }
            }
        }
    }
    pub(super) fn chunk(&self, delta: Value, reason: Option<&str>) -> Result<()> {
        let mut data = self.base.clone();
        data["choices"] = json!([{"index":0,"delta":delta,"finish_reason":reason}]);
        if self.include_usage {
            data["usage"] = Value::Null;
        }
        let start = Instant::now();
        self.send_frame(Frame::Data(data))?;
        self.send_time.set(self.send_time.get() + start.elapsed());
        Ok(())
    }
    pub fn stage(&self, name: &'static str) {
        if let Some(ticket) = &self.ticket {
            ticket.progress(name);
        }
    }

    // Progress is optional. A slow client must never stall inference for a meter.
    pub fn progress(&self, processed: usize, prefill_s: f64, generated: usize, decode_s: f64) {
        self.stage(if generated == 0 { "prefill" } else { "decode" });
        self.publish_progress(processed, prefill_s, generated, decode_s);
        if !self.live_timings {
            return;
        }
        let mut data = self.base.clone();
        data["choices"] = json!([]);
        data["progress"] = json!({
            "prefill_tps": (prefill_s > 0.).then_some(processed as f64 / prefill_s),
            "decode_tps": (generated > 1 && decode_s > 0.).then(|| (generated - 1) as f64 / decode_s),
            "generated": generated,
            "speculation": self.speculation,
            "processed": processed
        });
        let _ = self.tx.try_send(Frame::Data(data));
    }
    pub fn start(&self) -> Result<()> {
        self.stage("prefill");
        if self.stream {
            self.chunk(json!({"role":"assistant","content":""}), None)?;
            self.send_time.set(Duration::ZERO);
        }
        Ok(())
    }
    pub fn emit(&mut self, deltas: Vec<Delta>) -> Result<()> {
        for delta in deltas {
            match delta {
                Delta::Text(s) if self.stream => self.chunk(json!({"content":s}), None)?,
                Delta::Reasoning(_) if !self.include_reasoning => {}
                Delta::Reasoning(s) if self.stream => {
                    self.chunk(json!({"reasoning_content":s}), None)?
                }
                Delta::Text(s) => self.content.push_str(&s),
                Delta::Reasoning(s) => self.reasoning.push_str(&s),
                Delta::Call { name, arguments } => {
                    let index = self.calls.len();
                    let id = format!("call_{}_{index}", self.base["id"].as_str().unwrap());
                    if self.stream {
                        self.chunk(json!({"tool_calls":[{"index":index,"id":id,"type":"function","function":{"name":name,"arguments":""}}]}),None)?;
                        self.chunk(json!({"tool_calls":[{"index":index,"function":{"arguments":arguments}}]}),None)?;
                    }
                    self.calls.push(json!({"id":id,"type":"function","function":{"name":name,"arguments":arguments}}));
                }
            }
        }
        Ok(())
    }
    pub fn finish(
        &self,
        prompt: usize,
        cached: usize,
        generated: usize,
        stopped: bool,
        prefill_s: f64,
        decode_tps: Option<f64>,
    ) -> Result<()> {
        self.stage("finishing");
        let reason = if !stopped {
            "length"
        } else if self.calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        let usage = json!({"prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated,
            "prompt_tokens_details":{"cached_tokens":cached}});
        let mut data = self.base.clone();
        if self.stream {
            self.chunk(json!({}), Some(reason))?;
            if self.include_usage || self.include_timings {
                data["choices"] = json!([]);
                if self.include_usage {
                    data["usage"] = usage;
                }
                if self.include_timings {
                    let prefill_tps = (prompt > cached && prefill_s > 0.0)
                        .then(|| (prompt - cached) as f64 / prefill_s);
                    data["timings"] = json!({"prefill_tps":prefill_tps,"decode_tps":decode_tps,"speculation":self.speculation});
                    if let Some(vision) = &self.vision {
                        data["timings"]["vision"] = serde_json::to_value(vision)?;
                    }
                }
                self.send_frame(Frame::Data(data))?;
            }
            self.send_frame(Frame::Done)?;
        } else {
            let mut message = json!({"role":"assistant","content":self.content});
            if !self.reasoning.is_empty() {
                message["reasoning_content"] = json!(self.reasoning);
            }
            if !self.calls.is_empty() {
                message["tool_calls"] = json!(self.calls);
                if self.content.is_empty() {
                    message["content"] = Value::Null;
                }
            }
            data["choices"] = json!([{"index":0,"message":message,"finish_reason":reason}]);
            data["usage"] = usage;
            self.send_frame(Frame::Data(data))?;
        }
        Ok(())
    }
}
