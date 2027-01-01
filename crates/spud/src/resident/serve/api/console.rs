//! Opt-in local snapshots. No HTTP routes, request content or credentials.
//! Bounded non-blocking publication, independent of SSE and client options.
use super::*;
use futures_util::future::select;
use std::pin::pin;
use std::{collections::VecDeque, sync::RwLock};
use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};

// Replaced only at model boundaries, never acquired by the generation loop.
static SETTINGS: RwLock<Option<Value>> = RwLock::new(None);

pub(in crate::resident::serve) fn clear_settings() {
    if let Ok(mut settings) = SETTINGS.write() {
        *settings = None;
    }
}

// Qwen charges the padded decoder slabs to VRAM, including when the raw
// embedding bytes move to mapped memory. Expert and MTP bytes are unpadded.
fn decoder_padding(n: u64) -> Option<u64> {
    crate::plan::slab_stride(n).ok()?.checked_sub(n)
}

fn placement(
    mut weights: crate::plan::tiers::Bytes,
    padding: Option<u64>,
    allocated: u64,
    payload: u64,
    ple: u64,
    vision: u64,
    files: Option<u64>,
) -> Option<Value> {
    // Permanent ownership only. Staging, cache copies and temporary loans
    // never make a second copy of the same tensor part of the denominator.
    weights.vram = weights.vram.checked_sub(padding?)?;
    let resident = weights.total().ok()?;
    let disk = payload.checked_sub(resident)?;
    let inactive = disk.checked_sub(ple)?.checked_sub(vision)?;
    Some(json!({
        "vram": weights.vram, "mapped": weights.mapped, "pageable": weights.pageable,
        "ple": ple, "vision": vision, "inactive": inactive,
        "gpu_extra": allocated.checked_sub(weights.vram),
        "file_extra": files.and_then(|n| n.checked_sub(payload))
    }))
}

#[cfg(feature = "hip")]
pub(in crate::resident::serve) fn publish(
    model: &spud_reference::Model,
    weights: crate::plan::tiers::Bytes,
    allocated: usize,
    projector: Option<&crate::resident::vision::Projector>,
    mut settings: Value,
) {
    use spud_format::graph::Role;
    use spud_reference::WeightSource;

    let (external, projector_file) = projector.map_or((0, Some(0)), |p| p.storage_bytes());
    let (mut payload, mut ple, mut vision) = (external, 0, external);
    let mut padding = Some(0u64);
    for t in &model.inventory.tensors {
        payload += t.stored_bytes;
        match t.role {
            Role::Decoder if model.spec.is_qwen4() => {
                padding = padding.and_then(|n| n.checked_add(decoder_padding(t.stored_bytes)?));
            }
            Role::Ple => ple += t.stored_bytes,
            Role::Vision => vision += t.stored_bytes,
            _ => {}
        }
    }
    // main_bytes includes all GGUF shards and attached Nano MTP tensors.
    // The separate PLE file contains whole padded pages.
    let files = model
        .main_bytes()
        .ok()
        .and_then(|n| n.checked_add(ple))
        .and_then(|n| n.checked_add(projector_file?));
    // Nano loads every attached tensor (including its optional MTP).
    // Its host tiers hold raw embeddings and experts. Only VRAM slabs are padded.
    if model.spec.is_nemochonk() {
        padding = weights
            .total()
            .ok()
            .and_then(|n| n.checked_sub(payload - external));
    }
    settings["placement"] = placement(
        weights,
        padding,
        allocated as u64,
        payload,
        ple,
        vision,
        files,
    )
    .unwrap_or(Value::Null);
    if let Ok(mut slot) = SETTINGS.write() {
        *slot = Some(settings);
    }
}

#[test]
fn aligned_slabs_are_overhead_not_weights() {
    let weights = crate::plan::tiers::Bytes {
        vram: 512,
        mapped: 32,
        pageable: 20,
    };
    let padding = decoder_padding(123).unwrap() + decoder_padding(256).unwrap();
    let p = placement(weights, Some(padding), 612, 441, 10, 0, None).unwrap();
    assert_eq!(p["vram"], 379);
    assert_eq!(p["gpu_extra"], 233);
    assert_eq!(p["inactive"], 0);
    assert!(placement(weights, Some(513), 612, 441, 10, 0, None).is_none());
}

#[test]
fn placement_counts_each_tier_once() {
    use crate::plan::tiers::Bytes;
    let weights = Bytes {
        vram: 7,
        mapped: 3,
        pageable: 2,
    };
    let p = placement(weights, Some(0), 10, 24, 9, 2, Some(28)).unwrap();
    assert_eq!(
        p,
        json!({"vram":7,"mapped":3,"pageable":2,"ple":9,"vision":2,
        "inactive":1,"gpu_extra":3,"file_extra":4})
    );
    assert!(placement(weights, Some(0), 7, 11, 0, 0, None).is_none());
    assert!(placement(weights, Some(0), 7, 14, 3, 0, None).is_none());
    let p = placement(weights, Some(0), 6, 12, 0, 0, None).unwrap();
    assert!(p["gpu_extra"].is_null() && p["file_extra"].is_null());
}

#[derive(Default, serde::Serialize)]
pub(super) struct Sample {
    time: u64,
    prompt: u64,
    cached: u64,
    generated: u64,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
    ttft_s: Option<f64>,
    accepted: u64,
    proposed: u64,
    stream: bool,
}

fn acceptance(mtp: &Value) -> (u64, u64) {
    let sum = |v: &Value, histogram: bool| -> u64 {
        v.as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(i, n)| n.as_u64().unwrap_or_default() * if histogram { i as u64 } else { 1 })
            .sum()
    };
    // Qwen counts windows by accepted length. Nano counts each position.
    let p = &mtp["proposed"];
    (
        sum(&mtp["accepted"], p.is_u64()),
        p.as_u64().unwrap_or_else(|| sum(p, false)),
    )
}

pub(super) enum Event {
    Start,
    Live(Sample),
    Done(Sample),
}
pub(super) struct Reporter {
    tx: mpsc::Sender<Event>,
    cached: Cell<usize>,
    last: Cell<f64>,
}
impl Reporter {
    pub(super) fn new(tx: &mpsc::Sender<Event>) -> Self {
        let _ = tx.try_send(Event::Start);
        Self {
            tx: tx.clone(),
            cached: Cell::new(0),
            last: Cell::new(-1.),
        }
    }
}
impl Reply {
    pub(in crate::resident::serve) fn cache_hit(&self, n: usize) {
        if let Some(r) = &self.reporter {
            r.cached.set(n);
        }
    }
    pub(super) fn publish_progress(&self, n: usize, p: f64, g: usize, d: f64) {
        let Some(r) = &self.reporter else { return };
        if p + d - r.last.get() < 0.2 && g != 1 {
            return;
        }
        r.last.set(p + d);
        let cached = r.cached.get() as u64;
        let _ = r.tx.try_send(Event::Live(Sample {
            prompt: n as u64 + cached,
            cached,
            generated: g as u64,
            prefill_tps: (p > 0.).then_some(n as f64 / p),
            decode_tps: (d > 0. && g > 1).then(|| (g - 1) as f64 / d),
            ..Default::default()
        }));
    }
    pub(in crate::resident::serve) fn scalar_result(
        &self,
        prompt: usize,
        generated: usize,
        prefill: f64,
        rate: Option<f64>,
    ) {
        if self.reporter.is_some() {
            self.publish_result(
                &json!({"prompt":prompt,"generated":generated,"decode_tps":rate}),
                (prefill > 0.).then_some(prompt as f64 / prefill),
            );
        }
    }
    pub(in crate::resident::serve) fn publish_result(&self, v: &Value, prefill: Option<f64>) {
        let Some(r) = &self.reporter else { return };
        let number = |k: &str| v[k].as_u64().unwrap_or_default();
        let (accepted, proposed) = acceptance(&v["mtp"]);
        let _ = r.tx.try_send(Event::Done(Sample {
            time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            prompt: number("prompt"),
            cached: number("cached"),
            generated: number("generated"),
            prefill_tps: prefill.or_else(|| v["prefill_tps"].as_f64()),
            decode_tps: v["decode_tps"].as_f64(),
            ttft_s: v["ttft_s"].as_f64(),
            accepted,
            proposed,
            stream: self.stream,
        }));
    }
}

#[derive(Default, serde::Serialize)]
struct Session {
    completed: u64,
    prompt: u64,
    cached: u64,
    generated: u64,
    accepted: u64,
    proposed: u64,
    recent: VecDeque<Sample>,
    live: Option<Sample>,
}
impl Session {
    fn record(&mut self, event: Event) {
        match event {
            Event::Start => self.live = None,
            Event::Live(s) => self.live = Some(s),
            Event::Done(s) => {
                self.live = None;
                self.completed += 1;
                self.prompt += s.prompt;
                self.cached += s.cached;
                self.generated += s.generated;
                self.accepted += s.accepted;
                self.proposed += s.proposed;
                if self.recent.len() == 32 {
                    self.recent.pop_back();
                }
                self.recent.push_front(s);
            }
        }
    }
}

// CPU-only protocol tests do not link the native DXGI implementation.
#[cfg(not(feature = "hip"))]
fn memory() -> Option<[u64; 3]> {
    None
}

#[cfg(feature = "hip")]
fn memory() -> Option<[u64; 3]> {
    unsafe extern "C" {
        fn spud_console_memory(out: *mut u64) -> i32;
    }
    let mut data = [0; 3];
    // SAFETY: the DXGI-only query writes three u64 values on success.
    (unsafe { spud_console_memory(data.as_mut_ptr()) } == 0).then_some(data)
}

async fn send(pipe: &NamedPipeServer, mut bytes: &[u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        pipe.writable().await?;
        match pipe.try_write(bytes) {
            Ok(0) => return Ok(()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    // Let the reader close after the newline, before discarding the buffer.
    pipe.readable().await?;
    Ok(())
}

pub(in crate::resident::serve) fn pipe_id() -> Option<String> {
    let id = std::env::var("SPUD_CONSOLE_PIPE").ok()?;
    if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(id)
}

// No inherited stderr pipe. Return startup diagnostics only to this launch.
pub(in crate::resident::serve) fn startup_error(error: &anyhow::Error) {
    use std::io::Write;
    if let (Some(id), Some(local)) = (pipe_id(), std::env::var_os("LOCALAPPDATA")) {
        let path = std::path::PathBuf::from(local)
            .join("Spud/Desktop")
            .join(format!("{id}.error"));
        if let Ok(mut file) = std::fs::File::create_new(path) {
            let _ = write!(file, "{error:#}");
        }
    }
}

pub(super) fn start(api: &Api, port: u16) -> Option<mpsc::Sender<Event>> {
    let id = pipe_id()?;
    let path = format!(r"\\.\pipe\Spud-{id}");
    let queue = api.queue.clone();
    let capacity = api.queue_size;
    let context = api.registry.max_context();
    let (tx, mut rx) = mpsc::channel(128);
    // This runtime sleeps while detached. A slow DXGI query or IPC peer
    // cannot occupy the HTTP executor or inference worker.
    std::thread::Builder::new()
        .name("console".into())
        .spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            let session = std::cell::RefCell::new(Session::default());
            let drain = async {
                while let Some(event) = rx.recv().await {
                    session.borrow_mut().record(event);
                }
            };
            let serve = async {
                loop {
                    let Ok(pipe) = ServerOptions::new()
                        .first_pipe_instance(true)
                        .reject_remote_clients(true)
                        .create(&path)
                    else {
                        return;
                    };
                    if pipe.connect().await.is_err() {
                        continue;
                    }
                    let settings = SETTINGS.read().ok().and_then(|s| s.clone());
                    let mut data = json!({
                        "port": port, "context": context, "settings": settings,
                        "queue": queue.health(capacity, Instant::now()),
                        "session": *session.borrow(), "dxgi": memory()
                    })
                    .to_string();
                    data.push('\n');
                    let _ = tokio::time::timeout(
                        Duration::from_millis(800),
                        send(&pipe, data.as_bytes()),
                    )
                    .await;
                }
            };
            rt.block_on(async {
                let _ = select(pin!(drain), pin!(serve)).await;
            });
        })
        .ok()?;
    Some(tx)
}

#[test]
fn bounded_content_free_results() {
    assert_eq!(
        acceptance(&json!({"proposed":9,"accepted":[1,2,3]})),
        (8, 9)
    );
    assert_eq!(
        acceptance(&json!({"proposed":[5,4],"accepted":[4,2]})),
        (6, 9)
    );
    let mut s = Session::default();
    for n in 0..50 {
        s.record(Event::Done(Sample {
            prompt: n,
            ..Default::default()
        }));
    }
    assert_eq!(
        (s.recent.len(), s.completed, s.recent[0].prompt),
        (32, 50, 49)
    );
}
