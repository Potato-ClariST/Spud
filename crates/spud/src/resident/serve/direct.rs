//! Shared prompt, checkpoint and verified decode protocol for HIP GGUF models.
//! Models own their layer graph, cache state and rollback implementation.
use super::*;
use crate::resident::{
    sequence::{Device, Target},
    vision,
};
use lookup::Lookup;
use sample::Sampling;
use spud_format::families::muse::{EOM, MESSAGE, START};

pub(super) struct Turn {
    pub prompt: Prompt,
    pub images: Vec<vision::Image>,
    pub stops: Vec<String>,
    pub limit: usize,
}
impl Turn {
    pub fn prepare(
        job: &mut Job,
        id: &str,
        encoder: &Encoder,
        projector: Option<&vision::Projector>,
        image_limit: usize,
        ctx: usize,
        previous: Vec<vision::Image>,
    ) -> Result<Self> {
        let stops = job.request.validate(id)?;
        let mut images = vec![];
        let mut budget = job.request.image_budget(ctx);
        budget.reuse(previous);
        let prompt = encoder.encode_media(&mut job.request.chat, |url, second, ids| {
            ensure!(!job.reply.closed(), "cancelled during image preparation");
            let adapter =
                projector.ok_or_else(|| anyhow::anyhow!("image input requires --mmproj"))?;
            adapter.append(&mut images, (url, second), ids, image_limit, &mut budget)
        })?;
        if !images.is_empty() {
            let hits = images.iter().filter(|im| im.projected()).count();
            eprintln!("Vision projections reused {hits} of {}", images.len());
        }
        ensure!(!prompt.ids.is_empty(), "empty prompt");
        let limit = job.request.limit(ctx, prompt.ids.len())?;
        Ok(Self {
            prompt,
            images,
            stops,
            limit,
        })
    }
}

/// Retain the position before the final prompt token. This lets both workers
/// regenerate logits on an exact prefix hit without keeping a copy of them.
pub(super) fn prefill_prefix(
    device: &mut impl Target,
    ids: &[u32],
    prefix: &mut Vec<u32>,
    reuse: bool,
    reply: &Reply,
) -> Result<Instant> {
    let start = Instant::now();
    device.prepare_prompt(ids.len());
    let cached = device.position();
    reply.cache_hit(cached);
    let split = ids.len() - 1;
    ensure!(cached <= split && device.tile() > 0);
    for chunk in ids[cached..split].chunks(device.tile()) {
        device.ingest(chunk, false, || reply.closed())?;
        reply.progress(
            device.position() - cached,
            start.elapsed().as_secs_f64(),
            0,
            0.,
        );
    }
    if reuse && cached != split {
        prefix.clear();
        device.save()?;
        prefix.extend_from_slice(&ids[..split]);
    }
    Ok(start)
}

/// The final prompt token uses the decode workspace. A staged target can
/// retain its weights here instead of transferring them again for decode.
pub(super) fn finish_prefill(
    device: &mut impl Target,
    ids: &[u32],
    reply: &Reply,
) -> Result<usize> {
    ensure!(device.position() + 1 == ids.len());
    device.ingest(&ids[ids.len() - 1..], true, || reply.closed())?;
    device.begin_decode()
}

pub(super) fn lookup(
    reply: &mut Reply,
    device: &impl Target,
    enabled: bool,
    sampling: &Sampling,
    prompt: &Prompt,
    ctx: usize,
    flash: bool,
) -> Lookup {
    let lookup = Lookup::new(
        enabled && sampling.can_verify(true) && device.tile() >= 3,
        &prompt.ids,
        ctx,
        flash,
    );
    if lookup.mode() != "off" {
        reply.speculation = lookup.mode();
    }
    lookup
}

pub(super) struct Stream<'a> {
    pub model: &'a Model,
    pub encoder: &'a Encoder,
    pub sampling: &'a Sampling,
    pub gpu_sampling: bool,
    pub companion: bool,
    pub input: usize,
    pub start: Instant,
    pub prefill: f64,
    pub limit: usize,
    pub thinking: bool,
    pub stops: Vec<String>,
}

pub(super) struct Decoded {
    pub ids: Vec<u32>,
    pub ttft: f64,
    pub rate: Option<f64>,
    pub p95_ms: Option<f64>,
    pub stopped: bool,
    pub on_device: bool,
}

/// A companion can verify a group here. Returning false leaves the anchor
/// for ordinary decoding. The stream owns all token emission and stop checks.
pub(super) struct Round<'a> {
    pub ids: &'a [u32],
    pub sampling: &'a Sampling,
    pub on_device: bool,
    pub pending: &'a mut std::collections::VecDeque<u32>,
    pub logits: &'a mut [f32],
    pub reply: &'a Reply,
}

impl Stream<'_> {
    pub fn run<D: Device>(
        self,
        device: &mut D,
        reply: &mut Reply,
        lookup: &mut Lookup,
        mut companion: impl FnMut(&mut D, Round<'_>) -> Result<bool>,
    ) -> Result<Decoded> {
        let muse = self.model.spec.family_id == spud_format::families::muse::ID;
        let mut channels = Channels {
            parser: output::Parser::new(self.thinking, self.stops),
            header: muse.then(Vec::new),
        };
        let sampling = self.sampling;
        let greedy = sampling.plain_greedy();
        let on_device = self.gpu_sampling && (!self.companion || greedy);
        let mut ttft = self.prefill;
        let mut ids = Vec::new();
        let decode = Instant::now();
        let mut gaps = Vec::new();
        let mut previous = None;
        let mut logits = vec![
            0f32;
            if on_device {
                0
            } else {
                self.model.spec.vocab_size
            }
        ];
        let terminal = |v| self.encoder.dialect().terminal(v);
        while ids.len() < self.limit {
            ensure!(!reply.closed(), "client closed");
            let token = if let Some(id) = lookup.pending.pop_front() {
                id
            } else if on_device {
                device.penalties(&ids, sampling.penalties())?;
                device.sample(sampling.device_draw(ids.len()))?
            } else {
                device.read_logits(&mut logits)?;
                if self.companion {
                    sampling
                        .distribution(&mut logits, &ids, &[])?
                        .draw(sampling.coin(ids.len(), 3))
                } else {
                    sampling.pick_row(&mut logits, &ids, &[])
                }
            };
            let now = Instant::now();
            if let Some(last) = previous.replace(now) {
                gaps.push(now.duration_since(last).as_secs_f64() * 1000.);
            } else {
                ttft = now.duration_since(self.start).as_secs_f64();
            }
            ids.push(token);
            if terminal(token) {
                channels.parser.stopped = true;
                break;
            }
            let bytes = tokenizer::piece(&self.model.inventory.tokenizer, token)?;
            if muse {
                reply.emit(channels.push(token, &bytes))?;
            } else if let Some([s, e]) = self.encoder.dialect().thinking_tags()
                && (token == s || token == e)
            {
                reply.emit(channels.parser.finish())?;
                channels.parser.thinking = token == s;
            } else {
                reply.emit(channels.parser.text(&bytes))?;
            }
            reply.progress(
                self.input,
                self.prefill,
                ids.len(),
                decode.elapsed().as_secs_f64(),
            );
            if channels.parser.stopped || ids.len() == self.limit {
                break;
            }
            if lookup.advance(
                device,
                token,
                self.limit - ids.len(),
                |offset| sampling.device_draw(ids.len() + offset),
                terminal,
                || reply.closed(),
            )? {
                continue;
            }
            if self.companion
                && companion(
                    device,
                    Round {
                        ids: &ids,
                        sampling,
                        on_device,
                        pending: &mut lookup.pending,
                        logits: &mut logits,
                        reply,
                    },
                )?
            {
                continue;
            }
            if on_device && greedy {
                lookup
                    .pending
                    .push_back(device.step_greedy(token, || reply.closed())?);
            } else {
                device.ingest(&[token], true, || reply.closed())?;
            }
        }
        reply.emit(channels.finish())?;
        let duration = decode.elapsed().as_secs_f64();
        let rate = (ids.len() > 1 && duration > 0.).then(|| (ids.len() - 1) as f64 / duration);
        let p95_ms = (!gaps.is_empty()).then(|| {
            let index = (95 * gaps.len()).div_ceil(100) - 1;
            *gaps.select_nth_unstable_by(index, f64::total_cmp).1
        });
        Ok(Decoded {
            p95_ms,
            ids,
            ttft,
            rate,
            stopped: channels.parser.stopped,
            on_device,
        })
    }
}

struct Channels {
    parser: output::Parser,
    header: Option<Vec<u8>>,
}
impl Channels {
    fn finish(&mut self) -> Vec<output::Delta> {
        let mut out = Vec::new();
        if let Some(bytes) = self.header.take() {
            self.parser.thinking = false;
            out = self.parser.text(&bytes);
        }
        out.extend(self.parser.finish());
        out
    }

    fn push(&mut self, id: u32, bytes: &[u8]) -> Vec<output::Delta> {
        if matches!(id, EOM | START) {
            let out = self.finish();
            self.header = Some(Vec::new());
            return out;
        }
        if id == MESSAGE {
            let role = self.header.take().unwrap_or_default();
            self.parser.thinking = false;
            match std::str::from_utf8(&role).map(str::trim) {
                Ok("to=self" | "assistant to=self") => self.parser.thinking = true,
                Ok(
                    "to=user" | "assistant to=user" | "to=commentary" | "assistant to=commentary",
                ) => {}
                _ => return self.parser.text(&role),
            }
        } else if let Some(header) = &mut self.header {
            if bytes.len() > 128 - header.len() {
                self.parser.thinking = false;
                let mut out = self.parser.text(&self.header.take().unwrap());
                if !self.parser.stopped {
                    out.extend(self.parser.text(bytes));
                }
                return out;
            }
            header.extend_from_slice(bytes);
        } else {
            return self.parser.text(bytes);
        }
        vec![]
    }
}

pub(super) fn token_digest(ids: &[u32]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use output::Delta::{Reasoning, Text};

    fn channels() -> Channels {
        Channels {
            parser: output::Parser::new(true, vec![]),
            header: Some(vec![]),
        }
    }
    #[test]
    fn recipients_switch_channels() {
        let mut c = channels();
        for name in ["self", "commentary", "user"] {
            for prefix in ["", "assistant "] {
                assert!(c.push(START, b"").is_empty());
                assert!(
                    c.push(0, format!("{prefix}to={name}").as_bytes())
                        .is_empty()
                );
                assert!(c.push(MESSAGE, b"").is_empty());
                let expected = if name == "self" {
                    Reasoning("x".into())
                } else {
                    Text("x".into())
                };
                assert_eq!(c.push(0, b"x"), [expected]);
            }
        }
    }
    #[test]
    fn malformed_recipients_stream_as_text() {
        let mut c = channels();
        c.push(0, b"to=someone");
        assert_eq!(c.push(MESSAGE, b""), [Text("to=someone".into())]);
        assert_eq!(c.push(0, b"x"), [Text("x".into())]);
        c.push(EOM, b"");
        assert!(c.push(0, &[b'a'; 128]).is_empty());
        assert_eq!(c.push(0, b"b"), [Text("a".repeat(128)), Text("b".into())]);
        assert!(c.header.is_none());
        assert_eq!(c.push(0, b"rest"), [Text("rest".into())]);
        c.push(START, b"");
        c.push(0, &[255]);
        assert_eq!(
            c.push(MESSAGE, b""),
            [Text(String::from(char::REPLACEMENT_CHARACTER))]
        );
    }
}
