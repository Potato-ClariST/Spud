//! Local trace and quality fixtures. Never enabled in the runtime CLI.
use super::attention::{select_decode, selected};
use super::*;
use clap::Parser;
use spud_reference::{Observer, Scalar, State};
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

#[derive(Default)]
pub(super) struct Details {
    pub scores: Vec<Vec<f32>>,
    rows: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Details {
    pub fn cache_row(
        &mut self,
        kv: Span,
        cache: Span,
        pos: usize,
        values: plan::KvValue,
    ) -> Result<()> {
        let mut row = vec![0f32; 1024];
        kv.read(&mut row)?;
        let stride = values.row_bytes();
        let mut encoded = vec![0u8; stride];
        cache.part(pos * stride, stride).read(&mut encoded)?;
        if values == plan::KvValue::Nvfp4 {
            for (head, bytes) in row
                .as_chunks::<256>()
                .0
                .iter()
                .zip(encoded.as_chunks::<144>().0)
            {
                let mut samples = *head;
                ensure!(
                    spud_reference::quant::roundtrip_nvfp4(&mut samples)? == *bytes,
                    "NVFP4 storage mismatch at {pos}"
                );
            }
            // The legacy trace file records Q8 samples only. Router scores
            // are collected separately for the sparse-boundary test.
            return Ok(());
        }
        let mut expanded = vec![0f32; 1024];
        let mut control = row.clone();
        let q8_len = if values == plan::KvValue::Q4 {
            512
        } else {
            1024
        };
        if values == plan::KvValue::Q4 {
            let bytes = spud_reference::quant::roundtrip_q4(&mut control[512..])?;
            ensure!(encoded[544..] == bytes, "Q4 storage mismatch at {pos}");
            expanded[512..].copy_from_slice(&control[512..]);
        }
        for (src, dst) in encoded[..q8_len / 32 * 34]
            .as_chunks::<34>()
            .0
            .iter()
            .zip(expanded.as_chunks_mut::<32>().0)
        {
            spud_reference::quant::block(spud_format::layout::Encoding::Q8_0, src, dst)?;
        }
        spud_reference::roundtrip_q8(&mut control[..q8_len])?;
        ensure!(
            expanded == control,
            "Q8 storage mismatch at {pos}, sparse layer {}",
            self.rows.len()
        );
        self.rows.push((row, expanded));
        Ok(())
    }

    fn write(self, trace: &mut Trace) -> Result<()> {
        ensure!(self.rows.len() == 10 && self.scores.len() == 40);
        for (i, (row, q8)) in self.rows.iter().enumerate() {
            let l = 4 * i + 3;
            trace.values(l, "key_input", &row[..512])?;
            trace.values(l, "value_input", &row[512..])?;
            trace.values(l, "key_q8", &q8[..512])?;
            trace.values(l, "value_q8", &q8[512..])?;
        }
        for (i, scores) in self.scores.iter().enumerate() {
            trace.values(i, "ffn_moe_logits", scores)?;
        }
        Ok(())
    }
}

struct Trace {
    pos: usize,
    file: BufWriter<File>,
}

impl Trace {
    fn header(&mut self, layer: usize, name: &str, kind: char, n: usize) -> Result<()> {
        let name = match name {
            "ple_rows" | "ple_embd" | "logits" => name.to_string(),
            _ => format!("{name}-{layer}"),
        };
        writeln!(self.file, "{} {name} {kind} {n}", self.pos)?;
        Ok(())
    }
}

impl Observer for Trace {
    fn values(&mut self, layer: usize, op: &str, values: &[f32]) -> Result<()> {
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite {op}");
        self.header(layer, op, 'f', values.len())?;
        for v in values {
            self.file.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
    fn indices(&mut self, layer: usize, op: &str, ids: &[u32]) -> Result<()> {
        self.header(layer, op, 'i', ids.len())?;
        for id in ids {
            self.file.write_all(&id.to_le_bytes())?;
        }
        Ok(())
    }
}

#[derive(Parser)]
struct Fixture {
    #[command(flatten)]
    limits: plan::Limits,
}

fn replay_limits(name: &str, ctx: u64, experts: u64, tile: u64) -> Result<plan::Limits> {
    Ok(Fixture::try_parse_from([
        name,
        "--model",
        &env::var("SPUD_TEST_MODEL")?,
        "--ctx",
        &ctx.to_string(),
        "--threads",
        "8",
        "--gpu-mib",
        "12288",
        "--gpu-experts",
        &experts.to_string(),
        "--prefill-chunk",
        &tile.to_string(),
        // Historical accuracy fixtures compare against FP32 page scores and
        // the Q8 prompt kernels. Replays with a recorded precision override
        // this below.
        "--exact-scores",
        "--q8-prompt",
        "--stream-experts",
    ])?
    .limits)
}

/// The recorded choices that decide the arithmetic and grouping of a prompt.
fn restore_prompt(limits: &mut plan::Limits, recorded: &serde_json::Value) -> Result<()> {
    let k = &mut limits.kernels;
    k.wmma_scores = recorded["wmma_scores"] == true;
    // Reports from before the FP16 prompt kernels do not have the switch.
    k.q8_prompt = recorded["q8_prompt"] != false;
    k.compact_routing = recorded["compact_routing"] == true;
    k.gpu_prompt_groups = recorded["gpu_prompt_groups"] == true;
    k.gpu_prompt_softmax = recorded["gpu_prompt_softmax"] == true;
    ensure!(
        cfg!(feature = "replay") || !k.gpu_prompt_softmax,
        "GPU softmax requires a replay build"
    );
    k.early_stage = recorded["early_stage"] == true;
    k.stage_16 = recorded["stage_16"] == true;
    k.host_gather = recorded["host_gather"] == true;
    Ok(())
}

mod context;
mod decode;
mod oracle;
mod quality;
pub(super) use quality::scored_texts;
mod retrieval;
mod rust_controls;
mod rust_ffn;
pub(super) use retrieval::Retrieval;
