//! Shared checked GGUF layout for direct DFlash2 targets. Family adapters
//! specify supported graph shapes and the meaning of each capture index.
use super::direct::{Flash, Geometry};
use crate::ops::Matrix;
use crate::resident::{Gpu, auxiliary::Weights};
use anyhow::{Context, Result, ensure};
use spud_format::layout::Encoding::{self, *};
use spud_reference::WeightSource;
use std::{
    collections::HashMap,
    io::{Read, Seek, SeekFrom},
};

pub(in crate::resident) struct Draft {
    tensors: Weights,
    shape: Geometry,
    taps: Vec<usize>,
    mask: u32,
    rows: usize,
    pub bytes: usize,
}
impl Draft {
    pub fn inspect(
        tensors: Weights,
        model: &dyn WeightSource,
        s: Geometry,
        rows: usize,
        taps: &[usize],
        mask: u32,
    ) -> Result<Self> {
        let meta = &tensors.meta;
        let rank = if s.candidates == 1 { 1 } else { 256 };
        ensure!(
            meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
                && meta
                    .get("tokenizer.ggml.tokens")
                    .is_some_and(|v| Some(v) == model.inventory().tokenizer.get("tokens"))
                && meta
                    .get("tokenizer.ggml.mask_token_id")
                    .and_then(|v| v.as_u64())
                    == Some(mask as u64)
                && model.spec().hidden_size == s.width
                && model.spec().vocab_size == s.vocab,
            "draft and target vocabulary or dimensions differ"
        );
        for (key, n) in [
            ("embedding_length", s.width),
            ("block_count", s.layers),
            ("block_size", s.block),
            ("attention.sliding_window", s.window),
            ("attention.head_count", s.heads),
            ("attention.head_count_kv", s.kv),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("feed_forward_length", s.ff),
            ("conv_kernel_size", s.conv),
            ("conv_group_size", 16),
            ("selector_rank", rank),
            ("selector_top_k", s.candidates.max(16)),
        ] {
            ensure!(
                meta.get(&format!("dflash.{key}")).and_then(|v| v.as_u64()) == Some(n as u64),
                "unsupported draft {key}"
            );
        }
        let pattern: Vec<_> = (0..s.layers)
            .map(|i| s.global.is_none() || i + 1 < s.layers)
            .collect();
        ensure!(
            meta.get("dflash.attention.causal")
                .and_then(|v| v.as_bool())
                == Some(false)
                && meta.get("dflash.target_layers") == Some(&serde_json::json!(taps))
                && meta.get("dflash.attention.sliding_window_pattern")
                    == Some(&serde_json::json!(pattern))
                && meta
                    .get("dflash.attention.rope_pattern")
                    .map_or(s.global.is_none(), |v| *v == serde_json::json!(pattern))
                && meta.get("dflash.rope.freq_base").and_then(|v| v.as_f64())
                    == Some(s.theta as f64)
                && meta
                    .get("dflash.attention.layer_norm_rms_epsilon")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|v| v as f32 == s.eps),
            "unsupported draft attention or capture indices"
        );
        let mut bytes = s.bytes(rows, taps.len());
        let mut count = 0;
        let mut check = |name: &str, shape: &[usize], enc: &[Encoding]| -> Result<()> {
            // gguf::read strips trailing singleton axes. Keep the leading
            // rank of a [1, vocab] codebook, but [width, 1] becomes [width].
            let shape = if let [n, 1] = shape {
                std::slice::from_ref(n)
            } else {
                shape
            };
            let e = tensors.check(name, shape, enc)?;
            bytes = bytes
                .checked_add(usize::try_from(e.bytes)?)
                .context("draft too large")?;
            count += 1;
            Ok(())
        };
        let matrix = &spud_format::capabilities::MATRIX_ENCODINGS;
        check("fc.weight", &[s.width * taps.len(), s.width], matrix)?;
        for name in ["enc.output_norm.weight", "output_norm.weight"] {
            check(name, &[s.width], &[F32])?;
        }
        let formats: &[_] = if rank == 1 { &[F16] } else { matrix };
        check("selector_hidden.weight", &[s.width, rank], formats)?;
        for role in ["predecessor", "successor"] {
            check(
                &format!("selector_{role}.weight"),
                &[rank, s.vocab],
                formats,
            )?;
        }
        for i in 0..s.layers {
            for op in ["attn", "ffn"] {
                check(&format!("blk.{i}.{op}_norm.weight"), &[s.width], &[F32])?;
                check(
                    &format!("blk.{i}.{op}_conv_base"),
                    &[s.width, s.conv, 2],
                    &[F32],
                )?;
                check(
                    &format!("blk.{i}.{op}_conv_proj.weight"),
                    &[s.width, s.width * s.conv / 8],
                    matrix,
                )?;
            }
            for role in ["q", "k"] {
                check(&format!("blk.{i}.attn_{role}_norm.weight"), &[128], &[F32])?;
            }
            for (name, k, n) in [
                ("attn_q", s.width, s.heads * 128),
                ("attn_k", s.width, s.kv * 128),
                ("attn_v", s.width, s.kv * 128),
                ("attn_output", s.heads * 128, s.width),
                ("ffn_up", s.width, s.ff),
                ("ffn_gate", s.width, s.ff),
                ("ffn_down", s.ff, s.width),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[k, n], matrix)?;
            }
        }
        ensure!(tensors.entries.len() == count, "unexpected draft tensors");
        if rank == 1 {
            let mut file = &tensors.file;
            for (key, e) in &tensors.entries {
                if key.starts_with("selector_") {
                    let mut v = vec![0; e.bytes as usize];
                    file.seek(SeekFrom::Start(e.offset))?;
                    file.read_exact(&mut v)?;
                    ensure!(v.iter().all(|&x| x == 0), "rank-one selector must be zero");
                    bytes -= v.len();
                }
            }
        }
        Ok(Self {
            tensors,
            shape: s,
            taps: taps.to_vec(),
            mask,
            rows,
            bytes,
        })
    }
    pub fn load(self, g: &mut Gpu) -> Result<Flash> {
        let before = g.bytes;
        let mut w = HashMap::new();
        let mut buf = vec![0u8; 4 << 20];
        for (name, t) in &self.tensors.entries {
            if self.shape.candidates == 1 && name.starts_with("selector_") {
                continue;
            }
            let dst = g.alloc(t.bytes as usize)?;
            let data = self.tensors.load(name, dst, &mut buf)?;
            w.insert(
                name.trim_end_matches(".weight").to_owned(),
                Matrix {
                    data,
                    k: t.dims[0] as usize,
                    n: t.dims.get(1).copied().unwrap_or(1) as usize,
                    enc: t.encoding,
                },
            );
        }
        let f = Flash::allocate(g, self.shape, w, self.taps, self.mask, self.rows)?;
        ensure!(g.bytes - before == self.bytes, "draft ownership mismatch");
        Ok(f)
    }
}
