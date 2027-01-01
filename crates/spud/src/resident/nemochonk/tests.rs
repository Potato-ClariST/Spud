//! Level-2 likelihood verification test for NemoChonk (matches dense_likelihood protocol).
use super::*;
#[cfg(feature = "matrix-trial")]
mod demand;
#[cfg(feature = "matrix-trial")]
mod mirrors;
use clap::Parser;
use spud_reference::Model;
use std::path::PathBuf;

#[test]
fn promotion_batches_preserve_layer_pitch_and_admission_cadence() -> Result<()> {
    // Five predictions, two target layers and an unused companion region.
    // The last three rows are rejected. ID 511 and repeated IDs are valid.
    let record = [
        0, 10, 11, 12, 13, 14, 511, 1, 511, 2, 90, 91, 92, 93, 94, 95, 42, 3, 44, 5, 80, 81, 82,
        83, 84, 85, 99, 99,
    ];
    let batches = |keep, companion| -> Result<Vec<Vec<Vec<u32>>>> {
        Ok(
            forward::promotion_batches(&record, 2, 2, 5, keep, companion)?
                .map(|layer| layer.map(<[u32]>::to_vec).collect())
                .collect(),
        )
    };
    assert_eq!(
        batches(2, true)?,
        vec![vec![vec![511, 1, 511, 2]], vec![vec![42, 3, 44, 5]]]
    );
    assert_eq!(
        batches(1, true)?,
        vec![vec![vec![511, 1]], vec![vec![42, 3]]]
    );
    assert_eq!(batches(5, true)?[1], vec![record[16..26].to_vec()]);
    // Direct verification ages once per accepted row. A rejected suffix
    // cannot provide a second hit on a later retry.
    let direct = [0, 10, 11, 12, 2, 3, 2, 4, 9, 8];
    let mut cache = super::super::residency::Slots::new(512, 0, 0);
    cache.lend();
    for keep in [1, 2] {
        cache.clear();
        let routes = forward::promotion_batches(&direct, 1, 2, 3, keep, false)?
            .next()
            .unwrap();
        let mut admitted = Vec::new();
        for (i, route) in routes.enumerate() {
            if let Some((id, _, _)) = cache.promotion(route, i as u32 + 1) {
                admitted.push(id);
            }
        }
        assert_eq!(admitted, if keep == 1 { vec![] } else { vec![2] });
    }
    let plain = [0, 7, 511, 1];
    for companion in [false, true] {
        let mut routes = forward::promotion_batches(&plain, 1, 2, 1, 1, companion)?;
        assert_eq!(routes.next().unwrap().next().unwrap(), &[511, 1]);
        assert!(routes.next().is_none());
    }
    Ok(())
}

#[test]
fn promotion_batches_reject_invalid_prefix_and_incomplete_records() {
    let record = [0, 9, 8, 1, 2, 3, 4];
    for (top, rows, keep) in [
        (2, 2, 0),
        (2, 2, 3),
        (2, 0, 0),
        (0, 2, 1),
        (usize::MAX, 2, 1),
    ] {
        assert!(forward::promotion_batches(&record, 1, top, rows, keep, true).is_err());
    }
    assert!(forward::promotion_batches(&record[..6], 1, 2, 2, 1, true).is_err());
    assert!(forward::promotion_batches(&record[1..], 1, 2, 2, 1, false).is_err());
}

fn lse_nll(logits: &[f32], target: u32) -> f64 {
    let mx = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
    let sum: f64 = logits.iter().map(|&v| (v as f64 - mx).exp()).sum();
    (mx + sum.ln()) - logits[target as usize] as f64
}

impl Runtime {
    fn forward_all_logits(
        &mut self,
        ids: &[u32],
        start_score: usize,
        mut on_row: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let rows = ids.len();
        let h = self.spec.hidden_size;
        ensure!(rows > 0 && rows <= self.tile && self.position + rows <= self.ctx);
        self.work.topk_err.part(0, 4).clear()?;
        self.work.ids.upload(ids)?;
        embed::lookup(
            &self.gpu,
            self.globals["token_embd"],
            self.work.ids,
            self.work.cur,
            rows,
        )?;
        hc::broadcast(&self.gpu, self.work.cur, self.work.streams, h, rows)?;
        for i in 0..self.layers.len() {
            self.run_layer(i, rows, false, 0)?;
        }
        self.finish_routes(rows, false, false)?;
        let r = self.spec.nemochonk_rules.as_ref().unwrap();
        let head = self.globals["output"];
        let mut buf = vec![0f32; self.spec.vocab_size];
        for row in start_score..rows {
            let st = self.work.streams.floats(row * 3 * h, 3 * h);
            hc::read_norm(
                &self.gpu,
                st,
                self.globals["hc_head_read"].data,
                Some(self.globals["output_norm"].data),
                self.work.norm,
                h,
                1,
                r.rms_norm_eps,
            )?;
            let inp = linear::pack(&self.gpu, head, self.work.norm, self.work.pack_work, 1)?;
            linear::project(&self.gpu, head, inp, self.work.logits, 1)?;
            self.work.logits.read(&mut buf)?;
            on_row(row, &buf);
        }
        self.gpu.sync_compute()?;
        kv::commit(
            &self.gpu,
            self.work.kv_desc,
            &self.commits,
            self.position,
            rows,
        )?;
        gdp::commit(&self.gpu, self.work.gdp_desc, self.gdp_states.len())?;
        self.gpu.sync_compute()?;
        self.position += rows;
        Ok(())
    }
}

#[test]
#[ignore = "requires NemoChonk GGUF and gfx1201 HIP device"]
fn nemochonk_likelihood() -> Result<()> {
    let model_path = PathBuf::from(std::env::var("SPUD_PPL_MODEL")?);
    let dir = PathBuf::from(std::env::var("SPUD_PPL_DIR")?);
    let decode = std::env::var_os("SPUD_PPL_DECODE").is_some();
    let model = Model::open(&model_path, true)?;
    let raw = std::fs::read(dir.join("sample.tokens"))?;
    let tokens: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let chunk_size = 512usize;
    let chunks = tokens.len() / chunk_size;
    let mut rt = Runtime::configured(&model, chunk_size.max(512), None)?;
    let mut logits = vec![0f32; model.spec.vocab_size];
    let mut total_nll = 0.0f64;
    let mut total_cnt = 0usize;
    let start_pos = chunk_size / 2; // score last 255 targets per 512-token window, matching stock llama-perplexity
    for c in 0..chunks {
        let win = &tokens[c * chunk_size..(c + 1) * chunk_size];
        rt.reset_state()?;
        let mut c_nll = 0.0f64;
        let mut c_cnt = 0usize;
        if decode {
            let mut p = 0usize;
            while p < start_pos {
                let e = (p + rt.tile).min(start_pos);
                rt.forward(&win[p..e], false, || false)?;
                p = e;
            }
            for pos in start_pos..chunk_size - 1 {
                rt.forward(&win[pos..pos + 1], true, || false)?;
                rt.logits_row(0, &mut logits)?;
                c_nll += lse_nll(&logits, win[pos + 1]);
                c_cnt += 1;
            }
        } else {
            let mut p = 0usize;
            while p < chunk_size - 1 {
                let e = (p + rt.tile).min(chunk_size - 1);
                let s_off = start_pos.saturating_sub(p);
                if e <= start_pos {
                    rt.forward(&win[p..e], false, || false)?;
                } else {
                    rt.forward_all_logits(&win[p..e], s_off, |row, row_logits| {
                        let pos = p + row;
                        c_nll += lse_nll(row_logits, win[pos + 1]);
                        c_cnt += 1;
                    })?;
                }
                p = e;
            }
        }
        eprintln!(
            "chunk {c}: n={c_cnt} mean_nll={:.6} ppl={:.4}",
            c_nll / c_cnt as f64,
            (c_nll / c_cnt as f64).exp()
        );
        total_nll += c_nll;
        total_cnt += c_cnt;
    }
    let ppl = (total_nll / total_cnt as f64).exp();
    eprintln!(
        "TOTAL: n={total_cnt} mean_nll={:.6} ppl={ppl:.4}",
        total_nll / total_cnt as f64
    );
    Ok(())
}

// Loss of every token of long texts with the Q8_1 and the FP16 prompt products
// on one runtime and placement, as `dense_prompt_loss` does.
#[test]
#[ignore = "requires gfx1201, SPUD_PPL_MODEL, SPUD_TEXTS and SPUD_OUT"]
fn nemochonk_prompt_loss() -> Result<()> {
    use clap::Parser;
    const N: usize = 8192;
    let var = |name| std::env::var(name);
    let texts = crate::resident::trace::scored_texts()?;
    let model = Model::open(&PathBuf::from(var("SPUD_PPL_MODEL")?), false)?;
    let out = PathBuf::from(var("SPUD_OUT")?);
    let tile = var("SPUD_TILE").unwrap_or("8192".into());
    let cmd = crate::Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "input.gguf",
        "--ctx",
        "8192",
        "--prefill-chunk",
        &tile,
    ])?;
    let crate::Command::Plan(options) = cmd.command else {
        unreachable!()
    };
    let mut rt = Runtime::configured(&model, N, Some(&options.limits))?;
    for (name, path) in &texts {
        let text = std::fs::read_to_string(path)?;
        let ids = crate::tokenizer::encode(&model.inventory.tokenizer, &text)?;
        ensure!(ids.len() > N, "{path} is too short");
        let targets = ids[1..=N].to_vec();
        for (mode, half, tile) in [("q8", false, rt.tile.min(2048)), ("fp16", true, rt.tile)] {
            rt.gpu.policy.prompt16 = half;
            rt.reset_state()?;
            let mut losses: Vec<(f64, u32)> = vec![];
            for chunk in ids[..N].chunks(tile) {
                rt.forward_all_logits(chunk, 0, |_, row| {
                    let target = targets[losses.len()];
                    losses.push((lse_nll(row, target), crate::best(row)));
                })?;
            }
            ensure!(losses.len() == N && losses.iter().all(|l| l.0.is_finite()));
            let bytes: Vec<u8> = losses
                .iter()
                .flat_map(|(l, b)| [(*l as f32).to_le_bytes(), b.to_le_bytes()].concat())
                .collect();
            std::fs::write(out.join(format!("{name}.{mode}.bin")), bytes)?;
            let ppl =
                |l: &[(f64, u32)]| (l.iter().map(|l| l.0).sum::<f64>() / l.len() as f64).exp();
            eprintln!(
                "{name} {mode} tile {tile} ppl {:.4} second half {:.4}",
                ppl(&losses),
                ppl(&losses[N / 2..N - 1])
            );
        }
    }
    Ok(())
}

fn companion_runtime() -> Result<Runtime> {
    let model = Model::open(&PathBuf::from(std::env::var("SPUD_PPL_MODEL")?), false)?
        .with_nc_mtp(&PathBuf::from(std::env::var("SPUD_NC_MTP")?))?;
    // The largest tiles leave too little of 64 GB of RAM for the experts.
    let args = "spud plan --model x --ctx 8192 --prefill-chunk 512 --gpu-mib 12800";
    let crate::Command::Plan(options) = crate::Cli::try_parse_from(args.split(' '))?.command else {
        unreachable!()
    };
    Runtime::configured(&model, 8192, Some(&options.limits))
}

#[test]
#[ignore = "requires NemoChonk Nano GGUF, matching MTP, mapped expert loans and gfx1201"]
fn nemochonk_companion_admission() -> Result<()> {
    let mut rt = companion_runtime()?;
    rt.reset_state()?;
    rt.forward(&[1, 3, 4420, 4], true, || false)?;
    let first = rt.position;
    let anchor = rt.sample_greedy()?;
    rt.checkpoint()?;
    rt.forward(&[anchor], true, || false)?;
    let expected = rt.sample_greedy()?;
    rt.restore(first)?;
    rt.warm()?;
    ensure!(rt.borrowed > 0, "requires borrowed direct expert slots");
    let chain = [anchor, 1, 3, 4420, 4];
    let top = rt.spec.top_k();
    let layers = rt.layers[..rt.trunk()]
        .iter()
        .filter(|w| w.is_moe())
        .count();
    let reads =
        |rt: &Runtime| rt.traffic.vram_hits + rt.traffic.mapped_hits + rt.traffic.pageable_hits;
    let charged = reads(&rt);
    let cost = (layers * top * chain.len()) as u64;
    let before = rt.traffic.promotion_bytes;
    let mut checks = 0;
    let predictions = rt.greedy_window(&chain, || {
        checks += 1;
        false
    })?;
    assert_eq!(predictions[0], expected);
    assert_eq!(reads(&rt) - charged, cost);
    assert!(rt.commit_prefix(&chain, 0).is_err());
    assert_eq!(
        (rt.position, rt.online, rt.traffic.promotion_bytes),
        (first, 0, before)
    );

    // Give real mapped routes from the rejected suffix prompt heat. They
    // must retain their backing addresses even if an empty slot is available.
    let mut cold = Vec::new();
    for (i, w) in rt.layers[..rt.trunk()].iter().enumerate() {
        let Some(t) = w.expert_table.as_ref().filter(|t| t.direct()) else {
            continue;
        };
        let Some(cache) = &t.cache else { continue };
        let Some(mapped) = w._mapped_owners.first().and_then(|owner| owner.device()) else {
            continue;
        };
        let start = 1 + chain.len() + i * chain.len() * top;
        let routes = &rt.record[start..start + chain.len() * top];
        for &id in &routes[top..] {
            let idx = id as usize;
            let addr = t.up_host[idx];
            if !routes[..top].contains(&id)
                && addr.wrapping_sub(mapped.into()) < mapped.size() as u64
            {
                cache.hit(idx, 1);
                cold.push((i, idx, addr, t.down_host[idx]));
                break;
            }
        }
    }
    ensure!(
        !cold.is_empty(),
        "requires at least one mapped suffix-only expert"
    );
    // Cancel at the final check after all route records have been validated.
    let mut probe = 0;
    assert!(
        rt.greedy_window(&chain, || {
            probe += 1;
            probe == checks
        })
        .is_err()
    );
    assert_eq!(reads(&rt) - charged, 2 * cost);
    assert_eq!(
        (rt.position, rt.online, rt.traffic.promotion_bytes),
        (first, 0, before)
    );
    // The sampling path resolves acceptance on the host after target().
    rt.target(&chain, chain.len(), true, || false)?;
    assert_eq!(rt.sample_row(0)?, expected);
    assert_eq!(reads(&rt) - charged, 3 * cost);
    assert_eq!(
        (rt.position, rt.online, rt.traffic.promotion_bytes),
        (first, 0, before)
    );
    rt.commit_prefix(&chain, 1)?;
    assert_eq!(rt.position, first + 1);
    assert!(rt.online <= layers);
    for (i, id, up, down) in cold {
        let t = rt.layers[i].expert_table.as_ref().unwrap();
        assert_eq!((t.up_host[id], t.down_host[id]), (up, down));
    }
    rt.restore(first)?;
    assert_eq!(rt.borrowed, 0);
    assert_eq!(rt.greedy_step(anchor, || false)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires NemoChonk Nano GGUF, matching MTP and gfx1201"]
fn nemochonk_companion_rollback() -> Result<()> {
    let mut rt = companion_runtime()?;
    for context in [0, 2304] {
        rt.reset_state()?;
        for ids in vec![4420; context].chunks(rt.tile) {
            rt.forward(ids, false, || false)?;
        }
        check_prefixes(&mut rt)?;
    }
    Ok(())
}

fn check_prefixes(rt: &mut Runtime) -> Result<()> {
    rt.forward(&[1, 3, 4420, 4], true, || false)?;
    let anchor = rt.sample_greedy()?;
    rt.checkpoint()?;
    let first = rt.position;
    let suffix = |rt: &Runtime| -> Result<Vec<u8>> {
        let k = rt.kv_caches.last().unwrap();
        let i = rt.idx_caches.last().unwrap();
        let mut bytes = vec![0u8; 4 * (k.bytes + 256)];
        k.live
            .part(first * k.bytes, 4 * k.bytes)
            .read(&mut bytes[..4 * k.bytes])?;
        i.live
            .part(first * 256, 4 * 256)
            .read(&mut bytes[4 * k.bytes..])?;
        Ok(bytes)
    };
    let original = suffix(rt)?;
    let mut chain = [anchor; 5];
    rt.with_draft(4, |rt| {
        for j in 0..4 {
            rt.draft(chain[j], j)?;
            chain[j + 1] = rt.sample_greedy()?;
        }
        Ok(())
    })?;
    assert!(original == suffix(rt)?);
    let failed = rt.with_draft(1, |rt| -> Result<()> {
        rt.draft(anchor, 0)?;
        anyhow::bail!("cancel")
    });
    assert!(failed.is_err() && original == suffix(rt)?);
    // Read every live prefix byte, including the companion and GDP states.
    let fingerprint = |rt: &Runtime| -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        let mut add = |span: Span| -> Result<()> {
            let mut bytes = vec![0u8; span.size()];
            span.read(&mut bytes)?;
            hash.update(bytes);
            Ok(())
        };
        for st in &rt.gdp_states {
            add(st.live_s)?;
            add(st.live_conv)?;
        }
        for k in &rt.kv_caches {
            add(k.live.part(0, rt.position * k.bytes))?;
        }
        for i in &rt.idx_caches {
            add(i.live.part(0, rt.position * 256))?;
        }
        add(rt.work.hidden.unwrap().floats(0, rt.spec.hidden_size))?;
        Ok(hash.finalize().to_vec())
    };
    let read_logits = |rt: &Runtime, row| -> Result<Vec<u32>> {
        let mut out = vec![0.; rt.spec.vocab_size];
        rt.logits_row(row, &mut out)?;
        Ok(out.into_iter().map(f32::to_bits).collect())
    };
    let mut expected = Vec::new();
    for &token in &chain {
        rt.forward(&[token], true, || false)?;
        expected.push((rt.sample_greedy()?, fingerprint(rt)?, read_logits(rt, 0)?));
    }
    // A restore leaves the later rows in place. Without other bytes there, a
    // row that is never committed would still match.
    let spoiled = {
        let keys = rt
            .idx_caches
            .iter()
            .map(|i| i.live.part(first * 256, 5 * 256));
        let rows = |k: &kv::Cache| k.live.part(first * k.bytes, 5 * k.bytes);
        let mut spoiled = Vec::new();
        for span in rt.kv_caches.iter().map(rows).chain(keys) {
            let mut bytes = vec![0u8; span.size()];
            span.read(&mut bytes)?;
            bytes.iter_mut().for_each(|b| *b = !*b);
            spoiled.push((span, bytes));
        }
        spoiled
    };
    for prefix in 1..=5 {
        rt.restore(first)?;
        for (span, bytes) in &spoiled {
            span.upload(bytes)?;
        }
        rt.target(&chain, 5, true, || false)?;
        assert_eq!(rt.sample_row(prefix - 1)?, expected[prefix - 1].0);
        assert!(
            read_logits(rt, prefix - 1)? == expected[prefix - 1].2,
            "logits at {first}, prefix {prefix}"
        );
        rt.commit_prefix(&chain, prefix)?;
        assert_eq!(fingerprint(rt)?, expected[prefix - 1].1, "prefix {prefix}");
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and the nano target in SPUD_PPL_MODEL"]
fn shared_steps_nano() -> Result<()> {
    use crate::resident::tests::steps;
    let (model, limits) = steps::direct_model()?;
    let mut rt = Runtime::configured(&model, steps::CTX, Some(&limits))?;

    rt.gpu.diagnostics.submissions = Some(Default::default());
    steps::direct(&mut rt, "nano")
}
