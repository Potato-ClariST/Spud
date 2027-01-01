//! Score the same target mask and input IDs exported by llama-perplexity.
use super::*;
#[cfg(feature = "matrix-trial")]
mod matrix;
use clap::Parser;
use spud_reference::Model;
use std::{env, fs, path::PathBuf};
mod decode;

#[test]
#[ignore = "requires a real dense GGUF and stock token file"]
fn dense_likelihood() -> Result<()> {
    let path = PathBuf::from(env::var("SPUD_PPL_MODEL")?);
    let folder = PathBuf::from(env::var("SPUD_PPL_DIR")?);
    let source = Model::open(&path, true)?;
    let tokens: Vec<u32> = serde_json::from_slice(&fs::read(folder.join("sample.tokens"))?)?;
    let n = 512;
    ensure!(!tokens.is_empty() && tokens.len().is_multiple_of(n));
    let cmd = crate::Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "input.gguf",
        "--ctx",
        "512",
        "--prefill-chunk",
        "512",
    ])?;
    let crate::Command::Plan(options) = cmd.command else {
        unreachable!()
    };
    eprintln!(
        "stock arithmetic controls Q8_F32={} RoPE_step={}",
        env::var_os("SPUD_PPL_Q8_FP32").is_some(),
        env::var_os("SPUD_PPL_ROPE_STEP").is_some()
    );
    let mut rt = Runtime::configured(&source, n, Some(&options.limits))?;
    let vocab = source.spec.vocab_size;
    let h = source.spec.hidden_size;
    let batch = env::var_os("SPUD_PPL_DECODE").is_none();
    let head = if batch {
        rt.gpu.alloc(vocab * n / 2 * 4)?
    } else {
        rt.work.logits
    };
    // Optional final scores for the stock per-position comparison. No
    // activations, layer hooks or changes to production inference.
    use std::io::{BufWriter, Write};
    let mut dump = env::var_os("SPUD_PPL_LOGITS")
        .map(fs::File::create)
        .transpose()?
        .map(BufWriter::new);
    let mut scores = vec![0f32; vocab];
    let mut raw = Vec::with_capacity(4 * vocab);
    let mut nll = 0.;
    let mut targets = 0;
    for block in tokens.chunks_exact(n) {
        rt.position = 0;
        let mut ids = block.to_vec();
        // llama-perplexity saves the original corpus IDs, then replaces
        // the first input of each independent window if add_bos is set.
        if source
            .inventory
            .tokenizer
            .get("add_bos_token")
            .is_some_and(|v| v == true)
        {
            ids[0] = source.spec.special_tokens.bos.context("missing BOS")?;
        }
        let start = n / 2;
        if batch {
            // A pair of equal panels exercises the short projection path.
            // Both sides score the same 255 transitions with the same split.
            let split = cfg!(feature = "matrix-trial")
                && env::var_os("SPUD_TRIAL_SPLIT_PREFILL").is_some_and(|s| s == "1");
            let rows = if split { start } else { n };
            for input in ids.chunks_exact(rows) {
                rt.forward(input, false, || false)?;
            }
            rt.logits(rt.work.x.floats((rows - start) * h, start * h), start, head)?;
        } else {
            for chunk in ids[..start].chunks(128) {
                rt.forward(chunk, false, || false)?;
            }
        }
        let before = nll;
        for (i, pair) in ids[start..].windows(2).enumerate() {
            if !batch {
                rt.forward(&pair[..1], true, || false)?;
            }
            head.floats(if batch { i * vocab } else { 0 }, vocab)
                .read(&mut scores)?;
            ensure!(scores.iter().all(|x| x.is_finite()));
            if let Some(file) = dump.as_mut() {
                raw.clear();
                raw.extend(scores.iter().flat_map(|x| x.to_le_bytes()));
                file.write_all(&raw)?;
            }
            let max = f64::from(scores[crate::best(&scores) as usize]);
            let z = scores
                .iter()
                .map(|&v| (f64::from(v) - max).exp())
                .sum::<f64>();
            nll += max + z.ln() - f64::from(scores[pair[1] as usize]);
            targets += 1;
        }
        eprintln!("chunk ppl={}", ((nll - before) / (start - 1) as f64).exp());
    }
    if let Some(mut file) = dump {
        file.flush()?;
    }
    ensure!(targets == tokens.len() / n * (n / 2 - 1) && nll.is_finite());
    eprintln!(
        "batch={batch} likelihood sample.tokens targets={targets} nll={} ppl={}",
        nll / targets as f64,
        (nll / targets as f64).exp()
    );
    Ok(())
}

// GPU time per kernel over one prompt, with the Q8_1 and the FP16 products.
#[test]
#[ignore = "requires gfx1201 and SPUD_PPL_MODEL, prints timings"]
fn dense_prompt_costs() -> Result<()> {
    let source = Model::open(&PathBuf::from(env::var("SPUD_PPL_MODEL")?), false)?;
    let tile = env::var("SPUD_TILE").unwrap_or("1024".into());
    let cmd = crate::Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "input.gguf",
        "--ctx",
        "16384",
        "--prefill-chunk",
        &tile,
    ])?;
    let crate::Command::Plan(options) = cmd.command else {
        unreachable!()
    };
    let mut rt = Runtime::configured(&source, 16384, Some(&options.limits))?;
    super::super::gpu::VerifyCosts::install_prefill(&mut rt.gpu)?;
    let ids: Vec<u32> = (0..8192).map(|i| 1000 + i * 7919 % 50000).collect();
    for half in [false, true] {
        rt.gpu.policy.prompt16 = half;
        for probed in [false, true] {
            rt.position = 0;
            let start = std::time::Instant::now();
            for chunk in ids.chunks(rt.tile) {
                let probe = rt.gpu.diagnostics.prefill_costs.as_mut().unwrap();
                if probed {
                    probe.get_mut().begin(chunk.len());
                }
                rt.forward(chunk, false, || false)?;
                let probe = rt.gpu.diagnostics.prefill_costs.as_mut().unwrap();
                probe.get_mut().finish()?;
            }
            eprintln!(
                "fp16={half} probed={probed} {:.3} s",
                start.elapsed().as_secs_f64()
            );
        }
        let probe = rt.gpu.diagnostics.prefill_costs.as_mut().unwrap().get_mut();
        eprintln!("COSTS {}", probe.report()?);
        probe.reset();
    }
    Ok(())
}

// Loss of every token of long texts with the Q8_1 and the FP16 prompt
// products on one runtime. llama-perplexity with one 8,192-token chunk scores
// the second half of the same tokens.
#[test]
#[ignore = "requires gfx1201, SPUD_PPL_MODEL, SPUD_TEXTS and SPUD_OUT"]
fn dense_prompt_loss() -> Result<()> {
    const N: usize = 8192;
    let texts = crate::resident::trace::scored_texts()?;
    let source = Model::open(&PathBuf::from(env::var("SPUD_PPL_MODEL")?), false)?;
    let out = PathBuf::from(env::var("SPUD_OUT")?);
    let tile = env::var("SPUD_TILE").unwrap_or("2048".into());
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
    let mut rt = Runtime::configured(&source, N, Some(&options.limits))?;
    let (vocab, h) = (source.spec.vocab_size, source.spec.hidden_size);
    let rows = 256;
    let head = rt.gpu.alloc(vocab * rows * 4)?;
    let mut scores = vec![0f32; vocab * rows];
    for (name, path) in &texts {
        // With the BOS of the model, as llama-perplexity reads the text.
        let text = fs::read_to_string(path)?;
        let mut ids = crate::tokenizer::encode(&source.inventory.tokenizer, &text)?;
        ensure!(ids.len() > N, "{path} is too short");
        let targets = ids[1..=N].to_vec();
        ids.truncate(N);
        for (mode, half) in [("q8", false), ("fp16", true)] {
            rt.gpu.policy.prompt16 = half;
            rt.position = 0;
            let mut losses: Vec<(f32, u32)> = vec![];
            for chunk in ids.chunks(rt.tile) {
                rt.forward(chunk, false, || false)?;
                for start in (0..chunk.len()).step_by(rows) {
                    let n = rows.min(chunk.len() - start);
                    // The head always takes the FP16 or Q8_1 path of its rows.
                    rt.logits(rt.work.x.floats(start * h, n * h), n, head)?;
                    head.floats(0, n * vocab).read(&mut scores[..n * vocab])?;
                    use rayon::prelude::*;
                    let at = losses.len();
                    losses.par_extend(scores[..n * vocab].par_chunks(vocab).enumerate().map(
                        |(i, row)| {
                            let best = crate::best(row);
                            let max = f64::from(row[best as usize]);
                            let z: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
                            let own = f64::from(row[targets[at + i] as usize]);
                            ((max + z.ln() - own) as f32, best)
                        },
                    ));
                }
            }
            ensure!(losses.len() == N && losses.iter().all(|l| l.0.is_finite()));
            let bytes: Vec<u8> = losses
                .iter()
                .flat_map(|(l, b)| [l.to_le_bytes(), b.to_le_bytes()].concat())
                .collect();
            fs::write(out.join(format!("{name}.{mode}.bin")), bytes)?;
            let ppl = |l: &[(f32, u32)]| {
                (l.iter().map(|l| f64::from(l.0)).sum::<f64>() / l.len() as f64).exp()
            };
            eprintln!(
                "{name} {mode} ppl {:.4} second half {:.4}",
                ppl(&losses),
                ppl(&losses[N / 2..N - 1])
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires HIP"]
fn packed_iq_matches_native() -> Result<()> {
    use spud_format::layout::Encoding::*;
    let mut g = Gpu::open_dense()?;
    let mut seed = 9u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (enc, size) in [(IQ3_XXS, 98usize), (IQ2_S, 82)] {
        for k in [6656usize, 19968] {
            let n = 128;
            let x = g.alloc(k * 4)?;
            x.upload(
                &(0..k)
                    .map(|_| (rand() as f32 - 128.) / 128.)
                    .collect::<Vec<_>>(),
            )?;
            let pack = g.alloc(k * 4)?;
            let y = g.alloc(n * 4)?;
            let mut matrices = vec![];
            for _ in 0..2 {
                let mut bytes = vec![0u8; k * n / 256 * size];
                for chunk in bytes.chunks_exact_mut(size) {
                    chunk[1] = 0x18;
                    for b in &mut chunk[2..] {
                        *b = rand();
                    }
                }
                let data = g.alloc(bytes.len())?;
                data.upload(&bytes)?;
                matrices.push((Matrix { data, k, n, enc }, bytes));
            }
            let m = matrices[0].0;
            let a = linear::pack(&g, m, x, pack, 1)?;
            let run = |g: &Gpu| -> Result<Vec<u32>> {
                let mut value = vec![0; 2 * n];
                linear::project(g, m, a, y, 1)?;
                y.read(&mut value[..n])?;
                ensure!(linear::pair(g, m, matrices[1].0, a, y)?);
                y.read(&mut value[n..])?;
                Ok(value)
            };
            let expected = run(&g)?;
            for restore in [false, true] {
                for (m, raw) in &matrices {
                    g.launch(
                        c"iq_repack",
                        raw.len() / (32 * size),
                        256,
                        &mut [
                            m.data.into(),
                            (size as u32).into(),
                            u32::from(restore).into(),
                        ],
                    )?;
                    if restore {
                        let mut bytes = vec![0u8; raw.len()];
                        m.data.read(&mut bytes)?;
                        ensure!(bytes == *raw, "repack round-trip failed");
                    } else {
                        g.packed_iq.insert(m.data.into());
                    }
                }
                if !restore {
                    let actual = run(&g)?;
                    for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
                        ensure!(
                            a == b,
                            "{enc:?} K={k}, row {i}: native {} packed {}",
                            f32::from_bits(*a),
                            f32::from_bits(*b)
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and the muse target in SPUD_PPL_MODEL"]
fn shared_steps_muse() -> Result<()> {
    use crate::resident::tests::steps;
    let (model, limits) = steps::direct_model()?;
    let mut rt = Runtime::configured(&model, steps::CTX, Some(&limits))?;
    rt.graph_enabled = false;
    rt.gpu.diagnostics.submissions = Some(Default::default());
    steps::direct(&mut rt, "muse")
}
