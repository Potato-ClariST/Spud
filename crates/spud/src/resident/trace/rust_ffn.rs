//! Compare the feed-forward path with the pinned CPU graph, then supply
//! its mixed input to distinguish routing drift from projection error.
use super::*;
use crate::resident::weights::quant::Hc;
use std::collections::HashMap;
use std::io::{BufRead, Seek, SeekFrom};

const N: usize = 256;

fn values(file: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0; count * 4];
    file.read_exact(&mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

fn download(x: Span, count: usize) -> Result<Vec<f32>> {
    let mut data = vec![0f32; count];
    x.read(&mut data)?;
    ensure!(data.iter().all(|v| v.is_finite()));
    Ok(data)
}

#[test]
#[ignore = "requires the pinned stock --trace-layers output and verified UD-IQ4_XS"]
fn rust_ffn_components() -> Result<()> {
    let base = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let mut layers = File::open(base.join("stock-layers.bin"))?;
    let mut ffn = BufReader::new(File::open(base.join("stock-layers.bin.ffn"))?);
    let mut out = File::create(base.join("ffn.jsonl"))?;
    let mut limits = replay_limits("ffn", 262144, 3270, 4096)?;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(Gpu::open()?, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.cache.values == plan::KvValue::Q8 && !rt.gpu.policy.gpu_prompt_groups);
    let [streams, code, input, output, work] = rt.buffers(N);
    for line in include_str!("../../../../../tests/fixtures/phase-e-rust.txt").lines() {
        let name = line.split_whitespace().next().context("name")?;
        for id in line.split_whitespace().skip(3) {
            let mut b = [0; 4];
            layers.read_exact(&mut b)?;
            ensure!(u32::from_le_bytes(b) == id.parse::<u32>()?);
        }
        let size = (N * 8192 * 4) as i64;
        layers.seek(SeekFrom::Current(23 * size))?;
        let post = values(&mut layers, N * 8192)?;
        let final_state = values(&mut layers, N * 8192)?;
        layers.seek(SeekFrom::Current(16 * size))?;
        let mut stock = HashMap::new();
        for _ in 0..8 {
            let mut header = String::new();
            ffn.read_line(&mut header)?;
            let (tag, count) = header
                .trim()
                .split_once("-23 ")
                .context("layer 23 trace header")?;
            let count = count.parse::<usize>()?;
            let width = match tag {
                "hc_inject" => 4,
                "hc_gate" => 8192,
                "ffn_moe_logits" => 256,
                "ffn_moe_topk" => 8,
                "hc_mixed" | "ffn_shexp_gated" | "ffn_moe_out" | "ffn_out" => 2048,
                _ => anyhow::bail!("unknown stock tensor {tag}"),
            };
            ensure!(count == N * width);
            ensure!(
                stock
                    .insert(tag.to_string(), values(&mut ffn, count)?)
                    .is_none()
            );
        }
        for replace in [false, true] {
            streams.upload(&post)?;
            let op = Ops {
                gpu: &rt.gpu,
                layer: &rt.weights.layers[23],
                streams,
                code,
                input,
                output,
                work,
                pos: 0,
                n: N,
            };
            let packed = op.read(Hc::Ffn)?;
            ensure!(packed.is_none());
            let mut errors = serde_json::Map::new();
            let mut compare = |key: &str, x: Vec<f32>| -> Result<()> {
                let expected = &stock[key];
                ensure!(x.len() == expected.len() && expected.iter().all(|v| v.is_finite()));
                errors.insert(
                    key.to_owned(),
                    serde_json::json!(crate::relative(expected, &x)),
                );
                Ok(())
            };
            compare(
                "hc_gate",
                download(work.floats(N * 8192, N * 8192), N * 8192)?,
            )?;
            compare("hc_mixed", download(input, N * 2048)?)?;
            let inject = download(code, N * 260)?;
            let actual: Vec<_> = inject
                .as_chunks::<260>()
                .0
                .iter()
                .flat_map(|row| row[256..].iter().copied())
                .collect();
            let expected: Vec<_> = stock["hc_inject"]
                .iter()
                .map(|v| 2. / (1. + (-v).exp()))
                .collect();
            let inject_error = crate::relative(&expected, &actual);
            ensure!(inject_error.is_finite());
            if replace {
                input.upload(&stock["hc_mixed"])?;
            }
            op.moe(
                (None, false),
                &mut rt.pinned,
                &rt.pool,
                rt.quantized,
                rt.stream.as_mut(),
                None,
            )?;
            let scores = download(input.floats(N * 2048, N * 256), N * 256)?;
            let mut changed = 0;
            for (i, row) in scores.as_chunks::<256>().0.iter().enumerate() {
                let mut ids: [usize; 256] = std::array::from_fn(|j| j);
                ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                let chosen = &stock["ffn_moe_topk"][i * 8..i * 8 + 8];
                ensure!(chosen.iter().enumerate().all(|(j, v)| v.to_bits() < 256
                    && !chosen[..j].iter().any(|u| u.to_bits() == v.to_bits())));
                if chosen
                    .iter()
                    .any(|v| !ids[..8].contains(&(v.to_bits() as usize)))
                {
                    changed += 1;
                }
            }
            compare("ffn_moe_logits", scores)?;
            let mut shared = download(work.floats(N * 1024, N * 2048), N * 2048)?;
            let gate = download(work.floats(N * 3072, N), N)?;
            let combined = download(output, N * 2048)?;
            for (i, x) in shared.iter_mut().enumerate() {
                *x *= gate[i / 2048];
            }
            compare(
                "ffn_moe_out",
                combined.iter().zip(&shared).map(|(a, b)| a - b).collect(),
            )?;
            compare("ffn_shexp_gated", shared)?;
            compare("ffn_out", combined)?;
            errors.insert("injection_gain".into(), serde_json::json!(inject_error));
            let residual = crate::relative(&final_state, &download(streams, N * 8192)?);
            ensure!(
                changed == 0 && residual <= 1e-3,
                "layer 23 {name} changed {changed} routes, residual {residual}"
            );
            let row = serde_json::json!({"case":name,"stock_input":replace,"delta":errors,"changed_sets":changed,"residual":residual});
            writeln!(out, "{row}")?;
            eprintln!("{name} {replace} {changed} {residual:.6}");
            run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
        }
    }
    ensure!(ffn.fill_buf()?.is_empty());
    Ok(())
}
